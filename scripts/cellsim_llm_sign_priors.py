"""LLM-informed sign priors for the compiled embedding cell.

Extracts directional knowledge from cellgemma-e4b via SHORT constrained
generations (30 tokens instead of 512), parses the +GENE/-GENE emissions,
and builds a signed adjacency matrix that overlays the unsigned embedding
operator.

This gives CellSim the sign information it lacks (sign accuracy 0.41 vs
Pillar I's 0.82) without running full autoregressive inference.

Pipeline:
  1. For each of 138 measured knockdown genes, run a 30-token FSM-constrained
     generation (K=1, T=0.7) to get the model's top predicted signed genes.
  2. Parse +GENE/-GENE tokens into a signed adjacency matrix S[source, target]
     = +1 (up) or -1 (down).
  3. Build the signed operator: (1 - decay) I + gain * (embedding_off + alpha * S)
  4. Run compiled knockdown responses through the signed operator.
  5. Score against measured K562 deltas (fit/eval split, no leakage).
  6. Compare to unsigned baseline and Pillar I.

Usage:
    python scripts/cellsim_llm_sign_priors.py [--from-cache]

    --from-cache  Reuse an existing probe cache (all 138 knockdowns present)
                  and skip model loading entirely; CPU-only rescoring.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

MODEL_DIR = Path(os.environ.get("CELLGEMMA_MODEL_DIR", r"E:\models\cellgemma-e4b"))
PIE_DIR = Path(os.environ.get("PIE_REPLOGLE_DIR", r"E:\models\benchmarks\pie_replogle\preprocessed"))
OUT = Path(os.environ.get("CELLSIM_SIGN_OUT", r"E:\models\benchmarks\pie_replogle\cellsim_llm_sign_priors.json"))

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from cellgemma_plus.assets import (
    build_pseudobulk_control,
    build_prompt,
    parse_residual_tokens_audited,
)
from cellgemma_plus.calibrate import score_lfc_predictions
from cellgemma_plus.fsm import CellGemmaPlusEngine
from cellgemma_plus.types import GeneticPerturbation, RunConfig
from build_embedding_cell import (
    DECAY,
    GAIN,
    SPARSITY_K,
    STEPS,
    embedding_operator,
    load_embeddings,
    load_panel,
)
from cellgemma_plus.virtual_cell import (
    ExactTransitionBlock,
    ReferenceCell,
    passes_trace_spec,
    replay_block,
    verify_transition,
)


PROBE_TOKENS = 30  # short generation: ~15 signed emissions per knockdown
ALPHA_GRID = (0.5, 1.0, 2.0, 4.0)  # sign overlay weight multiplier


def decoder_shared_genes(
    panel: list[str],
    pie_pos: dict[str, int],
    model_dir: Path = MODEL_DIR,
) -> list[str]:
    """Return panel ∩ PIE ∩ decoder-vocabulary genes in panel order.

    This is the coordinate set used by the unified three-way benchmark. It is
    deliberately separate from the knockdown-gene set: a measured knockdown can
    be compiled/probed even when its own gene is absent from these coordinates.
    """
    decoder_path = model_dir / "decoders" / "k562" / "mean_delta_global.json"
    if not decoder_path.exists():
        raise FileNotFoundError(f"decoder vocabulary not found: {decoder_path}")
    decoder_genes = {
        str(gene).upper()
        for gene in json.loads(decoder_path.read_text(encoding="utf-8"))
    }
    return [gene for gene in panel if gene in pie_pos and gene in decoder_genes]


def load_measured() -> tuple[dict[str, np.ndarray], dict[str, int]]:
    meta = json.loads((PIE_DIR / "meta.json").read_text(encoding="utf-8"))
    pie_genes = [g.upper() for g in meta["genes"]]
    pie_pos = {g: i for i, g in enumerate(pie_genes)}
    delta_p = np.load(PIE_DIR / "delta_p.npy")
    ctx_ids = np.load(PIE_DIR / "ctx_ids.npy")
    pert_ids = np.load(PIE_DIR / "pert_ids.npy")
    id_to_pert = {v: k.upper() for k, v in meta["pert_to_id"].items()}
    k562 = meta["context_to_id"]["k562"]
    kd = {id_to_pert[int(pert_ids[r])]: delta_p[r] for r in np.flatnonzero(ctx_ids == k562)}
    return kd, pie_pos


def run_sign_probes(
    engine: CellGemmaPlusEngine,
    genes: list[str],
    cache_path: Path,
) -> dict[str, list[tuple[str, float]]]:
    """Run short constrained generations and parse signed gene emissions.

    Returns {source_gene: [(target_gene, sign), ...]} where sign is +1 or -1.
    """
    cache: dict[str, Any] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    pb_ctrl = build_pseudobulk_control("k562", model_dir=MODEL_DIR)
    assets = engine.get_decoder_assets("k562")
    kg = engine.get_kg_sentences()
    gene_to_idx = {g: i for i, g in enumerate(pb_ctrl.genes)}

    results: dict[str, list[tuple[str, float]]] = {}
    for i, gene in enumerate(genes, 1):
        key = f"probe::{gene}"
        if key in cache:
            results[gene] = [(t, float(s)) for t, s in cache[key]]
            continue

        t0 = time.perf_counter()
        pert = GeneticPerturbation(gene, mode="knockdown")
        b_pb = build_prompt(pb_ctrl, pert, assets.mean_deltas, kg_sentences=kg)

        # Short constrained generation: 30 tokens, K=1, T=0.7
        raw = engine.generate_raw_batch(
            b_pb.turn_wrapped_prompt,
            allowed_genes=pb_ctrl.genes,
            dataset="k562",
            config=RunConfig(
                do_sample=True,
                temperature=0.7,
                max_new_tokens=PROBE_TOKENS,
                seed=4200 + i,
                constrained=True,
                prevent_duplicate_genes=True,
            ),
        )

        raw_text = raw[0]["raw_text"]
        audit = parse_residual_tokens_audited(raw_text, gene_to_idx)
        signed_genes: list[tuple[str, float]] = [(g, 1.0) for g in audit.up_genes]
        signed_genes.extend((g, -1.0) for g in audit.down_genes)

        results[gene] = signed_genes
        cache[key] = [[t, s] for t, s in signed_genes]
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
        print(f"  [probe {i}/{len(genes)}] {gene}: {len(signed_genes)} signed genes, {time.perf_counter() - t0:.1f}s", flush=True)

    return results


def load_sign_matrix_from_cache(
    cache_path: Path,
    genes: list[str],
) -> dict[str, list[tuple[str, float]]]:
    """Load every cached probe emission without constructing an LLM engine.

    The cache must contain all requested genes. Failing loudly on an
    incomplete cache prevents silently scoring a partial sign overlay.
    """
    if not cache_path.exists():
        raise FileNotFoundError(f"probe cache not found: {cache_path}")

    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    missing = [gene for gene in genes if f"probe::{gene}" not in cache]
    if missing:
        preview = ", ".join(missing[:5])
        raise RuntimeError(
            f"probe cache is incomplete: missing {len(missing)}/{len(genes)} "
            f"knockdowns (first missing: {preview})"
        )

    sign_matrix: dict[str, list[tuple[str, float]]] = {}
    for gene in genes:
        entries: list[tuple[str, float]] = []
        for target, sign in cache[f"probe::{gene}"]:
            sign_value = float(sign)
            if sign_value == 0.0:
                continue
            entries.append((str(target).upper(), 1.0 if sign_value > 0 else -1.0))
        sign_matrix[gene] = entries
    return sign_matrix


def build_signed_operator(
    embed: np.ndarray,
    panel: list[str],
    sign_matrix: dict[str, list[tuple[str, float]]],
    alpha: float,
    k: int = SPARSITY_K,
    gain: float = GAIN,
    decay: float = DECAY,
    sign_convention: str = "response",
) -> np.ndarray:
    """Embedding operator with LLM-informed signed overlay.

    operator = (1 - decay) I + gain * (embedding_off + alpha * S)
    where S[target, source] carries the LLM-predicted sign.

    Sign convention matters. The probe emits +1 for a target that goes UP when
    the source is knocked down (its ``up_genes`` list; the Stage-2 decoder is
    fed ``is_up=1.0`` for those). But the reference dynamics are
    ``psi <- shock + A @ psi``, and a knockdown zeroes the source shock, so the
    first-order response of a direct target is ``-A[target, source]``: an
    up-regulated target requires a NEGATIVE edge. Adding the emission sign
    directly therefore inverts every edge (this is the same convention as the
    DoRothEA cell, where a +1 stimulation edge is a positive operator entry and
    the target moves down under knockdown).

    ``sign_convention="response"`` (default) negates the emission sign so the
    knockdown response matches the probe. ``"edge"`` keeps the raw sign for
    callers that already supply DoRothEA-style edge signs.
    """
    if sign_convention not in ("response", "edge"):
        raise ValueError(f"sign_convention must be 'response' or 'edge', got {sign_convention!r}")
    edge_sign = -1.0 if sign_convention == "response" else 1.0
    unit = embed / np.maximum(np.linalg.norm(embed, axis=1, keepdims=True), 1e-12)
    sim = unit @ unit.T
    baseline = float(np.median(sim))
    n = len(embed)
    off = np.zeros((n, n))
    for i in range(n):
        order = np.argsort(-sim[i])
        taken = 0
        for j in order:
            if j == i:
                continue
            w = float(sim[i, j] - baseline)
            if w <= 0.0:
                break
            off[j, i] = w
            taken += 1
            if taken >= k:
                break

    pos = {g: i for i, g in enumerate(panel)}
    S = np.zeros((n, n))
    n_edges = 0
    for src, targets in sign_matrix.items():
        if src not in pos:
            continue
        for tgt, sign in targets:
            if tgt not in pos:
                continue
            S[pos[tgt], pos[src]] += edge_sign * sign
            n_edges += 1

    interaction = off + alpha * S
    operator = (1.0 - decay) * np.eye(n) + gain * interaction
    norm = float(np.linalg.norm(operator, ord=2))
    cap = 0.8
    if norm > cap:
        operator *= cap / norm
    print(f"  signed overlay: {n_edges} LLM edges, alpha={alpha}, spectral norm {norm:.4f}")
    return operator


def compiled_responses(
    operator: np.ndarray,
    panel: list[str],
    genes: list[str],
    steps: int = STEPS,
) -> dict[str, np.ndarray]:
    cell = ReferenceCell(operator, np.eye(len(panel)))
    rng = np.random.default_rng(0)
    shocks = rng.normal(scale=0.25, size=(2, len(panel)))
    reports = verify_transition(cell, shocks, steps=5)
    if not all(passes_trace_spec(r) for r in reports):
        raise SystemExit("trace gate failed; biology blocked")

    block = ExactTransitionBlock(cell)
    basal = np.ones(len(panel))
    control = replay_block(block, torch.from_numpy(basal.astype(np.float32)), steps)[-1].numpy().astype(np.float64)
    responses: dict[str, np.ndarray] = {}
    for gene in genes:
        pos = panel.index(gene)
        shock = basal.copy()
        shock[pos] = 0.0
        state = replay_block(block, torch.from_numpy(shock.astype(np.float32)), steps)[-1].numpy().astype(np.float64)
        responses[gene] = state - control
    return responses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-cache",
        action="store_true",
        help="Load a complete existing probe cache and skip model loading.",
    )
    args = parser.parse_args()

    # Load data
    panel, ctrl_expr = load_panel(400)
    embed, panel = load_embeddings(panel)
    embed = np.asarray(embed, dtype=np.float32)
    print(f"panel: {len(panel)} genes, embedding: {embed.shape}")

    kd, pie_pos = load_measured()
    # Score on the unified benchmark coordinates (panel ∩ PIE ∩ decoder, 354
    # genes) so results are directly comparable to Stock/Pillar I. Compilation
    # and probes still cover every measured knockdown on the panel (138 genes),
    # including sources absent from the scoring coordinates.
    shared = decoder_shared_genes(panel, pie_pos, MODEL_DIR)
    shared_idx = np.array([panel.index(g) for g in shared])
    pie_idx = np.array([pie_pos[g] for g in shared])
    measured = [g for g in panel if g in pie_pos and g in kd]
    print(f"unified scoring genes: {len(shared)}, measured knockdowns: {len(measured)}")

    # Fit/eval split
    rng = np.random.default_rng(1)
    order = rng.permutation(len(measured))
    fit_genes = [measured[i] for i in order[: len(order) // 2]]
    eval_genes = [measured[i] for i in order[len(order) // 2:]]
    print(f"fit: {len(fit_genes)}, eval: {len(eval_genes)}")

    # Baseline: unsigned embedding cell
    base_op = embedding_operator(embed)
    base_resp = compiled_responses(base_op, panel, measured)
    print(f"baseline compiled: done")

    def score_on(preds: dict[str, np.ndarray], genes: list[str]) -> dict[str, float]:
        rows = []
        for gene in genes:
            if gene not in kd:
                continue
            pred = preds[gene][shared_idx]
            obs = kd[gene][pie_idx]
            t_idx = shared.index(gene) if gene in shared else None
            s = score_lfc_predictions(pred, obs, t_idx)
            rows.append(s)
        if not rows:
            return {"scored": 0}
        return {
            "scored": len(rows),
            "mean_pearson": round(float(np.mean([r["pearson_delta"] for r in rows])), 6),
            "mean_deg50": round(float(np.mean([r["deg50_pearson"] for r in rows])), 6),
            "mean_deg50_excl_target": round(float(np.mean([r["deg50_pearson_excl_target"] for r in rows])), 6),
            "mean_sign_acc": round(float(np.mean([r["deg50_sign_acc"] for r in rows])), 6),
            "mean_rmse": round(float(np.mean([r["rmse"] for r in rows])), 6),
        }

    results: dict[str, Any] = {}
    results["baseline"] = {"fit": score_on(base_resp, fit_genes), "eval": score_on(base_resp, eval_genes)}
    print(f"baseline fit: {results['baseline']['fit']}")
    print(f"baseline eval: {results['baseline']['eval']}")

    results["sign_convention"] = "response"
    results["n_shared_genes"] = len(shared)
    results["scoring_coordinates"] = "panel ∩ PIE ∩ decoder vocabulary"

    # Load LLM sign probes, or reuse the complete cache when requested.
    probe_cache = Path(str(OUT).replace(".json", "_probe_cache.json"))
    if args.from_cache:
        print(f"\n=== LLM sign probes loaded from cache: {probe_cache} ===")
        sign_matrix = load_sign_matrix_from_cache(probe_cache, measured)
    else:
        print(f"\n=== LLM sign probes ({PROBE_TOKENS} tokens each) ===")
        engine = CellGemmaPlusEngine(MODEL_DIR, allow_cpu=False)
        engine.ensure_loaded()
        sign_matrix = run_sign_probes(engine, measured, probe_cache)
        # Free the engine before building operators
        del engine
        torch.cuda.empty_cache()

    n_signed = sum(len(v) for v in sign_matrix.values())
    print(f"total signed emissions: {n_signed} across {len(sign_matrix)} knockdowns")

    # Build signed operators and score
    for alpha in ALPHA_GRID:
        t0 = time.perf_counter()
        op = build_signed_operator(embed, panel, sign_matrix, alpha)
        resp = compiled_responses(op, panel, measured)
        dt = time.perf_counter() - t0
        f = score_on(resp, fit_genes)
        e = score_on(resp, eval_genes)
        results[f"signed_alpha{alpha}"] = {"fit": f, "eval": e, "time_s": round(dt, 1)}
        print(f"alpha={alpha}: fit r={f.get('mean_pearson', float('nan')):+.4f} sign={f.get('mean_sign_acc', float('nan')):.4f} | eval r={e.get('mean_pearson', float('nan')):+.4f} sign={e.get('mean_sign_acc', float('nan')):.4f}")

    # Select alpha on the fit split only; eval remains an untouched check.
    candidates = {k: v for k, v in results.items() if k.startswith("signed_alpha")}
    best_alpha = max(candidates, key=lambda k: candidates[k]["fit"].get("mean_pearson", -9))
    print(f"\nbest alpha on fit: {best_alpha}")

    alpha_val = float(best_alpha.replace("signed_alpha", ""))
    op_best = build_signed_operator(embed, panel, sign_matrix, alpha_val)
    resp_best = compiled_responses(op_best, panel, measured)
    full = score_on(resp_best, measured)
    results["full_best"] = full
    print(f"full {len(measured)} best: {full}")

    # Save
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nResults saved to {OUT}")


if __name__ == "__main__":
    main()
