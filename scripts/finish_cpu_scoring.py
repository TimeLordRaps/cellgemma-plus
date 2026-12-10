"""CPU-only completion of the Dec 8-9 threads (no GPU, no model load).

1. LLM sign priors from the 118 cached 30-token probes (20 probes still need
   a GPU run; they are reported as missing, not imputed). Scores the signed
   operator over the alpha grid on the same fit/eval split as the transplant.
2. Propagated-sign transplant: the direct DoRothEA overlay is vacuous on the
   top-expressed panel (0 of 6613 edges have both endpoints on panel; only 3
   TF sources are panel genes). Instead, each panel source inherits the mean
   DoRothEA sign over edges from its embedding-space neighbors to panel
   targets, giving a signed overlay on the existing embedding edges.
3. Paired statistics for the completed 8192-token subset (n=10).

Usage:
    python scripts/finish_cpu_scoring.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from cellgemma_plus.calibrate import paired_bootstrap_ci, score_lfc_predictions
from cellgemma_plus.virtual_cell import (
    ExactTransitionBlock,
    ReferenceCell,
    passes_trace_spec,
    replay_block,
    verify_transition,
)
from build_embedding_cell import (
    DECAY,
    GAIN,
    SPARSITY_K,
    STEPS,
    embedding_operator,
    load_embeddings,
    load_panel,
)
from cellsim_pillar_transplant import load_signed_edges, REGULON
from cellsim_llm_sign_priors import build_signed_operator, load_measured

BENCH = Path(r"E:\models\benchmarks\pie_replogle")
PROBE_CACHE = BENCH / "cellsim_llm_sign_priors_probe_cache.json"
STOCK_8192 = BENCH / "stock_8192_subset.json"
OUT = BENCH / "finish_cpu_scoring.json"
MODEL_DIR = Path(r"E:\models\cellgemma-e4b")


def compiled_responses(operator: np.ndarray, panel: List[str], genes: List[str], steps: int = STEPS) -> Dict[str, np.ndarray]:
    cell = ReferenceCell(operator, np.eye(len(panel)))
    rng = np.random.default_rng(0)
    shocks = rng.normal(scale=0.25, size=(2, len(panel)))
    reports = verify_transition(cell, shocks, steps=5)
    if not all(passes_trace_spec(r) for r in reports):
        raise SystemExit("trace gate failed; biology blocked")
    block = ExactTransitionBlock(cell)
    basal = np.ones(len(panel))
    control = replay_block(block, torch.from_numpy(basal.astype(np.float32)), steps)[-1].numpy().astype(np.float64)
    responses: Dict[str, np.ndarray] = {}
    for gene in genes:
        pos = panel.index(gene)
        shock = basal.copy()
        shock[pos] = 0.0
        state = replay_block(block, torch.from_numpy(shock.astype(np.float32)), steps)[-1].numpy().astype(np.float64)
        responses[gene] = state - control
    return responses


def propagated_signed_operator(
    embed: np.ndarray,
    panel: List[str],
    edges: Dict[tuple, float],
    signed_gain: float = 1.0,
    k: int = SPARSITY_K,
    gain: float = GAIN,
    decay: float = DECAY,
    n_neighbors: int = 10,
) -> np.ndarray:
    """Embedding operator whose existing edges carry propagated DoRothEA signs.

    For each panel source s and panel target t on an embedding edge, the sign
    is the mean DoRothEA consensus sign over edges (u -> v) where u ranges
    over s's nearest embedding neighbors and v over t's (both including
    themselves). Edges with no signed evidence keep the unsigned weight.
    """
    unit = embed / np.maximum(np.linalg.norm(embed, axis=1, keepdims=True), 1e-12)
    sim = unit @ unit.T
    baseline = float(np.median(sim))
    n = len(embed)
    pos = {g: i for i, g in enumerate(panel)}

    # neighbor sets per panel gene (including self), by embedding cosine
    neighbor_sets: List[List[str]] = []
    for i in range(n):
        order = np.argsort(-sim[i])[: n_neighbors + 1]
        neighbor_sets.append([panel[j] for j in order])

    edges_by_source: Dict[str, List[tuple]] = {}
    for (s2, t2), sign in edges.items():
        edges_by_source.setdefault(s2, []).append((t2, sign))

    off = np.zeros((n, n))
    n_signed = 0
    for i in range(n):
        order = np.argsort(-sim[i])
        src_neighbors = neighbor_sets[i]
        taken = 0
        for j in order:
            if j == i:
                continue
            w = float(sim[i, j] - baseline)
            if w <= 0.0:
                break
            tgt_neighbors = set(neighbor_sets[j])
            votes = [
                sign
                for nb in src_neighbors
                for (t2, sign) in edges_by_source.get(nb, [])
                if t2 in tgt_neighbors
            ]
            if votes:
                w = w * float(np.mean(votes))
                n_signed += 1
            off[j, i] = w
            taken += 1
            if taken >= k:
                break

    operator = (1.0 - decay) * np.eye(n) + gain * (off + signed_gain * 0.0) if signed_gain == 0 else None
    # signed_gain scales the signed part relative to unsigned magnitude:
    # rebuild as unsigned + signed_gain * (signed - unsigned) on signed edges.
    if signed_gain != 1.0:
        unsigned = np.zeros((n, n))
        for i in range(n):
            order = np.argsort(-sim[i])
            taken = 0
            for j in order:
                if j == i:
                    continue
                w = float(sim[i, j] - baseline)
                if w <= 0.0:
                    break
                unsigned[j, i] = w
                taken += 1
                if taken >= k:
                    break
        operator = (1.0 - decay) * np.eye(n) + gain * (unsigned + signed_gain * (off - unsigned))
    else:
        operator = (1.0 - decay) * np.eye(n) + gain * off
    norm = float(np.linalg.norm(operator, ord=2))
    cap = 0.8
    if norm > cap:
        operator *= cap / norm
    print(f"  propagated signs: {n_signed} signed embedding edges, signed_gain={signed_gain}, norm {norm:.4f}")
    return operator


def main() -> None:
    results: Dict[str, object] = {}

    # --- 8192 paired stats (already-complete GPU run) ---
    stock = json.loads(STOCK_8192.read_text(encoding="utf-8"))
    rows = stock["_summary"]["rows"]
    r512 = np.array([r["stock_512"] for r in rows], dtype=np.float64)
    r8192 = np.array([r["stock_8192"] for r in rows], dtype=np.float64)
    rsim = np.array([r["cellsim"] for r in rows], dtype=np.float64)
    results["stock_8192_paired"] = {
        "n": len(rows),
        "mean_512": round(float(r512.mean()), 4),
        "mean_8192": round(float(r8192.mean()), 4),
        "mean_cellsim": round(float(rsim.mean()), 4),
        "diff_8192_minus_512": paired_bootstrap_ci(r8192 - r512),
        "diff_cellsim_minus_8192": paired_bootstrap_ci(rsim - r8192),
        "wins_8192_over_512": int(np.sum(r8192 > r512)),
        "wins_cellsim_over_8192": int(np.sum(rsim > r8192)),
        "hit_cap_8192": int(sum(1 for r in rows if r["gene_tokens_8192"] >= 4096)),
        "note": "gene_tokens counted by whitespace split of raw text; 4096 = two trajectories hit the 8192-token cap exactly (2 tokens/gene emission).",
    }
    print("8192 paired:", json.dumps(results["stock_8192_paired"], indent=1))

    # --- shared setup for CPU scoring ---
    panel, _ctrl = load_panel(400)
    embed, panel = load_embeddings(panel)
    embed = np.asarray(embed, dtype=np.float32)
    kd, pie_pos = load_measured()
    mdg = json.loads((MODEL_DIR / "decoders" / "k562" / "mean_delta_global.json").read_text(encoding="utf-8"))
    cg_g2i = {g.upper(): int(i) for g, i in mdg.items()}
    shared = [g for g in panel if g in pie_pos and g in cg_g2i]
    shared_idx = np.array([panel.index(g) for g in shared])
    pie_idx = np.array([pie_pos[g] for g in shared])
    measured = [g for g in shared if g in kd]
    rng = np.random.default_rng(1)
    order = rng.permutation(len(measured))
    fit_genes = [measured[i] for i in order[: len(order) // 2]]
    eval_genes = [measured[i] for i in order[len(order) // 2:]]
    print(f"panel {len(panel)}, shared {len(shared)}, measured {len(measured)}, fit {len(fit_genes)}, eval {len(eval_genes)}")

    def score_on(preds: Dict[str, np.ndarray], genes: List[str]) -> Dict[str, float]:
        rows_s = []
        for gene in genes:
            if gene not in kd:
                continue
            pred = preds[gene][shared_idx]
            obs = kd[gene][pie_idx]
            t_idx = shared.index(gene) if gene in shared else None
            rows_s.append(score_lfc_predictions(pred, obs, t_idx))
        if not rows_s:
            return {"scored": 0}
        return {
            "scored": len(rows_s),
            "mean_pearson": round(float(np.mean([r["pearson_delta"] for r in rows_s])), 6),
            "mean_deg50_excl_target": round(float(np.mean([r["deg50_pearson_excl_target"] for r in rows_s])), 6),
            "mean_sign_acc": round(float(np.mean([r["deg50_sign_acc"] for r in rows_s])), 6),
            "mean_rmse": round(float(np.mean([r["rmse"] for r in rows_s])), 6),
        }

    base_op = embedding_operator(embed)
    base_resp = compiled_responses(base_op, panel, measured)
    results["baseline"] = {"fit": score_on(base_resp, fit_genes), "eval": score_on(base_resp, eval_genes)}
    print("baseline:", results["baseline"])

    # --- 1. LLM sign priors from cached probes (CPU only) ---
    cache = json.loads(PROBE_CACHE.read_text(encoding="utf-8"))
    sign_matrix = {
        k.replace("probe::", ""): [(t, float(s)) for t, s in v]
        for k, v in cache.items()
        if k.startswith("probe::")
    }
    probed = [g for g in measured if g in sign_matrix]
    missing = [g for g in measured if g not in sign_matrix]
    results["llm_sign_priors"] = {
        "probed_measured": len(probed),
        "missing_measured_needs_gpu": missing,
        "note": "20 probes were not run before the Dec 9 handoff stopped at 118/138; scoring uses probed genes only.",
    }
    print(f"LLM probes: {len(probed)} measured genes probed, missing {len(missing)}")
    for alpha in (0.5, 1.0, 2.0, 4.0):
        t0 = time.perf_counter()
        op = build_signed_operator(embed, panel, sign_matrix, alpha)
        resp = compiled_responses(op, panel, probed)
        f = score_on(resp, [g for g in fit_genes if g in sign_matrix])
        e = score_on(resp, [g for g in eval_genes if g in sign_matrix])
        results["llm_sign_priors"][f"alpha{alpha}"] = {"fit": f, "eval": e, "time_s": round(time.perf_counter() - t0, 1)}
        print(f"llm alpha={alpha}: fit r={f.get('mean_pearson', float('nan')):+.4f} sign={f.get('mean_sign_acc', float('nan')):.4f} | eval r={e.get('mean_pearson', float('nan')):+.4f} sign={e.get('mean_sign_acc', float('nan')):.4f}")

    # --- 2. Propagated DoRothEA signs ---
    edges = load_signed_edges(REGULON)
    results["propagated_signs"] = {"dorothea_edges": len(edges)}
    for sg in (0.5, 1.0, 2.0):
        t0 = time.perf_counter()
        op = propagated_signed_operator(embed, panel, edges, signed_gain=sg)
        resp = compiled_responses(op, panel, measured)
        f = score_on(resp, fit_genes)
        e = score_on(resp, eval_genes)
        results["propagated_signs"][f"sg{sg}"] = {"fit": f, "eval": e, "time_s": round(time.perf_counter() - t0, 1)}
        print(f"propagated sg={sg}: fit r={f.get('mean_pearson', float('nan')):+.4f} sign={f.get('mean_sign_acc', float('nan')):.4f} | eval r={e.get('mean_pearson', float('nan')):+.4f} sign={e.get('mean_sign_acc', float('nan')):.4f}")

    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nResults saved to {OUT}")


if __name__ == "__main__":
    main()
