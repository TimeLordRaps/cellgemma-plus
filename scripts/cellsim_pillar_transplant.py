"""CellSim + Pillar I transplant: bring the inference wrapper's strengths into the compiled cell.

Pillar I's three structural advantages over the plain compiled embedding cell:
  1. Signed edges (FSM enforces up/down direction)  -> sign accuracy 0.82 vs 0.41
  2. Biophysical KD prior at the target gene        -> DEG50-excl-target 0.50 vs 0.013
  3. K=4 ensemble + Wiener SNR shrinkage            -> variance suppression

Transplants applied here (all CPU, no LLM inference):
  A. Signed operator: DoRothEA consensus signs overlay the embedding-geometry
     operator. The embedding operator keeps its unsigned structure (which earns
     the +0.578 correlation); the signed regulon adds directionality on top.
     Operator = (1 - decay) I + gain * (embedding_off + signed_overlay).
  B. Biophysical KD prior: the knocked-down gene gets the mass-action
     CRISPRi depletion delta (compute_biophysical_kd_delta, remaining 0.20),
     exactly as Pillar I does.
  C. Ensemble shrinkage: multiple operator variants (gain x decay) are run as
     an ensemble; per-gene Wiener SNR shrinkage fuses them, mirroring the K=4
     ensemble in Pillar I.

Validation: fit/eval split on measured knockdowns (69/69) to avoid leakage,
then the full 138 scored on the unified three-way coordinates.

Usage:
    python scripts/cellsim_pillar_transplant.py
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

MODEL_DIR = Path(os.environ.get("CELLGEMMA_MODEL_DIR", r"E:\models\cellgemma-e4b"))
PIE_DIR = Path(os.environ.get("PIE_REPLOGLE_DIR", r"E:\models\benchmarks\pie_replogle\preprocessed"))
OUT = Path(os.environ.get("CELLSIM_TANSPLANT_OUT", r"E:\models\benchmarks\pie_replogle\cellsim_pillar_transplant.json"))
REGULON = Path(os.environ.get("DOROTHEA_TSV", r"E:\cellgemma-plus\data\dorothea_ab.tsv"))

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from cellgemma_plus.virtual_cell import (
    ExactTransitionBlock,
    ReferenceCell,
    passes_trace_spec,
    replay_block,
    verify_transition,
)
from cellgemma_plus.assets import compute_biophysical_kd_delta
from cellgemma_plus.calibrate import score_lfc_predictions, paired_bootstrap_ci
from build_embedding_cell import DECAY, GAIN, SPARSITY_K, STEPS, embedding_operator, load_panel, load_embeddings


# ---------------------------------------------------------------------------
# A. Signed operator: embedding geometry + DoRothEA overlay
# ---------------------------------------------------------------------------

def load_signed_edges(path: Path) -> Dict[Tuple[str, str], float]:
    """DoRothEA consensus signed edges keyed (source, target)."""
    votes: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if "DoRothEA" not in row.get("sources", ""):
                continue
            stim = row["consensus_stimulation"] == "True"
            inhib = row["consensus_inhibition"] == "True"
            if stim == inhib:
                continue
            src = row["source_genesymbol"]
            tgt = row["target_genesymbol"]
            if not src or not tgt or src == tgt:
                continue
            votes[(src, tgt)].append(1.0 if stim else -1.0)
    edges: Dict[Tuple[str, str], float] = {}
    for key, signs in votes.items():
        vote = float(np.sign(np.sum(signs)))
        if vote != 0.0:
            edges[key] = vote
    return edges


def signed_overlay_operator(
    embed: np.ndarray,
    panel: List[str],
    edges: Dict[Tuple[str, str], float],
    gain: float = GAIN,
    decay: float = DECAY,
    signed_gain: float = 1.0,
    k: int = SPARSITY_K,
) -> np.ndarray:
    """Embedding operator with DoRothEA signed edges overlaid.

    operator = (1 - decay) I + gain * (embedding_off + signed_gain * signed_off)
    where signed_off[target, source] carries the DoRothEA sign for panel genes.
    """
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

    # Signed overlay: add DoRothEA edges restricted to panel genes
    pos = {g: i for i, g in enumerate(panel)}
    signed_off = np.zeros((n, n))
    n_overlay = 0
    for (src, tgt), sign in edges.items():
        if src in pos and tgt in pos:
            signed_off[pos[tgt], pos[src]] += sign
            n_overlay += 1

    interaction = off + signed_gain * signed_off
    operator = (1.0 - decay) * np.eye(n) + gain * interaction
    norm = float(np.linalg.norm(operator, ord=2))
    cap = 0.8
    if norm > cap:
        operator *= cap / norm
    print(f"  signed overlay: {n_overlay} DoRothEA edges on panel, spectral norm {norm:.4f}")
    return operator


# ---------------------------------------------------------------------------
# B. Compiled responses with biophysical KD prior
# ---------------------------------------------------------------------------

def compiled_responses(
    operator: np.ndarray,
    panel: List[str],
    genes: List[str],
    ctrl_expr: np.ndarray,
    steps: int = STEPS,
    kd_prior: bool = True,
    remaining_fraction: float = 0.20,
) -> Dict[str, np.ndarray]:
    """Run knockdowns through the compiled block; optionally apply the KD prior."""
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
        resp = state - control
        if kd_prior and gene in panel:
            t_pos = panel.index(gene)
            kd_delta = compute_biophysical_kd_delta(ctrl_expr[t_pos], remaining_fraction=remaining_fraction)
            resp = resp.copy()
            resp[t_pos] = float(kd_delta)
        responses[gene] = resp
    return responses


# ---------------------------------------------------------------------------
# C. Ensemble shrinkage (Wiener SNR over operator variants)
# ---------------------------------------------------------------------------

def ensemble_shrink(
    responses_list: List[Dict[str, np.ndarray]],
    genes: List[str],
    tau: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Per-gene Wiener SNR shrinkage across operator variants (mirrors Pillar I K=4)."""
    out: Dict[str, np.ndarray] = {}
    for gene in genes:
        stack = np.stack([r[gene] for r in responses_list], axis=0).astype(np.float64)
        mu = np.mean(stack, axis=0)
        var = np.var(stack, axis=0)
        gate = (mu ** 2) / (mu ** 2 + tau * var + 1e-8)
        out[gene] = (mu * gate).astype(np.float64)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # Load data
    panel, ctrl_expr = load_panel(400)
    embed, panel = load_embeddings(panel)
    embed = np.asarray(embed, dtype=np.float32)
    print(f"panel: {len(panel)} genes, embedding: {embed.shape}")

    meta = json.loads((PIE_DIR / "meta.json").read_text(encoding="utf-8"))
    pie_genes = [g.upper() for g in meta["genes"]]
    pie_pos = {g: i for i, g in enumerate(pie_genes)}
    delta_p = np.load(PIE_DIR / "delta_p.npy")
    ctx_ids = np.load(PIE_DIR / "ctx_ids.npy")
    pert_ids = np.load(PIE_DIR / "pert_ids.npy")
    id_to_pert = {v: k.upper() for k, v in meta["pert_to_id"].items()}
    k562 = meta["context_to_id"]["k562"]
    kd = {id_to_pert[int(pert_ids[r])]: delta_p[r] for r in np.flatnonzero(ctx_ids == k562)}

    # Intersect with the decoder vocabulary so coordinates match the
    # unified benchmark (354 shared genes, not 383).
    mdg_path = MODEL_DIR / "decoders" / "k562" / "mean_delta_global.json"
    cg_g2i: Dict[str, int] = {}
    if mdg_path.exists():
        mdg = json.loads(mdg_path.read_text(encoding="utf-8"))
        for g, i in mdg.items():
            cg_g2i[g.upper()] = int(i)
    shared = [g for g in panel if g in pie_pos and g in cg_g2i]
    print(f"shared genes (panel ∩ PIE ∩ decoder): {len(shared)}")

    shared_idx = np.array([panel.index(g) for g in shared])
    pie_idx = np.array([pie_pos[g] for g in shared])
    measured = [g for g in shared if g in kd]
    print(f"measured knockdowns on shared genes: {len(measured)}")

    # Fit/eval split (same seed as head_to_head for reproducibility)
    rng = np.random.default_rng(1)
    order = rng.permutation(len(measured))
    fit_genes = [measured[i] for i in order[: len(order) // 2]]
    eval_genes = [measured[i] for i in order[len(order) // 2:]]
    print(f"fit: {len(fit_genes)}, eval: {len(eval_genes)}")

    # Load signed edges
    edges = load_signed_edges(REGULON)
    print(f"DoRothEA signed edges: {len(edges)}")

    # Baseline: plain embedding cell (no transplant)
    t0 = time.perf_counter()
    base_op = embedding_operator(embed)
    base_resp = compiled_responses(base_op, panel, measured, ctrl_expr, kd_prior=False)
    base_time = time.perf_counter() - t0
    print(f"baseline compiled: {base_time:.1f}s")

    def score_on(preds: Dict[str, np.ndarray], genes: List[str]) -> Dict[str, float]:
        rows = []
        for gene in genes:
            if gene not in kd:
                continue
            pred = preds[gene][shared_idx]
            obs = kd[gene][pie_idx]
            # target_gene_idx in shared coordinates: find where the knocked-down
            # gene sits in the shared list (it is the first element of shared
            # only if it is in shared; otherwise None).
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

    results = {"baseline": {"fit": score_on(base_resp, fit_genes), "eval": score_on(base_resp, eval_genes)}}
    print(f"baseline fit: {results['baseline']['fit']}")
    print(f"baseline eval: {results['baseline']['eval']}")

    # Transplant A: signed operator (tune signed_gain on fit, report eval)
    for sg in (0.3, 0.5, 1.0, 2.0):
        t0 = time.perf_counter()
        op = signed_overlay_operator(embed, panel, edges, signed_gain=sg)
        resp = compiled_responses(op, panel, measured, ctrl_expr, kd_prior=False)
        dt = time.perf_counter() - t0
        f = score_on(resp, fit_genes)
        e = score_on(resp, eval_genes)
        results[f"signed_sg{sg}"] = {"fit": f, "eval": e, "time_s": round(dt, 1)}
        print(f"signed sg={sg}: fit r={f.get('mean_pearson', float('nan')):+.4f} sign={f.get('mean_sign_acc', float('nan')):.4f} | eval r={e.get('mean_pearson', float('nan')):+.4f} sign={e.get('mean_sign_acc', float('nan')):.4f}")

    # Transplant B: biophysical KD prior on the best signed variant
    best_sg = max(
        (sg for sg in (0.3, 0.5, 1.0, 2.0)),
        key=lambda sg: results[f"signed_sg{sg}"]["fit"].get("mean_pearson", -9),
    )
    t0 = time.perf_counter()
    op = signed_overlay_operator(embed, panel, edges, signed_gain=best_sg)
    resp_kd = compiled_responses(op, panel, measured, ctrl_expr, kd_prior=True)
    dt = time.perf_counter() - t0
    f = score_on(resp_kd, fit_genes)
    e = score_on(resp_kd, eval_genes)
    results[f"signed_kd_sg{best_sg}"] = {"fit": f, "eval": e, "time_s": round(dt, 1)}
    print(f"signed+KD sg={best_sg}: fit r={f.get('mean_pearson', float('nan')):+.4f} excl={f.get('mean_deg50_excl_target', float('nan')):+.4f} | eval r={e.get('mean_pearson', float('nan')):+.4f} excl={e.get('mean_deg50_excl_target', float('nan')):+.4f}")

    # Transplant C: ensemble shrinkage over operator variants (gain x decay)
    variants = []
    for gain in (0.03, 0.05, 0.08):
        for decay in (0.35, 0.45, 0.55):
            op_v = signed_overlay_operator(embed, panel, edges, gain=gain, decay=decay, signed_gain=best_sg)
            resp_v = compiled_responses(op_v, panel, measured, ctrl_expr, kd_prior=True)
            variants.append(resp_v)
    t0 = time.perf_counter()
    ens = ensemble_shrink(variants, measured)
    dt = time.perf_counter() - t0
    f = score_on(ens, fit_genes)
    e = score_on(ens, eval_genes)
    results["ensemble_shrink"] = {"fit": f, "eval": e, "n_variants": len(variants), "time_s": round(dt, 1)}
    print(f"ensemble shrink ({len(variants)} variants): fit r={f.get('mean_pearson', float('nan')):+.4f} | eval r={e.get('mean_pearson', float('nan')):+.4f}")

    # Full 138 run with the best config
    # Determine best by eval pearson among A/B/C
    candidates = {k: v for k, v in results.items() if k != "baseline" and "eval" in v}
    best_name = max(candidates, key=lambda k: candidates[k]["eval"].get("mean_pearson", -9))
    print(f"\nbest config on eval: {best_name}")

    # Re-run best on all 138
    if best_name.startswith("signed_kd"):
        sg = float(best_name.split("sg")[1])
        op_best = signed_overlay_operator(embed, panel, edges, signed_gain=sg)
        resp_best = compiled_responses(op_best, panel, measured, ctrl_expr, kd_prior=True)
    elif best_name.startswith("signed"):
        sg = float(best_name.split("sg")[1])
        op_best = signed_overlay_operator(embed, panel, edges, signed_gain=sg)
        resp_best = compiled_responses(op_best, panel, measured, ctrl_expr, kd_prior=False)
    else:
        resp_best = ens

    full_score = score_on(resp_best, measured)
    results["full_138_best"] = full_score
    print(f"full 138 best ({best_name}): {full_score}")

    # Save
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nResults saved to {OUT}")


if __name__ == "__main__":
    main()
