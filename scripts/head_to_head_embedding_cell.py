"""Head-to-head: compiled embedding cell vs zero-LLM baselines on measured K562 data.

Questions
1. Does the embedding-derived compiled cell beat the k562 decoder's own
   mean_delta_global file and a zero predictor on measured knockdown deltas?
2. Does the answer survive hyperparameter selection: tune (sparsity, gain) on
   half the measured knockdowns, report the other half (no leakage).

The operator is built from frozen embedding geometry only, so it has no access
to measured deltas at construction time; selection uses the fit half only.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

MODEL_DIR = Path(os.environ.get("CELLGEMMA_MODEL_DIR", r"E:\models\cellgemma-e4b"))
PIE_DIR = Path(os.environ.get("PIE_REPLOGLE_DIR", r"E:\models\benchmarks\pie_replogle\preprocessed"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cellgemma_plus.virtual_cell import (
    ExactTransitionBlock,
    ReferenceCell,
    passes_trace_spec,
    replay_block,
    verify_transition,
)
from build_embedding_cell import DECAY, SPECTRAL_CAP, STEPS, embedding_operator, load_panel, load_embeddings


def compiled_responses(operator: np.ndarray, panel: list[str], genes: list[str]) -> dict[str, np.ndarray]:
    import torch

    cell = ReferenceCell(operator, np.eye(len(panel)))
    rng = np.random.default_rng(0)
    shocks = rng.normal(scale=0.25, size=(2, len(panel)))
    reports = verify_transition(cell, shocks, steps=5)
    if not all(passes_trace_spec(r) for r in reports):
        raise SystemExit("trace gate failed; biology blocked")

    block = ExactTransitionBlock(cell)
    basal = np.ones(len(panel))
    control = replay_block(block, torch.from_numpy(basal.astype(np.float32)), STEPS)[-1].numpy().astype(np.float64)
    responses: dict[str, np.ndarray] = {}
    for gene in genes:
        pos = panel.index(gene)
        shock = basal.copy()
        shock[pos] = 0.0
        state = replay_block(block, torch.from_numpy(shock.astype(np.float32)), STEPS)[-1].numpy().astype(np.float64)
        responses[gene] = state - control
    return responses


def score(predictions: dict[str, np.ndarray], kd: dict[str, np.ndarray], shared_idx, pie_idx) -> dict:
    corrs = []
    for gene, pred in predictions.items():
        if gene not in kd:
            continue
        a = pred[shared_idx]
        b = kd[gene][pie_idx]
        mask = (np.abs(a) > 1e-6) | (np.abs(b) > 1e-6)
        if mask.sum() >= 10:
            corr = float(np.corrcoef(a[mask], b[mask])[0, 1])
            if np.isfinite(corr):
                corrs.append(corr)
    if not corrs:
        return {"scored": 0}
    return {"scored": len(corrs), "mean_corr": float(np.mean(corrs)), "median_corr": float(np.median(corrs))}


def main() -> None:
    panel, _ = load_panel()
    embed, panel = load_embeddings(panel)
    embed = np.asarray(embed, dtype=np.float32)

    meta = json.loads((PIE_DIR / "meta.json").read_text(encoding="utf-8"))
    pie_genes = [g.upper() for g in meta["genes"]]
    pie_pos = {g: i for i, g in enumerate(pie_genes)}
    delta_p = np.load(PIE_DIR / "delta_p.npy")
    ctx_ids = np.load(PIE_DIR / "ctx_ids.npy")
    pert_ids = np.load(PIE_DIR / "pert_ids.npy")
    id_to_pert = {v: k.upper() for k, v in meta["pert_to_id"].items()}
    k562 = meta["context_to_id"]["k562"]
    kd = {id_to_pert[int(pert_ids[r])]: delta_p[r] for r in np.flatnonzero(ctx_ids == k562)}

    shared = [g for g in panel if g in pie_pos]
    shared_idx = np.array([panel.index(g) for g in shared])
    pie_idx = np.array([pie_pos[g] for g in shared])
    measured_shared = [g for g in shared if g in kd]
    print(f"measured panel knockdowns: {len(measured_shared)}")

    # Baseline 1: zero predictor.
    zero = {g: np.zeros(len(panel)) for g in measured_shared}
    print("zero predictor:", score(zero, kd, shared_idx, pie_idx))

    # Baseline 2: k562 decoder mean_delta_global.
    mdg_path = MODEL_DIR / "decoders" / "k562" / "mean_delta_global.json"
    mdg = json.loads(mdg_path.read_text(encoding="utf-8"))
    mdg_vec = np.array([float(mdg.get(g, 0.0)) for g in shared])
    mdg_pred = {g: mdg_vec for g in measured_shared}
    print("mean_delta_global:", score(mdg_pred, kd, shared_idx, pie_idx))

    # Embedding cell with default hyperparameters, then a held-out sweep.
    measured_set = set(measured_shared)
    rng = np.random.default_rng(1)
    order = rng.permutation(len(measured_shared))
    fit_genes = [measured_shared[i] for i in order[: len(order) // 2]]
    eval_genes = [measured_shared[i] for i in order[len(order) // 2:]]

    sweep = [(k, gain) for k in (4, 8, 16) for gain in (0.02, 0.05, 0.10)]
    best = None
    for k, gain in sweep:
        op = embedding_operator(embed, k=k, gain=gain, decay=DECAY)
        responses = compiled_responses(op, panel, measured_shared)
        fit = score({g: responses[g] for g in fit_genes}, kd, shared_idx, pie_idx)
        evl = score({g: responses[g] for g in eval_genes}, kd, shared_idx, pie_idx)
        print(f"k={k:2d} gain={gain:.2f}: fit {fit.get('mean_corr', float('nan')):+.4f} | eval {evl.get('mean_corr', float('nan')):+.4f}")
        if best is None or fit.get("mean_corr", -9) > best[0]:
            best = (fit.get("mean_corr", -9), k, gain, evl)
    print(f"best on fit half: k={best[1]} gain={best[2]} -> held-out eval {best[3]}")


if __name__ == "__main__":
    main()