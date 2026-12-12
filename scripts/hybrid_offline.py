"""Offline hybrid test: cached generative vectors + CellSim residual.

pred_hybrid = pred_cg + alpha * pred_cellsim

where pred_cg are the cached base-CellGemma vectors (fair_head_to_head.json,
``cg::GENE``, 354 shared coordinates) and pred_cellsim is the dense
cap-0.99 + mass-action r=0.05 compiled machine (the measured hedge
config). Alpha is fit by least squares on the fit half (seed 0) and
evaluated on the eval half, scored with the unified protocol
(full-profile Pearson, DEG50-excl-target, sign accuracy).

Also tests: CellSim-only (alpha=inf equivalent), cg-only (alpha=0),
and a per-gene Wiener shrinkage variant. No GPU needed.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cellgemma_plus.calibrate import score_lfc_predictions
from cellgemma_plus.virtual_cell import ReferenceCell
from generalization_sweep import load_kd_lines, sign_vectors, sim_matrix
from sweep_gain_cap_panel import load_panel_cached

BASE = Path(r"E:\models\benchmarks\pie_replogle")
OUT = Path(os.environ.get("HYBRID_OFFLINE_OUT", str(BASE / "hybrid_offline.json")))
MASS_ACTION_RATE = 0.05


def decoder_shared(panel, pie_pos):
    """Panel ∩ PIE ∩ decoder vocabulary (the 354 cg coordinates, in order)."""
    import os as _os
    model_dir = Path(_os.environ.get("CELLGEMMA_MODEL_DIR", r"E:\models\cellgemma-e4b"))
    mdg_path = model_dir / "decoders" / "k562" / "mean_delta_global.json"
    cg_g2i = {}
    if mdg_path.exists():
        mdg = json.loads(mdg_path.read_text(encoding="utf-8"))
        cg_g2i = {g.upper(): int(i) for g, i in mdg.items()}
    return [g for g in panel if g in pie_pos and g in cg_g2i]


def cellsim_responses(panel, embed, genes, shared):
    """Dense cap-0.99 + mass-action responses on the shared coordinates."""
    from build_embedding_cell import dense_embedding_operator
    op = dense_embedding_operator(embed)
    cell = ReferenceCell(op, np.eye(len(panel)), mass_action=np.full(len(panel), MASS_ACTION_RATE))
    basal = np.ones(len(panel))
    control = cell.trace(basal, 2000)[-1]
    si = np.array([panel.index(g) for g in shared])
    out = {}
    for g in genes:
        u = basal.copy()
        u[panel.index(g)] = 0.0
        out[g] = (cell.trace(u, 2000)[-1] - control)[si]
    return out


def score_preds(preds, kd, pie_pos, shared, genes):
    rows = []
    for g in genes:
        if g not in kd or g not in preds:
            continue
        obs = kd[g][[pie_pos[s] for s in shared]]
        t_idx = shared.index(g) if g in shared else None
        rows.append(score_lfc_predictions(preds[g], obs, t_idx))
    if not rows:
        return {}
    return {
        "n": len(rows),
        "pearson": float(np.mean([r["pearson_delta"] for r in rows])),
        "deg50_excl": float(np.mean([r["deg50_pearson_excl_target"] for r in rows])),
        "sign_acc": float(np.mean([r["deg50_sign_acc"] for r in rows])),
        "rmse": float(np.mean([r["rmse"] for r in rows])),
    }


def main() -> None:
    panel, embed = load_panel_cached(400)
    lines, pie_pos = load_kd_lines()
    kd = lines["k562"]

    fair = json.loads((BASE / "fair_head_to_head.json").read_text())
    cg = {k[4:]: np.array(v, dtype=np.float64) for k, v in fair.items() if k.startswith("cg::")}
    print(f"cached cg vectors: {len(cg)}, dim {len(next(iter(cg.values())))}")

    genes = sorted(g for g in cg if g in kd)
    shared = decoder_shared(panel, pie_pos)
    cs = cellsim_responses(panel, embed, genes, shared)
    print(f"cellsim responses on {len(shared)} shared coords for {len(genes)} KDs")

    # Sanity: cg vector length must match shared coords.
    assert len(next(iter(cg.values()))) == len(shared), "coordinate mismatch"

    rng = np.random.default_rng(0)
    perm = rng.permutation(len(genes))
    fit_genes = [genes[i] for i in perm[: len(genes) // 2]]
    eval_genes = [genes[i] for i in perm[len(genes) // 2:]]

    # Fit alpha by least squares on fit half: obs ~ cg + alpha*cs.
    num = den = 0.0
    for g in fit_genes:
        obs = kd[g][[pie_pos[s] for s in shared]]
        r = obs - cg[g]
        num += float(r @ cs[g])
        den += float(cs[g] @ cs[g])
    alpha = num / den if den > 0 else 0.0
    print(f"fit alpha = {alpha:.4f}")

    def hybrid(a):
        return {g: cg[g] + a * cs[g] for g in genes}

    results = {}
    for label, preds in [
        ("cg_only", cg),
        ("cellsim_only", cs),
        (f"hybrid_alpha{alpha:.3f}", hybrid(alpha)),
        ("hybrid_alpha0.5", hybrid(0.5)),
        ("hybrid_alpha1.0", hybrid(1.0)),
        ("hybrid_alpha2.0", hybrid(2.0)),
    ]:
        results[label] = {
            "fit": score_preds(preds, kd, pie_pos, shared, fit_genes),
            "eval": score_preds(preds, kd, pie_pos, shared, eval_genes),
        }
        e = results[label]["eval"]
        print(f"{label:22s} eval pearson={e['pearson']:+.4f} deg50excl={e['deg50_excl']:+.4f} "
              f"sign={e['sign_acc']:.3f} rmse={e['rmse']:.4f} (n={e['n']})", flush=True)

    results["alpha_fit"] = alpha
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
