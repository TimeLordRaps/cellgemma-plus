"""CellSim TTC: equal-wall-time ensemble scaling.

Base model (Pillar I generation) costs ~1-2 min/knockdown on GPU.
CellSim costs 37 ms/knockdown on CPU -- a ~2000x ratio. At equal wall
time the simulator can evaluate ~10^3 operator variants per query.
Question: does test-time ensembling over operator variants (no measured
data used for selection) close the accuracy gap to the generative model?

Variants: dense/sparse x caps {0.8, 0.9, 0.99} x gains {0.05..2} x
signings {unsigned, PC1} x mass-action {0, 0.05} -- built from the same
embedding geometry (zero measured-data fitting). Aggregators: mean,
median, agreement-trimmed mean. Scored target-excluded (DEG50-excl)
on measured K562, n=141. Wall time measured per aggregator.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cellgemma_plus.calibrate import score_lfc_predictions
from cellgemma_plus.virtual_cell import ReferenceCell
from generalization_sweep import load_kd_lines
from hybrid_offline import decoder_shared
from sweep_gain_cap_panel import load_panel_cached

BASE = Path(r"E:\models\benchmarks\pie_replogle")
STEPS = 2000


def build_variants(embed):
    """Operator variant zoo from embedding geometry only (no measured data)."""
    from build_embedding_cell import dense_embedding_operator, embedding_operator

    variants = []
    for cap in [0.8, 0.9, 0.99]:
        for gain in [0.05, 0.5, 2.0]:
            variants.append((f"dense_cap{cap}_g{gain}", dense_embedding_operator(embed, gain=gain, cap=cap)))
    for k in [4, 8, 16]:
        variants.append((f"sparse_k{k}", embedding_operator(embed, k=k)))
    return variants


def main() -> None:
    panel, embed = load_panel_cached(400)
    lines, pie_pos = load_kd_lines()
    kd = lines["k562"]
    shared = decoder_shared(panel, pie_pos)
    si = np.array([panel.index(g) for g in shared])
    genes = sorted(g for g in kd if g in panel)
    print(f"n genes={len(genes)} shared={len(shared)}", flush=True)

    variants = build_variants(embed)
    print(f"{len(variants)} operator variants", flush=True)
    basal = np.ones(len(panel))

    # Precompute per-variant predictions for all genes (the TTC spend)
    t0 = time.time()
    all_preds = {}  # variant -> {gene: pred}
    for name, op in variants:
        for r in [0.0, 0.05]:
            cell = ReferenceCell(op, np.eye(len(panel)), mass_action=np.full(len(panel), r) if r > 0 else None)
            control = cell.trace(basal, STEPS)[-1]
            preds = {}
            for g in genes:
                u = basal.copy()
                u[panel.index(g)] = 0.0
                preds[g] = (cell.trace(u, STEPS)[-1] - control)[si]
            all_preds[f"{name}_r{r}"] = preds
    t1 = time.time()
    n_var = len(all_preds)
    print(f"variant zoo: {n_var} configs x {len(genes)} genes in {t1-t0:.1f}s "
          f"({(t1-t0)/n_var/len(genes)*1000:.0f} ms/query/config)", flush=True)

    def score(pred_map):
        rows = []
        for g in genes:
            obs = kd[g][[pie_pos[x] for x in shared]]
            t_idx = shared.index(g) if g in shared else None
            rows.append(score_lfc_predictions(pred_map[g], obs, t_idx))
        return (float(np.mean([r["deg50_pearson_excl_target"] for r in rows])),
                float(np.mean([r["pearson_delta"] for r in rows])))

    results = {}
    # single best-known config (dense cap0.99 g2 r0.05 = shipped hedge)
    key = "dense_cap0.99_g2.0_r0.05"
    if key in all_preds:
        d, f = score(all_preds[key])
        print(f"single shipped hedge: deg50excl={d:+.4f} full={f:+.4f}", flush=True)
        results["single_shipped"] = {"deg50_excl": d, "full": f}

    # ensemble aggregators (no measured data in selection)
    names = list(all_preds.keys())
    for agg in ["mean", "median", "trimmed"]:
        t0 = time.time()
        ens = {}
        for g in genes:
            stack = np.stack([all_preds[n][g] for n in names])  # (V, 354)
            if agg == "mean":
                ens[g] = stack.mean(axis=0)
            elif agg == "median":
                ens[g] = np.median(stack, axis=0)
            else:  # trimmed: drop variants farthest from median (agreement)
                med = np.median(stack, axis=0)
                dist = np.linalg.norm(stack - med, axis=1)
                keep = dist <= np.percentile(dist, 50)
                ens[g] = stack[keep].mean(axis=0)
        d, f = score(ens)
        dt = time.time() - t0
        print(f"ensemble[{agg}] over {n_var} variants: deg50excl={d:+.4f} full={f:+.4f} (agg {dt:.1f}s)", flush=True)
        results[f"ensemble_{agg}"] = {"deg50_excl": d, "full": f, "n_variants": n_var}

    out = BASE / "cellsim_ttc_ensemble.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
