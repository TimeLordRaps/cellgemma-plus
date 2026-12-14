"""Sweep operator-shape axes at the cap=0.99 operating point.

Axes never swept together (all on panel 400, raw cosine, PC1 signs,
decay 0.45, gain 2.0, cap 0.99 unless varied):
- k in {8, 16, 32, 64, 128, dense}  (sparsity at the new cap)
- baseline in {median, mean, 0}     (edge-weight offset)
- edge power p in {0.5, 1, 2}       (w^p weighting)
- ensemble: average of sparse(k=8) and dense responses (protocol hedge)

Protocol: seeded split-half fit/eval on measured K562 knockdowns;
BOTH full-profile and target-excluded reported (they disagree —
see ab_sparse_vs_dense_full). Selection on fit target-excluded.

Output: E:\\models\\benchmarks\\pie_replogle\\cellsim_operator_shape.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from generalization_sweep import load_kd_lines, score_excl, sign_vectors, sim_matrix
from sweep_gain_cap_panel import load_panel_cached, resolvent_responses

BASE = Path(r"E:\models\benchmarks\pie_replogle")
OUT = Path(os.environ.get("OPERATOR_SHAPE_OUT", str(BASE / "cellsim_operator_shape.json")))


def build(sim, signs, k, baseline_mode, power, decay=0.45, gain=2.0, cap=0.99):
    n = sim.shape[0]
    if baseline_mode == "median":
        baseline = float(np.median(sim))
    elif baseline_mode == "mean":
        baseline = float(np.mean(sim))
    else:
        baseline = 0.0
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
            s = 1.0
            for sv in signs:
                s *= sv[j] * sv[i]
            off[j, i] = (w ** power) * s
            taken += 1
            if taken >= k:
                break
    op = (1.0 - decay) * np.eye(n) + gain * off
    norm = float(np.linalg.norm(op, ord=2))
    if norm > cap:
        op *= cap / norm
    return op


def full_profile(resp, kd, panel, pie_pos, genes):
    shared = [g for g in panel if g in pie_pos]
    si = np.array([panel.index(g) for g in shared])
    pi = np.array([pie_pos[g] for g in shared])
    cs = []
    for g in genes:
        if g not in kd:
            continue
        a, b = resp[g][si], kd[g][pi]
        m = (np.abs(a) > 1e-6) | (np.abs(b) > 1e-6)
        if m.sum() >= 10 and a[m].std() > 0 and b[m].std() > 0:
            cs.append(float(np.corrcoef(a[m], b[m])[0, 1]))
    return float(np.mean(cs)) if cs else None


def evaluate(op, panel, kd, pie_pos, fit_genes, eval_genes, measured):
    resp = resolvent_responses(op, panel, measured)
    return {
        "fit_excl": score_excl(resp, kd, panel, pie_pos, fit_genes)[0],
        "eval_excl": score_excl(resp, kd, panel, pie_pos, eval_genes)[0],
        "fit_full": full_profile(resp, kd, panel, pie_pos, fit_genes),
        "eval_full": full_profile(resp, kd, panel, pie_pos, eval_genes),
    }, resp


def main() -> None:
    panel, embed = load_panel_cached(400)
    sim = sim_matrix(embed, "raw")
    signs = sign_vectors(embed, "pc1")
    lines, pie_pos = load_kd_lines()
    kd = lines["k562"]
    measured = sorted(g for g in panel if g in kd)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(measured))
    fit_genes = [measured[i] for i in perm[: len(measured) // 2]]
    eval_genes = [measured[i] for i in perm[len(measured) // 2:]]

    results = []
    resps = {}
    configs = [
        (f"k={k}", {"k": k, "baseline_mode": "median", "power": 1.0})
        for k in [8, 16, 32, 64, 128, len(panel) - 1]
    ]
    configs.extend(
        (f"baseline={bm}", {"k": len(panel) - 1, "baseline_mode": bm, "power": 1.0})
        for bm in ["mean", "zero"]
    )
    configs.extend(
        (f"power={p}", {"k": len(panel) - 1, "baseline_mode": "median", "power": p})
        for p in [0.5, 2.0]
    )

    for label, kw in configs:
        op = build(sim, signs, **kw)
        scores, resp = evaluate(op, panel, kd, pie_pos, fit_genes, eval_genes, measured)
        resps[label] = resp
        rec = {"config": label, **scores}
        results.append(rec)
        print(f"{label:16s} fit_excl={scores['fit_excl']:+.4f} eval_excl={scores['eval_excl']:+.4f} "
              f"fit_full={scores['fit_full']:+.4f} eval_full={scores['eval_full']:+.4f}", flush=True)
        OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Ensemble: average sparse(k=8) and dense responses (protocol hedge).
    for w_dense in [0.25, 0.5, 0.75]:
        ens = {g: (1 - w_dense) * resps["k=8"][g] + w_dense * resps[f"k={len(panel) - 1}"][g]
               for g in measured}
        rec = {"config": f"ensemble_wdense={w_dense}",
               "fit_excl": score_excl(ens, kd, panel, pie_pos, fit_genes)[0],
               "eval_excl": score_excl(ens, kd, panel, pie_pos, eval_genes)[0],
               "fit_full": full_profile(ens, kd, panel, pie_pos, fit_genes),
               "eval_full": full_profile(ens, kd, panel, pie_pos, eval_genes)}
        results.append(rec)
        print(f"{rec['config']:16s} fit_excl={rec['fit_excl']:+.4f} eval_excl={rec['eval_excl']:+.4f} "
              f"fit_full={rec['fit_full']:+.4f} eval_full={rec['eval_full']:+.4f}", flush=True)

    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
