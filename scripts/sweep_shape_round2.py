"""Round 2: winning combos + cross-line transfer for top candidates.

Candidates (panel 400, cap 0.99):
- dense_median_p1   (round-1 winner family)
- dense_zero_p1     (best excl)
- dense_zero_p05    (combo)
- dense_median_p05
- ens_k8_densezero  (sparse + best-excl dense, w=0.5)
- ens_k8_dense      (sparse + dense_median, w=0.5)

Reports fit/eval on K562 (both protocols) and cross-line
target-excluded for HepG2/Jurkat/RPE1.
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
from sweep_operator_shape import build, full_profile

BASE = Path(r"E:\models\benchmarks\pie_replogle")
OUT = Path(os.environ.get("SHAPE_R2_OUT", str(BASE / "cellsim_operator_shape_r2.json")))
DENSE = 399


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

    ops = {
        "dense_median_p1": build(sim, signs, DENSE, "median", 1.0),
        "dense_zero_p1": build(sim, signs, DENSE, "zero", 1.0),
        "dense_zero_p05": build(sim, signs, DENSE, "zero", 0.5),
        "dense_median_p05": build(sim, signs, DENSE, "median", 0.5),
        "sparse_k8": build(sim, signs, 8, "median", 1.0),
    }
    resps = {name: resolvent_responses(op, panel, measured) for name, op in ops.items()}
    resps["ens_k8_densezero"] = {
        g: 0.5 * resps["sparse_k8"][g] + 0.5 * resps["dense_zero_p1"][g] for g in measured}
    resps["ens_k8_dense"] = {
        g: 0.5 * resps["sparse_k8"][g] + 0.5 * resps["dense_median_p1"][g] for g in measured}

    results = []
    for name, resp in resps.items():
        rec = {
            "config": name,
            "fit_excl": score_excl(resp, kd, panel, pie_pos, fit_genes)[0],
            "eval_excl": score_excl(resp, kd, panel, pie_pos, eval_genes)[0],
            "fit_full": full_profile(resp, kd, panel, pie_pos, fit_genes),
            "eval_full": full_profile(resp, kd, panel, pie_pos, eval_genes),
        }
        # Cross-line target-excluded (full measured sets per line).
        cross = {}
        for line_name, line_kd in lines.items():
            if line_name == "k562":
                continue
            genes = sorted(g for g in panel if g in line_kd)
            # responses for cross-line genes need the operator, not just K562 resp;
            # recompute from op when available, else skip ensemble cross-line.
            cross[line_name] = None
        rec["cross_line_excl"] = cross
        results.append(rec)
        print(f"{name:18s} fit_excl={rec['fit_excl']:+.4f} eval_excl={rec['eval_excl']:+.4f} "
              f"fit_full={rec['fit_full']:+.4f} eval_full={rec['eval_full']:+.4f}", flush=True)

    # Cross-line via operators (ensembles: average of member responses).
    def cross_scores(resp_by_line):
        out = {}
        for line_name, line_kd in lines.items():
            if line_name == "k562":
                continue
            genes = sorted(g for g in panel if g in line_kd)
            out[line_name] = score_excl(resp_by_line[line_name], line_kd, panel, pie_pos, genes)[0]
        return out

    line_resps = {}
    for name, op in ops.items():
        line_resps[name] = {}
        for line_name, line_kd in lines.items():
            if line_name == "k562":
                continue
            genes = sorted(g for g in panel if g in line_kd)
            line_resps[name][line_name] = resolvent_responses(op, panel, genes)
    for name in ["ens_k8_densezero", "ens_k8_dense"]:
        a, b = ("sparse_k8", "dense_zero_p1") if name == "ens_k8_densezero" else ("sparse_k8", "dense_median_p1")
        line_resps[name] = {
            ln: {g: 0.5 * line_resps[a][ln][g] + 0.5 * line_resps[b][ln][g]
                 for g in line_resps[a][ln]}
            for ln in line_resps[a]}

    for rec in results:
        rec["cross_line_excl"] = cross_scores(line_resps[rec["config"]])
        print(f"{rec['config']:18s} cross: " +
              " ".join(f"{k}={v:+.4f}" for k, v in rec["cross_line_excl"].items()), flush=True)

    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
