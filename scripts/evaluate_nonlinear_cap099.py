"""Nonlinear circuits recheck at the dense cap=0.99 operating point.

Same constructions as evaluate_nonlinear_circuits.py (uniform
mass-action rates; rank-4 bilinear Hill from embedding PCs), but on
the cap=0.99 dense operator and cached embeddings. Seed-0 split-half
(same as the cap/shape sweeps) for comparability. Best variant is
trace-gated through CompiledCell.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cellgemma_plus.virtual_cell import CompiledCell, ReferenceCell, passes_trace_spec
from generalization_sweep import load_kd_lines, score_excl, sign_vectors, sim_matrix
from sweep_gain_cap_panel import build_operator_v2, load_panel_cached
from sweep_operator_shape import full_profile

BASE = Path(r"E:\models\benchmarks\pie_replogle")
OUT = Path(os.environ.get("NONLINEAR99_OUT", str(BASE / "nonlinear_cap099.json")))


def fixed_point_responses(cell: ReferenceCell, panel, genes, steps=2000):
    basal = np.ones(len(panel))
    control = cell.trace(basal, steps)[-1]
    out = {}
    for g in genes:
        u = basal.copy()
        u[panel.index(g)] = 0.0
        out[g] = cell.trace(u, steps)[-1] - control
    return out


def main() -> None:
    panel, embed = load_panel_cached(400)
    sim = sim_matrix(embed, "raw")
    signs = sign_vectors(embed, "pc1")
    op = build_operator_v2(sim, signs, 0.45, 2.0, 0.99, False)
    readout = np.eye(len(panel))
    lines, pie_pos = load_kd_lines()
    kd = lines["k562"]
    measured = sorted(g for g in panel if g in kd)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(measured))
    fit_genes = [measured[i] for i in perm[: len(measured) // 2]]
    eval_genes = [measured[i] for i in perm[len(measured) // 2:]]

    def scores(resp):
        return {
            "fit_excl": score_excl(resp, kd, panel, pie_pos, fit_genes)[0],
            "eval_excl": score_excl(resp, kd, panel, pie_pos, eval_genes)[0],
            "fit_full": full_profile(resp, kd, panel, pie_pos, fit_genes),
            "eval_full": full_profile(resp, kd, panel, pie_pos, eval_genes),
        }

    results = {}
    base_cell = ReferenceCell(op, readout)
    results["linear"] = scores(fixed_point_responses(base_cell, panel, measured))
    print("linear:", {k: round(v, 4) for k, v in results["linear"].items()}, flush=True)

    for rate in (0.02, 0.05, 0.1, 0.2):
        cell = ReferenceCell(op, readout, mass_action=np.full(len(panel), rate))
        results[f"mass_action_r{rate}"] = scores(fixed_point_responses(cell, panel, measured))
        print(f"mass_action r={rate}:", {k: round(v, 4) for k, v in results[f'mass_action_r{rate}'].items()}, flush=True)

    X = embed.astype(np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    scores_pc = Xc @ Vt.T
    s1 = np.sign(scores_pc[:, 0]); s1[s1 == 0] = 1
    for beta in (0.1, 0.3, 1.0):
        for hill_scale in (0.5, 2.0):
            rank = 4
            Rfac = np.stack([beta * scores_pc[:, f] for f in range(rank)])
            Lfac = np.stack([beta * scores_pc[:, f] * s1 for f in range(rank)])
            B = np.einsum("fi,fj,fk->ijk", Lfac, Rfac, Rfac)
            fro = float(np.linalg.norm(B))
            if fro > 0:
                B = B * (0.5 / fro)
            cell = ReferenceCell(op, readout, bilinear=B, hill_scale=hill_scale)
            key = f"hill_beta{beta}_scale{hill_scale}"
            results[key] = scores(fixed_point_responses(cell, panel, measured))
            print(f"{key}:", {k: round(v, 4) for k, v in results[key].items()}, flush=True)

    best = max(results, key=lambda k: results[k]["fit_excl"])
    print(f"\nbest on fit_excl: {best} {results[best]}")

    # Trace-gate the best nonlinear variant through CompiledCell.
    if best.startswith("mass_action"):
        rate = float(best.split("_r")[1])
        cell = ReferenceCell(op, readout, mass_action=np.full(len(panel), rate))
        compiled = CompiledCell(cell)
        shocks = np.random.default_rng(0).normal(scale=0.25, size=(3, len(panel)))
        reports = compiled.verify(shocks, steps=5)
        print("CompiledCell trace gate passed:", all(passes_trace_spec(r) for r in reports),
              "max err:", max(r["max_abs_error"] for r in reports))
        results["best_trace_gate"] = {"passed": bool(all(passes_trace_spec(r) for r in reports))}

    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
