"""Mass-action recheck at dense cap=0.99 (incremental writes, no Hill tensor).

Hill variants are skipped here: the 400^3 bilinear tensor (512MB) is
the memory risk under current page-file pressure, and the prior
evaluation (nonlinear_circuits.json) already showed Hill hurts at
cap=0.8. Mass-action is the live candidate: it trades a little
target-excluded for a lot of full-profile.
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
OUT = Path(os.environ.get("MASSACTION99_OUT", str(BASE / "massaction_cap099.json")))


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
    results["linear"] = scores(fixed_point_responses(ReferenceCell(op, readout), panel, measured))
    print("linear:", {k: round(v, 4) for k, v in results["linear"].items()}, flush=True)
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")

    for rate in (0.02, 0.05, 0.1, 0.2):
        cell = ReferenceCell(op, readout, mass_action=np.full(len(panel), rate))
        results[f"mass_action_r{rate}"] = scores(fixed_point_responses(cell, panel, measured))
        print(f"mass_action r={rate}:", {k: round(v, 4) for k, v in results[f'mass_action_r{rate}'].items()}, flush=True)
        OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Cross-line target-excluded for linear vs r=0.05 (the hedge point).
    for label, cell in [("linear", ReferenceCell(op, readout)),
                        ("mass_action_r0.05", ReferenceCell(op, readout, mass_action=np.full(len(panel), 0.05)))]:
        cross = {}
        for line_name, line_kd in lines.items():
            if line_name == "k562":
                continue
            genes = sorted(g for g in panel if g in line_kd)
            resp = fixed_point_responses(cell, panel, genes)
            cross[line_name] = score_excl(resp, line_kd, panel, pie_pos, genes)[0]
        results[f"{label}_cross_excl"] = cross
        print(f"{label} cross:", {k: round(v, 4) for k, v in cross.items()}, flush=True)
        OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Trace-gate mass-action r=0.05 through CompiledCell.
    cell = ReferenceCell(op, readout, mass_action=np.full(len(panel), 0.05))
    compiled = CompiledCell(cell)
    shocks = np.random.default_rng(0).normal(scale=0.25, size=(3, len(panel)))
    reports = compiled.verify(shocks, steps=5)
    ok = bool(all(passes_trace_spec(r) for r in reports))
    print("CompiledCell(mass-action) trace gate passed:", ok,
          "max err:", max(r["max_abs_error"] for r in reports), flush=True)
    results["mass_action_r0.05_trace_gate"] = {"passed": ok}
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
