"""Compile the cap=0.99 CellSim operator through CompiledCell and gate it.

Winner from sweep_gain_cap_panel (panel 400, raw cosine, PC1 signs,
dense, decay 0.45, gain 2.0, cap 0.99): target-excluded K562 0.169 on
the common 141 vs shipped cap=0.8's 0.146.

Checks:
1. Trace gate: CompiledCell vs NumPy ReferenceCell on random shocks.
2. Compiled fixed point == resolvent response (contraction, cap<1).
3. Cross-line target-excluded scores: cap=0.99 vs shipped cap=0.8.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cellgemma_plus.virtual_cell import CompiledCell, ReferenceCell, passes_trace_spec
from generalization_sweep import load_kd_lines, score_excl, sign_vectors, sim_matrix
from sweep_gain_cap_panel import build_operator_v2, load_panel_cached, resolvent_responses

BASE = Path(r"E:\models\benchmarks\pie_replogle")


def main() -> None:
    panel, embed = load_panel_cached(400)
    sim = sim_matrix(embed, "raw")
    signs = sign_vectors(embed, "pc1")
    lines, pie_pos = load_kd_lines()

    for label, gain, cap in [("cap099", 2.0, 0.99), ("shipped_cap08", 0.5, 0.8)]:
        op = build_operator_v2(sim, signs, 0.45, gain, cap, False)
        print(f"{label}: spectral norm {float(np.linalg.norm(op, ord=2)):.4f}")
        # Cross-line target-excluded.
        for line_name, line_kd in lines.items():
            genes = sorted(g for g in panel if g in line_kd)
            resp = resolvent_responses(op, panel, genes)
            s, n = score_excl(resp, line_kd, panel, pie_pos, genes)
            print(f"  {label} {line_name}: {s:+.4f} (n={n})")

    # Compile the winner and trace-gate.
    op = build_operator_v2(sim, signs, 0.45, 2.0, 0.99, False)
    cell = ReferenceCell(op, np.eye(len(panel)))
    compiled = CompiledCell(cell)
    rng = np.random.default_rng(0)
    shocks = rng.normal(scale=0.25, size=(3, len(panel)))
    reports = compiled.verify(shocks, steps=5)
    print("trace gate passed:", all(passes_trace_spec(r) for r in reports))
    print("max abs err:", max(r["max_abs_error"] for r in reports))

    # Compiled fixed point vs resolvent for a few knockdowns.
    # cap=0.99 converges slowly: steps ~ log(tol)/log(0.99) ~ 700 for 1e-3.
    kd = lines["k562"]
    measured = sorted(g for g in panel if g in kd)[:5]
    resp = resolvent_responses(op, panel, measured)
    for g in measured:
        shock = np.ones(len(panel))
        shock[panel.index(g)] = 0.0
        fixed = compiled.steady_state(shock, steps=2000)
        basal_fixed = compiled.steady_state(np.ones(len(panel)), steps=2000)
        got = fixed - basal_fixed
        err = float(np.max(np.abs(got - resp[g])))
        print(f"  {g}: compiled-vs-resolvent max err {err:.2e}")


if __name__ == "__main__":
    main()
