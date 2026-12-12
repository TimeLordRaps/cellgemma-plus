"""Analyze gain/cap/panel sweep: shipped config vs best, per panel.

Also scores each panel's best operator on the COMMON measured subset
(panel-400's 141 K562 knockdowns) for a fair cross-panel comparison.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from generalization_sweep import load_kd_lines, score_excl, sign_vectors, sim_matrix
from sweep_gain_cap_panel import build_operator_v2, load_panel_cached, resolvent_responses

BASE = Path(r"E:\models\benchmarks\pie_replogle")


def main() -> None:
    lines, pie_pos = load_kd_lines()
    kd = lines["k562"]
    panel400, _ = load_panel_cached(400)
    common = sorted(g for g in panel400 if g in kd)
    print(f"common measured subset (panel400 K562): {len(common)}")

    for p in [400, 1000, 2000]:
        d = json.loads((BASE / f"cellsim_gain_cap_panel_{p}.json").read_text())
        res = d["results"]
        ship = [r for r in res if r["gain"] == 0.5 and r["cap"] == 0.8 and not r["row_norm"]][0]
        best = max(res, key=lambda r: r["fit"])
        print(f"panel {p}: shipped fit={ship['fit']:+.4f} eval={ship['eval']:+.4f} | "
              f"best-fit fit={best['fit']:+.4f} eval={best['eval']:+.4f} "
              f"(g={best['gain']}, cap={best['cap']}, rn={best['row_norm']})")

        # Fair comparison: best operator scored on the common subset.
        panel, embed = load_panel_cached(p)
        sim = sim_matrix(embed, "raw")
        signs = sign_vectors(embed, "pc1")
        for label, cfg in [("shipped", ship), ("best", best)]:
            op = build_operator_v2(sim, signs, 0.45, cfg["gain"], cfg["cap"], cfg["row_norm"])
            genes = [g for g in common if g in panel]
            resp = resolvent_responses(op, panel, genes)
            s, n = score_excl(resp, kd, panel, pie_pos, genes)
            print(f"  panel {p} {label} on common subset: {s:+.4f} (n={n})")


if __name__ == "__main__":
    main()
