"""A/B: shipped sparse builder (k=8, gain=0.05) at cap 0.8 vs 0.99.

build_embedding_cell.embedding_operator is the shipped CellSim builder
(sparse k=8). The gain/cap sweep measured the DENSE operator. This
checks whether cap=0.99 also helps (or even binds) for the sparse one.
Same target-excluded protocol, common panel-400 measured subset.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_embedding_cell as bec
from generalization_sweep import load_kd_lines, score_excl
from sweep_gain_cap_panel import load_panel_cached, resolvent_responses


def main() -> None:
    panel, embed = load_panel_cached(400)
    lines, pie_pos = load_kd_lines()
    kd = lines["k562"]
    measured = sorted(g for g in panel if g in kd)
    for cap in [0.8, 0.99]:
        bec.SPECTRAL_CAP = cap
        op = bec.embedding_operator(embed)
        norm = float(np.linalg.norm(op, ord=2))
        resp = resolvent_responses(op, panel, measured)
        s, n = score_excl(resp, kd, panel, pie_pos, measured)
        print(f"sparse k=8 cap={cap}: norm={norm:.4f} target-excl={s:+.4f} (n={n})")


if __name__ == "__main__":
    main()
