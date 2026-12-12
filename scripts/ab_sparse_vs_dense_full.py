"""Sparse (shipped) vs dense (sweep winner) on FULL-PROFILE scoring.

The shipped builder's headline numbers are full-profile Pearson
(target coordinate included). Target-excluded already showed dense
wins (0.146 vs 0.036). This checks full-profile so a default switch
is justified on both protocols, at cap 0.99 for dense / 0.8 sparse.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_embedding_cell as bec
from generalization_sweep import load_kd_lines, score_excl, sign_vectors, sim_matrix
from sweep_gain_cap_panel import build_operator_v2, load_panel_cached, resolvent_responses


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
    return float(np.mean(cs)), len(cs)


def main() -> None:
    panel, embed = load_panel_cached(400)
    lines, pie_pos = load_kd_lines()
    kd = lines["k562"]
    measured = sorted(g for g in panel if g in kd)

    bec.SPECTRAL_CAP = 0.8
    op_sparse = bec.embedding_operator(embed)
    sim = sim_matrix(embed, "raw")
    signs = sign_vectors(embed, "pc1")
    op_dense = build_operator_v2(sim, signs, 0.45, 2.0, 0.99, False)

    for label, op in [("sparse k=8 (shipped)", op_sparse), ("dense cap0.99", op_dense)]:
        resp = resolvent_responses(op, panel, measured)
        sf, nf = full_profile(resp, kd, panel, pie_pos, measured)
        se, ne = score_excl(resp, kd, panel, pie_pos, measured)
        print(f"{label}: full-profile={sf:+.4f} target-excl={se:+.4f} (n={nf})")


if __name__ == "__main__":
    main()
