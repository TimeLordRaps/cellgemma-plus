"""CellSim v2: Jacobian-sourced operator.

v1 operator: cosine geometry of token embeddings (static, symmetric).
v2 operator: the frozen model's response Jacobian -- Pillar I @8192
cached knockdown responses (138 knockdowns x 354 shared genes), i.e.
finite-difference probes of the generative pathway. Zero SGD (probing,
not training). Same contract as v1: (1-d)I + g * symmetrized J, spectral
cap 0.99, mass-action r=0.05, linear resolvent dynamics (v2 dynamics
tests showed the resolvent is optimal for a given operator).

Scored target-excluded (DEG50-excl) on measured K562 deltas, n=138.
Reference: embedding operator +0.167 (paper) / +0.156 (n=141 runs);
Pillar I itself +0.549 DEG50-excl @8192.

Caveat: J columns are the model's responses on the same knockdowns
scored here -- the operator is a compiled surrogate of the generative
pathway, so scores near Pillar's are expected if the surrogate is
faithful; the test is whether a *linear resolvent on J* retains the
generative signal (vs embedding geometry's +0.167).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cellgemma_plus.calibrate import score_lfc_predictions
from generalization_sweep import load_kd_lines
from hybrid_offline import decoder_shared
from sweep_gain_cap_panel import load_panel_cached

BASE = Path(r"E:\models\benchmarks\pie_replogle")
CACHE = Path(r"G:\My Drive\cellgemma-plus-runs\unified_head_to_head_8192.json")
R = 0.05
STEPS = 2000


def trace_linear(op, shock, steps=STEPS):
    psi = shock.copy()
    for _ in range(steps):
        new = shock + op @ psi - R * psi
        if np.max(np.abs(new - psi)) < 1e-12:
            psi = new
            break
        psi = new
    return psi


def main() -> None:
    panel, embed = load_panel_cached(400)
    lines, pie_pos = load_kd_lines()
    kd = lines["k562"]
    shared = decoder_shared(panel, pie_pos)
    si = np.array([panel.index(g) for g in shared])
    genes = sorted(g for g in kd if g in panel)
    print(f"n genes={len(genes)} shared={len(shared)}", flush=True)

    # Jacobian from Pillar@8192 cache: J[knockdown, response_gene] on shared coords
    cache = json.loads(CACHE.read_text())
    J = {}
    for k, v in cache.items():
        if k.startswith("cgplus8192::"):
            J[k[len("cgplus8192::"):]] = np.array(v, dtype=np.float64)
    print(f"Jacobian columns: {len(J)}", flush=True)

    # Build panel-space operator: embed J (shared x shared) into panel x panel.
    # J_shared[a, b] = response of shared[b] to knockdown of shared[a].
    # Symmetrize, place on panel indices, zero elsewhere.
    n = len(panel)
    pos_in_panel = {g: i for i, g in enumerate(panel)}
    Js = np.zeros((len(shared), len(shared)))
    for a, ga in enumerate(shared):
        if ga in J:
            Js[a] = J[ga]
    Jsym = 0.5 * (Js + Js.T)
    np.fill_diagonal(Jsym, 0.0)
    W = np.zeros((n, n))
    idx = np.array([pos_in_panel[g] for g in shared])
    W[np.ix_(idx, idx)] = Jsym

    results = {}
    basal = np.ones(n)
    for gain in [0.5, 1.0, 2.0]:
        for decay in [0.45]:
            op = (1.0 - decay) * np.eye(n) + gain * W
            norm = float(np.linalg.norm(op, ord=2))
            if norm > 0.99:
                op *= 0.99 / norm
            control = trace_linear(op, basal)
            rows = []
            for g in genes:
                u = basal.copy()
                u[pos_in_panel[g]] = 0.0
                pred = (trace_linear(op, u) - control)[si]
                obs = kd[g][[pie_pos[x] for x in shared]]
                t_idx = shared.index(g) if g in shared else None
                rows.append(score_lfc_predictions(pred, obs, t_idx))
            deg50 = float(np.mean([r["deg50_pearson_excl_target"] for r in rows]))
            full = float(np.mean([r["pearson_delta"] for r in rows]))
            print(f"gain={gain} decay={decay}: deg50excl={deg50:+.4f} full={full:+.4f} (n={len(rows)})", flush=True)
            results[f"g{gain}_d{decay}"] = {"deg50_excl": deg50, "full": full, "n": len(rows)}

    out = BASE / "cellsim_v2_jacobian.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
