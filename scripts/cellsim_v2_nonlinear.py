"""CellSim v2: nonlinear fixed-point operator.

v1 dynamics (ReferenceCell): psi <- shock + A psi - r psi  (linear resolvent).
v2 dynamics:                 psi <- shock + A sigma(psi) - r psi
with sigma(x) = x / (1 + |x|/s)  (soft saturation; s=inf recovers v1).

Rationale: gene expression saturates; a linear resolvent does not. The
nonlinearity is still a contraction when ||A|| * Lip(sigma) < 1 (Lip=1
for this sigma), so the fixed point exists and the CellSim trace-gate
contract still applies. Operator construction is IDENTICAL to v1
(dense PC1-signed, cap 0.99, mass-action r=0.05) -- only the dynamics
change, so any score difference is attributable to the nonlinearity.

Scored target-excluded (DEG50-excl) on K562 n=138, the honest metric.
Sweep s in {0.25, 0.5, 1, 2, 5, inf}.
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
MASS_ACTION_RATE = 0.05
STEPS = 2000


def sigma(x: np.ndarray, s: float) -> np.ndarray:
    if np.isinf(s):
        return x
    return x / (1.0 + np.abs(x) / s)


def trace_nonlinear(op, shock, s, steps=STEPS, r=MASS_ACTION_RATE):
    psi = shock.copy()
    for _ in range(steps):
        new = shock + op @ sigma(psi, s) - r * psi
        if np.max(np.abs(new - psi)) < 1e-12:
            psi = new
            break
        psi = new
    return psi


def main() -> None:
    from build_embedding_cell import dense_embedding_operator

    panel, embed = load_panel_cached(400)
    lines, pie_pos = load_kd_lines()
    kd = lines["k562"]
    shared = decoder_shared(panel, pie_pos)
    si = np.array([panel.index(g) for g in shared])
    genes = sorted(g for g in kd if g in panel)
    print(f"n genes={len(genes)} shared={len(shared)}", flush=True)

    op = dense_embedding_operator(embed)
    print(f"operator spectral norm={np.linalg.norm(op, ord=2):.4f}", flush=True)
    basal = np.ones(len(panel))

    results = {}
    for s in [0.25, 0.5, 1.0, 2.0, 5.0, np.inf]:
        control = trace_nonlinear(op, basal, s)
        rows = []
        for g in genes:
            u = basal.copy()
            u[panel.index(g)] = 0.0
            pred = (trace_nonlinear(op, u, s) - control)[si]
            obs = kd[g][[pie_pos[x] for x in shared]]
            t_idx = shared.index(g) if g in shared else None
            rows.append(score_lfc_predictions(pred, obs, t_idx))
        deg50 = float(np.mean([r["deg50_pearson_excl_target"] for r in rows]))
        full = float(np.mean([r["pearson_delta"] for r in rows]))
        sign = float(np.mean([r["deg50_sign_acc"] for r in rows]))
        label = "inf (v1 linear)" if np.isinf(s) else str(s)
        print(f"s={label}: deg50excl={deg50:+.4f} full={full:+.4f} sign={sign:.3f} (n={len(rows)})", flush=True)
        results[label] = {"deg50_excl": deg50, "full": full, "sign": sign, "n": len(rows)}

    out = BASE / "cellsim_v2_nonlinear.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
