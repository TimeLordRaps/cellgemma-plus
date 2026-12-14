"""CellSim v2 axes 2+3: Hill-switch nonlinearity and Langevin sampling.

Axis 2 (Hill): sigma(x) = x^n / (x^n + s^n) for x>0 (0 for x<=0), n=2.
Switch-like activation (bistable GRN motifs) instead of soft saturation.
Note: Hill kills negative excursions -> signed edges act only through
positive state; shock is all-ones so states stay >=0 in practice.

Axis 3 (Langevin): psi <- shock + A psi - r psi + tau * eps, eps~N(0,I).
Stationary mean = linear fixed point (v1); stationary variance response
to knockdown is the new observable. Score: does knockdown-induced
variance change at DEG50 coordinates correlate with |observed delta|?

Both scored target-excluded (DEG50-excl) on K562, same protocol as
cellsim_v2_nonlinear.py. v1 linear reference included for control.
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
R = 0.05
STEPS = 2000


def hill(x, s, n=2.0):
    xp = np.maximum(x, 0.0)
    return xp ** n / (xp ** n + s ** n)


def trace_hill(op, shock, s, steps=STEPS):
    psi = shock.copy()
    for _ in range(steps):
        new = shock + op @ hill(psi, s) - R * psi
        if np.max(np.abs(new - psi)) < 1e-12:
            psi = new
            break
        psi = new
    return psi


def trace_linear(op, shock, steps=STEPS):
    psi = shock.copy()
    for _ in range(steps):
        new = shock + op @ psi - R * psi
        if np.max(np.abs(new - psi)) < 1e-12:
            psi = new
            break
        psi = new
    return psi


def langevin_var(op, shock, tau, steps=4000, burn=1000, seed=0):
    """Stationary variance of psi under additive Langevin noise."""
    rng = np.random.default_rng(seed)
    psi = shock.copy()
    acc = np.zeros_like(psi)
    acc2 = np.zeros_like(psi)
    cnt = 0
    for t in range(steps):
        psi = shock + op @ psi - R * psi + tau * rng.normal(size=psi.shape)
        if t >= burn:
            acc += psi
            acc2 += psi ** 2
            cnt += 1
    mean = acc / cnt
    return mean, acc2 / cnt - mean ** 2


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
    basal = np.ones(len(panel))
    results = {}

    # v1 linear reference (same run conditions)
    control = trace_linear(op, basal)
    rows = []
    for g in genes:
        u = basal.copy(); u[panel.index(g)] = 0.0
        pred = (trace_linear(op, u) - control)[si]
        obs = kd[g][[pie_pos[x] for x in shared]]
        t_idx = shared.index(g) if g in shared else None
        rows.append(score_lfc_predictions(pred, obs, t_idx))
    d = float(np.mean([r["deg50_pearson_excl_target"] for r in rows]))
    print(f"v1 linear: deg50excl={d:+.4f}", flush=True)
    results["v1_linear"] = {"deg50_excl": d}

    # Hill axis
    for s in [0.5, 1.0, 2.0]:
        control = trace_hill(op, basal, s)
        rows = []
        for g in genes:
            u = basal.copy(); u[panel.index(g)] = 0.0
            pred = (trace_hill(op, u, s) - control)[si]
            obs = kd[g][[pie_pos[x] for x in shared]]
            t_idx = shared.index(g) if g in shared else None
            rows.append(score_lfc_predictions(pred, obs, t_idx))
        d = float(np.mean([r["deg50_pearson_excl_target"] for r in rows]))
        f = float(np.mean([r["pearson_delta"] for r in rows]))
        print(f"Hill s={s}: deg50excl={d:+.4f} full={f:+.4f}", flush=True)
        results[f"hill_s{s}"] = {"deg50_excl": d, "full": f}

    # Langevin axis: variance response vs |observed delta| (DEG50 coords)
    deg50_idx = None  # computed per gene below via score fn internals fallback
    for tau in [0.1, 0.3]:
        _, var_ctrl = langevin_var(op, basal, tau)
        corrs = []
        for g in genes:
            u = basal.copy(); u[panel.index(g)] = 0.0
            _, var_kd = langevin_var(op, u, tau, seed=1)
            dvar = (var_kd - var_ctrl)[si]
            obs = kd[g][[pie_pos[x] for x in shared]]
            # exclude target coordinate
            mask = np.ones(len(shared), dtype=bool)
            if g in shared:
                mask[shared.index(g)] = False
            c = np.corrcoef(dvar[mask], np.abs(obs[mask]))[0, 1]
            corrs.append(c)
        m = float(np.nanmean(corrs))
        print(f"Langevin tau={tau}: mean corr(dVar, |obs delta|) excl-target = {m:+.4f} (n={len(corrs)})", flush=True)
        results[f"langevin_tau{tau}"] = {"mean_corr_dvar_absobs": m, "n": len(corrs)}

    out = BASE / "cellsim_v2_hill_langevin.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
