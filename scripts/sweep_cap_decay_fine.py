"""Fine sweep around the winner: cap in {0.97,0.99,0.995,0.999} x decay.

Panel 400, raw/PC1/dense, gain 2.0. Same seeded fit/eval split as
sweep_gain_cap_panel. Guards against cap->1 ill-conditioning of the
resolvent: report condition number of (I-A) alongside scores.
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

    results = []
    for decay in [0.2, 0.45, 0.6]:
        for cap in [0.97, 0.99, 0.995, 0.999]:
            op = build_operator_v2(sim, signs, decay, 2.0, cap, False)
            cond = float(np.linalg.cond(np.eye(len(panel)) - op))
            resp = resolvent_responses(op, panel, measured)
            s_fit, _ = score_excl(resp, kd, panel, pie_pos, fit_genes)
            s_eval, _ = score_excl(resp, kd, panel, pie_pos, eval_genes)
            s_all, n = score_excl(resp, kd, panel, pie_pos, measured)
            rec = {"decay": decay, "cap": cap, "fit": s_fit, "eval": s_eval,
                   "all": s_all, "n": n, "cond_I_minus_A": cond}
            results.append(rec)
            print(f"decay={decay} cap={cap}: fit={s_fit:+.4f} eval={s_eval:+.4f} "
                  f"all={s_all:+.4f} cond={cond:.3g}", flush=True)

    out = BASE / "cellsim_cap_decay_fine.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
