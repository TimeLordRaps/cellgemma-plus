"""Hybrid vs Pillar I: cached cgplus vectors + alpha * CellSim residual.

Same protocol as hybrid_offline.py but the generative parent is
CellGemma+ Pillar I (FSM mask, K=4, Wiener, KD prior; vectors cached
in unified_head_to_head_v2.json under ``cgplus::GENE``). Alpha fit by
least squares on the fit half (seed 0), evaluated on the eval half
with the unified scoring (full-profile, DEG50-excl, sign acc, RMSE).
Also reports the full-138 hybrid at the fit alpha.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from generalization_sweep import load_kd_lines
from hybrid_offline import cellsim_responses, decoder_shared, score_preds
from sweep_gain_cap_panel import load_panel_cached

BASE = Path(r"E:\models\benchmarks\pie_replogle")
OUT = Path(os.environ.get("HYBRID_PILLAR_OUT", str(BASE / "hybrid_pillar.json")))


def main() -> None:
    panel, embed = load_panel_cached(400)
    lines, pie_pos = load_kd_lines()
    kd = lines["k562"]

    uni = json.loads((BASE / "unified_head_to_head_v2.json").read_text())
    cgp = {k[8:]: np.array(v, dtype=np.float64) for k, v in uni.items() if k.startswith("cgplus::")}
    print(f"cached Pillar I vectors: {len(cgp)}, dim {len(next(iter(cgp.values())))}")

    genes = sorted(g for g in cgp if g in kd)
    shared = decoder_shared(panel, pie_pos)
    assert len(next(iter(cgp.values()))) == len(shared)
    cs = cellsim_responses(panel, embed, genes, shared)

    rng = np.random.default_rng(0)
    perm = rng.permutation(len(genes))
    fit_genes = [genes[i] for i in perm[: len(genes) // 2]]
    eval_genes = [genes[i] for i in perm[len(genes) // 2:]]

    num = den = 0.0
    for g in fit_genes:
        obs = kd[g][[pie_pos[s] for s in shared]]
        r = obs - cgp[g]
        num += float(r @ cs[g])
        den += float(cs[g] @ cs[g])
    alpha = num / den if den > 0 else 0.0
    print(f"fit alpha = {alpha:.4f}")

    def hybrid(a):
        return {g: cgp[g] + a * cs[g] for g in genes}

    results = {"alpha_fit": alpha}
    for label, preds in [
        ("pillar_only", cgp),
        ("cellsim_only", cs),
        (f"hybrid_alpha{alpha:.3f}", hybrid(alpha)),
        ("hybrid_alpha0.5", hybrid(0.5)),
        ("hybrid_alpha1.0", hybrid(1.0)),
    ]:
        results[label] = {
            "fit": score_preds(preds, kd, pie_pos, shared, fit_genes),
            "eval": score_preds(preds, kd, pie_pos, shared, eval_genes),
            "full138": score_preds(preds, kd, pie_pos, shared, genes),
        }
        e = results[label]["eval"]
        f = results[label]["full138"]
        print(f"{label:22s} eval pearson={e['pearson']:+.4f} deg50excl={e['deg50_excl']:+.4f} "
              f"sign={e['sign_acc']:.3f} | full138 pearson={f['pearson']:+.4f} deg50excl={f['deg50_excl']:+.4f}", flush=True)

    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
