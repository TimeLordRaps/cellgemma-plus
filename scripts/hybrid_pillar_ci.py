"""Paired bootstrap CI: hybrid (fit alpha) vs Pillar I only, per-KD pearson.

Uses the repo's paired_bootstrap_ci on per-knockdown pearson_delta
differences over the eval half (alpha fit on the disjoint fit half).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cellgemma_plus.calibrate import paired_bootstrap_ci, score_lfc_predictions
from generalization_sweep import load_kd_lines
from hybrid_offline import cellsim_responses, decoder_shared
from sweep_gain_cap_panel import load_panel_cached

BASE = Path(r"E:\models\benchmarks\pie_replogle")


def main() -> None:
    panel, embed = load_panel_cached(400)
    lines, pie_pos = load_kd_lines()
    kd = lines["k562"]
    uni = json.loads((BASE / "unified_head_to_head_v2.json").read_text())
    cgp = {k[8:]: np.array(v, dtype=np.float64) for k, v in uni.items() if k.startswith("cgplus::")}
    genes = sorted(g for g in cgp if g in kd)
    shared = decoder_shared(panel, pie_pos)
    cs = cellsim_responses(panel, embed, genes, shared)

    rng = np.random.default_rng(0)
    perm = rng.permutation(len(genes))
    fit_genes = [genes[i] for i in perm[: len(genes) // 2]]
    eval_genes = [genes[i] for i in perm[len(genes) // 2:]]

    num = den = 0.0
    for g in fit_genes:
        obs = kd[g][[pie_pos[s] for s in shared]]
        r = obs - cgp[g]
        num += float(r @ cs[g]); den += float(cs[g] @ cs[g])
    alpha = num / den
    print(f"alpha = {alpha:.4f}")

    def per_kd(preds, gene_list):
        out = {}
        for g in gene_list:
            obs = kd[g][[pie_pos[s] for s in shared]]
            t_idx = shared.index(g) if g in shared else None
            out[g] = score_lfc_predictions(preds[g], obs, t_idx)["pearson_delta"]
        return out

    hyb = {g: cgp[g] + alpha * cs[g] for g in genes}
    a = per_kd(cgp, eval_genes)
    b = per_kd(hyb, eval_genes)
    common = [g for g in eval_genes if g in a and g in b]
    ci = paired_bootstrap_ci(np.array([a[g] for g in common]), np.array([b[g] for g in common]))
    print(f"eval n={len(common)} pillar={np.mean([a[g] for g in common]):.4f} "
          f"hybrid={np.mean([b[g] for g in common]):.4f}")
    print("paired bootstrap CI (hybrid - pillar):", ci)

    out = BASE / "hybrid_pillar_ci.json"
    out.write_text(json.dumps({"alpha": alpha, "n_eval": len(common), "ci": ci}, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
