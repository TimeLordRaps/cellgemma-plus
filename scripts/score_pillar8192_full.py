"""Score the completed Pillar I @8192 Colab run on all 138 (unified protocol).

Cache: Drive `unified_head_to_head_8192.json`, keys `cgplus8192::<GENE>`
-> 354-float shared-coordinate vectors. Scores with the unified metrics,
compares against Pillar I @512 and stock @8192, then runs the hybrid
(Pillar@8192 + alpha * CellSim) paired-bootstrap protocol with alpha fit
on a disjoint half (same seed/protocol as hybrid_pillar_ci.py).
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
CACHE = Path(r"G:\My Drive\cellgemma-plus-runs\unified_head_to_head_8192.json")


def main() -> None:
    panel, embed = load_panel_cached(400)
    lines, pie_pos = load_kd_lines()
    kd = lines["k562"]
    shared = decoder_shared(panel, pie_pos)

    cache = json.loads(CACHE.read_text())
    preds = {}
    for k, v in cache.items():
        if not k.startswith("cgplus8192::"):
            continue
        gene = k[len("cgplus8192::"):]
        lfc = np.array(v, dtype=np.float64)
        if len(lfc) == len(shared):
            preds[gene] = lfc
        else:
            print(f"  {gene}: len {len(lfc)} != shared {len(shared)} — skipped")
    print(f"scored vectors: {len(preds)}")

    genes = sorted(g for g in preds if g in kd)
    rows = []
    per_gene = {}
    for g in genes:
        obs = kd[g][[pie_pos[s] for s in shared]]
        t_idx = shared.index(g) if g in shared else None
        r = score_lfc_predictions(preds[g], obs, t_idx)
        rows.append(r)
        per_gene[g] = r["pearson_delta"]
    print(f"n={len(rows)}")
    print(f"pillar8192 pearson={np.mean([r['pearson_delta'] for r in rows]):+.4f} "
          f"deg50excl={np.mean([r['deg50_pearson_excl_target'] for r in rows]):+.4f} "
          f"sign={np.mean([r['deg50_sign_acc'] for r in rows]):.3f} "
          f"rmse={np.mean([r['rmse'] for r in rows]):.4f}")

    out = BASE / "pillar8192_full_scored.json"
    out.write_text(json.dumps({
        "n": len(rows),
        "pearson": float(np.mean([r["pearson_delta"] for r in rows])),
        "deg50_excl": float(np.mean([r["deg50_pearson_excl_target"] for r in rows])),
        "sign_acc": float(np.mean([r["deg50_sign_acc"] for r in rows])),
        "rmse": float(np.mean([r["rmse"] for r in rows])),
        "per_gene_pearson": per_gene,
    }, indent=2), encoding="utf-8")
    print(f"wrote {out}")

    # hybrid @8192: alpha fit on disjoint half (seed 0, same as hybrid_pillar_ci.py)
    cs = cellsim_responses(panel, embed, genes, shared)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(genes))
    fit_genes = [genes[i] for i in perm[: len(genes) // 2]]
    eval_genes = [genes[i] for i in perm[len(genes) // 2:]]
    num = den = 0.0
    for g in fit_genes:
        obs = kd[g][[pie_pos[s] for s in shared]]
        r = obs - preds[g]
        num += float(r @ cs[g])
        den += float(cs[g] @ cs[g])
    alpha = num / den
    print(f"hybrid alpha = {alpha:.4f}")

    def per_kd(pred_map, gene_list):
        out_d = {}
        for g in gene_list:
            obs = kd[g][[pie_pos[s] for s in shared]]
            t_idx = shared.index(g) if g in shared else None
            out_d[g] = score_lfc_predictions(pred_map[g], obs, t_idx)["pearson_delta"]
        return out_d

    hyb = {g: preds[g] + alpha * cs[g] for g in genes}
    a = per_kd(preds, eval_genes)
    b = per_kd(hyb, eval_genes)
    common = [g for g in eval_genes if g in a and g in b]
    ci = paired_bootstrap_ci(np.array([a[g] for g in common]), np.array([b[g] for g in common]))
    print(f"eval n={len(common)} pillar8192={np.mean([a[g] for g in common]):.4f} "
          f"hybrid8192={np.mean([b[g] for g in common]):.4f}")
    print("paired bootstrap CI (hybrid8192 - pillar8192):", ci)

    out2 = BASE / "hybrid8192_pillar_ci.json"
    out2.write_text(json.dumps({
        "alpha": alpha, "n_eval": len(common), "ci": ci,
        "pillar8192_eval": float(np.mean([a[g] for g in common])),
        "hybrid8192_eval": float(np.mean([b[g] for g in common])),
    }, indent=2), encoding="utf-8")
    print(f"wrote {out2}")


if __name__ == "__main__":
    main()
