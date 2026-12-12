"""Score the completed stock-8192 run on all 138 (unified protocol).

The 8192-token stock run (Google's card recipe: max_new_tokens=8192)
finished with 139 cached entries. This scores its `lfc` vectors on
the 354 shared coordinates with the unified metrics and compares
against the 512-token stock arm and Pillar I.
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


def main() -> None:
    panel, _ = load_panel_cached(400)
    lines, pie_pos = load_kd_lines()
    kd = lines["k562"]
    shared = decoder_shared(panel, pie_pos)

    cache = json.loads((BASE / "stock_8192_full.json").read_text())
    preds = {}
    hit_cap = 0
    for k, v in cache.items():
        if not k.startswith("cg8192::"):
            continue
        gene = k[8:]
        lfc = v["lfc"]
        # lfc may be full-length (decoder vocab) or shared-length; handle both.
        if len(lfc) == len(shared):
            preds[gene] = np.array(lfc, dtype=np.float64)
        else:
            print(f"  {gene}: lfc len {len(lfc)} != shared {len(shared)} — skipped")
            continue
        hit_cap += int(v.get("hit_cap_8192", False))
    print(f"scored vectors: {len(preds)}, hit 8192 cap: {hit_cap}")

    genes = sorted(g for g in preds if g in kd)
    rows = []
    for g in genes:
        obs = kd[g][[pie_pos[s] for s in shared]]
        t_idx = shared.index(g) if g in shared else None
        rows.append(score_lfc_predictions(preds[g], obs, t_idx))
    print(f"n={len(rows)}")
    print(f"stock8192 pearson={np.mean([r['pearson_delta'] for r in rows]):+.4f} "
          f"deg50excl={np.mean([r['deg50_pearson_excl_target'] for r in rows]):+.4f} "
          f"sign={np.mean([r['deg50_sign_acc'] for r in rows]):.3f} "
          f"rmse={np.mean([r['rmse'] for r in rows]):.4f}")

    out = BASE / "stock8192_full_scored.json"
    out.write_text(json.dumps({
        "n": len(rows),
        "pearson": float(np.mean([r["pearson_delta"] for r in rows])),
        "deg50_excl": float(np.mean([r["deg50_pearson_excl_target"] for r in rows])),
        "sign_acc": float(np.mean([r["deg50_sign_acc"] for r in rows])),
        "rmse": float(np.mean([r["rmse"] for r in rows])),
        "hit_cap_8192": hit_cap,
    }, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
