"""Summarize cellsim_pillar_transplant.json arms (eval split)."""

import json
from pathlib import Path

d = json.loads(Path(r"E:\models\benchmarks\pie_replogle\cellsim_pillar_transplant.json").read_text())
for k, v in d.items():
    if isinstance(v, dict) and "eval" in v:
        e = v["eval"]
        print(f"{k:18s} pearson={e.get('mean_pearson'):.4f} "
              f"deg50excl={e.get('mean_deg50_excl_target'):+.4f} "
              f"signacc={e.get('mean_sign_acc'):.3f} rmse={e.get('mean_rmse'):.4f}")
    else:
        print(k, ":", str(v)[:150])
