"""CellSim-as-verifier feasibility: does prefix consistency predict errors?

Uses cached stock@8192 trajectories (generated_text_tokens + final lfc).
For each knockdown trajectory, at each token prefix:
  - build partial shock (target=0, signed genes so far as +/- perturbations)
  - run CellSim (embedding operator) -> predicted delta on shared coords
  - consistency = corr(predicted delta, final generated lfc)
Tests:
  1. Does mean prefix consistency predict final per-knockdown accuracy
     (Pearson vs measured)?  (verifier signal exists?)
  2. At each position, does consistency rank the actual next token above
     random panel-gene alternatives?  (token-level guidance signal?)
CPU only; ~37ms per CellSim trace.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cellgemma_plus.calibrate import score_lfc_predictions
from cellgemma_plus.virtual_cell import ReferenceCell
from generalization_sweep import load_kd_lines
from hybrid_offline import decoder_shared
from sweep_gain_cap_panel import load_panel_cached

BASE = Path(r"E:\models\benchmarks\pie_replogle")
TOKEN_RE = re.compile(r"([+-])([A-Z0-9\-]+)")


def parse_tokens(text_tokens):
    """generated_text_tokens may be a string or list; normalize to text."""
    if isinstance(text_tokens, list):
        text = " ".join(str(t) for t in text_tokens)
    else:
        text = str(text_tokens)
    return [(s, g) for s, g in TOKEN_RE.findall(text)]


def main() -> None:
    from build_embedding_cell import dense_embedding_operator

    panel, embed = load_panel_cached(400)
    lines, pie_pos = load_kd_lines()
    kd = lines["k562"]
    shared = decoder_shared(panel, pie_pos)
    si = np.array([panel.index(g) for g in shared])
    panel_pos = {g: i for i, g in enumerate(panel)}

    cache = json.loads((BASE / "stock_8192_full.json").read_text())
    trajs = {}
    for k, v in cache.items():
        if k.startswith("cg8192::"):
            trajs[k[8:]] = v
    print(f"trajectories: {len(trajs)}", flush=True)

    op = dense_embedding_operator(embed)
    cell = ReferenceCell(op, np.eye(len(panel)), mass_action=np.full(len(panel), 0.05))
    basal = np.ones(len(panel))
    control = cell.trace(basal, 2000)[-1]

    rng = np.random.default_rng(0)
    rows = []
    t0 = time.time()
    for gene, v in sorted(trajs.items()):
        if gene not in kd or gene not in panel_pos:
            continue
        toks = parse_tokens(v.get("generated_text_tokens", ""))
        final_lfc = np.array(v["lfc"], dtype=np.float64)
        if len(final_lfc) != len(shared):
            continue
        # final accuracy vs measured
        obs = kd[gene][[pie_pos[s] for s in shared]]
        t_idx = shared.index(gene) if gene in shared else None
        acc = score_lfc_predictions(final_lfc, obs, t_idx)["pearson_delta"]

        # prefix consistency curve (subsample prefixes for speed: every token up to 30)
        shock = basal.copy()
        shock[panel_pos[gene]] = 0.0
        consistencies = []
        seen = []
        for sgn, g in toks[:30]:
            if g in panel_pos:
                shock[panel_pos[g]] += 0.3 if sgn == "+" else -0.3
                seen.append((sgn, g))
            pred = (cell.trace(shock, 2000)[-1] - control)[si]
            if np.std(pred) > 1e-12 and np.std(final_lfc) > 1e-12:
                consistencies.append(float(np.corrcoef(pred, final_lfc)[0, 1]))
        if not consistencies:
            continue
        mean_cons = float(np.mean(consistencies))
        rows.append({"gene": gene, "acc": acc, "mean_consistency": mean_cons,
                     "n_tokens": len(toks), "cons_curve": consistencies})
    dt = time.time() - t0
    print(f"scored {len(rows)} trajectories in {dt:.0f}s", flush=True)

    accs = np.array([r["acc"] for r in rows])
    cons = np.array([r["mean_consistency"] for r in rows])
    c = np.corrcoef(cons, accs)[0, 1]
    print(f"corr(mean prefix consistency, final accuracy) = {c:+.3f} (n={len(rows)})", flush=True)
    # quartile split
    q = np.argsort(cons)
    lo = accs[q[: len(q) // 4]].mean()
    hi = accs[q[-len(q) // 4:]].mean()
    print(f"bottom-quartile consistency acc={lo:+.3f} vs top-quartile acc={hi:+.3f}", flush=True)

    out = BASE / "cellsim_verifier_feasibility.json"
    out.write_text(json.dumps({
        "n": len(rows), "corr_consistency_accuracy": float(c),
        "bottom_quartile_acc": float(lo), "top_quartile_acc": float(hi),
        "seconds": dt,
    }, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
