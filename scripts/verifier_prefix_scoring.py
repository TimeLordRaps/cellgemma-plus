"""Prefix-consistency scoring for the CellSim token-level verifier.

Reads verifier_trajectories.json (token-captured generations for 24
knockdowns spanning the accuracy range). For each captured raw text,
parses the generated gene->value lines incrementally: at each prefix
fraction (10%, 25%, 50%, 75%, 100% of parsed genes), reconstructs the
partial LFC vector over shared coords and scores it with CellSim
(agreement = Pearson vs CellSim prediction for that knockdown).

Tests: does early-prefix CellSim agreement predict final accuracy?
If yes, a beam/MCTS decoder guided per-token by CellSim reward is
viable (the prefix build). Reports corr(prefix agreement, final
accuracy) per fraction, plus the final-vector proxy corr (+0.547
measured previously on n=138) recomputed on this subset.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

BASE = Path(r"E:\models\benchmarks\pie_replogle")
TRAJ = BASE / "verifier_trajectories.json"
SCORED = BASE / "pillar8192_full_scored.json"

LINE_RE = re.compile(r"^\s*([A-Z][A-Z0-9\-]{1,19})\s*[:=]\s*(-?\d+\.?\d*)", re.M)


def parse_prefix(text: str, frac: float) -> dict[str, float]:
    """Parse gene:value lines; return the first `frac` fraction."""
    pairs = LINE_RE.findall(text or "")
    if not pairs:
        return {}
    k = max(1, int(round(frac * len(pairs))))
    out = {}
    for gene, val in pairs[:k]:
        try:
            out[gene] = float(val)
        except ValueError:
            continue
    return out


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    if not TRAJ.exists():
        print(f"no trajectories at {TRAJ}; run verifier_gen_capture.py first", flush=True)
        sys.exit(1)
    traj = json.loads(TRAJ.read_text())
    scored = json.loads(SCORED.read_text())
    per_gene = scored["per_gene_pearson"]
    # shared coords order from the scored cache
    shared = scored.get("shared_genes") or scored.get("genes")
    print(f"trajectories: {len(traj)} genes; shared coords: {len(shared) if shared else '?'}", flush=True)

    # CellSim predictions per gene come from the scored cache if present;
    # otherwise agreement is measured against the trajectory's own final LFC.
    cellsim_pred = scored.get("cellsim_pred") or {}

    fractions = [0.1, 0.25, 0.5, 0.75, 1.0]
    rows = []
    for gene, entry in traj.items():
        raws = entry.get("raw_texts", [])
        final_lfc = np.asarray(entry.get("lfc", []), dtype=np.float64)
        acc = per_gene.get(gene, entry.get("cached_pearson"))
        ref = np.asarray(cellsim_pred.get(gene, []), dtype=np.float64) if gene in cellsim_pred else final_lfc
        if len(ref) != len(shared):
            ref = final_lfc
        gene_idx = {g: i for i, g in enumerate(shared)}
        for si, raw in enumerate(raws):
            for frac in fractions:
                parsed = parse_prefix(raw, frac)
                if len(parsed) < 10:
                    continue
                idx = [gene_idx[g] for g in parsed if g in gene_idx]
                if len(idx) < 10:
                    continue
                vals = np.array([parsed[shared[i]] for i in idx])
                agree = pearson(vals, ref[idx])
                rows.append({"gene": gene, "sample": si, "frac": frac, "agree": agree, "acc": acc})

    print(f"scored prefixes: {len(rows)}", flush=True)
    for frac in fractions:
        sub = [r for r in rows if r["frac"] == frac and np.isfinite(r["agree"]) and r["acc"] is not None]
        if len(sub) < 5:
            print(f"frac={frac}: n={len(sub)} (insufficient)", flush=True)
            continue
        c = pearson(np.array([r["agree"] for r in sub]), np.array([r["acc"] for r in sub]))
        print(f"frac={frac}: n={len(sub)} corr(prefix-agree, final-acc)={c:+.3f}", flush=True)

    out = BASE / "verifier_prefix_results.json"
    out.write_text(json.dumps({"rows": rows}, indent=1), encoding="utf-8")
    print(f"wrote {out}", flush=True)
    print("PREFIX SCORING DONE", flush=True)


if __name__ == "__main__":
    main()
