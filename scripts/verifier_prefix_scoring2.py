"""Prefix-consistency scoring for the CellSim token-level verifier (v2).

Reads the Colab raw-text cache (unified_head_to_head_8192.json.raw_texts.json,
format {gene: [raw_text, ...]}) produced by the patched run_pillar8192.py.
For each captured text, parses gene:value lines incrementally; at each
prefix fraction, reconstructs the partial LFC vector over shared coords
and scores agreement vs the CellSim prediction for that knockdown
(cellsim_responses from hybrid_offline -- same operator as the hybrid).

Test: corr(prefix agreement, final accuracy) per fraction. If early
prefixes already predict final accuracy, per-token CellSim-guided
beam/MCTS decoding is viable. Final-vector proxy on n=138 was +0.547.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

BASE = Path(r"E:\models\benchmarks\pie_replogle")
RAW = Path(__import__("os").environ.get(
    "VERIFIER_RAW_CACHE", str(BASE / "verifier_trajectories.json")))
SCORED = BASE / "pillar8192_full_scored.json"

LINE_RE = re.compile(r"^\s*([A-Z][A-Z0-9\-]{1,19})\s*[:=]\s*(-?\d+\.?\d*)", re.M)


def parse_prefix(text: str, frac: float) -> dict[str, float]:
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
    if not RAW.exists():
        print(f"no raw-text cache at {RAW}; run the Colab rerun first", flush=True)
        sys.exit(1)
    raw_cache = json.loads(RAW.read_text())
    # Normalize both cache formats to {gene: [texts]}:
    # - verifier notebook: {gene: {raw_texts: [...], lfc: [...]}}
    # - run_pillar8192 raw cache: {gene: [texts]}
    norm = {}
    for g, v in raw_cache.items():
        if isinstance(v, dict):
            norm[g] = v.get("raw_texts", [])
        elif isinstance(v, list):
            norm[g] = v
    raw_cache = norm
    scored = json.loads(SCORED.read_text())
    per_gene = scored["per_gene_pearson"]

    from build_embedding_cell import load_panel
    from generalization_sweep import load_kd_lines
    from hybrid_offline import cellsim_responses, decoder_shared

    panel, _ = load_panel(400)
    _, pie_pos = load_kd_lines()
    shared = decoder_shared(panel, pie_pos)
    gene_idx = {g: i for i, g in enumerate(shared)}
    genes = [g for g in raw_cache if g in per_gene]
    print(f"raw genes: {len(raw_cache)}, scored overlap: {len(genes)}, shared: {len(shared)}", flush=True)

    # CellSim predictions for these knockdowns (same operator as hybrid;
    # embed via load_panel_cached exactly as score_pillar8192_full.py does).
    from sweep_gain_cap_panel import load_panel_cached
    _, embed = load_panel_cached(400)
    cs_pred = cellsim_responses(panel, embed, genes, shared)
    print(f"cellsim predictions: {len(cs_pred)}", flush=True)

    fractions = [0.1, 0.25, 0.5, 0.75, 1.0]
    rows = []
    for gene in genes:
        ref = np.asarray(cs_pred[gene], dtype=np.float64)
        acc = per_gene[gene]
        for si, raw in enumerate(raw_cache[gene]):
            for frac in fractions:
                parsed = parse_prefix(raw, frac)
                idx = [gene_idx[g] for g in parsed if g in gene_idx]
                if len(idx) < 10:
                    continue
                vals = np.array([parsed[shared[i]] for i in idx])
                agree = pearson(vals, ref[idx])
                rows.append({"gene": gene, "sample": si, "frac": frac,
                             "agree": agree, "acc": acc, "n_parsed": len(idx)})

    print(f"scored prefixes: {len(rows)}", flush=True)
    for frac in fractions:
        sub = [r for r in rows if r["frac"] == frac and np.isfinite(r["agree"])]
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
