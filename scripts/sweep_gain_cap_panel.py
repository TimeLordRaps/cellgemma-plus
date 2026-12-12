"""Sweep the unswept CellSim axes: gain x cap x panel x normalization.

The generalization sweep covered similarity type, sign vectors, k,
and decay — but gain (0.5), spectral cap (0.8), and panel size (400)
were fixed constants. This sweep varies them on the winning family
(raw cosine, PC1 signs, dense k, decay 0.45), plus a row-normalized
off-diagonal variant.

Protocol (matches evaluate_nonlinear_circuits): measured K562
knockdowns split into seeded fit/eval halves; selection on fit,
report on eval. Scoring is target-excluded Pearson on shared panel
genes. The winner is then checked cross-line (HepG2/Jurkat/RPE1).

Output: E:\\models\\benchmarks\\pie_replogle\\cellsim_gain_cap_panel.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

MODEL_DIR = Path(os.environ.get("CELLGEMMA_MODEL_DIR", r"E:\models\cellgemma-e4b"))
PIE_DIR = Path(os.environ.get("PIE_REPLOGLE_DIR", r"E:\models\benchmarks\pie_replogle\preprocessed"))
OUT = Path(os.environ.get("GAIN_CAP_PANEL_OUT",
                          r"E:\models\benchmarks\pie_replogle\cellsim_gain_cap_panel.json"))
if os.environ.get("SWEEP_PANEL"):
    OUT = OUT.with_name(f"cellsim_gain_cap_panel_{os.environ['SWEEP_PANEL']}.json")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from generalization_sweep import load_kd_lines, score_excl, sign_vectors, sim_matrix

def _cache_dir() -> Path:
    # Resolved at call time, not import time: notebooks set
    # PANEL_CACHE_DIR after importing this module.
    return Path(os.environ.get("PANEL_CACHE_DIR", r"E:\models\benchmarks\pie_replogle"))


CACHE_DIR = _cache_dir()  # default snapshot for any external readers


def load_panel_cached(panel_size: int):
    """Load (panel, embed) from the cached npz (avoids shard mmap)."""
    d = np.load(_cache_dir() / f"panel{panel_size}_embeddings.npz", allow_pickle=False)
    return list(d["panel"]), d["embed"]


def build_operator_v2(sim, signs, decay, gain, cap, normalize_rows=False):
    """Dense PC1-signed operator with explicit gain/cap; optional row-norm."""
    n = sim.shape[0]
    baseline = float(np.median(sim))
    off = np.zeros((n, n))
    for i in range(n):
        w = sim[i] - baseline
        s = np.ones(n)
        for sv in signs:
            s = s * sv * sv[i]
        row = w * s
        row[i] = 0.0
        off[:, i] = row
    # The sweep keeps edges in descending sim order until w<=0; for dense
    # k that is exactly the positive (sim-baseline) mask. Replicate it.
    mask = (sim - baseline) > 0
    np.fill_diagonal(mask, False)
    off = off * mask
    if normalize_rows:
        # each source column sums to 1 in magnitude (outgoing budget)
        col = np.abs(off).sum(axis=0, keepdims=True)
        off = off / np.maximum(col, 1e-12)
    op = (1.0 - decay) * np.eye(n) + gain * off
    norm = float(np.linalg.norm(op, ord=2))
    if norm > cap:
        op *= cap / norm
    return op


def resolvent_responses(op, panel, genes):
    n = len(panel)
    R = np.linalg.inv(np.eye(n) - op)
    basal = np.ones(n)
    control = R @ basal
    out = {}
    for g in genes:
        u = basal.copy()
        u[panel.index(g)] = 0.0
        out[g] = R @ u - control
    return out


def main() -> None:
    lines, pie_pos = load_kd_lines()
    kd = lines["k562"]
    only_panel = int(os.environ.get("SWEEP_PANEL", "0")) or None
    results = []
    panels = {}
    for panel_size in [400, 1000, 2000]:
        if only_panel and panel_size != only_panel:
            continue
        panel, embed = load_panel_cached(panel_size)
        panels[panel_size] = (panel, embed)
        print(f"panel_size={panel_size}: usable {len(panel)}", flush=True)

    for panel_size, (panel, embed) in panels.items():
        sim = sim_matrix(embed, "raw")
        signs = sign_vectors(embed, "pc1")
        measured = sorted(g for g in panel if g in kd)
        rng = np.random.default_rng(0)
        perm = rng.permutation(len(measured))
        fit_genes = [measured[i] for i in perm[: len(measured) // 2]]
        eval_genes = [measured[i] for i in perm[len(measured) // 2:]]
        for gain in [0.1, 0.25, 0.5, 1.0, 2.0]:
            for cap in [0.5, 0.8, 0.95, 0.99]:
                for norm_rows in [False, True]:
                    op = build_operator_v2(sim, signs, 0.45, gain, cap, norm_rows)
                    resp = resolvent_responses(op, panel, measured)
                    s_fit, nf = score_excl(resp, kd, panel, pie_pos, fit_genes)
                    s_eval, ne = score_excl(resp, kd, panel, pie_pos, eval_genes)
                    rec = {"panel": panel_size, "gain": gain, "cap": cap,
                           "row_norm": norm_rows, "fit": s_fit, "eval": s_eval,
                           "n_fit": nf, "n_eval": ne}
                    results.append(rec)
                    print(f"panel={panel_size} gain={gain} cap={cap} "
                          f"rownorm={norm_rows}: fit={s_fit:+.4f} eval={s_eval:+.4f}", flush=True)
                    # crash-resilient: persist after every config
                    OUT.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
        # free sim matrix memory between panels
        del sim

    results.sort(key=lambda r: -(r["fit"] or -9))
    print("\nTOP 5 by fit:")
    for r in results[:5]:
        print(r)
    best = results[0]
    print("\nBEST eval:", max(results, key=lambda r: r["eval"] or -9))

    # Cross-line transfer for the fit winner.
    panel, embed = panels[best["panel"]]
    sim = sim_matrix(embed, "raw")
    signs = sign_vectors(embed, "pc1")
    op = build_operator_v2(sim, signs, 0.45, best["gain"], best["cap"], best["row_norm"])
    cross = {}
    for line_name, line_kd in lines.items():
        genes = sorted(g for g in panel if g in line_kd)
        if not genes:
            continue
        resp = resolvent_responses(op, panel, genes)
        s, n = score_excl(resp, line_kd, panel, pie_pos, genes)
        cross[line_name] = {"score": s, "n": n}
    print("cross-line (fit winner):", cross)

    OUT.write_text(json.dumps({"results": results, "best_by_fit": best,
                               "cross_line": cross}, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
