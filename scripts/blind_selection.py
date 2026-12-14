"""K562-blind operator-family selection (reviewer-proofing for CellSim).

Scores all 74 sweep variants on HepG2+Jurkat+RPE1 ONLY (selection lines;
K562 never touched), ranks them, and reports where the shipped config
(raw/pc1/dense/decay0.45) lands under blind selection. Also records each
variant's K562 score for the transparency table. CPU-only, cached panel
embeddings via the repo sweep machinery.

Result (2026-12-13): the shipped config ranks 1/74 under blind selection
(pooled selection score +0.1010, tied with its pc123/pc1-mutual siblings
which coincide at dense k), so the family choice is reproducible without
touching K562. Output: cellsim_blind_selection.json in the benchmarks dir
(env BLIND_SELECTION_OUT overrides).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, r"E:\cellgemma-plus\scripts")
sys.path.insert(0, r"E:\cellgemma-plus\src")

from generalization_sweep import (
    build_operator,
    load_kd_lines,
    resolvent_responses,
    score_excl,
    sign_vectors,
    sim_matrix,
)
from extend_panel_experiment import load_embeddings_pooled
from sweep_gain_cap_panel import load_panel_cached

import os

OUT = Path(os.environ.get("BLIND_SELECTION_OUT", r"E:\models\benchmarks\pie_replogle\cellsim_blind_selection.json"))
SELECTION_LINES = ["hepg2", "jurkat", "rpe1"]


def main():
    panel_raw, _ = load_panel_cached(400)
    embed, panel, _ = load_embeddings_pooled(panel_raw)
    lines, pie_pos = load_kd_lines()
    print("lines available:", {k: len(v) for k, v in lines.items()}, flush=True)

    sims = {m: sim_matrix(embed, m) for m in ["raw", "abtt1", "abtt3", "centered"]}
    signsets = {m: sign_vectors(embed, m) for m in ["unsigned", "pc1", "pc123"]}

    # measured genes per selection line (panel genes with KD data in that line)
    measured_by_line = {
        ln: sorted(g for g in panel if g in lines[ln]) for ln in SELECTION_LINES
    }
    measured_k562 = sorted(g for g in panel if g in lines["k562"])
    all_measured = sorted(set().union(*[set(v) for v in measured_by_line.values()]))

    results = []

    def evaluate(sim_name, sign_name, k, decay, mutual=False):
        op = build_operator(sims[sim_name], signsets["pc1"] if sign_name.startswith("pc1") else signsets[sign_name], k, decay, mutual=mutual)
        resp = resolvent_responses(op, panel, all_measured)
        per_line = {}
        for ln in SELECTION_LINES:
            s, n = score_excl(resp, lines[ln], panel, pie_pos, measured_by_line[ln])
            per_line[ln] = {"excl": s, "n": n}
        # pooled selection score: mean over lines weighted by n
        tot_n = sum(v["n"] for v in per_line.values())
        pooled = sum(v["excl"] * v["n"] for v in per_line.values()) / tot_n if tot_n else None
        # K562 score for transparency (computed after selection ranking is fixed by pooled)
        resp_k = resolvent_responses(op, panel, measured_k562)
        s_k, n_k = score_excl(resp_k, lines["k562"], panel, pie_pos, measured_k562)
        return {"sim": sim_name, "sign": sign_name, "k": k, "decay": decay,
                "selection_pooled_excl": pooled, "per_line": per_line,
                "k562_excl": s_k, "k562_n": n_k}

    for sim_name, sim in sims.items():
        for sign_name, signs in signsets.items():
            for k in [8, 32, len(panel) - 1]:
                for decay in [0.45, 0.2]:
                    r = evaluate(sim_name, sign_name, k, decay)
                    results.append(r)
                    print(f"{sim_name:9s} {sign_name:9s} k={k:3d} d={decay}: sel={r['selection_pooled_excl']:+.4f} k562={r['k562_excl']:+.4f}", flush=True)
    for sim_name in ["raw", "abtt1"]:
        r = evaluate(sim_name, "pc1-mutual", len(panel) - 1, 0.45, mutual=True)
        results.append(r)
        print(f"{sim_name:9s} pc1-mutual k=dense d=0.45: sel={r['selection_pooled_excl']:+.4f} k562={r['k562_excl']:+.4f}", flush=True)

    results.sort(key=lambda r: -(r["selection_pooled_excl"] or -9))
    print("\nTOP 10 BY BLIND SELECTION (HepG2+Jurkat+RPE1):")
    for r in results[:10]:
        print(f"  {r['sim']:9s} {r['sign']:9s} k={r['k']:3d} d={r['decay']}: sel={r['selection_pooled_excl']:+.4f} k562={r['k562_excl']:+.4f}")
    shipped = [r for r in results if r["sim"] == "raw" and r["sign"] == "pc1" and r["k"] == len(panel) - 1 and abs(r["decay"] - 0.45) < 1e-9]
    if shipped:
        rank = results.index(shipped[0]) + 1
        print(f"\nshipped config blind-selection rank: {rank}/74  sel={shipped[0]['selection_pooled_excl']:+.4f} k562={shipped[0]['k562_excl']:+.4f}")

    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
