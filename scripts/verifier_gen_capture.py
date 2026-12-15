"""Token-captured generation subset for the CellSim verifier prefix test.

Generates Pillar I @8192 responses for 24 knockdowns spanning the
accuracy range (8 low / 8 mid / 8 high by cached per-gene Pearson),
capturing raw token text per sample. Output: verifier_trajectories.json
with {gene: {raw_texts: [...], lfc: [...]}} for prefix-consistency scoring.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

MODEL_DIR = Path(os.environ.get("CELLGEMMA_MODEL_DIR", r"E:\models\cellgemma-e4b"))
BASE = Path(r"E:\models\benchmarks\pie_replogle")
OUT = Path(os.environ.get("VERIFIER_TRAJ_OUT", str(BASE / "verifier_trajectories.json")))


def pick_subset(n_per=8):
    scored = json.loads((BASE / "pillar8192_full_scored.json").read_text())
    per = scored["per_gene_pearson"]
    items = sorted(per.items(), key=lambda kv: kv[1])
    lo = [g for g, _ in items[:n_per]]
    hi = [g for g, _ in items[-n_per:]]
    mid = [g for g, _ in items[len(items) // 2 - n_per // 2: len(items) // 2 + n_per // 2]]
    return lo + mid + hi, per


def extract_raw(pred) -> str:
    for attr in ("raw_text", "text", "output_text", "generated_text"):
        v = getattr(pred, attr, None)
        if isinstance(v, str) and v:
            return v
    # nested reconstruction?
    rec = getattr(pred, "reconstruction", None)
    if rec is not None:
        for attr in ("raw_text", "text"):
            v = getattr(rec, attr, None)
            if isinstance(v, str) and v:
                return v
    return ""


def main() -> None:
    from cellgemma_plus.assets import build_pseudobulk_control, reconstruct_wiener_ensemble
    from cellgemma_plus.fsm import CellGemmaPlusEngine
    from cellgemma_plus.types import GeneticPerturbation, RunConfig
    from build_embedding_cell import load_panel
    from generalization_sweep import load_kd_lines

    genes, per = pick_subset()
    print(f"subset: {len(genes)} genes", flush=True)
    panel, _ = load_panel(400)
    lines, pie_pos = load_kd_lines()
    engine = CellGemmaPlusEngine(model_dir=MODEL_DIR)
    engine.ensure_loaded()
    pb_ctrl = build_pseudobulk_control("k562", model_dir=MODEL_DIR)
    cg_g2i = {g: j for j, g in enumerate(pb_ctrl.genes)}
    shared = [g for g in panel if g in pie_pos and g in cg_g2i]
    print(f"shared coords: {len(shared)}", flush=True)

    out = {}
    if OUT.exists():
        out = json.loads(OUT.read_text())
    for i, gene in enumerate(genes, 1):
        if gene in out:
            print(f"[{i}/{len(genes)}] {gene}: cached", flush=True)
            continue
        t0 = time.perf_counter()
        pert = GeneticPerturbation(gene, mode="knockdown")
        try:
            preds = engine.predict_batch(
                pb_ctrl, pert,
                config=RunConfig(do_sample=True, temperature=0.7, max_new_tokens=4096,
                                 seed=3500 + 1, constrained=True,
                                 prevent_duplicate_genes=True, num_return_sequences=2),
                effective_len_floor=550,
            )
        except Exception as exc:
            print(f"[{i}/{len(genes)}] {gene}: FAILED {type(exc).__name__}: {exc}", flush=True)
            continue
        raws = [extract_raw(p) for p in preds]
        t_idx = cg_g2i.get(gene)
        if t_idx is not None:
            w_out = reconstruct_wiener_ensemble(
                preds, residual_weight=0.5,
                knockdown_target_gene=gene,
                knockdown_remaining_fraction=0.20)
        else:
            w_out = reconstruct_wiener_ensemble(preds, residual_weight=0.5)
        pred_lfc = w_out.prediction.reconstruction.predicted_lfc
        vec = [float(pred_lfc[cg_g2i[g]]) for g in shared if g in cg_g2i]
        out[gene] = {"raw_texts": raws, "lfc": vec, "cached_pearson": per.get(gene)}
        OUT.write_text(json.dumps(out), encoding="utf-8")
        print(f"[{i}/{len(genes)}] {gene}: {time.perf_counter()-t0:.0f}s raws={[len(r) for r in raws]}", flush=True)
    print("VERIFIER GEN DONE", flush=True)


if __name__ == "__main__":
    main()
