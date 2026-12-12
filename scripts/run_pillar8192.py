"""Pillar I at Google's 8192-token recipe (resumable, per-gene cached).

The unified head-to-head ran Pillar I at max_new_tokens=512 (our cap).
Google's card specifies 8192. This runner generates Pillar I vectors
(FSM mask, K=4, Wiener, KD prior — identical to the unified Arm 2)
at 8192 tokens for the 138 measured K562 knockdowns, caching each
gene to disk immediately (``cgplus8192::GENE`` keys) so the multi-hour
run is fully resumable.

Waits for >= MIN_FREE_GIB VRAM before loading (other sessions share
this GPU). Usage (miniforge CUDA python):

    $env:CELLGEMMA_REQUIRE_FULL_GPU="1"
    python scripts/run_pillar8192.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

MODEL_DIR = Path(os.environ.get("CELLGEMMA_MODEL_DIR", r"E:\models\cellgemma-e4b"))
PIE_DIR = Path(os.environ.get("PIE_REPLOGLE_DIR", r"E:\models\benchmarks\pie_replogle\preprocessed"))
OUT = Path(os.environ.get("PILLAR8192_OUT",
                          r"E:\models\benchmarks\pie_replogle\unified_head_to_head_8192.json"))
MIN_FREE_GIB = float(os.environ.get("PILLAR8192_MIN_FREE_GIB", "20"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cellgemma_plus.assets import (build_pseudobulk_control, load_kg_sentences,
                                   reconstruct_wiener_ensemble)
from cellgemma_plus.fsm import CellGemmaPlusEngine
from cellgemma_plus.types import GeneticPerturbation, RunConfig
from unified_head_to_head import load_measured


def wait_for_gpu(min_free_gib: float) -> None:
    import torch
    while True:
        free, total = torch.cuda.mem_get_info()
        free_gib = free / 1024 ** 3
        print(f"[wait] free VRAM {free_gib:.1f} GiB (need {min_free_gib})", flush=True)
        if free_gib >= min_free_gib:
            return
        time.sleep(120)


def select_genes() -> list:
    """The exact 138-gene comparison set of the unified head-to-head.

    Primary source: scripts/pillar8192_genes.json (extracted from the
    unified cache's cgplus:: keys). The seed-0 permutation
    reconstruction diverges by 3 genes (legacy symbols EPRS/H2AFZ/PHB
    absent from kg_sentences.json) — do not rely on it alone.
    """
    genes_path = Path(__file__).resolve().parent / "pillar8192_genes.json"
    if genes_path.exists():
        return [str(g) for g in json.loads(genes_path.read_text(encoding="utf-8"))]
    kd, _ = load_measured()
    from build_embedding_cell import load_panel
    panel, _ = load_panel(400)
    measured_all = [g for g in panel if g in kd]
    rng = np.random.default_rng(0)
    order = rng.permutation(len(measured_all))
    genes = [measured_all[i] for i in order[:138]]
    kg = load_kg_sentences(MODEL_DIR)
    return [g for g in genes if g in kg]


def main() -> None:
    kd, pie_pos = load_measured()
    meta = json.loads((PIE_DIR / "meta.json").read_text(encoding="utf-8"))
    panel_genes = [g.upper() for g in meta["genes"]]

    cache: dict = {}
    if OUT.exists():
        cache = json.loads(OUT.read_text(encoding="utf-8"))
        print(f"loaded cache: {len(cache)} entries from {OUT}", flush=True)

    genes = select_genes()
    # Pre-flight: every gene must resolve in kg_sentences.json, else
    # fail now (listing all) instead of dying mid-run at that gene.
    kg = load_kg_sentences(MODEL_DIR)
    missing = [g for g in genes if g not in kg]
    if missing:
        raise KeyError(f"genes missing from kg_sentences.json: {missing}")
    from build_embedding_cell import load_panel
    panel, _ = load_panel(400)
    todo = [g for g in genes if f"cgplus8192::{g}" not in cache]
    print(f"genes: {len(genes)}, remaining: {len(todo)}", flush=True)
    if not todo:
        print("all done")
        return

    wait_for_gpu(MIN_FREE_GIB)

    engine = CellGemmaPlusEngine(model_dir=MODEL_DIR)
    engine.ensure_loaded()
    pb_ctrl = build_pseudobulk_control("k562", model_dir=MODEL_DIR)
    cg_g2i = {g: j for j, g in enumerate(pb_ctrl.genes)}
    shared = [g for g in panel if g in pie_pos and g in cg_g2i]
    print(f"shared coords: {len(shared)}", flush=True)

    for i, gene in enumerate(todo, 1):
        t0 = time.perf_counter()
        pert = GeneticPerturbation(gene, mode="knockdown")
        preds = engine.predict_batch(
            pb_ctrl,
            pert,
            config=RunConfig(
                do_sample=True,
                temperature=0.7,
                max_new_tokens=8192,
                seed=3500 + genes.index(gene) + 1,
                constrained=True,
                prevent_duplicate_genes=True,
                num_return_sequences=4,
            ),
            effective_len_floor=550,
        )
        t_idx = cg_g2i.get(gene)
        w_out = reconstruct_wiener_ensemble(
            preds,
            residual_weight=0.5,
            knockdown_target_gene=gene if t_idx is not None else None,
            knockdown_remaining_fraction=0.20,
        )
        pred_lfc = w_out.prediction.reconstruction.predicted_lfc
        vec = [float(pred_lfc[cg_g2i[g]]) for g in shared if g in cg_g2i]
        cache[f"cgplus8192::{gene}"] = vec
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(cache), encoding="utf-8")
        print(f"[cgplus8192 {i}/{len(todo)}] {gene}: {time.perf_counter() - t0:.1f}s "
              f"(cache {len(cache)})", flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
