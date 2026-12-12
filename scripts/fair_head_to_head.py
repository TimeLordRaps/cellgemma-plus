"""Fair head-to-head: base CellGemma Stage-1+Stage-2 vs the compiled embedding cell.

Same measured K562 knockdowns, same shared gene panel, same scoring metric
(Pearson correlation of predicted vs measured log1p deltas). Base CellGemma runs
pseudobulk conditioning, T=0.7, K=1 sample at max_new_tokens=512 — OUR cap, not
Google's card recipe (8192; stock@8192 scores +0.448 vs +0.352 here, see
score_stock8192_full.py). The embedding cell is the frozen-weights operator
compiled into the exact block.

Results are cached to JSON so the expensive GPU leg is not repeated.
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
OUT = Path(os.environ.get("FAIR_HEAD_TO_HEAD_OUT", r"E:\models\benchmarks\pie_replogle\fair_head_to_head.json"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cellgemma_plus.assets import build_pseudobulk_control, load_control_sample
from cellgemma_plus.fsm import CellGemmaPlusEngine
from cellgemma_plus.types import GeneticPerturbation, RunConfig
from build_embedding_cell import (
    DECAY,
    STEPS,
    embedding_operator,
    load_embeddings,
    load_panel,
)
from head_to_head_embedding_cell import compiled_responses, score

PANEL_SIZE = 400
MAX_NEW_TOKENS = 512
MAX_KNOCKDOWNS = 138  # all measured panel knockdowns; cache makes reruns resumable


def load_measured() -> tuple[dict[str, np.ndarray], dict[str, int]]:
    meta = json.loads((PIE_DIR / "meta.json").read_text(encoding="utf-8"))
    pie_genes = [g.upper() for g in meta["genes"]]
    pie_pos = {g: i for i, g in enumerate(pie_genes)}
    delta_p = np.load(PIE_DIR / "delta_p.npy")
    ctx_ids = np.load(PIE_DIR / "ctx_ids.npy")
    pert_ids = np.load(PIE_DIR / "pert_ids.npy")
    id_to_pert = {v: k.upper() for k, v in meta["pert_to_id"].items()}
    k562 = meta["context_to_id"]["k562"]
    kd = {id_to_pert[int(pert_ids[r])]: delta_p[r] for r in np.flatnonzero(ctx_ids == k562)}
    return kd, pie_pos


def main() -> None:
    panel, _ = load_panel(PANEL_SIZE)
    embed, panel = load_embeddings(panel)
    embed = np.asarray(embed, dtype=np.float32)
    kd, pie_pos = load_measured()

    measured_all = [g for g in panel if g in kd]
    # Deterministic stratified subset so the GPU leg stays bounded and the
    # comparison remains on identical knockdowns for every arm.
    rng = np.random.default_rng(0)
    order = rng.permutation(len(measured_all))
    measured = [measured_all[i] for i in order[:MAX_KNOCKDOWNS]]
    print(f"measured knockdowns on panel: {len(measured_all)}; using {len(measured)}")

    shared = [g for g in panel if g in pie_pos]
    shared_idx = np.array([panel.index(g) for g in shared])
    pie_idx = np.array([pie_pos[g] for g in shared])

    cache: dict = {}
    if OUT.exists():
        cache = json.loads(OUT.read_text(encoding="utf-8"))

    # --- Leg 1: base CellGemma (GPU Stage-1 + Stage-2) ---
    engine = CellGemmaPlusEngine(model_dir=MODEL_DIR)
    engine.ensure_loaded()
    pb_ctrl = build_pseudobulk_control("k562", model_dir=MODEL_DIR)
    assets = engine.get_decoder_assets("k562")
    kg = engine.get_kg_sentences()

    cg_lfc: dict[str, list[float]] = {}
    cg_g2i = {g: j for j, g in enumerate(pb_ctrl.genes)}
    for i, gene in enumerate(measured, 1):
        key = f"cg::{gene}"
        if key in cache:
            cg_lfc[gene] = cache[key]
            continue
        t0 = time.perf_counter()
        pert = GeneticPerturbation(gene, mode="knockdown")
        bundle = engine.predict_batch(
            pb_ctrl,
            pert,
            config=RunConfig(
                do_sample=True,
                temperature=0.7,
                max_new_tokens=MAX_NEW_TOKENS,
                seed=3100 + i,
                constrained=False,
                prevent_duplicate_genes=False,
            ),
        )[0]
        lfc = bundle.reconstruction.predicted_lfc
        vec = [float(lfc[cg_g2i[g]]) for g in shared if g in cg_g2i]
        cg_lfc[gene] = vec
        cache[key] = vec
        OUT.write_text(json.dumps(cache), encoding="utf-8")
        print(f"[{i}/{len(measured)}] {gene}: {time.perf_counter() - t0:.1f}s", flush=True)

    # --- Leg 2: compiled embedding cell ---
    op = embedding_operator(embed)
    responses = compiled_responses(op, panel, measured)
    emb_score = score({g: responses[g] for g in measured}, kd, shared_idx, pie_idx)

    # --- Leg 3: score base CellGemma on the identical pairs ---
    # Restrict every arm to the genes base CellGemma can actually predict, so
    # all three systems are scored on exactly the same coordinates.
    cg_genes = [g for g in shared if g in cg_g2i]
    cg_shared_idx = np.array([shared.index(g) for g in cg_genes])
    cg_pie_idx = np.array([pie_pos[g] for g in cg_genes])
    cg_measured = [g for g in cg_lfc if g in kd]

    corrs = []
    for gene in cg_measured:
        a = np.array(cg_lfc[gene], dtype=np.float64)
        b = kd[gene][cg_pie_idx]
        mask = (np.abs(a) > 1e-6) | (np.abs(b) > 1e-6)
        if mask.sum() >= 10:
            corr = float(np.corrcoef(a[mask], b[mask])[0, 1])
            if np.isfinite(corr):
                corrs.append(corr)
    cg_score = {
        "scored": len(corrs),
        "mean_corr": float(np.mean(corrs)) if corrs else None,
        "genes": len(cg_genes),
    }

    # Embedding cell on the identical coordinate subset. score() indexes
    # predictions by shared_idx, so pass full-panel vectors with the
    # panel-relative indices of cg_genes (not the already-restricted ones).
    cg_panel_idx = np.array([panel.index(g) for g in cg_genes])
    emb_score = score({g: responses[g] for g in cg_measured}, kd, cg_panel_idx, cg_pie_idx)

    mdg = json.loads((MODEL_DIR / "decoders" / "k562" / "mean_delta_global.json").read_text(encoding="utf-8"))
    mdg_vec = np.array([float(mdg.get(g, 0.0)) for g in cg_genes])
    mdg_score = score({g: mdg_vec for g in cg_measured}, kd, np.arange(len(cg_genes)), cg_pie_idx)

    result = {
        "panel_size": len(cg_genes),
        "measured_knockdowns": len(cg_measured),
        "base_cellgemma_stock": cg_score,
        "compiled_embedding_cell": emb_score,
        "mean_delta_global": mdg_score,
    }
    print(json.dumps(result, indent=2))
    cache["_result"] = result
    OUT.write_text(json.dumps(cache), encoding="utf-8")


if __name__ == "__main__":
    main()