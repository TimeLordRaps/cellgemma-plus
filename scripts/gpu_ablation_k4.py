"""GPU ablation: unconstrained K=4 ensemble + Wiener shrinkage vs FSM K=4.

Isolates the grammar mask's marginal contribution: same pseudobulk prompt,
same K=4 sampling (T=0.7), same Wiener+floor+prior pipeline; only
constrained=True/False differs. Batch-1, full GPU residency required.
Resumable per-gene cache.

Usage (miniforge CUDA python):
    $env:CELLGEMMA_REQUIRE_FULL_GPU="1"
    python scripts/gpu_ablation_k4.py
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
CACHE_IN = Path(r"E:\models\benchmarks\quantum_cell_eval\k562_n50_cache.json")
OUT = Path(os.environ.get("GPU_ABLATION_OUT", r"E:\models\benchmarks\pie_replogle\gpu_ablation_k4.json"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cellgemma_plus.assets import build_pseudobulk_control, build_prompt, load_decoder_assets, load_kg_sentences, reconstruct_expression, reconstruct_wiener_ensemble
from cellgemma_plus.calibrate import paired_bootstrap_ci, score_lfc_predictions
from cellgemma_plus.fsm import CellGemmaPlusEngine
from cellgemma_plus.types import GeneticPerturbation, PredictionBundle, RunConfig


def wiener_score(texts, gene, pb, assets, kg, c_idx, obs, t_idx):
    pert = GeneticPerturbation(gene, mode="knockdown")
    b = build_prompt(pb, pert, assets.mean_deltas, kg_sentences=kg)
    bundles = []
    for i, t in enumerate(texts):
        rec = reconstruct_expression(t, pb, b, assets, effective_len_floor=550)
        bundles.append(PredictionBundle(f"{gene}_{i}", pb, pert.to_jsonable(), b, t, rec, {}))
    w = reconstruct_wiener_ensemble(bundles, residual_weight=0.5, wiener_tau=1.0, knockdown_remaining_fraction=0.20)
    return score_lfc_predictions(w.prediction.reconstruction.predicted_lfc[c_idx], obs, t_idx)["pearson_delta"]


def main() -> None:
    cache50 = json.loads(CACHE_IN.read_text(encoding="utf-8"))
    genes = sorted(cache50.keys())
    print(f"genes: {len(genes)}")

    meta = json.loads((PIE_DIR / "meta.json").read_text(encoding="utf-8"))
    pie_genes = [g.upper() for g in meta["genes"]]
    delta_p = np.load(PIE_DIR / "delta_p.npy"); ctx_ids = np.load(PIE_DIR / "ctx_ids.npy"); pert_ids = np.load(PIE_DIR / "pert_ids.npy")
    id_to_pert = {v: k.upper() for k, v in meta["pert_to_id"].items()}
    k562 = meta["context_to_id"]["k562"]
    kd = {id_to_pert[int(pert_ids[r])]: delta_p[r] for r in np.flatnonzero(ctx_ids == k562)}

    engine = CellGemmaPlusEngine(MODEL_DIR, allow_cpu=False)
    engine.ensure_loaded()
    print(f"strategy: {engine.device_strategy}")
    pb = build_pseudobulk_control("k562", model_dir=MODEL_DIR)
    assets = load_decoder_assets("k562", MODEL_DIR)
    kg = load_kg_sentences(MODEL_DIR)
    cg_g2i = {g: i for i, g in enumerate(pb.genes)}
    common = [(pi, cg_g2i[g]) for pi, g in enumerate(pie_genes) if g in cg_g2i]
    p_idx = np.array([x[0] for x in common]); c_idx = np.array([x[1] for x in common])
    shared_genes = [pie_genes[i] for i in p_idx]

    cache: dict = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    for gi, gene in enumerate(genes, 1):
        if gene in cache or gene not in kd:
            continue
        t0 = time.perf_counter()
        pert = GeneticPerturbation(gene, mode="knockdown")
        b = build_prompt(pb, pert, assets.mean_deltas, kg_sentences=kg)
        bundles = engine.predict_batch(
            pb, pert,
            config=RunConfig(do_sample=True, temperature=0.7, max_new_tokens=512, seed=9100 + gi,
                             constrained=False, prevent_duplicate_genes=False, collect_telemetry=False,
                             num_return_sequences=4),
        )
        texts = [bun.raw_text for bun in bundles]
        cache[gene] = {"raw_k4_texts": texts, "seconds": round(time.perf_counter() - t0, 1)}
        OUT.write_text(json.dumps(cache), encoding="utf-8")
        print(f"[{gi}/{len(genes)}] {gene}: {cache[gene]['seconds']}s", flush=True)

    rows = {"unconstrained_k4_wiener": [], "fsm_k4_wiener": []}
    for gene in genes:
        if gene not in kd or gene not in cache:
            continue
        obs = kd[gene][p_idx].astype(np.float32)
        t_idx = shared_genes.index(gene) if gene in shared_genes else None
        fsm_texts = [(c["raw_text"] if isinstance(c, dict) else str(c)) for c in cache50[gene].get("pb_fsm_k4", [])]
        if len(fsm_texts) < 4:
            continue
        rows["unconstrained_k4_wiener"].append(wiener_score(cache[gene]["raw_k4_texts"], gene, pb, assets, kg, c_idx, obs, t_idx))
        rows["fsm_k4_wiener"].append(wiener_score(fsm_texts, gene, pb, assets, kg, c_idx, obs, t_idx))

    u = np.array(rows["unconstrained_k4_wiener"]); f = np.array(rows["fsm_k4_wiener"])
    ci = paired_bootstrap_ci(f, u, n_boot=10000, seed=42)
    summary = {
        "n": int(len(u)),
        "unconstrained_k4_wiener_mean_r": round(float(u.mean()), 4),
        "fsm_k4_wiener_mean_r": round(float(f.mean()), 4),
        "fsm_minus_unconstrained": ci,
        "note": "Same prompt/seeds differ (unconstrained seed 9100+i vs cached FSM seeds); pipeline identical (Wiener tau=1, floor 550, BioKD prior).",
    }
    print(json.dumps(summary, indent=2))
    cache["_summary"] = summary
    OUT.write_text(json.dumps(cache), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
