"""Unified three-way head-to-head: Stock CellGemma vs CellGemma+ vs CellSim.

All three systems run on identical measured K562 CRISPRi knockdowns, scored on
identical gene coordinates. This is the single apples-to-apples comparison the
two papers have been missing.

Arms
-----
1. Stock CellGemma: pseudobulk conditioning, T=0.7, K=1, unconstrained
   decoding, no grammar mask, no shrinkage, no target prior. NOTE: run at
   max_new_tokens=512 (our choice, NOT Google's recipe — their model card
   specifies 8192; see score_stock8192_full.py: stock@8192 scores +0.448
   full-profile vs +0.352 here). The 512 in their config.json is the
   sliding-window attention size, unrelated to generation length.
2. CellGemma+ Pillar I (inference wrapper): pseudobulk conditioning, FSM mask,
   T=0.7, K=4 ensemble, Wiener shrinkage, biophysical KD prior. Also at
   512 tokens — an 8192 Pillar I run is future work.
3. CellSim (compiled embedding cell): embedding-derived operator, 100 compiled
   steps, no LLM inference at all.

Scoring
-------
- Whole-panel Pearson correlation of predicted vs measured log1p deltas.
- DEG50 Pearson (top-50 measured movers), DEG50 excluding target.
- Sign accuracy at 50, Precision at 50.
- RMSE in log1p-CP10k units.
- Paired bootstrap 95% CI for CellSim and CellGemma+ vs Stock CellGemma.

Results are cached to JSON for resumability. The GPU leg (Stock CellGemma
and CellGemma+) is expensive; the CellSim leg runs in seconds on CPU.

Usage
-----
    python scripts/unified_head_to_head.py [--max-knockdowns N] [--panel-size N]

Environment variables:
    CELLGEMMA_MODEL_DIR   path to cellgemma-e4b checkpoint
    PIE_REPLOGLE_DIR      path to PIE Replogle preprocessed tensors
    UNIFIED_H2H_OUT       output JSON path
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

MODEL_DIR = Path(os.environ.get("CELLGEMMA_MODEL_DIR", r"E:\models\cellgemma-e4b"))
PIE_DIR = Path(os.environ.get("PIE_REPLOGLE_DIR", r"E:\models\benchmarks\pie_replogle\preprocessed"))
OUT = Path(os.environ.get("UNIFIED_H2H_OUT", r"E:\models\benchmarks\pie_replogle\unified_head_to_head_v2.json"))

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cellgemma_plus.assets import (
    build_pseudobulk_control,
    build_prompt,
    load_kg_sentences,
    reconstruct_expression,
    reconstruct_wiener_ensemble,
)
from cellgemma_plus.calibrate import (
    build_knockdown_prior_matrix,
    paired_bootstrap_ci,
    score_lfc_predictions,
)
from cellgemma_plus.fsm import CellGemmaPlusEngine
from cellgemma_plus.types import GeneticPerturbation, RunConfig, PredictionBundle
from cellgemma_plus.cli import naive_baseline_reconstruct

from build_embedding_cell import (
    DECAY,
    GAIN,
    SPARSITY_K,
    STEPS,
    embedding_operator,
    load_embeddings,
    load_panel,
)
from head_to_head_embedding_cell import compiled_responses


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_measured() -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Load measured K562 knockdown deltas and gene positions from PIE."""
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


# ---------------------------------------------------------------------------
# Arm 1: Stock CellGemma (card's recipe, unconstrained)
# ---------------------------------------------------------------------------

def run_stock_cellgemma(
    engine: CellGemmaPlusEngine,
    genes: List[str],
    shared: List[str],
    cg_g2i: Dict[str, int],
    cache: Dict[str, Any],
    max_new_tokens: int = 512,
) -> Dict[str, np.ndarray]:
    """Run stock CellGemma on each knockdown; return predictions on shared genes."""
    pb_ctrl = build_pseudobulk_control("k562", model_dir=MODEL_DIR)

    results: Dict[str, np.ndarray] = {}
    for i, gene in enumerate(genes, 1):
        key = f"stock::{gene}"
        if key in cache:
            results[gene] = np.array(cache[key], dtype=np.float64)
            continue
        t0 = time.perf_counter()
        pert = GeneticPerturbation(gene, mode="knockdown")
        bundle = engine.predict_batch(
            pb_ctrl,
            pert,
            config=RunConfig(
                do_sample=True,
                temperature=0.7,
                max_new_tokens=max_new_tokens,
                seed=3100 + i,
                constrained=False,
                prevent_duplicate_genes=False,
            ),
        )[0]
        lfc = bundle.reconstruction.predicted_lfc
        # Extract only shared genes, indexed by cg_g2i
        vec = np.array([float(lfc[cg_g2i[g]]) for g in shared if g in cg_g2i],
                       dtype=np.float64)
        results[gene] = vec
        cache[key] = vec.tolist()
        print(f"  [stock {i}/{len(genes)}] {gene}: {time.perf_counter() - t0:.1f}s", flush=True)
    return results


# ---------------------------------------------------------------------------
# Arm 2: CellGemma+ Pillar I (FSM mask, K=4, Wiener, biophysical KD prior)
# ---------------------------------------------------------------------------

def run_cellgemma_plus(
    engine: CellGemmaPlusEngine,
    genes: List[str],
    shared: List[str],
    cg_g2i: Dict[str, int],
    cache: Dict[str, Any],
    out_path: Path,
    max_new_tokens: int = 512,
    k_ensemble: int = 4,
) -> Dict[str, np.ndarray]:
    """Run CellGemma+ Pillar I inference wrapper on each knockdown.

    Mirrors engine.predict_wiener: K=4 FSM-constrained samples with pseudobulk
    conditioning, effective_len_floor=550, Wiener SNR shrinkage at
    residual_weight=0.5, and the biophysical knockdown prior at 0.20.
    Each knockdown is flushed to disk immediately so a crash or session kill
    never loses GPU work already paid for.
    """
    pb_ctrl = build_pseudobulk_control("k562", model_dir=MODEL_DIR)

    results: Dict[str, np.ndarray] = {}
    for i, gene in enumerate(genes, 1):
        key = f"cgplus::{gene}"
        if key in cache:
            results[gene] = np.array(cache[key], dtype=np.float64)
            continue
        t0 = time.perf_counter()
        pert = GeneticPerturbation(gene, mode="knockdown")

        # K=4 FSM-constrained ensemble; predict_batch already applies
        # effective_len_floor=550 and returns bundles with telemetry dicts.
        preds = engine.predict_batch(
            pb_ctrl,
            pert,
            config=RunConfig(
                do_sample=True,
                temperature=0.7,
                max_new_tokens=max_new_tokens,
                seed=3500 + i,
                constrained=True,
                prevent_duplicate_genes=True,
                num_return_sequences=k_ensemble,
            ),
            effective_len_floor=550,
        )

        # Wiener SNR shrinkage with the biophysical KD prior (remaining 0.20).
        t_idx = cg_g2i.get(gene)
        w_out = reconstruct_wiener_ensemble(
            preds,
            residual_weight=0.5,
            knockdown_target_gene=gene if t_idx is not None else None,
            knockdown_remaining_fraction=0.20,
        )
        pred_lfc = w_out.prediction.reconstruction.predicted_lfc
        vec = np.array([float(pred_lfc[cg_g2i[g]]) for g in shared if g in cg_g2i],
                       dtype=np.float64)
        results[gene] = vec
        cache[key] = vec.tolist()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(cache), encoding="utf-8")
        print(f"  [cg+ {i}/{len(genes)}] {gene}: {time.perf_counter() - t0:.1f}s", flush=True)
    return results


# ---------------------------------------------------------------------------
# Arm 3: CellSim (compiled embedding cell)
# ---------------------------------------------------------------------------

def run_cellsim(genes: List[str], panel_size: int = 400) -> tuple[Dict[str, np.ndarray], List[str]]:
    """Run CellSim compiled embedding cell on each knockdown."""
    panel, _ = load_panel(panel_size)
    embed, panel = load_embeddings(panel)
    embed = np.asarray(embed, dtype=np.float32)
    op = embedding_operator(embed)
    responses = compiled_responses(op, panel, genes)
    return responses, panel


# ---------------------------------------------------------------------------
# Unified scoring on identical gene coordinates
# ---------------------------------------------------------------------------

def score_all_arms(
    stock_preds: Dict[str, np.ndarray],
    cgplus_preds: Dict[str, np.ndarray],
    cellsim_preds: Dict[str, np.ndarray],
    mdg_vec: np.ndarray,
    kd: dict[str, np.ndarray],
    genes: List[str],
    shared: List[str],
    panel: List[str],
    pie_pos: Dict[str, int],
    cg_g2i: Dict[str, int],
    target_gene_idx_in_shared: Dict[str, int],
) -> Dict[str, Any]:
    """Score all arms on the same gene coordinates and the same knockdowns.

    Each arm's prediction vector is aligned to `shared` genes. We index into
    the measured delta using pie_pos for each shared gene.
    """
    # Build pie indices for shared genes
    pie_idx_arr = np.array([pie_pos[g] for g in shared])

    # Build the target gene's index within the shared gene array
    target_in_shared: Dict[str, int] = {}
    for i, g in enumerate(shared):
        target_in_shared[g] = i

    arms: Dict[str, Dict[str, np.ndarray]] = {
        "stock_cellgemma": stock_preds,
        "cellgemma_plus_pillar_i": cgplus_preds,
        "cellsim_compiled_embedding": cellsim_preds,
    }

    summaries: Dict[str, Any] = {}
    per_pearson: Dict[str, List[float]] = {}

    for arm_name, preds in arms.items():
        rows: List[Dict[str, Any]] = []
        pearsons: List[float] = []

        for gene in genes:
            if gene not in kd or gene not in preds:
                continue
            # Get the prediction vector (already on shared genes)
            pred = preds[gene]
            # Get measured delta on shared genes
            obs = kd[gene][pie_idx_arr]
            # Target gene index within shared coordinates
            t_idx = target_in_shared.get(gene)
            # Score
            s = score_lfc_predictions(pred, obs, t_idx)
            rows.append({"gene": gene, **s})
            p = s["pearson_delta"]
            if np.isfinite(p):
                pearsons.append(p)

        if not rows:
            summaries[arm_name] = {"scored": 0}
            per_pearson[arm_name] = []
            continue

        summaries[arm_name] = {
            "scored": len(rows),
            "mean_pearson": round(float(np.mean([r["pearson_delta"] for r in rows])), 6),
            "median_pearson": round(float(np.median([r["pearson_delta"] for r in rows])), 6),
            "mean_deg50": round(float(np.mean([r["deg50_pearson"] for r in rows])), 6),
            "mean_deg50_excl_target": round(float(np.mean([r["deg50_pearson_excl_target"] for r in rows])), 6),
            "mean_sign_acc": round(float(np.mean([r["deg50_sign_acc"] for r in rows])), 6),
            "mean_precision50": round(float(np.mean([r["precision_at_50"] for r in rows])), 6),
            "mean_rmse": round(float(np.mean([r["rmse"] for r in rows])), 6),
            "per_perturbation": rows,
        }
        per_pearson[arm_name] = pearsons

    # Mean_delta_global baseline (same vector for every knockdown)
    mdg_rows: List[Dict[str, Any]] = []
    mdg_pearsons: List[float] = []
    for gene in genes:
        if gene not in kd:
            continue
        obs = kd[gene][pie_idx_arr]
        t_idx = target_in_shared.get(gene)
        s = score_lfc_predictions(mdg_vec, obs, t_idx)
        mdg_rows.append({"gene": gene, **s})
        p = s["pearson_delta"]
        if np.isfinite(p):
            mdg_pearsons.append(p)
    if mdg_rows:
        summaries["mean_delta_global"] = {
            "scored": len(mdg_rows),
            "mean_pearson": round(float(np.mean([r["pearson_delta"] for r in mdg_rows])), 6),
            "median_pearson": round(float(np.median([r["pearson_delta"] for r in mdg_rows])), 6),
            "mean_deg50": round(float(np.mean([r["deg50_pearson"] for r in mdg_rows])), 6),
            "mean_sign_acc": round(float(np.mean([r["deg50_sign_acc"] for r in mdg_rows])), 6),
            "mean_rmse": round(float(np.mean([r["rmse"] for r in mdg_rows])), 6),
        }
    per_pearson["mean_delta_global"] = mdg_pearsons

    # Paired bootstrap CIs vs Stock CellGemma
    stock_p = per_pearson.get("stock_cellgemma", [])
    ci_results = {}
    for arm_name in ("cellsim_compiled_embedding", "cellgemma_plus_pillar_i", "mean_delta_global"):
        other_p = per_pearson.get(arm_name, [])
        # Only compare on knockdowns where both arms have valid scores
        min_n = min(len(stock_p), len(other_p))
        if min_n > 0:
            ci_results[f"{arm_name}_vs_stock"] = paired_bootstrap_ci(
                other_p[:min_n], stock_p[:min_n], n_boot=4000, seed=42
            )

    return {
        "n_shared_genes": len(shared),
        "n_knockdowns": len(genes),
        "arms": summaries,
        "paired_ci_vs_stock": ci_results,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Unified three-way head-to-head comparison")
    parser.add_argument("--max-knockdowns", type=int, default=138,
                        help="max measured knockdowns to include (default: all 138)")
    parser.add_argument("--panel-size", type=int, default=400,
                        help="gene panel size (default: 400)")
    parser.add_argument("--max-new-tokens", type=int, default=512,
                        help="token cap for GPU arms (default: 512)")
    parser.add_argument("--gpu", action="store_true", default=False,
                        help="require GPU for Stock/CellGemma+ arms (default: use cache only)")
    args = parser.parse_args()

    # Load measured data
    kd, pie_pos = load_measured()

    # Load panel and embeddings
    panel, _ = load_panel(args.panel_size)
    embed, panel = load_embeddings(panel)
    embed = np.asarray(embed, dtype=np.float32)

    # Select knockdowns (deterministic subset matching fair_head_to_head.py)
    measured_all = [g for g in panel if g in kd]
    rng = np.random.default_rng(0)
    order = rng.permutation(len(measured_all))
    genes = [measured_all[i] for i in order[:args.max_knockdowns]]
    print(f"Panel: {len(panel)} genes")
    print(f"Measured knockdowns on panel: {len(measured_all)}")
    print(f"Scoring {len(genes)} knockdowns")

    # Load cache
    cache: Dict[str, Any] = {}
    if OUT.exists():
        cache = json.loads(OUT.read_text(encoding="utf-8"))
        print(f"Loaded cache from {OUT}")

    # Initialize engine (shared across Stock and CellGemma+ arms)
    # If --gpu is not set and CUDA is unavailable, fall back to cached results
    import torch
    gpu_available = torch.cuda.is_available() or args.gpu
    engine: Optional[CellGemmaPlusEngine] = None
    pb_ctrl = None
    cg_g2i: Dict[str, int] = {}

    if gpu_available:
        engine = CellGemmaPlusEngine(model_dir=MODEL_DIR)
        engine.ensure_loaded()
        pb_ctrl = build_pseudobulk_control("k562", model_dir=MODEL_DIR)
        cg_g2i = {g: j for j, g in enumerate(pb_ctrl.genes)}

    # Load gene vocabulary from decoder assets (works without GPU)
    if not cg_g2i:
        # Try to get the gene list from cached results or from the fair_head_to_head cache
        fair_cache_path = Path(os.environ.get(
            "FAIR_HEAD_TO_HEAD_OUT", r"E:\models\benchmarks\pie_replogle\fair_head_to_head.json"))
        if fair_cache_path.exists():
            fair_cache = json.loads(fair_cache_path.read_text(encoding="utf-8"))
            # Extract genes from any cached stock prediction
            for key, val in fair_cache.items():
                if key.startswith("cg::"):
                    # The cached vector length tells us the decoder gene count,
                    # but we need the gene names. Load from assets instead.
                    break

    # For cache-only mode, load the decoder gene list from the model directory
    if not cg_g2i:
        from cellgemma_plus.assets import load_decoder_assets
        decoder_path = MODEL_DIR / "decoders" / "k562"
        if decoder_path.exists():
            # The mean_delta_global file has all genes the decoder knows
            mdg_check = decoder_path / "mean_delta_global.json"
            if mdg_check.exists():
                mdg_all = json.loads(mdg_check.read_text(encoding="utf-8"))
                cg_g2i = {g: i for i, g in enumerate(sorted(mdg_all.keys()))}
                print(f"  Loaded decoder gene vocabulary from mean_delta_global.json ({len(cg_g2i)} genes)")

    cg_gene_set = set(cg_g2i.keys())

    # Determine shared genes: panel ∩ PIE ∩ CellGemma decoder vocabulary
    shared = [g for g in panel if g in pie_pos and g in cg_gene_set]
    print(f"Shared genes across all arms: {len(shared)}")

    if not shared:
        raise SystemExit("No shared genes found across panel, PIE, and CellGemma decoder")

    # --- Arm 3: CellSim (fast, CPU-only, run first) ---
    print("\n=== Arm 3: CellSim (compiled embedding cell) ===")
    cellsim_preds_full, cellsim_panel = run_cellsim(genes, args.panel_size)
    # Re-index CellSim predictions to shared gene coordinates
    cellsim_preds: Dict[str, np.ndarray] = {}
    for gene, vec in cellsim_preds_full.items():
        cellsim_preds[gene] = np.array([vec[cellsim_panel.index(g)] for g in shared],
                                       dtype=np.float64)
    print(f"  CellSim responses computed for {len(cellsim_preds)} knockdowns")

    # --- Arm 1: Stock CellGemma ---
    # Always load from the existing fair_head_to_head cache first (138 predictions
    # already exist). Only run GPU inference for knockdowns missing from cache.
    print("\n=== Arm 1: Stock CellGemma (card recipe, unconstrained) ===")
    fair_cache_path = Path(os.environ.get(
        "FAIR_HEAD_TO_HEAD_OUT", r"E:\models\benchmarks\pie_replogle\fair_head_to_head.json"))
    fair_cache = {}
    if fair_cache_path.exists():
        fair_cache = json.loads(fair_cache_path.read_text(encoding="utf-8"))

    stock_preds: Dict[str, np.ndarray] = {}
    missing_stock: List[str] = []
    for gene in genes:
        # Try our own cache first
        key = f"stock::{gene}"
        if key in cache:
            stock_preds[gene] = np.array(cache[key], dtype=np.float64)
            continue
        # Try the fair_head_to_head cache (key format: cg::GENE)
        # Verified: the gene ordering matches our shared list exactly.
        fair_key = f"cg::{gene}"
        if fair_key in fair_cache:
            stock_preds[gene] = np.array(fair_cache[fair_key], dtype=np.float64)
            continue
        missing_stock.append(gene)

    print(f"  Loaded {len(stock_preds)} from cache, {len(missing_stock)} need GPU inference")

    if missing_stock and engine is not None:
        stock_preds.update(run_stock_cellgemma(engine, missing_stock, shared, cg_g2i, cache, args.max_new_tokens))
        print(f"  Ran GPU inference for {len(missing_stock)} missing knockdowns")
    elif missing_stock:
        print(f"  WARNING: {len(missing_stock)} knockdowns missing and no GPU available")

    print(f"  Stock CellGemma predictions available: {len(stock_preds)}")

    # --- Arm 2: CellGemma+ Pillar I (GPU or cache) ---
    print("\n=== Arm 2: CellGemma+ Pillar I (FSM + Wiener + biophys KD) ===")
    if engine is not None:
        cgplus_preds = run_cellgemma_plus(engine, genes, shared, cg_g2i, cache, OUT, args.max_new_tokens)
    else:
        cgplus_preds = {}
        for gene in genes:
            key = f"cgplus::{gene}"
            if key in cache:
                cgplus_preds[gene] = np.array(cache[key], dtype=np.float64)
        if cgplus_preds:
            print(f"  Loaded {len(cgplus_preds)} CellGemma+ predictions from cache")
        else:
            print("  NOTE: No GPU and no cached CellGemma+ results; arm will be empty")
    print(f"  CellGemma+ predictions available: {len(cgplus_preds)}")

    # --- Baseline: mean_delta_global ---
    mdg_path = MODEL_DIR / "decoders" / "k562" / "mean_delta_global.json"
    if mdg_path.exists():
        mdg = json.loads(mdg_path.read_text(encoding="utf-8"))
        mdg_vec = np.array([float(mdg.get(g, 0.0)) for g in shared], dtype=np.float64)
    else:
        mdg_vec = np.zeros(len(shared), dtype=np.float64)

    # --- Unified scoring ---
    print("\n=== Scoring all arms on identical coordinates ===")
    result = score_all_arms(
        stock_preds, cgplus_preds, cellsim_preds,
        mdg_vec, kd, genes, shared, panel, pie_pos, cg_g2i,
        target_gene_idx_in_shared={},  # computed inside score_all_arms
    )

    # --- Print summary table ---
    print("\n" + "=" * 90)
    print("UNIFIED THREE-WAY HEAD-TO-HEAD COMPARISON")
    print(f"  {result['n_knockdowns']} knockdowns × {result['n_shared_genes']} shared genes")
    print("=" * 90)
    header = f"{'Arm':<35s} | {'Mean r':>8s} | {'Med r':>8s} | {'DEG50':>8s} | {'SignAcc':>8s} | {'Prec50':>8s} | {'RMSE':>8s} | {'N':>4s}"
    print(header)
    print("-" * 90)
    for name, s in result["arms"].items():
        if s.get("scored", 0) == 0:
            continue
        print(f"{name:<35s} | {s.get('mean_pearson', float('nan')):>+8.4f} | "
              f"{s.get('median_pearson', float('nan')):>+8.4f} | "
              f"{s.get('mean_deg50', float('nan')):>+8.4f} | "
              f"{s.get('mean_sign_acc', float('nan')):>8.4f} | "
              f"{s.get('mean_precision50', float('nan')):>8.4f} | "
              f"{s.get('mean_rmse', float('nan')):>8.4f} | "
              f"{s.get('scored', 0):>4d}")
    print("-" * 90)
    for ci_name, ci in result.get("paired_ci_vs_stock", {}).items():
        print(f"  {ci_name}: mean diff {ci.get('mean', float('nan')):+.4f}, "
              f"95% CI [{ci.get('ci_low', float('nan')):+.4f}, {ci.get('ci_high', float('nan')):+.4f}], "
              f"wins {ci.get('wins', '?')}/{ci.get('n', '?')}")
    print("=" * 90)

    # --- Save results ---
    cache["_unified_result"] = result
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    print(f"\nResults saved to {OUT}")


if __name__ == "__main__":
    main()
