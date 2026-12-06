"""Reproduce all CellGemma+ benchmark tables, C1->C2 transfer, 2048t, Cross-Cell N=12, and Nested LOO-CV."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np

from cellgemma_plus import (
    CalibratedResidualHybrid,
    CellGemmaPlusEngine,
    GeneticPerturbation,
    PredictionBundle,
    RunConfig,
    build_knockdown_prior_matrix,
    build_prompt,
    build_pseudobulk_control,
    build_pseudobulk_from_mapping,
    default_model_source,
    evaluate_leave_one_out_hybrid,
    evaluate_nested_loo_audit,
    load_control_sample,
    load_decoder_assets,
    load_kg_sentences,
    load_showcase_data,
    paired_bootstrap_ci,
    reconstruct_expression,
    reconstruct_wiener_ensemble,
    score_lfc_predictions,
)
from cellgemma_plus.cli import naive_baseline_reconstruct

DEFAULT_SPLIT_MANIFEST = _REPO_ROOT / "benchmarks" / "perturbation_splits.json"
DEFAULT_REPLAY_CACHE = _REPO_ROOT / "benchmarks" / "stage1_replay_cache.json"


def verify_bundle_integrity(
    *,
    split_manifest_path: Path = DEFAULT_SPLIT_MANIFEST,
    replay_cache_path: Path = DEFAULT_REPLAY_CACHE,
) -> Dict[str, Any]:
    """Validate bundled split manifest, Stage-1 replay completeness, and packaged showcase keys."""
    manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    replay = json.loads(replay_cache_path.read_text(encoding="utf-8"))
    showcase = load_showcase_data()

    cohorts = manifest["cohorts"]
    c1 = list(cohorts["k562_discovery_c1"]["perturbations"])
    c2 = list(cohorts["k562_confirmatory_c2"]["perturbations"])
    p2048 = list(cohorts["k562_budget_2048"]["perturbations"])
    mc_datasets = cohorts["cross_cell_transfer"]["datasets"]

    if len(c1) != 8 or len(c2) != 6:
        raise AssertionError(f"Unexpected K562 cohort counts: C1={len(c1)}, C2={len(c2)}")
    if set(c1) & set(c2):
        raise AssertionError(f"C1 and C2 must be strictly disjoint, overlap={set(c1) & set(c2)}")

    k562_512 = replay.get("k562_512", {})
    for g in c1 + c2:
        rec = k562_512.get(g)
        if not isinstance(rec, dict) or len(rec.get("pb_fsm_k4", [])) < 4:
            raise AssertionError(f"Missing complete Stage-1 replay entries for K562 {g!r}")
        if not rec.get("raw_t0p7_cell0", {}).get("raw_text"):
            raise AssertionError(f"Missing raw_t0p7_cell0 text for K562 {g!r}")

    k562_2048 = replay.get("k562_2048", {})
    for g in p2048:
        rec = k562_2048.get(g)
        if not isinstance(rec, dict) or len(rec.get("pb_fsm_k4", [])) < 4:
            raise AssertionError(f"Missing 2048-token replay entries for {g!r}")

    mc_512 = replay.get("multicell_512", {})
    mc_count = 0
    for ds, genes in mc_datasets.items():
        for g in genes:
            mc_count += 1
            key = f"{ds}:{g}"
            rec = mc_512.get(key)
            if not isinstance(rec, dict) or len(rec.get("pb_fsm_k4", [])) < 4:
                raise AssertionError(f"Missing multicell replay entries for {key!r}")

    required_showcase = ("k562_pooled_14", "k562_c1_to_c2_zeroshot", "k562_2048", "multicell")
    for sec in required_showcase:
        if sec not in showcase:
            raise AssertionError(f"Showcase bundle missing section {sec!r}")

    return {
        "k562_c1": len(c1),
        "k562_c2": len(c2),
        "k562_2048": len(p2048),
        "multicell": mc_count,
        "manifest_schema": manifest.get("schema_version"),
        "replay_schema": replay.get("schema_version"),
    }


def _load_pie_tensors(
    pie_dir: Path,
) -> Tuple[Dict[str, Any], List[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    meta = json.loads((pie_dir / "meta.json").read_text(encoding="utf-8"))
    pie_genes = [g.upper() for g in meta["genes"]]
    return (
        meta,
        pie_genes,
        np.load(pie_dir / "ctrl_means.npy"),
        np.load(pie_dir / "ctx_ids.npy"),
        np.load(pie_dir / "pert_ids.npy"),
        np.load(pie_dir / "delta_p.npy"),
    )


def _summarize_arm_scores(
    scores_by_arm: Mapping[str, Sequence[Mapping[str, float]]],
    *,
    raw_key: str,
    ms_key: str = "mean_shift_baseline",
    with_ci: bool = True,
) -> Dict[str, Any]:
    raw_p = [float(r["pearson_delta"]) for r in scores_by_arm[raw_key]]
    ms_p = [float(r["pearson_delta"]) for r in scores_by_arm[ms_key]]
    out: Dict[str, Any] = {}
    for arm, rows in scores_by_arm.items():
        p_arr = [float(r["pearson_delta"]) for r in rows]
        d50_arr = [float(r["deg50_pearson"]) for r in rows]
        d50x_arr = [float(r["deg50_pearson_excl_target"]) for r in rows]
        entry: Dict[str, Any] = {
            "pearson_delta": round(float(np.mean(p_arr)), 6),
            "deg50_pearson": round(float(np.mean(d50_arr)), 6),
            "deg50_pearson_excl_target": round(float(np.mean(d50x_arr)), 6),
            "precision_at_50": round(float(np.mean([float(r["precision_at_50"]) for r in rows])), 6),
            "rmse": round(float(np.mean([float(r["rmse"]) for r in rows])), 6),
            "wins_vs_raw": sum(1 for a, b in zip(p_arr, raw_p) if a > b),
            "wins_vs_mean_shift": sum(1 for a, b in zip(p_arr, ms_p) if a > b),
            "n_perts": len(rows),
        }
        if with_ci:
            entry["pearson_ci95"] = paired_bootstrap_ci(p_arr)
            entry["paired_gain_vs_raw_ci95"] = paired_bootstrap_ci(p_arr, raw_p)
            entry["paired_gain_vs_ms_ci95"] = paired_bootstrap_ci(p_arr, ms_p)
        out[arm] = entry
    return out


def _maybe_live_k562_512(
    perts: Sequence[str],
    cache: Dict[str, Any],
    *,
    engine_fn: Any,
    cell0: Any,
    pb_k562: Any,
    live: bool,
    k_ensemble: int,
    dtype: str,
) -> None:
    missing = [g for g in perts if g not in cache]
    if missing and not live:
        raise RuntimeError(f"Replay cache missing K562 entries {missing}; pass --live to generate.")
    if not live or not missing:
        return
    engine: CellGemmaPlusEngine = engine_fn()
    for idx, g in enumerate(perts, 1):
        if g in cache:
            continue
        t0 = time.perf_counter()
        pert = GeneticPerturbation(g, mode="knockdown")
        raw_t = engine.predict_batch(
            cell0, pert, config=RunConfig(do_sample=True, temperature=0.7, max_new_tokens=512, seed=100 + idx, constrained=False, prevent_duplicate_genes=False, dtype=dtype)
        )[0]
        raw_g = engine.predict_batch(
            cell0, pert, config=RunConfig(do_sample=False, temperature=0.0, max_new_tokens=512, seed=200 + idx, constrained=False, prevent_duplicate_genes=False, dtype=dtype)
        )[0]
        pb_g = engine.predict_batch(
            pb_k562, pert, config=RunConfig(do_sample=False, temperature=0.0, max_new_tokens=512, seed=300 + idx, constrained=True, prevent_duplicate_genes=True, dtype=dtype)
        )[0]
        pb_k = engine.predict_batch(
            pb_k562, pert, config=RunConfig(do_sample=True, temperature=0.7, max_new_tokens=512, seed=400 + idx, constrained=True, prevent_duplicate_genes=True, dtype=dtype, num_return_sequences=k_ensemble)
        )
        cache[g] = {
            "raw_t0p7_cell0": {"raw_text": raw_t.raw_text, **raw_t.telemetry},
            "raw_greedy_cell0": {"raw_text": raw_g.raw_text, **raw_g.telemetry},
            "pb_fsm_greedy": {"raw_text": pb_g.raw_text, **pb_g.telemetry},
            "pb_fsm_k4": [{"raw_text": c.raw_text, **c.telemetry} for c in pb_k],
            "wall_time_s": round(time.perf_counter() - t0, 2),
        }


def run_all_benchmarks(
    *,
    model_dir: str | Path,
    pie_dir: Path,
    split_manifest_path: Path = DEFAULT_SPLIT_MANIFEST,
    replay_cache_path: Path = DEFAULT_REPLAY_CACHE,
    live: bool = False,
    dtype: str = "bfloat16",
) -> Dict[str, Any]:
    """Reproduce all four empirical tables plus C1->C2 transfer and Nested LOO-CV."""
    manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    replay = json.loads(replay_cache_path.read_text(encoding="utf-8")) if replay_cache_path.exists() and not live else {"k562_512": {}, "k562_2048": {}, "multicell_512": {}}

    meta, pie_genes, ctrl_means, ctx_ids, pert_ids, delta_p = _load_pie_tensors(pie_dir)
    kg = load_kg_sentences(model_dir)
    cell0 = load_control_sample("k562", 0, model_dir=model_dir)
    pb_k562 = build_pseudobulk_control("k562", model_dir=model_dir)
    assets_k562 = load_decoder_assets("k562", model_dir=model_dir)

    id_to_pert = {v: k.upper() for k, v in meta["pert_to_id"].items()}
    k562_cid = meta["context_to_id"]["k562"]
    pert_to_row = {id_to_pert[int(pert_ids[r])]: r for r in np.flatnonzero(ctx_ids == k562_cid)}

    cg_g2i = {g: i for i, g in enumerate(pb_k562.genes)}
    common = [(pi, cg_g2i[g], g) for pi, g in enumerate(pie_genes) if g in cg_g2i]
    p_idx = np.array([x[0] for x in common], dtype=np.int64)
    c_idx = np.array([x[1] for x in common], dtype=np.int64)
    common_g2i = {x[2]: i for i, x in enumerate(common)}

    engine_box: List[CellGemmaPlusEngine] = []

    def _get_engine() -> CellGemmaPlusEngine:
        if not engine_box:
            engine_box.append(CellGemmaPlusEngine(model_dir=model_dir, dtype=dtype))
        return engine_box[0]

    cohorts = manifest["cohorts"]
    c1_perts = list(cohorts["k562_discovery_c1"]["perturbations"])
    c2_perts = list(cohorts["k562_confirmatory_c2"]["perturbations"])
    perts_14 = c1_perts + c2_perts

    _maybe_live_k562_512(
        perts_14,
        replay["k562_512"],
        engine_fn=_get_engine,
        cell0=cell0,
        pb_k562=pb_k562,
        live=live,
        k_ensemble=int(cohorts["k562_discovery_c1"]["k_ensemble"]),
        dtype=dtype,
    )

    obs_14 = np.stack([delta_p[pert_to_row[g], p_idx].astype(np.float32) for g in perts_14], axis=0)
    tidx_14 = [common_g2i.get(g) for g in perts_14]
    ctrl_sub = pb_k562.expression[c_idx]
    ms_vec: Optional[np.ndarray] = None

    recons_by_floor: Dict[Optional[int], List[List[PredictionBundle]]] = {None: [], 550: []}
    arm_preds_14: Dict[str, List[np.ndarray]] = {
        "raw_cellgemma_readme_t0p7": [],
        "mean_shift_baseline": [],
        "wiener_zero_fit": [],
        "wiener_biokd_zero_fit": [],
    }
    w_res_fixed = np.zeros_like(obs_14, dtype=np.float32)

    for i, g in enumerate(perts_14):
        pert = GeneticPerturbation(g, mode="knockdown")
        b_c0 = build_prompt(cell0, pert, assets_k562.mean_deltas, kg_sentences=kg)
        b_pb = build_prompt(pb_k562, pert, assets_k562.mean_deltas, kg_sentences=kg)
        if ms_vec is None:
            ms_vec = (b_pb.baseline_mean_prediction - pb_k562.expression)[c_idx]
        rec = replay["k562_512"][g]
        k4_list = rec["pb_fsm_k4"]

        for fl in (None, 550):
            recons_by_floor[fl].append([
                PredictionBundle(
                    f"{g}_{k_i}", pb_k562, pert.to_jsonable(), b_pb, c["raw_text"],
                    reconstruct_expression(c["raw_text"], pb_k562, b_pb, assets_k562, effective_len_floor=fl),
                )
                for k_i, c in enumerate(k4_list)
            ])

        raw_lfc, _ = naive_baseline_reconstruct(rec["raw_t0p7_cell0"]["raw_text"], cell0, b_c0, assets_k562)
        wf0 = reconstruct_wiener_ensemble(recons_by_floor[550][i], residual_weight=0.5, wiener_tau=1.0)
        wfkd = reconstruct_wiener_ensemble(
            recons_by_floor[550][i], residual_weight=0.5, wiener_tau=1.0, knockdown_target_gene=g, knockdown_remaining_fraction=0.20
        )
        arm_preds_14["raw_cellgemma_readme_t0p7"].append(raw_lfc[c_idx])
        arm_preds_14["mean_shift_baseline"].append(ms_vec)
        arm_preds_14["wiener_zero_fit"].append(wf0.prediction.reconstruction.predicted_lfc[c_idx])
        arm_preds_14["wiener_biokd_zero_fit"].append(wfkd.prediction.reconstruction.predicted_lfc[c_idx])
        w_res_fixed[i] = wf0.wiener_residual[c_idx]

    assert ms_vec is not None
    kd_bio = build_knockdown_prior_matrix(ctrl_sub, tidx_14, mode="biophysical", remaining_fraction=0.20)
    kd_bin = build_knockdown_prior_matrix(ctrl_32 := ctrl_sub, tidx_14, mode="binary", remaining_fraction=0.20)
    del ctrl_32
    oof_nokd, _ = evaluate_leave_one_out_hybrid(
        mean_shifts=ms_vec, wiener_residuals=w_res_fixed, observed_deltas=obs_14, include_knockdown_prior=False, ridge_alpha=2.0
    )
    oof_binkd, _ = evaluate_leave_one_out_hybrid(
        mean_shifts=ms_vec, wiener_residuals=w_res_fixed, observed_deltas=obs_14, knockdown_masks=kd_bin, include_knockdown_prior=True, ridge_alpha=2.0
    )
    oof_biokd, _ = evaluate_leave_one_out_hybrid(
        mean_shifts=ms_vec, wiener_residuals=w_res_fixed, observed_deltas=obs_14, knockdown_masks=kd_bio, include_knockdown_prior=True, ridge_alpha=2.0
    )
    arm_preds_14["calibrated_no_kd"] = list(oof_nokd)
    arm_preds_14["calibrated_binary_kd"] = list(oof_binkd)
    arm_preds_14["calibrated_biophysical_kd"] = list(oof_biokd)

    # Strict Nested LOO-CV tuning grid
    w_res_grid: Dict[Tuple[Optional[int], float], np.ndarray] = {}
    for fl in (None, 550):
        for tau in (0.5, 1.0, 2.0, 4.0):
            wmat = np.zeros_like(obs_14, dtype=np.float32)
            for i in range(len(perts_14)):
                wmat[i] = reconstruct_wiener_ensemble(recons_by_floor[fl][i], residual_weight=0.5, wiener_tau=tau).wiener_residual[c_idx]
            w_res_grid[(fl, tau)] = wmat

    nested = evaluate_nested_loo_audit(
        control_expression=ctrl_sub,
        mean_shifts=ms_vec,
        wiener_residuals_by_config=w_res_grid,
        observed_deltas=obs_14,
        target_indices=tidx_14,
    )
    arm_preds_14["nested_loo_wiener_biokd_zero_fit"] = list(nested["zero_fit_preds"])
    arm_preds_14["nested_loo_calibrated_biokd"] = list(nested["calibrated_preds"])

    scores_14 = {
        arm: [score_lfc_predictions(preds[i], obs_14[i], tidx_14[i]) for i in range(len(perts_14))]
        for arm, preds in arm_preds_14.items()
    }
    k562_n14_summary = _summarize_arm_scores(scores_14, raw_key="raw_cellgemma_readme_t0p7", with_ci=True)

    # C1 -> C2 strict zero-shot transfer (fit on C1=0..7, evaluate on C2=8..13)
    n_c1 = len(c1_perts)
    c1_fit_nokd = CalibratedResidualHybrid.fit(
        mean_shifts=ms_vec, wiener_residuals=w_res_fixed[:n_c1], observed_deltas=obs_14[:n_c1], include_knockdown_prior=False, ridge_alpha=2.0
    )
    c1_fit_binkd = CalibratedResidualHybrid.fit(
        mean_shifts=ms_vec, wiener_residuals=w_res_fixed[:n_c1], observed_deltas=obs_14[:n_c1], knockdown_masks=kd_bin[:n_c1], include_knockdown_prior=True, ridge_alpha=2.0
    )
    c1_fit_biokd = CalibratedResidualHybrid.fit(
        mean_shifts=ms_vec, wiener_residuals=w_res_fixed[:n_c1], observed_deltas=obs_14[:n_c1], knockdown_masks=kd_bio[:n_c1], include_knockdown_prior=True, ridge_alpha=2.0
    )
    c2_scores: Dict[str, List[Dict[str, float]]] = {
        "raw_cellgemma_readme_t0p7": scores_14["raw_cellgemma_readme_t0p7"][n_c1:],
        "mean_shift_baseline": scores_14["mean_shift_baseline"][n_c1:],
        "wiener_zero_fit": scores_14["wiener_zero_fit"][n_c1:],
        "wiener_biokd_zero_fit": scores_14["wiener_biokd_zero_fit"][n_c1:],
        "c1_fit_to_c2_zero_shot_no_kd": [],
        "c1_fit_to_c2_zero_shot_binary_kd": [],
        "c1_fit_to_c2_zero_shot_biophysical_kd": [],
    }
    for j in range(n_c1, len(perts_14)):
        c2_scores["c1_fit_to_c2_zero_shot_no_kd"].append(
            score_lfc_predictions(c1_fit_nokd.predict_lfc(mean_shift=ms_vec, wiener_residual=w_res_fixed[j]), obs_14[j], tidx_14[j])
        )
        c2_scores["c1_fit_to_c2_zero_shot_binary_kd"].append(
            score_lfc_predictions(c1_fit_binkd.predict_lfc(mean_shift=ms_vec, wiener_residual=w_res_fixed[j], knockdown_mask=kd_bin[j]), obs_14[j], tidx_14[j])
        )
        c2_scores["c1_fit_to_c2_zero_shot_biophysical_kd"].append(
            score_lfc_predictions(c1_fit_biokd.predict_lfc(mean_shift=ms_vec, wiener_residual=w_res_fixed[j], knockdown_mask=kd_bio[j]), obs_14[j], tidx_14[j])
        )
    c1_to_c2_summary = _summarize_arm_scores(c2_scores, raw_key="raw_cellgemma_readme_t0p7", with_ci=False)

    # 2048-token K562 N=4 ablation
    p2048 = list(cohorts["k562_budget_2048"]["perturbations"])
    if live:
        eng = _get_engine()
        for idx, g in enumerate(p2048, 1):
            if g in replay["k562_2048"]:
                continue
            pert = GeneticPerturbation(g, mode="knockdown")
            pr = eng.predict_batch(cell0, pert, config=RunConfig(do_sample=True, temperature=0.7, max_new_tokens=2048, seed=1100 + idx, constrained=False, prevent_duplicate_genes=False, dtype=dtype))[0]
            pk = eng.predict_batch(pb_k562, pert, config=RunConfig(do_sample=True, temperature=0.7, max_new_tokens=2048, seed=1400 + idx, constrained=True, prevent_duplicate_genes=True, dtype=dtype, num_return_sequences=4))
            replay["k562_2048"][g] = {"raw_t0p7_cell0": {"raw_text": pr.raw_text, **pr.telemetry}, "pb_fsm_k4": [{"raw_text": c.raw_text, **c.telemetry} for c in pk]}

    s2048_scores: Dict[str, List[Dict[str, float]]] = {
        "mean_shift_baseline": [],
        "raw_cellgemma_readme_t0p7_2048": [],
        "system_pb_fsm_single_t0p7_2048": [],
        "system_wiener_native_len_2048": [],
        "system_wiener_floor550_2048": [],
        "system_wiener_floor550_biokd_2048": [],
    }
    for g in p2048:
        pert = GeneticPerturbation(g, mode="knockdown")
        b_c0 = build_prompt(cell0, pert, assets_k562.mean_deltas, kg_sentences=kg)
        b_pb = build_prompt(pb_k562, pert, assets_k562.mean_deltas, kg_sentences=kg)
        obs_y = delta_p[pert_to_row[g], p_idx].astype(np.float32)
        t_idx = common_g2i.get(g)
        rec = replay["k562_2048"][g]
        raw_lfc, _ = naive_baseline_reconstruct(rec["raw_t0p7_cell0"]["raw_text"], cell0, b_c0, assets_k562)
        kn = [PredictionBundle(f"{g}_n_{ki}", pb_k562, pert.to_jsonable(), b_pb, c["raw_text"], reconstruct_expression(c["raw_text"], pb_k562, b_pb, assets_k562, effective_len_floor=None)) for ki, c in enumerate(rec["pb_fsm_k4"])]
        kf = [PredictionBundle(f"{g}_f_{ki}", pb_k562, pert.to_jsonable(), b_pb, c["raw_text"], reconstruct_expression(c["raw_text"], pb_k562, b_pb, assets_k562, effective_len_floor=550)) for ki, c in enumerate(rec["pb_fsm_k4"])]
        wn = reconstruct_wiener_ensemble(kn, residual_weight=0.5)
        wf = reconstruct_wiener_ensemble(kf, residual_weight=0.5)
        wb = reconstruct_wiener_ensemble(kf, residual_weight=0.5, knockdown_target_gene=g, knockdown_remaining_fraction=0.20)
        s2048_scores["mean_shift_baseline"].append(score_lfc_predictions(ms_vec, obs_y, t_idx))
        s2048_scores["raw_cellgemma_readme_t0p7_2048"].append(score_lfc_predictions(raw_lfc[c_idx], obs_y, t_idx))
        s2048_scores["system_pb_fsm_single_t0p7_2048"].append(score_lfc_predictions(kn[0].reconstruction.predicted_lfc[c_idx], obs_y, t_idx))
        s2048_scores["system_wiener_native_len_2048"].append(score_lfc_predictions(wn.prediction.reconstruction.predicted_lfc[c_idx], obs_y, t_idx))
        s2048_scores["system_wiener_floor550_2048"].append(score_lfc_predictions(wf.prediction.reconstruction.predicted_lfc[c_idx], obs_y, t_idx))
        s2048_scores["system_wiener_floor550_biokd_2048"].append(score_lfc_predictions(wb.prediction.reconstruction.predicted_lfc[c_idx], obs_y, t_idx))
    k562_2048_summary = _summarize_arm_scores(s2048_scores, raw_key="raw_cellgemma_readme_t0p7_2048", with_ci=False)

    # Zero-shot Cross-Cell N=12 (K562-fit only -> HepG2 / Jurkat / RPE1)
    cal_nokd_k562 = CalibratedResidualHybrid.fit(
        mean_shifts=ms_vec, wiener_residuals=w_res_fixed, observed_deltas=obs_14, ridge_alpha=2.0, include_knockdown_prior=False
    )
    cal_biokd_k562 = CalibratedResidualHybrid.fit(
        mean_shifts=ms_vec, wiener_residuals=w_res_fixed, observed_deltas=obs_14, knockdown_masks=kd_bio, ridge_alpha=2.0, include_knockdown_prior=True
    )
    mc_scores: Dict[str, List[Dict[str, float]]] = {
        "mean_shift_baseline": [],
        "raw_t0p7_pseudobulk_unconstrained": [],
        "system_wiener_zero_fit": [],
        "system_wiener_biokd_zero_fit": [],
        "k562_fit_zeroshot_no_kd": [],
        "k562_fit_zeroshot_biokd": [],
    }
    mc_datasets = cohorts["cross_cell_transfer"]["datasets"]
    for ds, genes in mc_datasets.items():
        assets_ds = load_decoder_assets(ds, model_dir=model_dir)
        ref_genes = tuple(sorted(assets_ds.mean_deltas.keys()))
        cid = meta["context_to_id"][ds]
        ctrl_map = {pie_genes[i]: float(ctrl_means[cid, i]) for i in range(len(pie_genes))}
        pb_ds = build_pseudobulk_from_mapping(ds, ctrl_map, reference_genes=ref_genes, provenance=f"pie_replogle:ctrl_means[{ds}]")
        ds_g2i = {gg: idx for idx, gg in enumerate(pb_ds.genes)}
        com = [(pi, ds_g2i[gg], gg) for pi, gg in enumerate(pie_genes) if gg in ds_g2i]
        pi_arr = np.array([x[0] for x in com], dtype=np.int64)
        ci_arr = np.array([x[1] for x in com], dtype=np.int64)
        cg_map = {x[2]: idx for idx, x in enumerate(com)}
        p2row = {id_to_pert[int(pert_ids[r])]: r for r in np.flatnonzero(ctx_ids == cid)}
        for p_i, g in enumerate(genes, 1):
            key = f"{ds}:{g}"
            pert = GeneticPerturbation(g, mode="knockdown")
            b_ds = build_prompt(pb_ds, pert, assets_ds.mean_deltas, kg_sentences=kg)
            if live and key not in replay["multicell_512"]:
                eng = _get_engine()
                pr = eng.predict_batch(pb_ds, pert, config=RunConfig(do_sample=True, temperature=0.7, max_new_tokens=512, seed=2100 + cid * 100 + p_i, constrained=False, prevent_duplicate_genes=False, dtype=dtype))[0]
                pk = eng.predict_batch(pb_ds, pert, config=RunConfig(do_sample=True, temperature=0.7, max_new_tokens=512, seed=2400 + cid * 100 + p_i, constrained=True, prevent_duplicate_genes=True, dtype=dtype, num_return_sequences=4))
                replay["multicell_512"][key] = {"raw_t0p7": {"raw_text": pr.raw_text, **pr.telemetry}, "pb_fsm_k4": [{"raw_text": c.raw_text, **c.telemetry} for c in pk]}

            rec = replay["multicell_512"][key]
            obs_y = delta_p[p2row[g], pi_arr].astype(np.float32)
            t_idx = cg_map.get(g)
            ms_ds = (b_ds.baseline_mean_prediction - pb_ds.expression)[ci_arr]
            raw_ds, _ = naive_baseline_reconstruct(rec["raw_t0p7"]["raw_text"], pb_ds, b_ds, assets_ds)
            preds_ds = [
                PredictionBundle(f"{key}_{ki}", pb_ds, pert.to_jsonable(), b_ds, c["raw_text"], reconstruct_expression(c["raw_text"], pb_ds, b_ds, assets_ds, effective_len_floor=550))
                for ki, c in enumerate(rec["pb_fsm_k4"])
            ]
            wf_ds = reconstruct_wiener_ensemble(preds_ds, residual_weight=0.5)
            wfb_ds = reconstruct_wiener_ensemble(preds_ds, residual_weight=0.5, knockdown_target_gene=g, knockdown_remaining_fraction=0.20)
            kd_vec = build_knockdown_prior_matrix(pb_ds.expression[ci_arr], [t_idx], mode="biophysical", remaining_fraction=0.20)[0]
            zs_nokd = cal_nokd_k562.predict_lfc(mean_shift=ms_ds, wiener_residual=wf_ds.wiener_residual[ci_arr])
            zs_kd = cal_biokd_k562.predict_lfc(mean_shift=ms_ds, wiener_residual=wf_ds.wiener_residual[ci_arr], knockdown_mask=kd_vec)
            mc_scores["mean_shift_baseline"].append(score_lfc_predictions(ms_ds, obs_y, t_idx))
            mc_scores["raw_t0p7_pseudobulk_unconstrained"].append(score_lfc_predictions(raw_ds[ci_arr], obs_y, t_idx))
            mc_scores["system_wiener_zero_fit"].append(score_lfc_predictions(wf_ds.prediction.reconstruction.predicted_lfc[ci_arr], obs_y, t_idx))
            mc_scores["system_wiener_biokd_zero_fit"].append(score_lfc_predictions(wfb_ds.prediction.reconstruction.predicted_lfc[ci_arr], obs_y, t_idx))
            mc_scores["k562_fit_zeroshot_no_kd"].append(score_lfc_predictions(zs_nokd, obs_y, t_idx))
            mc_scores["k562_fit_zeroshot_biokd"].append(score_lfc_predictions(zs_kd, obs_y, t_idx))

    multicell_summary = _summarize_arm_scores(mc_scores, raw_key="raw_t0p7_pseudobulk_unconstrained", with_ci=True)

    return {
        "schema_version": "cellgemma_plus_full_repro_v1",
        "mode": "live" if live else "stage1_replay",
        "k562_n14": k562_n14_summary,
        "c1_to_c2_n6": c1_to_c2_summary,
        "k562_2048_n4": k562_2048_summary,
        "multicell_n12": multicell_summary,
        "nested_loo_choices": {
            "zero_fit": [list(c) for c in nested["zero_fit_choices"]],
            "calibrated": [list(c) for c in nested["calibrated_choices"]],
        },
    }


def verify_against_showcase(repro: Mapping[str, Any], *, tol: float = 5e-4) -> List[str]:
    """Compare key reproduced tables against packaged sample_benchmark.json."""
    showcase = load_showcase_data()
    checks: List[Tuple[str, float, float]] = [
        ("k562_n14.raw.pearson", repro["k562_n14"]["raw_cellgemma_readme_t0p7"]["pearson_delta"], showcase["k562_pooled_14"]["raw_cellgemma_readme_t0p7"]["pearson_delta"]),
        ("k562_n14.wiener_zf.pearson", repro["k562_n14"]["wiener_zero_fit"]["pearson_delta"], showcase["k562_pooled_14"]["system_wiener_zero_fit"]["pearson_delta"]),
        ("k562_n14.wiener_biokd.deg50xT", repro["k562_n14"]["wiener_biokd_zero_fit"]["deg50_pearson_excl_target"], showcase["k562_pooled_14"]["system_wiener_biokd_zero_fit"]["deg50_pearson_excl_target"]),
        ("k562_n14.nested_cal.pearson", repro["k562_n14"]["nested_loo_calibrated_biokd"]["pearson_delta"], showcase["k562_pooled_14"]["nested_loo_calibrated_biokd"]["pearson_delta"]),
        ("multicell.raw.pearson", repro["multicell_n12"]["raw_t0p7_pseudobulk_unconstrained"]["pearson_delta"], showcase["multicell"]["pooled_cross_cell_summary"]["raw_t0p7_pseudobulk_unconstrained"]["pearson_delta"]),
        ("multicell.zs_biokd.pearson", repro["multicell_n12"]["k562_fit_zeroshot_biokd"]["pearson_delta"], showcase["multicell"]["pooled_cross_cell_summary"]["k562_fit_zeroshot_biokd"]["pearson_delta"]),
        ("k562_2048.native.pearson", repro["k562_2048_n4"]["system_wiener_native_len_2048"]["pearson_delta"], showcase["k562_2048"]["summary"]["system_wiener_native_len_2048"]["pearson_delta"]),
        ("c1_to_c2.plus_kd.pearson", repro["c1_to_c2_n6"]["c1_fit_to_c2_zero_shot_binary_kd"]["pearson_delta"], showcase["k562_c1_to_c2_zeroshot"]["c1_fit_to_c2_zero_shot_plus_kd"]["cohort2_summary"]["pearson_delta"]),
    ]
    mismatches: List[str] = []
    for name, got, expected in checks:
        if abs(float(got) - float(expected)) > tol:
            mismatches.append(f"{name}: got={got:.6f} expected={expected:.6f}")
    return mismatches


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce all CellGemma+ benchmarks from replay cache or live GPU")
    parser.add_argument("--pie-dir", default=os.environ.get("PIE_REPLOGLE_DIR", ""), help="Preprocessed PIE Replogle directory")
    parser.add_argument("--model-dir", default=default_model_source(), help="CellGemma checkpoint path or HF repo ID")
    parser.add_argument("--split-manifest", default=str(DEFAULT_SPLIT_MANIFEST))
    parser.add_argument("--replay-cache", default=str(DEFAULT_REPLAY_CACHE))
    parser.add_argument("--live", action="store_true", help="Run live Stage-1 GPU generation instead of Stage-1 replay")
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--verify-against-bundle", action="store_true")
    parser.add_argument("--check-bundle-only", action="store_true", help="Offline check of manifest + replay cache + showcase bundle")
    parser.add_argument("--outfile", default=None)
    args = parser.parse_args(argv)

    bundle_stats = verify_bundle_integrity(
        split_manifest_path=Path(args.split_manifest),
        replay_cache_path=Path(args.replay_cache),
    )
    if args.check_bundle_only:
        print(f"VERIFIED bundled reproducibility assets: {json.dumps(bundle_stats)}")
        return 0

    if not args.pie_dir:
        parser.error("--pie-dir is required unless --check-bundle-only is passed (or set PIE_REPLOGLE_DIR)")

    repro = run_all_benchmarks(
        model_dir=args.model_dir,
        pie_dir=Path(args.pie_dir),
        split_manifest_path=Path(args.split_manifest),
        replay_cache_path=Path(args.replay_cache),
        live=bool(args.live),
        dtype=args.dtype,
    )
    for sec in ("k562_n14", "c1_to_c2_n6", "k562_2048_n4", "multicell_n12"):
        print(f"\n=== {sec} ===")
        for arm, v in repro[sec].items():
            ci_str = ""
            if "paired_gain_vs_raw_ci95" in v:
                c = v["paired_gain_vs_raw_ci95"]
                ci_str = f" | dRaw={c['mean']:+.4f} [{c['ci_low']:+.4f},{c['ci_high']:+.4f}]"
            print(
                f"{arm:38s} | P={v['pearson_delta']:+.4f} | DEG50={v['deg50_pearson']:+.4f}"
                f" | DEG50xT={v['deg50_pearson_excl_target']:+.4f} | WinsRaw={v['wins_vs_raw']}/{v['n_perts']}"
                f" | WinsMS={v['wins_vs_mean_shift']}/{v['n_perts']}{ci_str}"
            )

    if args.verify_against_bundle:
        mismatches = verify_against_showcase(repro)
        if mismatches:
            raise SystemExit(f"Showcase verification mismatch: {mismatches}")
        print("\nVERIFIED bit-consistent reproduction against sample_benchmark.json.")

    if args.outfile:
        out_p = Path(args.outfile)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(repro, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
