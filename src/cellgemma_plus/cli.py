"""Reproducible CLI comparing baseline CellGemma vs. cellgemma-plus on PIE Replogle K562."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any
from collections.abc import Mapping, Sequence

import numpy as np
import torch

from .assets import (
    aggregate_ensemble,
    build_prompt,
    build_pseudobulk_control,
    build_stage1_consensus_prediction,
    default_model_source,
    load_control_sample,
    load_decoder_assets,
    load_kg_sentences,
    reconstruct_expression,
    reconstruct_wiener_ensemble,
)
from .calibrate import evaluate_leave_one_out_hybrid, paired_bootstrap_ci, score_lfc_predictions
from .fsm import CellGemmaPlusEngine
from .types import (
    ControlCellState,
    DecoderAssets,
    GeneticPerturbation,
    PredictionBundle,
    PromptBundle,
    RunConfig,
)


def _load_raw_cache(path: str | Path) -> dict[str, Any]:
    """Load and validate a benchmark raw-run cache file."""
    cache_path = Path(path)
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"raw cache file at {str(cache_path)!r} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"raw cache file must contain a JSON object, got {type(payload).__name__}")
    for gene, entry in payload.items():
        if not isinstance(entry, dict):
            raise ValueError(f"raw cache entry for {gene!r} must be an object, got {type(entry).__name__}")
        for field in ("raw_t0p7_cell0", "raw_greedy_cell0", "pb_vstd_greedy"):
            sub = entry.get(field)
            if not isinstance(sub, dict):
                raise ValueError(f"raw cache entry {gene!r}.{field} must be an object, got {type(sub).__name__}")
            if not isinstance(sub.get("raw_text"), str):
                raise ValueError(f"raw cache entry {gene!r}.{field}.raw_text must be a string, got {type(sub.get('raw_text')).__name__}")
        k4 = entry.get("pb_vstd_k4")
        if not isinstance(k4, list):
            raise ValueError(f"raw cache entry {gene!r}.pb_vstd_k4 must be a list, got {type(k4).__name__}")
        for i, cand in enumerate(k4):
            if not isinstance(cand, dict):
                raise ValueError(f"raw cache entry {gene!r}.pb_vstd_k4[{i}] must be an object, got {type(cand).__name__}")
            if not isinstance(cand.get("raw_text"), str):
                raise ValueError(f"raw cache entry {gene!r}.pb_vstd_k4[{i}].raw_text must be a string, got {type(cand.get('raw_text')).__name__}")
    return payload


def _load_pie_array(path: Path, label: str) -> np.ndarray:
    """Load one PIE ``.npy`` array, failing clearly on malformed files."""
    if path.is_dir():
        raise ValueError(f"PIE {label} at {str(path)!r} must be a file, got directory")
    try:
        return np.load(path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ValueError(f"PIE {label} at {str(path)!r} is not a valid .npy array: {exc}") from exc


def naive_baseline_reconstruct(
    raw_text: str,
    control: ControlCellState,
    prompt_bundle: PromptBundle,
    decoder_assets: DecoderAssets,
) -> tuple[np.ndarray, dict[str, int]]:
    """Reference reproduction of unconstrained parse + overwriting Stage-2 indexing."""
    if not isinstance(raw_text, str):
        raise TypeError(f"raw_text must be a string, got {type(raw_text).__name__}")
    if not isinstance(control, ControlCellState):
        raise TypeError(
            f"control must be a ControlCellState, got {type(control).__name__}"
        )
    if not isinstance(prompt_bundle, PromptBundle):
        raise TypeError(
            f"prompt_bundle must be a PromptBundle, got {type(prompt_bundle).__name__}"
        )
    if not isinstance(decoder_assets, DecoderAssets):
        raise TypeError(
            f"decoder_assets must be a DecoderAssets, got {type(decoder_assets).__name__}"
        )
    g2i = {g: i for i, g in enumerate(control.genes)}
    toks = raw_text.split()
    up = [t[1:].upper() for t in toks if t.startswith("+") and t[1:].upper() in g2i]
    dn = [t[1:].upper() for t in toks if t.startswith("-") and t[1:].upper() in g2i]

    baseline = prompt_bundle.baseline_mean_prediction
    residual_vec = np.zeros_like(baseline, dtype=np.float32)
    if up or dn:
        task_oh = [0.0] * 7 + [1.0]
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, dn)):
            for rank, g in enumerate(g_list):
                idx = g2i[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(dn))] + task_oh)
                ctrl_vals.append(float(baseline[idx]))
                idxs.append(idx)
        with torch.no_grad():
            deltas = decoder_assets.decoder(
                torch.tensor(feats, dtype=torch.float32),
                torch.tensor(ctrl_vals, dtype=torch.float32),
            )
        residual_vec[idxs] = deltas.detach().cpu().numpy().flatten().astype(np.float32)

    pred_expr = baseline + residual_vec
    pred_lfc = (pred_expr - control.expression).astype(np.float32)
    stats = {
        "raw_split_tokens": len(toks),
        "up_kept": len(up),
        "down_kept": len(dn),
        "ood_or_malformed_dropped": max(0, len(toks) - len(up) - len(dn)),
        "overwritten_duplicate_or_contradiction_slots": max(0, (len(up) + len(dn)) - len(set(up) | set(dn))),
    }
    return pred_lfc, stats


def stratified_k562_perturbations(
    n_perts: int,
    *,
    pie_dir: Path,
    split_file: Path,
    cg_genes: Sequence[str],
    kg_sentences: Mapping[str, str],
    cohort_offset: int = 0,
    exclude_perts: Sequence[str] = (),
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Select deterministic held-out K562 perturbations spanning full signal strength."""
    if isinstance(n_perts, bool) or not isinstance(n_perts, (int, np.integer)):
        raise ValueError(f"n_perts must be an integer, got {n_perts!r}")
    if n_perts < 1:
        raise ValueError(f"n_perts must be >= 1, got {n_perts}")
    if isinstance(cohort_offset, bool) or not isinstance(cohort_offset, (int, np.integer)):
        raise ValueError(f"cohort_offset must be an integer, got {cohort_offset!r}")
    if not isinstance(pie_dir, (str, Path)):
        raise TypeError(f"pie_dir must be a str or Path, got {type(pie_dir).__name__}")
    if isinstance(pie_dir, str) and not pie_dir.strip():
        raise ValueError("pie_dir must be a non-empty path")
    pie_dir = Path(pie_dir)
    if pie_dir.exists() and pie_dir.is_file():
        raise ValueError(f"pie_dir must be a directory path, got file {str(pie_dir)!r}")
    if not isinstance(split_file, (str, Path)):
        raise TypeError(f"split_file must be a str or Path, got {type(split_file).__name__}")
    if isinstance(split_file, str) and not split_file.strip():
        raise ValueError("split_file must be a non-empty path")
    split_file = Path(split_file)
    if split_file.exists() and split_file.is_dir():
        raise ValueError(f"split_file must be a file path, got directory {str(split_file)!r}")
    if isinstance(cg_genes, (str, bytes)) or not isinstance(cg_genes, Sequence):
        raise TypeError(f"cg_genes must be a sequence of strings, got {type(cg_genes).__name__}")
    for i, g in enumerate(cg_genes):
        if not isinstance(g, str):
            raise TypeError(f"cg_genes entry {i} must be a string, got {type(g).__name__}")
    if not isinstance(kg_sentences, Mapping):
        raise TypeError(f"kg_sentences must be a mapping, got {type(kg_sentences).__name__}")
    if isinstance(exclude_perts, (str, bytes)) or not isinstance(exclude_perts, Sequence):
        raise TypeError(f"exclude_perts must be a sequence of strings, got {type(exclude_perts).__name__}")
    for i, g in enumerate(exclude_perts):
        if not isinstance(g, str):
            raise TypeError(f"exclude_perts entry {i} must be a string, got {type(g).__name__}")
    meta_path = pie_dir / "meta.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"PIE meta.json at {str(meta_path)!r} is not valid JSON: {exc}") from exc
    if not isinstance(meta, dict):
        raise ValueError(f"PIE meta.json must contain a JSON object, got {type(meta).__name__}")
    for _key in ("genes", "pert_to_id", "context_to_id"):
        if _key not in meta:
            raise ValueError(f"PIE meta.json is missing required key {_key!r}")
    if not isinstance(meta["genes"], list) or not all(isinstance(g, str) for g in meta["genes"]):
        raise ValueError("PIE meta.json 'genes' must be a list of strings")
    if not isinstance(meta["pert_to_id"], dict) or not all(
        isinstance(v, int) and not isinstance(v, bool) for v in meta["pert_to_id"].values()
    ):
        raise ValueError("PIE meta.json 'pert_to_id' must map perturbation names to integer IDs")
    if not isinstance(meta["context_to_id"], dict) or "k562" not in meta["context_to_id"]:
        raise ValueError("PIE meta.json 'context_to_id' must be an object containing 'k562'")
    _k562 = meta["context_to_id"]["k562"]
    if isinstance(_k562, bool) or not isinstance(_k562, int):
        raise ValueError("PIE meta.json 'context_to_id'['k562'] must be an integer ID")
    pie_genes = [g.upper() for g in meta["genes"]]
    ctx_ids = _load_pie_array(pie_dir / "ctx_ids.npy", "ctx_ids.npy")
    pert_ids = _load_pie_array(pie_dir / "pert_ids.npy", "pert_ids.npy")
    delta_p = _load_pie_array(pie_dir / "delta_p.npy", "delta_p.npy")
    if ctx_ids.ndim != 1:
        raise ValueError(f"PIE ctx_ids.npy must be 1-D, got shape {ctx_ids.shape}")
    if pert_ids.ndim != 1:
        raise ValueError(f"PIE pert_ids.npy must be 1-D, got shape {pert_ids.shape}")
    if pert_ids.shape != ctx_ids.shape:
        raise ValueError(
            f"PIE pert_ids.npy shape {pert_ids.shape} must match ctx_ids.npy shape {ctx_ids.shape}"
        )
    if delta_p.ndim != 2:
        raise ValueError(f"PIE delta_p.npy must be 2-D, got shape {delta_p.shape}")
    if delta_p.shape != (ctx_ids.shape[0], len(pie_genes)):
        raise ValueError(
            f"PIE delta_p.npy shape {delta_p.shape} must be ({ctx_ids.shape[0]}, {len(pie_genes)}) "
            "to match ctx_ids.npy rows and meta.json genes"
        )
    for _label, _arr in (("ctx_ids.npy", ctx_ids), ("pert_ids.npy", pert_ids), ("delta_p.npy", delta_p)):
        if _arr.dtype.kind not in "fiu":
            raise ValueError(f"PIE {_label} must contain numeric values, got dtype {_arr.dtype}")
        if _arr.dtype.kind == "f" and not np.all(np.isfinite(_arr)):
            raise ValueError(f"PIE {_label} must contain only finite values")
    id_to_pert = {v: k.upper() for k, v in meta["pert_to_id"].items()}
    k562_cid = meta["context_to_id"]["k562"]
    pert_to_row = {id_to_pert[int(pert_ids[r])]: r for r in np.flatnonzero(ctx_ids == k562_cid)}

    cg_g2i = {g: i for i, g in enumerate(cg_genes)}
    common = [(pi, cg_g2i[g], g) for pi, g in enumerate(pie_genes) if g in cg_g2i]
    p_idx = np.array([x[0] for x in common], dtype=np.int64)
    c_idx = np.array([x[1] for x in common], dtype=np.int64)
    common_genes = [x[2] for x in common]
    common_g2i = {g: idx for idx, g in enumerate(common_genes)}

    excl = {g.upper() for g in exclude_perts}
    try:
        sp = json.loads(split_file.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"PIE split file at {str(split_file)!r} is not valid JSON: {exc}") from exc
    if not isinstance(sp, dict):
        raise ValueError(f"PIE split file must contain a JSON object, got {type(sp).__name__}")
    if "replogle.k562" not in sp:
        raise ValueError("PIE split file is missing required key 'replogle.k562'")
    _split_perts = sp["replogle.k562"]
    if not isinstance(_split_perts, list) or not all(isinstance(g, str) for g in _split_perts):
        raise ValueError("PIE split file 'replogle.k562' must be a list of strings")
    valid = [
        g.upper()
        for g in sp["replogle.k562"]
        if g.upper() in pert_to_row and g.upper() in kg_sentences and g.upper() not in excl
    ]
    scored = sorted(valid, key=lambda g: -float(np.linalg.norm(delta_p[pert_to_row[g], p_idx])))
    if n_perts >= len(scored):
        chosen = scored
    else:
        lo = min(max(0, int(cohort_offset)), max(0, len(scored) - n_perts))
        hi = max(lo + n_perts - 1, len(scored) - 1 - lo)
        idxs = np.linspace(lo, hi, n_perts, dtype=int)
        chosen = [scored[int(i)] for i in idxs]

    if not chosen:
        raise ValueError(
            "PIE split 'replogle.k562' has no eligible perturbations: every entry is missing "
            "from the PIE arrays/meta, absent from kg_sentences, or excluded"
        )
    obs_matrix = np.stack([delta_p[pert_to_row[g], p_idx] for g in chosen], axis=0).astype(np.float32)
    return chosen, obs_matrix, p_idx, c_idx, common_g2i


def run_benchmark(
    *,
    model_dir: str | Path,
    pie_dir: str | Path,
    split_file: str | Path,
    n_perts: int = 8,
    cohort_offset: int = 0,
    exclude_perts: Sequence[str] = (),
    max_new_tokens: int = 512,
    k_ensemble: int = 4,
    dtype: str = "bfloat16",
    outfile: str | Path | None = None,
    raw_cache_file: str | Path | None = None,
) -> dict[str, Any]:
    """Run controlled comparison across Raw CellGemma, Mean-Shift, and CellGemma+."""
    for _name, _val in (("n_perts", n_perts), ("max_new_tokens", max_new_tokens), ("k_ensemble", k_ensemble)):
        if isinstance(_val, bool) or not isinstance(_val, (int, np.integer)):
            raise TypeError(f"{_name} must be an integer, got {type(_val).__name__}")
        if _val < 1:
            raise ValueError(f"{_name} must be >= 1, got {_val}")
    if not isinstance(dtype, str):
        raise TypeError(f"dtype must be a string, got {type(dtype).__name__}")
    if dtype not in ("bfloat16", "float16", "float32"):
        raise ValueError(f"dtype must be one of 'bfloat16', 'float16', 'float32', got {dtype!r}")
    for _name, _val in (("model_dir", model_dir), ("pie_dir", pie_dir), ("split_file", split_file)):
        if not isinstance(_val, (str, Path)):
            raise TypeError(f"{_name} must be a str or Path, got {type(_val).__name__}")
        if not str(_val).strip():
            raise ValueError(f"{_name} must be non-empty")
    for _name, _val in (("outfile", outfile), ("raw_cache_file", raw_cache_file)):
        if _val is not None and not isinstance(_val, (str, Path)):
            raise TypeError(f"{_name} must be a str or Path, got {type(_val).__name__}")
        if _val is not None and not str(_val).strip():
            raise ValueError(f"{_name} must be non-empty")
        if _val is not None and Path(_val).is_dir():
            raise ValueError(f"{_name} must be a file path, got directory {str(_val)!r}")
        if _val is not None and Path(_val).suffix.lower() != ".json":
            raise ValueError(f"{_name} must have a '.json' suffix, got {Path(_val).suffix!r}")
    cell0 = load_control_sample("k562", 0, model_dir=model_dir)
    pb_ctrl = build_pseudobulk_control("k562", model_dir=model_dir)
    assets = load_decoder_assets("k562", model_dir=model_dir)
    kg = load_kg_sentences(model_dir=model_dir)

    perts, obs_matrix, _p_idx, c_idx, common_g2i = stratified_k562_perturbations(
        n_perts,
        pie_dir=Path(pie_dir),
        split_file=Path(split_file),
        cg_genes=cell0.genes,
        kg_sentences=kg,
        cohort_offset=cohort_offset,
        exclude_perts=exclude_perts,
    )

    cached_runs: dict[str, Any] = {}
    raw_cache_path = Path(raw_cache_file) if raw_cache_file is not None else None
    if raw_cache_path is not None and raw_cache_path.exists():
        cached_runs = _load_raw_cache(raw_cache_path)

    missing_gpu = [g for g in perts if g not in cached_runs]
    if missing_gpu:
        engine = CellGemmaPlusEngine(model_dir=model_dir, dtype=dtype)
        for idx, g in enumerate(perts, 1):
            if g in cached_runs:
                continue
            t0 = time.perf_counter()
            pert = GeneticPerturbation(gene_symbol=g, mode="knockdown")
            p_raw_t0p7 = engine.predict_batch(
                cell0,
                pert,
                config=RunConfig(
                    do_sample=True,
                    temperature=0.7,
                    max_new_tokens=max_new_tokens,
                    seed=100 + idx,
                    constrained=False,
                    prevent_duplicate_genes=False,
                    dtype=dtype,
                ),
            )[0]
            p_raw_greedy = engine.predict_batch(
                cell0,
                pert,
                config=RunConfig(
                    do_sample=False,
                    temperature=0.0,
                    max_new_tokens=max_new_tokens,
                    seed=200 + idx,
                    constrained=False,
                    prevent_duplicate_genes=False,
                    dtype=dtype,
                ),
            )[0]
            p_pb_greedy = engine.predict_batch(
                pb_ctrl,
                pert,
                config=RunConfig(
                    do_sample=False,
                    temperature=0.0,
                    max_new_tokens=max_new_tokens,
                    seed=300 + idx,
                    constrained=True,
                    prevent_duplicate_genes=True,
                    dtype=dtype,
                ),
            )[0]
            p_pb_k = engine.predict_batch(
                pb_ctrl,
                pert,
                config=RunConfig(
                    do_sample=True,
                    temperature=0.7,
                    max_new_tokens=max_new_tokens,
                    seed=400 + idx,
                    constrained=True,
                    prevent_duplicate_genes=True,
                    dtype=dtype,
                    num_return_sequences=k_ensemble,
                ),
            )
            cached_runs[g] = {
                "raw_t0p7_cell0": {"raw_text": p_raw_t0p7.raw_text, **p_raw_t0p7.telemetry},
                "raw_greedy_cell0": {"raw_text": p_raw_greedy.raw_text, **p_raw_greedy.telemetry},
                "pb_vstd_greedy": {"raw_text": p_pb_greedy.raw_text, **p_pb_greedy.telemetry},
                "pb_vstd_k4": [{"raw_text": c.raw_text, **c.telemetry} for c in p_pb_k],
                "wall_s": round(time.perf_counter() - t0, 2),
            }
            if raw_cache_path is not None:
                raw_cache_path.parent.mkdir(parents=True, exist_ok=True)
                raw_cache_path.write_text(json.dumps(cached_runs, indent=2), encoding="utf-8")

    arm_names = (
        "mean_shift_baseline",
        "raw_cellgemma_readme_t0p7",
        "raw_cellgemma_greedy_t0",
        "system_pb_vstd_greedy",
        "system_pb_vstd_single_t0p7",
        "system_pb_vstd_k4_mean_lfc",
        "system_pb_vstd_k4_floor550_mean_lfc",
        "system_pb_vstd_k4_stage1_consensus_floor550",
        "system_wiener_zero_fit",
    )
    per_arm_scores: dict[str, list[dict[str, float]]] = {name: [] for name in arm_names}
    wiener_res_sub_mat = np.zeros_like(obs_matrix, dtype=np.float32)
    kd_mask_mat = np.zeros_like(obs_matrix, dtype=np.float32)
    target_indices: list[int | None] = []
    mean_shift_sub: np.ndarray | None = None

    for row_i, g in enumerate(perts):
        pert = GeneticPerturbation(gene_symbol=g, mode="knockdown")
        bundle_c0 = build_prompt(cell0, pert, assets.mean_deltas, kg_sentences=kg)
        bundle_pb = build_prompt(pb_ctrl, pert, assets.mean_deltas, kg_sentences=kg)
        if mean_shift_sub is None:
            mean_shift_sub = (bundle_pb.baseline_mean_prediction - pb_ctrl.expression)[c_idx]

        t_common_idx = common_g2i.get(g)
        target_indices.append(t_common_idx)
        if t_common_idx is not None:
            kd_mask_mat[row_i, t_common_idx] = 1.0
        obs_y = obs_matrix[row_i]
        rec = cached_runs[g]

        per_arm_scores["mean_shift_baseline"].append(
            score_lfc_predictions((bundle_pb.baseline_mean_prediction - pb_ctrl.expression)[c_idx], obs_y, t_common_idx)
        )
        raw_t0p7_lfc, _ = naive_baseline_reconstruct(rec["raw_t0p7_cell0"]["raw_text"], cell0, bundle_c0, assets)
        per_arm_scores["raw_cellgemma_readme_t0p7"].append(score_lfc_predictions(raw_t0p7_lfc[c_idx], obs_y, t_common_idx))
        raw_greedy_lfc, _ = naive_baseline_reconstruct(rec["raw_greedy_cell0"]["raw_text"], cell0, bundle_c0, assets)
        per_arm_scores["raw_cellgemma_greedy_t0"].append(score_lfc_predictions(raw_greedy_lfc[c_idx], obs_y, t_common_idx))

        pb_greedy_recon = reconstruct_expression(rec["pb_vstd_greedy"]["raw_text"], pb_ctrl, bundle_pb, assets)
        per_arm_scores["system_pb_vstd_greedy"].append(
            score_lfc_predictions(pb_greedy_recon.predicted_lfc[c_idx], obs_y, t_common_idx)
        )

        k4_native: list[PredictionBundle] = []
        k4_floor550: list[PredictionBundle] = []
        for k_i, cand in enumerate(rec["pb_vstd_k4"]):
            recon_n = reconstruct_expression(cand["raw_text"], pb_ctrl, bundle_pb, assets)
            recon_f = reconstruct_expression(cand["raw_text"], pb_ctrl, bundle_pb, assets, effective_len_floor=550)
            tel_k = {"gene_token_logprobs": cand.get("gene_token_logprobs", {})}
            k4_native.append(PredictionBundle(f"{g}_n_{k_i}", pb_ctrl, pert.to_jsonable(), bundle_pb, cand["raw_text"], recon_n, tel_k))
            k4_floor550.append(PredictionBundle(f"{g}_f_{k_i}", pb_ctrl, pert.to_jsonable(), bundle_pb, cand["raw_text"], recon_f, tel_k))

        per_arm_scores["system_pb_vstd_single_t0p7"].append(
            score_lfc_predictions(k4_native[0].reconstruction.predicted_lfc[c_idx], obs_y, t_common_idx)
        )
        per_arm_scores["system_pb_vstd_k4_mean_lfc"].append(
            score_lfc_predictions(aggregate_ensemble(k4_native).lfc_mean[c_idx], obs_y, t_common_idx)
        )
        per_arm_scores["system_pb_vstd_k4_floor550_mean_lfc"].append(
            score_lfc_predictions(aggregate_ensemble(k4_floor550).lfc_mean[c_idx], obs_y, t_common_idx)
        )
        cons_pred, _ = build_stage1_consensus_prediction(k4_native, assets, effective_len_floor=550)
        per_arm_scores["system_pb_vstd_k4_stage1_consensus_floor550"].append(
            score_lfc_predictions(cons_pred.reconstruction.predicted_lfc[c_idx], obs_y, t_common_idx)
        )
        wiener_out = reconstruct_wiener_ensemble(k4_floor550, residual_weight=0.5, mean_shift_weight=1.0, wiener_tau=1.0)
        per_arm_scores["system_wiener_zero_fit"].append(
            score_lfc_predictions(wiener_out.prediction.reconstruction.predicted_lfc[c_idx], obs_y, t_common_idx)
        )
        wiener_res_sub_mat[row_i] = wiener_out.wiener_residual[c_idx]

    assert mean_shift_sub is not None
    oof_nokd, _ = evaluate_leave_one_out_hybrid(
        mean_shifts=mean_shift_sub,
        wiener_residuals=wiener_res_sub_mat,
        observed_deltas=obs_matrix,
        knockdown_masks=kd_mask_mat,
        ridge_alpha=2.0,
        include_knockdown_prior=False,
    )
    oof_kd, _ = evaluate_leave_one_out_hybrid(
        mean_shifts=mean_shift_sub,
        wiener_residuals=wiener_res_sub_mat,
        observed_deltas=obs_matrix,
        knockdown_masks=kd_mask_mat,
        ridge_alpha=2.0,
        include_knockdown_prior=True,
    )
    per_arm_scores["system_oof_wiener_no_kd"] = [
        score_lfc_predictions(oof_nokd[i], obs_matrix[i], target_indices[i]) for i in range(len(perts))
    ]
    per_arm_scores["system_oof_wiener_plus_kd"] = [
        score_lfc_predictions(oof_kd[i], obs_matrix[i], target_indices[i]) for i in range(len(perts))
    ]

    summary: dict[str, dict[str, Any]] = {}
    for arm, rows in per_arm_scores.items():
        summary[arm] = {
            m: round(float(np.nanmean([r[m] for r in rows])), 6) for m in rows[0]
        }
    raw_p = summary["raw_cellgemma_readme_t0p7"]["pearson_delta"]
    raw_p_arr = [r["pearson_delta"] for r in per_arm_scores["raw_cellgemma_readme_t0p7"]]
    for arm, rows in per_arm_scores.items():
        summary[arm]["mean_pearson_gain_vs_raw_t0p7"] = round(summary[arm]["pearson_delta"] - raw_p, 6)
        summary[arm]["paired_gain_vs_raw_ci95"] = paired_bootstrap_ci(
            [r["pearson_delta"] for r in rows], raw_p_arr
        )
        summary[arm]["wins_vs_raw_t0p7"] = sum(
            1 for r_a, r_r in zip(rows, per_arm_scores["raw_cellgemma_readme_t0p7"], strict=True) if r_a["pearson_delta"] > r_r["pearson_delta"]
        )
        summary[arm]["n_perts"] = len(rows)

    report = {
        "schema_version": "cellgemma_plus_benchmark_v1",
        "perturbations": perts,
        "common_gene_count": len(c_idx),
        "summary": summary,
        "per_perturbation_scores": {g: {arm: per_arm_scores[arm][i] for arm in per_arm_scores} for i, g in enumerate(perts)},
    }
    if outfile is not None:
        out_p = Path(outfile)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark raw CellGemma vs. cellgemma-plus on PIE Replogle K562")
    parser.add_argument("--model-dir", default=default_model_source(), help="Local checkpoint path or HF repo ID")
    parser.add_argument("--pie-dir", default=os.environ.get("PIE_REPLOGLE_DIR", ""), help="Path to preprocessed PIE Replogle directory")
    parser.add_argument("--split-file", default=os.environ.get("PIE_K562_SPLIT_FILE", ""), help="Path to PIE K562 unseen_ctx_pert test.json")
    parser.add_argument("--n-perts", type=int, default=8)
    parser.add_argument("--cohort-offset", type=int, default=0)
    parser.add_argument("--exclude-from-report", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--k-ensemble", type=int, default=4)
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--outfile", default=None)
    parser.add_argument("--raw-cache-file", default=None)
    args = parser.parse_args(argv)

    if not args.pie_dir or not args.split_file:
        parser.error("--pie-dir and --split-file are required (or set PIE_REPLOGLE_DIR / PIE_K562_SPLIT_FILE)")
    if not str(args.model_dir).strip():
        parser.error("--model-dir must be non-empty")

    for _flag, _val in (("--n-perts", args.n_perts), ("--max-new-tokens", args.max_new_tokens), ("--k-ensemble", args.k_ensemble)):
        if isinstance(_val, bool) or not isinstance(_val, int) or _val < 1:
            parser.error(f"{_flag} must be an integer >= 1")

    for _flag, _val in (("--outfile", args.outfile), ("--raw-cache-file", args.raw_cache_file)):
        if _val is not None and not str(_val).strip():
            parser.error(f"{_flag} must be non-empty")
        if _val is not None and Path(_val).is_dir():
            parser.error(f"{_flag} must be a file path, got directory {str(_val)!r}")
        if _val is not None and Path(_val).suffix.lower() != ".json":
            parser.error(f"{_flag} must have a '.json' suffix, got {Path(_val).suffix!r}")

    excl: list[str] = []
    if args.exclude_from_report:
        excl_path = Path(args.exclude_from_report)
        if not excl_path.exists() or excl_path.is_dir():
            parser.error(f"--exclude-from-report must be an existing file, got {str(excl_path)!r}")
        try:
            excl_payload = json.loads(excl_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            parser.error(f"--exclude-from-report is not valid JSON: {exc}")
        if not isinstance(excl_payload, dict):
            parser.error("--exclude-from-report must contain a JSON object with a 'perturbations' list")
        excl = excl_payload.get("perturbations", [])
        if not isinstance(excl, list) or not all(isinstance(g, str) for g in excl):
            parser.error("--exclude-from-report 'perturbations' must be a list of strings")

    report = run_benchmark(
        model_dir=args.model_dir,
        pie_dir=args.pie_dir,
        split_file=args.split_file,
        n_perts=args.n_perts,
        cohort_offset=args.cohort_offset,
        exclude_perts=excl,
        max_new_tokens=args.max_new_tokens,
        k_ensemble=args.k_ensemble,
        dtype=args.dtype,
        outfile=args.outfile,
        raw_cache_file=args.raw_cache_file,
    )
    print(f"Benchmarking {len(report['perturbations'])} perturbations: {report['perturbations']}")
    for arm, stats in report["summary"].items():
        print(
            f"{arm:42s} | Pearson={stats['pearson_delta']:+.4f} "
            f"| DEG50={stats['deg50_pearson']:+.4f} "
            f"| DEG50xT={stats['deg50_pearson_excl_target']:+.4f} "
            f"| Prec@50={stats['precision_at_50']:.3f} "
            f"| RMSE={stats['rmse']:.4f} "
            f"| GainVsRaw={stats['mean_pearson_gain_vs_raw_t0p7']:+.4f} "
            f"| Wins={stats['wins_vs_raw_t0p7']}/{stats['n_perts']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
