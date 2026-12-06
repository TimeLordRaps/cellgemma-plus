"""Extended validation: 2048-token budget ablation and cross-cell transfer (HepG2, Jurkat, RPE1)."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from cellgemma_plus import (
    CalibratedResidualHybrid,
    CellGemmaPlusEngine,
    ControlCellState,
    GeneticPerturbation,
    PredictionBundle,
    RunConfig,
    build_knockdown_prior_matrix,
    build_prompt,
    build_pseudobulk_control,
    build_pseudobulk_from_mapping,
    default_model_source,
    load_control_sample,
    load_decoder_assets,
    load_kg_sentences,
    reconstruct_expression,
    reconstruct_wiener_ensemble,
    score_lfc_predictions,
)
from cellgemma_plus.cli import naive_baseline_reconstruct


def _load_pie_tensors(pie_dir: Path) -> Tuple[Dict[str, Any], List[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    meta = json.loads((pie_dir / "meta.json").read_text(encoding="utf-8"))
    pie_genes = [g.upper() for g in meta["genes"]]
    ctrl_means = np.load(pie_dir / "ctrl_means.npy")
    ctx_ids = np.load(pie_dir / "ctx_ids.npy")
    pert_ids = np.load(pie_dir / "pert_ids.npy")
    delta_p = np.load(pie_dir / "delta_p.npy")
    return meta, pie_genes, ctrl_means, ctx_ids, pert_ids, delta_p


def run_length_2048_ablation(
    engine: CellGemmaPlusEngine,
    *,
    pie_dir: Path,
    perts: Sequence[str] = ("AQR", "SMC3", "BUB1", "USP37"),
    max_new_tokens: int = 2048,
    k_ensemble: int = 4,
    dtype: str = "bfloat16",
    outfile: Path,
    cache_file: Path,
) -> Dict[str, Any]:
    """Compare Raw CellGemma (T=0.7) vs CellGemma+ on K562 at max_new_tokens=2048."""
    meta, pie_genes, _ctrl_means, ctx_ids, pert_ids, delta_p = _load_pie_tensors(pie_dir)
    cell0 = load_control_sample("k562", 0, model_dir=engine.model_dir)
    pb_ctrl = build_pseudobulk_control("k562", model_dir=engine.model_dir)
    assets = engine.get_decoder_assets("k562")
    kg = engine.get_kg_sentences()

    id_to_pert = {v: k.upper() for k, v in meta["pert_to_id"].items()}
    k562_cid = meta["context_to_id"]["k562"]
    pert_to_row = {id_to_pert[int(pert_ids[r])]: r for r in np.flatnonzero(ctx_ids == k562_cid)}

    cg_g2i = {g: i for i, g in enumerate(cell0.genes)}
    common = [(pi, cg_g2i[g], g) for pi, g in enumerate(pie_genes) if g in cg_g2i]
    p_idx = np.array([x[0] for x in common], dtype=np.int64)
    c_idx = np.array([x[1] for x in common], dtype=np.int64)
    common_g2i = {x[2]: i for i, x in enumerate(common)}

    cache: Dict[str, Any] = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    for idx, g in enumerate(perts, 1):
        if g in cache:
            print(f"[2048 {idx}/{len(perts)}] {g}: loaded from cache", flush=True)
            continue
        t0 = time.perf_counter()
        pert = GeneticPerturbation(g, mode="knockdown")
        p_raw = engine.predict_batch(
            cell0,
            pert,
            config=RunConfig(
                do_sample=True,
                temperature=0.7,
                max_new_tokens=max_new_tokens,
                seed=1100 + idx,
                constrained=False,
                prevent_duplicate_genes=False,
                dtype=dtype,
            ),
        )[0]
        p_k = engine.predict_batch(
            pb_ctrl,
            pert,
            config=RunConfig(
                do_sample=True,
                temperature=0.7,
                max_new_tokens=max_new_tokens,
                seed=1400 + idx,
                constrained=True,
                prevent_duplicate_genes=True,
                dtype=dtype,
                num_return_sequences=k_ensemble,
            ),
        )
        cache[g] = {
            "raw_t0p7_cell0": {"raw_text": p_raw.raw_text, **p_raw.telemetry},
            "pb_fsm_k4": [{"raw_text": c.raw_text, **c.telemetry} for c in p_k],
            "wall_s": round(time.perf_counter() - t0, 2),
        }
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(cache, indent=2), encoding="utf-8")
        print(
            f"[2048 {idx}/{len(perts)}] {g}: {cache[g]['wall_s']:.1f}s "
            f"(raw_tok={p_raw.telemetry['generated_tokens']}, raw_eos={p_raw.telemetry['stopped_by_eos']}, "
            f"fsm_k0_veto={p_k[0].telemetry['vetoed_top1_steps']})",
            flush=True,
        )

    arms = (
        "mean_shift_baseline",
        "raw_cellgemma_readme_t0p7_2048",
        "system_pb_fsm_single_t0p7_2048",
        "system_wiener_native_len_2048",
        "system_wiener_floor550_2048",
        "system_wiener_floor550_biokd_2048",
    )
    scores: Dict[str, List[Dict[str, float]]] = {a: [] for a in arms}
    defects: List[Dict[str, Any]] = []

    for g in perts:
        pert = GeneticPerturbation(g, mode="knockdown")
        b_c0 = build_prompt(cell0, pert, assets.mean_deltas, kg_sentences=kg)
        b_pb = build_prompt(pb_ctrl, pert, assets.mean_deltas, kg_sentences=kg)
        obs_y = delta_p[pert_to_row[g], p_idx].astype(np.float32)
        t_idx = common_g2i.get(g)
        rec = cache[g]

        scores["mean_shift_baseline"].append(
            score_lfc_predictions((b_pb.baseline_mean_prediction - pb_ctrl.expression)[c_idx], obs_y, t_idx)
        )
        raw_lfc, raw_stats = naive_baseline_reconstruct(rec["raw_t0p7_cell0"]["raw_text"], cell0, b_c0, assets)
        scores["raw_cellgemma_readme_t0p7_2048"].append(score_lfc_predictions(raw_lfc[c_idx], obs_y, t_idx))

        defects.append({
            "gene": g,
            "raw_tokens": rec["raw_t0p7_cell0"].get("generated_tokens"),
            "raw_stopped_by_eos": rec["raw_t0p7_cell0"].get("stopped_by_eos"),
            **raw_stats,
            "fsm_tokens": [c.get("generated_tokens") for c in rec["pb_fsm_k4"]],
            "fsm_vetoes": [c.get("vetoed_top1_steps", 0) for c in rec["pb_fsm_k4"]],
        })

        k_native = [
            PredictionBundle(
                f"{g}_n_{i}", pb_ctrl, pert.to_jsonable(), b_pb, c["raw_text"],
                reconstruct_expression(c["raw_text"], pb_ctrl, b_pb, assets), c
            )
            for i, c in enumerate(rec["pb_fsm_k4"])
        ]
        k_floor = [
            PredictionBundle(
                f"{g}_f_{i}", pb_ctrl, pert.to_jsonable(), b_pb, c["raw_text"],
                reconstruct_expression(c["raw_text"], pb_ctrl, b_pb, assets, effective_len_floor=550), c
            )
            for i, c in enumerate(rec["pb_fsm_k4"])
        ]
        scores["system_pb_fsm_single_t0p7_2048"].append(
            score_lfc_predictions(k_native[0].reconstruction.predicted_lfc[c_idx], obs_y, t_idx)
        )
        w_nat = reconstruct_wiener_ensemble(k_native, residual_weight=0.5)
        w_flr = reconstruct_wiener_ensemble(k_floor, residual_weight=0.5)
        w_bio = reconstruct_wiener_ensemble(
            k_floor, residual_weight=0.5, knockdown_target_gene=g, knockdown_remaining_fraction=0.20
        )
        scores["system_wiener_native_len_2048"].append(
            score_lfc_predictions(w_nat.prediction.reconstruction.predicted_lfc[c_idx], obs_y, t_idx)
        )
        scores["system_wiener_floor550_2048"].append(
            score_lfc_predictions(w_flr.prediction.reconstruction.predicted_lfc[c_idx], obs_y, t_idx)
        )
        scores["system_wiener_floor550_biokd_2048"].append(
            score_lfc_predictions(w_bio.prediction.reconstruction.predicted_lfc[c_idx], obs_y, t_idx)
        )

    summary = {
        arm: {
            m: round(float(np.nanmean([r[m] for r in rows])), 6)
            for m in rows[0].keys()
        }
        for arm, rows in scores.items()
    }
    raw_p = summary["raw_cellgemma_readme_t0p7_2048"]["pearson_delta"]
    for arm, rows in scores.items():
        summary[arm]["gain_vs_raw_t0p7_2048"] = round(summary[arm]["pearson_delta"] - raw_p, 6)
        summary[arm]["wins_vs_raw_t0p7_2048"] = sum(
            1 for a, r in zip(rows, scores["raw_cellgemma_readme_t0p7_2048"]) if a["pearson_delta"] > r["pearson_delta"]
        )
        summary[arm]["n_perts"] = len(rows)

    out = {"max_new_tokens": max_new_tokens, "perturbations": list(perts), "summary": summary, "defects": defects, "per_perturbation": {g: {a: scores[a][i] for a in arms} for i, g in enumerate(perts)}}
    outfile.parent.mkdir(parents=True, exist_ok=True)
    outfile.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _fit_k562_cross_cell_calibrators(
    engine: CellGemmaPlusEngine,
    *,
    pie_dir: Path,
    k562_reports: Sequence[Tuple[Path, Path]],
) -> Tuple[CalibratedResidualHybrid, CalibratedResidualHybrid]:
    """Fit zero-shot cross-cell ridge calibrators strictly on K562 cohorts."""
    meta, pie_genes, _cm, ctx_ids, pert_ids, delta_p = _load_pie_tensors(pie_dir)
    pb_k562 = build_pseudobulk_control("k562", model_dir=engine.model_dir)
    assets_k562 = engine.get_decoder_assets("k562")
    kg = engine.get_kg_sentences()
    id_to_pert = {v: k.upper() for k, v in meta["pert_to_id"].items()}
    cid = meta["context_to_id"]["k562"]
    pert_to_row = {id_to_pert[int(pert_ids[r])]: r for r in np.flatnonzero(ctx_ids == cid)}

    cg_g2i = {g: i for i, g in enumerate(pb_k562.genes)}
    common = [(pi, cg_g2i[g], g) for pi, g in enumerate(pie_genes) if g in cg_g2i]
    p_idx = np.array([x[0] for x in common], dtype=np.int64)
    c_idx = np.array([x[1] for x in common], dtype=np.int64)
    common_g2i = {x[2]: i for i, x in enumerate(common)}

    all_obs, all_w, all_tidx = [], [], []
    ms_vec: Optional[np.ndarray] = None
    for rep_path, cache_path in k562_reports:
        perts = json.loads(rep_path.read_text(encoding="utf-8"))["perturbations"]
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        for g in perts:
            pert = GeneticPerturbation(g, mode="knockdown")
            b = build_prompt(pb_k562, pert, assets_k562.mean_deltas, kg_sentences=kg)
            if ms_vec is None:
                ms_vec = (b.baseline_mean_prediction - pb_k562.expression)[c_idx]
            preds = [
                PredictionBundle(f"{g}_{i}", pb_k562, pert.to_jsonable(), b, c["raw_text"], reconstruct_expression(c["raw_text"], pb_k562, b, assets_k562, effective_len_floor=550), c)
                for i, c in enumerate(cache[g]["pb_vstd_k4"])
            ]
            w_out = reconstruct_wiener_ensemble(preds, residual_weight=0.5)
            all_w.append(w_out.wiener_residual[c_idx])
            all_obs.append(delta_p[pert_to_row[g], p_idx].astype(np.float32))
            all_tidx.append(common_g2i.get(g))

    assert ms_vec is not None
    obs_mat = np.stack(all_obs, axis=0)
    w_mat = np.stack(all_w, axis=0)
    kd_bio = build_knockdown_prior_matrix(pb_k562.expression[c_idx], all_tidx, mode="biophysical", remaining_fraction=0.20)
    cal_nokd = CalibratedResidualHybrid.fit(mean_shifts=ms_vec, wiener_residuals=w_mat, observed_deltas=obs_mat, ridge_alpha=2.0, include_knockdown_prior=False)
    cal_biokd = CalibratedResidualHybrid.fit(mean_shifts=ms_vec, wiener_residuals=w_mat, observed_deltas=obs_mat, knockdown_masks=kd_bio, ridge_alpha=2.0, include_knockdown_prior=True)
    return cal_nokd, cal_biokd


def run_multicell_validation(
    engine: CellGemmaPlusEngine,
    *,
    pie_dir: Path,
    xdataset_split_file: Path,
    k562_cal_nokd: CalibratedResidualHybrid,
    k562_cal_biokd: CalibratedResidualHybrid,
    datasets: Sequence[str] = ("hepg2", "jurkat", "rpe1"),
    n_perts_per_cell: int = 4,
    max_new_tokens: int = 512,
    k_ensemble: int = 4,
    dtype: str = "bfloat16",
    outfile: Path,
    cache_file: Path,
) -> Dict[str, Any]:
    """Benchmark Raw T=0.7 vs CellGemma+ + K562 zero-shot transfer across unseen cell lines."""
    meta, pie_genes, ctrl_means, ctx_ids, pert_ids, delta_p = _load_pie_tensors(pie_dir)
    kg = engine.get_kg_sentences()
    xu = json.loads(xdataset_split_file.read_text(encoding="utf-8"))
    id_to_pert = {v: k.upper() for k, v in meta["pert_to_id"].items()}
    cache: Dict[str, Any] = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}

    per_cell_reports: Dict[str, Any] = {}
    for ds in datasets:
        assets = engine.get_decoder_assets(ds)
        ref_genes = tuple(sorted(assets.mean_deltas.keys()))
        cid = meta["context_to_id"][ds]
        ctrl_map = {pie_genes[i]: float(ctrl_means[cid, i]) for i in range(len(pie_genes))}
        pb_ctrl = build_pseudobulk_from_mapping(ds, ctrl_map, reference_genes=ref_genes, provenance=f"pie_replogle:ctrl_means[{ds}]")

        cg_g2i = {g: i for i, g in enumerate(pb_ctrl.genes)}
        common = [(pi, cg_g2i[g], g) for pi, g in enumerate(pie_genes) if g in cg_g2i]
        p_idx = np.array([x[0] for x in common], dtype=np.int64)
        c_idx = np.array([x[1] for x in common], dtype=np.int64)
        common_g2i = {x[2]: i for i, x in enumerate(common)}

        pert_to_row = {id_to_pert[int(pert_ids[r])]: r for r in np.flatnonzero(ctx_ids == cid)}
        valid = [g.upper() for g in xu[f"replogle.{ds}"] if g.upper() in pert_to_row and g.upper() in kg]
        scored = sorted(valid, key=lambda g: -float(np.linalg.norm(delta_p[pert_to_row[g], p_idx])))
        idxs = np.linspace(0, len(scored) - 1, n_perts_per_cell, dtype=int) if n_perts_per_cell < len(scored) else np.arange(len(scored))
        chosen = [scored[int(i)] for i in idxs]

        arms = (
            "mean_shift_baseline",
            "raw_t0p7_pseudobulk_unconstrained",
            "system_wiener_zero_fit",
            "system_wiener_biokd_zero_fit",
            "k562_fit_zeroshot_no_kd",
            "k562_fit_zeroshot_biokd",
        )
        scores: Dict[str, List[Dict[str, float]]] = {a: [] for a in arms}
        ctrl_sub = pb_ctrl.expression[c_idx]

        for p_i, g in enumerate(chosen, 1):
            ckey = f"{ds}:{g}"
            pert = GeneticPerturbation(g, mode="knockdown")
            b_pb = build_prompt(pb_ctrl, pert, assets.mean_deltas, kg_sentences=kg)
            if ckey not in cache:
                t0 = time.perf_counter()
                p_raw = engine.predict_batch(
                    pb_ctrl, pert, config=RunConfig(do_sample=True, temperature=0.7, max_new_tokens=max_new_tokens, seed=2100 + cid * 100 + p_i, constrained=False, prevent_duplicate_genes=False, dtype=dtype)
                )[0]
                p_k = engine.predict_batch(
                    pb_ctrl, pert, config=RunConfig(do_sample=True, temperature=0.7, max_new_tokens=max_new_tokens, seed=2400 + cid * 100 + p_i, constrained=True, prevent_duplicate_genes=True, dtype=dtype, num_return_sequences=k_ensemble)
                )
                cache[ckey] = {
                    "raw_t0p7": {"raw_text": p_raw.raw_text, **p_raw.telemetry},
                    "pb_fsm_k4": [{"raw_text": c.raw_text, **c.telemetry} for c in p_k],
                    "wall_s": round(time.perf_counter() - t0, 2),
                }
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(cache, indent=2), encoding="utf-8")
                print(f"[{ds} {p_i}/{len(chosen)}] {g}: {cache[ckey]['wall_s']:.1f}s (fsm_veto={p_k[0].telemetry['vetoed_top1_steps']})", flush=True)

            rec = cache[ckey]
            obs_y = delta_p[pert_to_row[g], p_idx].astype(np.float32)
            t_idx = common_g2i.get(g)
            ms_sub = (b_pb.baseline_mean_prediction - pb_ctrl.expression)[c_idx]

            scores["mean_shift_baseline"].append(score_lfc_predictions(ms_sub, obs_y, t_idx))
            raw_lfc, _ = naive_baseline_reconstruct(rec["raw_t0p7"]["raw_text"], pb_ctrl, b_pb, assets)
            scores["raw_t0p7_pseudobulk_unconstrained"].append(score_lfc_predictions(raw_lfc[c_idx], obs_y, t_idx))

            k_floor = [
                PredictionBundle(f"{ckey}_{i}", pb_ctrl, pert.to_jsonable(), b_pb, c["raw_text"], reconstruct_expression(c["raw_text"], pb_ctrl, b_pb, assets, effective_len_floor=550), c)
                for i, c in enumerate(rec["pb_fsm_k4"])
            ]
            w0 = reconstruct_wiener_ensemble(k_floor, residual_weight=0.5)
            w_bio = reconstruct_wiener_ensemble(k_floor, residual_weight=0.5, knockdown_target_gene=g, knockdown_remaining_fraction=0.20)
            scores["system_wiener_zero_fit"].append(score_lfc_predictions(w0.prediction.reconstruction.predicted_lfc[c_idx], obs_y, t_idx))
            scores["system_wiener_biokd_zero_fit"].append(score_lfc_predictions(w_bio.prediction.reconstruction.predicted_lfc[c_idx], obs_y, t_idx))

            w_res_sub = w0.wiener_residual[c_idx]
            kd_bio_vec = build_knockdown_prior_matrix(ctrl_sub, [t_idx], mode="biophysical", remaining_fraction=0.20)[0]
            p_zs_nokd = k562_cal_nokd.predict_lfc(mean_shift=ms_sub, wiener_residual=w_res_sub)
            p_zs_bio = k562_cal_biokd.predict_lfc(mean_shift=ms_sub, wiener_residual=w_res_sub, knockdown_mask=kd_bio_vec)
            scores["k562_fit_zeroshot_no_kd"].append(score_lfc_predictions(p_zs_nokd, obs_y, t_idx))
            scores["k562_fit_zeroshot_biokd"].append(score_lfc_predictions(p_zs_bio, obs_y, t_idx))

        cell_sum = {
            arm: {m: round(float(np.nanmean([r[m] for r in rows])), 6) for m in rows[0].keys()}
            for arm, rows in scores.items()
        }
        raw_p = cell_sum["raw_t0p7_pseudobulk_unconstrained"]["pearson_delta"]
        for arm, rows in scores.items():
            cell_sum[arm]["gain_vs_raw"] = round(cell_sum[arm]["pearson_delta"] - raw_p, 6)
            cell_sum[arm]["wins_vs_raw"] = sum(1 for a, r in zip(rows, scores["raw_t0p7_pseudobulk_unconstrained"]) if a["pearson_delta"] > r["pearson_delta"])
            cell_sum[arm]["n_perts"] = len(rows)
        per_cell_reports[ds] = {"perturbations": chosen, "summary": cell_sum, "per_perturbation": {g: {a: scores[a][i] for a in arms} for i, g in enumerate(chosen)}}

    # Pooled summary across all unseen cell lines (N = 12)
    pooled: Dict[str, Any] = {}
    all_arms = list(per_cell_reports[datasets[0]]["summary"].keys())
    raw_all_rows = [per_cell_reports[ds]["per_perturbation"][g]["raw_t0p7_pseudobulk_unconstrained"] for ds in datasets for g in per_cell_reports[ds]["perturbations"]]
    for arm in all_arms:
        rows = [per_cell_reports[ds]["per_perturbation"][g][arm] for ds in datasets for g in per_cell_reports[ds]["perturbations"]]
        pooled[arm] = {
            m: round(float(np.nanmean([r[m] for r in rows])), 6)
            for m in ("pearson_delta", "deg50_pearson", "deg50_pearson_excl_target", "precision_at_50", "rmse")
        }
        pooled[arm]["gain_vs_raw"] = round(pooled[arm]["pearson_delta"] - float(np.mean([r["pearson_delta"] for r in raw_all_rows])), 6)
        pooled[arm]["wins_vs_raw"] = sum(1 for a, r in zip(rows, raw_all_rows) if a["pearson_delta"] > r["pearson_delta"])
        pooled[arm]["n_perts"] = len(rows)

    out = {"datasets": list(datasets), "per_cell_line": per_cell_reports, "pooled_cross_cell_summary": pooled}
    outfile.parent.mkdir(parents=True, exist_ok=True)
    outfile.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Extended CellGemma+ validation (2048-token & multi-cell)")
    parser.add_argument("--mode", choices=("length_2048", "multicell"), required=True)
    parser.add_argument("--model-dir", default=default_model_source())
    parser.add_argument("--pie-dir", required=True)
    parser.add_argument("--xdataset-split-file", default=None)
    parser.add_argument("--k562-report-c1", default=None)
    parser.add_argument("--k562-cache-c1", default=None)
    parser.add_argument("--k562-report-c2", default=None)
    parser.add_argument("--k562-cache-c2", default=None)
    parser.add_argument("--outfile", required=True)
    parser.add_argument("--cache-file", required=True)
    args = parser.parse_args()

    engine = CellGemmaPlusEngine(model_dir=args.model_dir, dtype="bfloat16")
    if args.mode == "length_2048":
        res = run_length_2048_ablation(engine, pie_dir=Path(args.pie_dir), outfile=Path(args.outfile), cache_file=Path(args.cache_file))
        print("\n=== 2048-TOKEN K562 BENCHMARK ===")
        for arm, s in res["summary"].items():
            print(f"{arm:38s} | P={s['pearson_delta']:+.4f} | DEG50={s['deg50_pearson']:+.4f} | Prec50={s['precision_at_50']:.3f} | RMSE={s['rmse']:.4f} | vsRaw={s['gain_vs_raw_t0p7_2048']:+.4f} ({s['wins_vs_raw_t0p7_2048']}/{s['n_perts']})")
        return 0

    if not (args.xdataset_split_file and args.k562_report_c1 and args.k562_cache_c1 and args.k562_report_c2 and args.k562_cache_c2):
        parser.error("multicell mode requires --xdataset-split-file and --k562-report/cache-c1/c2")
    cal_nokd, cal_bio = _fit_k562_cross_cell_calibrators(
        engine,
        pie_dir=Path(args.pie_dir),
        k562_reports=[(Path(args.k562_report_c1), Path(args.k562_cache_c1)), (Path(args.k562_report_c2), Path(args.k562_cache_c2))],
    )
    res = run_multicell_validation(
        engine,
        pie_dir=Path(args.pie_dir),
        xdataset_split_file=Path(args.xdataset_split_file),
        k562_cal_nokd=cal_nokd,
        k562_cal_biokd=cal_bio,
        outfile=Path(args.outfile),
        cache_file=Path(args.cache_file),
    )
    print("\n=== POOLED CROSS-CELL SUMMARY (HepG2 + Jurkat + RPE1, N=12) ===")
    for arm, s in res["pooled_cross_cell_summary"].items():
        print(f"{arm:38s} | P={s['pearson_delta']:+.4f} | DEG50={s['deg50_pearson']:+.4f} | Prec50={s['precision_at_50']:.3f} | RMSE={s['rmse']:.4f} | vsRaw={s['gain_vs_raw']:+.4f} ({s['wins_vs_raw']}/{s['n_perts']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
