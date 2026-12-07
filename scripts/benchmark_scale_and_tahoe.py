"""Expanded validation: non-CRISPRi PIE_tahoe (N=20 small molecules) and K562 N=50 stratified benchmark."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cellgemma_plus import (
    CalibratedResidualHybrid,
    CellGemmaPlusEngine,
    PredictionBundle,
    RunConfig,
    SmallMoleculePerturbation,
    GeneticPerturbation,
    build_knockdown_prior_matrix,
    build_prompt,
    build_pseudobulk_control,
    build_pseudobulk_from_mapping,
    load_control_sample,
    paired_bootstrap_ci,
    reconstruct_expression,
    reconstruct_wiener_ensemble,
    score_lfc_predictions,
)
from cellgemma_plus.assets import compute_biophysical_kd_delta
from cellgemma_plus.cli import naive_baseline_reconstruct


def _summarize_arm(rows: List[Dict[str, float]], ref_rows: List[Dict[str, float]] | None = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "n": len(rows),
        "pearson_delta": round(float(np.mean([r["pearson_delta"] for r in rows])), 6),
        "deg50_pearson": round(float(np.mean([r["deg50_pearson"] for r in rows])), 6),
        "deg50_pearson_excl_target": round(float(np.mean([r["deg50_pearson_excl_target"] for r in rows])), 6),
        "deg200_pearson": round(float(np.mean([r["deg200_pearson"] for r in rows])), 6),
        "deg50_sign_acc": round(float(np.mean([r["deg50_sign_acc"] for r in rows])), 6),
        "precision_at_50": round(float(np.mean([r["precision_at_50"] for r in rows])), 6),
        "rmse": round(float(np.mean([r["rmse"] for r in rows])), 6),
    }
    if ref_rows is not None:
        ci = paired_bootstrap_ci(
            [r["pearson_delta"] for r in rows],
            [r["pearson_delta"] for r in ref_rows],
            n_boot=10000,
            seed=42,
        )
        out["ci95_vs_ref"] = ci
    return out


def run_tahoe(
    engine: CellGemmaPlusEngine,
    *,
    tahoe_dir: Path,
    eval_dir: Path,
    max_new_tokens: int = 512,
    k_ensemble: int = 4,
    dtype: str = "bfloat16",
) -> Dict[str, Any]:
    npz = np.load(tahoe_dir / "cvcl0023_5um_streamed.npz", allow_pickle=True)
    meta = json.loads((tahoe_dir / "preprocessed/meta.json").read_text(encoding="utf-8"))
    ctrl_means = np.load(tahoe_dir / "preprocessed/ctrl_means.npy")
    t_genes = [g.upper() for g in meta["genes"]]
    cid = meta["context_to_id"]["CVCL_0023"]
    ctrl_vec = ctrl_means[cid]
    mapping = {g: float(ctrl_vec[i]) for i, g in enumerate(t_genes)}

    cell0 = load_control_sample("tahoe", 0, model_dir=engine.model_dir)
    pb_ctrl = build_pseudobulk_from_mapping("tahoe", mapping, model_dir=engine.model_dir)
    assets = engine.get_decoder_assets("tahoe")

    cg_g2i = {g: i for i, g in enumerate(pb_ctrl.genes)}
    common = [(pi, cg_g2i[g], g) for pi, g in enumerate(t_genes) if g in cg_g2i]
    p_idx = np.array([x[0] for x in common], dtype=np.int64)
    c_idx = np.array([x[1] for x in common], dtype=np.int64)

    held_idx = np.flatnonzero(npz["is_train"] == 0)
    cache_file = eval_dir / "tahoe_n20_cache.json"
    out_file = eval_dir / "tahoe_n20_results.json"
    cache: Dict[str, Any] = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}

    for seq_i, r_i in enumerate(held_idx, 1):
        raw_name = str(npz["pert_names"][r_i])
        drug_name = raw_name[:-6] if raw_name.endswith("_5.0uM") else raw_name
        smiles = str(npz["smiles"][r_i])
        if raw_name in cache:
            print(f"[tahoe {seq_i}/{len(held_idx)}] {raw_name}: cached", flush=True)
            continue
        t0 = time.perf_counter()
        pert = SmallMoleculePerturbation(drug_name=drug_name, smiles=smiles, concentration=5.0, unit="uM")
        p_raw = engine.predict_batch(
            cell0,
            pert,
            config=RunConfig(
                do_sample=True,
                temperature=0.7,
                max_new_tokens=max_new_tokens,
                seed=2100 + seq_i,
                constrained=False,
                prevent_duplicate_genes=False,
                dtype=dtype,
            ),
        )[0]
        p_pb_raw = engine.predict_batch(
            pb_ctrl,
            pert,
            config=RunConfig(
                do_sample=True,
                temperature=0.7,
                max_new_tokens=max_new_tokens,
                seed=2200 + seq_i,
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
                seed=2400 + seq_i,
                constrained=True,
                prevent_duplicate_genes=True,
                dtype=dtype,
                num_return_sequences=k_ensemble,
            ),
        )
        cache[raw_name] = {
            "drug_name": drug_name,
            "smiles": smiles,
            "raw_cell0": {"raw_text": p_raw.raw_text, **p_raw.telemetry},
            "raw_pb": {"raw_text": p_pb_raw.raw_text, **p_pb_raw.telemetry},
            "pb_fsm_k4": [{"raw_text": c.raw_text, **c.telemetry} for c in p_k],
            "wall_s": round(time.perf_counter() - t0, 2),
        }
        cache_file.write_text(json.dumps(cache, indent=2), encoding="utf-8")
        print(f"[tahoe {seq_i}/{len(held_idx)}] {raw_name}: {cache[raw_name]['wall_s']:.1f}s", flush=True)

    arms = ("mean_shift_baseline", "raw_cellgemma_readme_t0p7", "raw_t0p7_pseudobulk", "wiener_zero_fit")
    scores: Dict[str, List[Dict[str, float]]] = {a: [] for a in arms}
    for r_i in held_idx:
        raw_name = str(npz["pert_names"][r_i])
        drug_name = raw_name[:-6] if raw_name.endswith("_5.0uM") else raw_name
        smiles = str(npz["smiles"][r_i])
        pert = SmallMoleculePerturbation(drug_name=drug_name, smiles=smiles, concentration=5.0, unit="uM")
        b_c0 = build_prompt(cell0, pert, assets.mean_deltas)
        b_pb = build_prompt(pb_ctrl, pert, assets.mean_deltas)
        obs_y = npz["deltas"][r_i, p_idx].astype(np.float32)
        rec = cache[raw_name]

        scores["mean_shift_baseline"].append(
            score_lfc_predictions((b_pb.baseline_mean_prediction - pb_ctrl.expression)[c_idx], obs_y)
        )
        raw_lfc, _ = naive_baseline_reconstruct(rec["raw_cell0"]["raw_text"], cell0, b_c0, assets)
        scores["raw_cellgemma_readme_t0p7"].append(score_lfc_predictions(raw_lfc[c_idx], obs_y))

        raw_pb_lfc, _ = naive_baseline_reconstruct(rec["raw_pb"]["raw_text"], pb_ctrl, b_pb, assets)
        scores["raw_t0p7_pseudobulk"].append(score_lfc_predictions(raw_pb_lfc[c_idx], obs_y))

        bundles = [
            PredictionBundle(
                f"{raw_name}_k{i}", pb_ctrl, pert.to_jsonable(), b_pb, c["raw_text"],
                reconstruct_expression(c["raw_text"], pb_ctrl, b_pb, assets, effective_len_floor=550), c,
            )
            for i, c in enumerate(rec["pb_fsm_k4"])
        ]
        w_res = reconstruct_wiener_ensemble(
            bundles, residual_weight=0.5, wiener_tau=1.0, knockdown_remaining_fraction=None
        )
        scores["wiener_zero_fit"].append(score_lfc_predictions(w_res.prediction.reconstruction.predicted_lfc[c_idx], obs_y))

    summary = {
        "dataset": "PIE_tahoe (CVCL_0023, 5.0 uM, is_train==0)",
        "n_drugs": int(len(held_idx)),
        "common_genes": int(len(common)),
        "knockdown_remaining_fraction": None,
        "arms": {
            "mean_shift_baseline": _summarize_arm(scores["mean_shift_baseline"], scores["raw_cellgemma_readme_t0p7"]),
            "raw_cellgemma_readme_t0p7": _summarize_arm(scores["raw_cellgemma_readme_t0p7"]),
            "raw_t0p7_pseudobulk": _summarize_arm(scores["raw_t0p7_pseudobulk"], scores["raw_cellgemma_readme_t0p7"]),
            "wiener_zero_fit": _summarize_arm(scores["wiener_zero_fit"], scores["raw_cellgemma_readme_t0p7"]),
        },
        "wiener_vs_pb_raw_ci95": paired_bootstrap_ci(
            [r["pearson_delta"] for r in scores["wiener_zero_fit"]],
            [r["pearson_delta"] for r in scores["raw_t0p7_pseudobulk"]],
            n_boot=10000,
            seed=42,
        ),
        "wiener_vs_ms_ci95": paired_bootstrap_ci(
            [r["pearson_delta"] for r in scores["wiener_zero_fit"]],
            [r["pearson_delta"] for r in scores["mean_shift_baseline"]],
            n_boot=10000,
            seed=42,
        ),
    }
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== TAHOE SUMMARY ===", json.dumps(summary, indent=2), flush=True)
    return summary


def run_k562_n50(
    engine: CellGemmaPlusEngine,
    *,
    pie_dir: Path,
    eval_dir: Path,
    n_perts: int = 50,
    max_new_tokens: int = 512,
    k_ensemble: int = 4,
    dtype: str = "bfloat16",
) -> Dict[str, Any]:
    cache_npz = np.load(eval_dir / "cellgemma_k562fold_cache.npz", allow_pickle=False)
    preds_npz = np.load(eval_dir / "cgp_k562_preds.npz", allow_pickle=False)
    ctrl_means = np.load(pie_dir / "preprocessed/ctrl_means.npy")
    dp = np.load(pie_dir / "preprocessed/delta_p.npy")
    ctx_ids = np.load(pie_dir / "preprocessed/ctx_ids.npy")

    pie_rows = cache_npz["pie_rows"]
    perts_all = [str(x).upper() for x in cache_npz["perts"]]
    p_idx = cache_npz["p_idx"]
    common_genes = [str(x).upper() for x in cache_npz["common_genes"]]
    cg2i = {g: i for i, g in enumerate(common_genes)}
    other_ms = cache_npz["other_ms"].astype(np.float32)

    test_idx = preds_npz["test_idx"]
    kg = engine.get_kg_sentences()
    Y_430 = dp[pie_rows[test_idx]][:, p_idx].astype(np.float32)
    norms = np.linalg.norm(Y_430, axis=1)
    order = np.array(
        [int(pos) for pos in np.argsort(norms) if perts_all[int(test_idx[pos])] in kg and perts_all[int(test_idx[pos])] in cg2i],
        dtype=np.int64,
    )
    strat_pos = order[np.linspace(0, len(order) - 1, n_perts, dtype=int)]
    sel_perts = [perts_all[int(test_idx[pos])] for pos in strat_pos]

    k562_ctx = int(ctx_ids[pie_rows[test_idx[0]]])
    ctrl_k562 = ctrl_means[k562_ctx, p_idx].astype(np.float32)

    cell0 = load_control_sample("k562", 0, model_dir=engine.model_dir)
    pb_ctrl = build_pseudobulk_control("k562", model_dir=engine.model_dir)
    assets = engine.get_decoder_assets("k562")
    pb_g2i = {g: i for i, g in enumerate(pb_ctrl.genes)}
    c_idx = np.array([pb_g2i[g] for g in common_genes], dtype=np.int64)

    cache_file = eval_dir / "k562_n50_cache.json"
    out_file = eval_dir / "k562_n50_results.json"
    gen_cache: Dict[str, Any] = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}

    for seq_i, g in enumerate(sel_perts, 1):
        if g in gen_cache:
            print(f"[k562_n50 {seq_i}/{len(sel_perts)}] {g}: cached", flush=True)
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
                seed=3100 + seq_i,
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
                seed=3400 + seq_i,
                constrained=True,
                prevent_duplicate_genes=True,
                dtype=dtype,
                num_return_sequences=k_ensemble,
            ),
        )
        gen_cache[g] = {
            "raw_cell0": {"raw_text": p_raw.raw_text, **p_raw.telemetry},
            "pb_fsm_k4": [{"raw_text": c.raw_text, **c.telemetry} for c in p_k],
            "wall_s": round(time.perf_counter() - t0, 2),
        }
        cache_file.write_text(json.dumps(gen_cache, indent=2), encoding="utf-8")
        print(f"[k562_n50 {seq_i}/{len(sel_perts)}] {g}: {gen_cache[g]['wall_s']:.1f}s", flush=True)

    arms = (
        "mean_shift_k562",
        "other_ms_zero_leak",
        "frozen_0gen_biokd",
        "adapter_rom_0gen_biokd",
        "raw_cellgemma_readme_t0p7",
        "wiener_zero_fit",
        "wiener_biokd_zero_fit",
        "calibrated_biokd_loo",
    )
    scores: Dict[str, List[Dict[str, float]]] = {a: [] for a in arms}
    wiener_vecs: List[np.ndarray] = []
    ms_vec = np.array([assets.mean_deltas[g] for g in common_genes], dtype=np.float32)
    t_indices: List[int] = []
    x0_targets: List[float] = []
    Y_50 = Y_430[strat_pos]

    for idx_i, (pos, g) in enumerate(zip(strat_pos, sel_perts)):
        t_gi = cg2i[g]
        t_indices.append(t_gi)
        x0_targets.append(float(ctrl_k562[t_gi]))
        obs_y = Y_50[idx_i]
        pert = GeneticPerturbation(g, mode="knockdown")
        b_c0 = build_prompt(cell0, pert, assets.mean_deltas, kg_sentences=kg)
        b_pb = build_prompt(pb_ctrl, pert, assets.mean_deltas, kg_sentences=kg)
        rec = gen_cache[g]

        scores["mean_shift_k562"].append(score_lfc_predictions(ms_vec, obs_y, t_gi))
        scores["other_ms_zero_leak"].append(score_lfc_predictions(other_ms, obs_y, t_gi))

        for arm_name, dz in (("frozen_0gen_biokd", preds_npz["D_frz"][pos]), ("adapter_rom_0gen_biokd", preds_npz["D_rom"][pos])):
            dv = dz - dz.mean()
            pr = other_ms + (dv / max(float(np.std(dv)), 1e-6)) * 0.015
            pr[t_gi] = compute_biophysical_kd_delta(float(ctrl_k562[t_gi]), remaining_fraction=0.20)
            scores[arm_name].append(score_lfc_predictions(pr, obs_y, t_gi))

        raw_lfc, _ = naive_baseline_reconstruct(rec["raw_cell0"]["raw_text"], cell0, b_c0, assets)
        scores["raw_cellgemma_readme_t0p7"].append(score_lfc_predictions(raw_lfc[c_idx], obs_y, t_gi))

        bundles = [
            PredictionBundle(
                f"{g}_k{i}", pb_ctrl, pert.to_jsonable(), b_pb, c["raw_text"],
                reconstruct_expression(c["raw_text"], pb_ctrl, b_pb, assets, effective_len_floor=550), c,
            )
            for i, c in enumerate(rec["pb_fsm_k4"])
        ]
        w_no_kd = reconstruct_wiener_ensemble(
            bundles, residual_weight=0.5, wiener_tau=1.0, knockdown_remaining_fraction=None
        )
        w_kd = reconstruct_wiener_ensemble(
            bundles,
            residual_weight=0.5,
            wiener_tau=1.0,
            knockdown_target_gene=g,
            knockdown_remaining_fraction=0.20,
        )
        scores["wiener_zero_fit"].append(score_lfc_predictions(w_no_kd.prediction.reconstruction.predicted_lfc[c_idx], obs_y, t_gi))
        scores["wiener_biokd_zero_fit"].append(score_lfc_predictions(w_kd.prediction.reconstruction.predicted_lfc[c_idx], obs_y, t_gi))
        wiener_vecs.append(w_kd.wiener_residual[c_idx].astype(np.float32))

    W_50 = np.stack(wiener_vecs, axis=0)
    kd_50 = build_knockdown_prior_matrix(
        ctrl_k562,
        t_indices,
        mode="biophysical",
        remaining_fraction=0.20,
    )
    for i in range(len(sel_perts)):
        tr = [j for j in range(len(sel_perts)) if j != i]
        cal = CalibratedResidualHybrid.fit(
            mean_shifts=ms_vec,
            wiener_residuals=W_50[tr],
            observed_deltas=Y_50[tr],
            knockdown_masks=kd_50[tr],
            ridge_alpha=2.0,
        )
        pred_i = cal.predict_lfc(mean_shift=ms_vec, wiener_residual=W_50[i], knockdown_mask=kd_50[i])
        scores["calibrated_biokd_loo"].append(score_lfc_predictions(pred_i, Y_50[i], t_indices[i]))

    summary = {
        "dataset": "K562 unseen_ctx_pert (stratified N=50)",
        "n_perts": len(sel_perts),
        "perts": sel_perts,
        "common_genes": len(common_genes),
        "arms": {
            name: _summarize_arm(scores[name], scores["raw_cellgemma_readme_t0p7"])
            for name in arms
        },
        "wiener_biokd_vs_ms_ci95": paired_bootstrap_ci(
            [r["pearson_delta"] for r in scores["wiener_biokd_zero_fit"]],
            [r["pearson_delta"] for r in scores["mean_shift_k562"]],
            n_boot=10000,
            seed=42,
        ),
        "cal_biokd_vs_ms_ci95": paired_bootstrap_ci(
            [r["pearson_delta"] for r in scores["calibrated_biokd_loo"]],
            [r["pearson_delta"] for r in scores["mean_shift_k562"]],
            n_boot=10000,
            seed=42,
        ),
    }
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== K562 N=50 SUMMARY ===", json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("tahoe", "k562_n50"), required=True)
    parser.add_argument("--model-dir", default=r"E:\models\cellgemma-e4b")
    parser.add_argument("--tahoe-dir", type=Path, default=Path(r"E:\models\benchmarks\pie_tahoe_stream"))
    parser.add_argument("--pie-dir", type=Path, default=Path(r"E:\models\benchmarks\pie_replogle"))
    parser.add_argument("--eval-dir", type=Path, default=Path(r"E:\models\benchmarks\quantum_cell_eval"))
    args = parser.parse_args()

    engine = CellGemmaPlusEngine(model_dir=args.model_dir)
    if args.mode == "tahoe":
        run_tahoe(engine, tahoe_dir=args.tahoe_dir, eval_dir=args.eval_dir)
    else:
        run_k562_n50(engine, pie_dir=args.pie_dir, eval_dir=args.eval_dir)


if __name__ == "__main__":
    main()
