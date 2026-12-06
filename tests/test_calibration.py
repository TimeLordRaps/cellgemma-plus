from __future__ import annotations

import numpy as np

from cellgemma_plus import (
    CalibratedResidualHybrid,
    evaluate_leave_one_out_hybrid,
    paired_bootstrap_ci,
    score_lfc_predictions,
)


def test_oof_calibrator_strictly_non_leaking_and_recovers_truth() -> None:
    rng = np.random.default_rng(123)
    n_perts, n_genes = 6, 40
    mean_shift = rng.normal(0.0, 0.08, size=n_genes).astype(np.float32)
    wiener_res = rng.normal(0.0, 0.12, size=(n_perts, n_genes)).astype(np.float32)
    kd_mask = np.zeros((n_perts, n_genes), dtype=np.float32)
    for i in range(n_perts):
        kd_mask[i, i] = 1.0

    obs = (
        0.55 * mean_shift[None, :]
        + 0.35 * wiener_res
        - 0.60 * kd_mask
        + rng.normal(0.0, 0.01, size=(n_perts, n_genes))
    ).astype(np.float32)

    preds_kd, models_kd = evaluate_leave_one_out_hybrid(
        mean_shifts=mean_shift,
        wiener_residuals=wiener_res,
        observed_deltas=obs,
        knockdown_masks=kd_mask,
        ridge_alpha=2.0,
        include_knockdown_prior=True,
    )
    preds_no_kd, _ = evaluate_leave_one_out_hybrid(
        mean_shifts=mean_shift,
        wiener_residuals=wiener_res,
        observed_deltas=obs,
        knockdown_masks=kd_mask,
        ridge_alpha=2.0,
        include_knockdown_prior=False,
    )

    m_kd = score_lfc_predictions(preds_kd[0], obs[0], target_gene_idx=0)
    m_nokd_offtarget = score_lfc_predictions(preds_no_kd[0, 1:], obs[0, 1:], target_gene_idx=None)
    assert m_kd["pearson_delta"] > 0.90
    assert m_kd["target_gene_pred_lfc"] < -0.40
    assert m_nokd_offtarget["pearson_delta"] > 0.90

    # Verify zero leakage: corrupting held-out target obs[0] must NOT alter preds_kd[0] or models_kd[0]!
    obs_corrupt = obs.copy()
    obs_corrupt[0] += 999.0
    preds_corrupt, models_corrupt = evaluate_leave_one_out_hybrid(
        mean_shifts=mean_shift,
        wiener_residuals=wiener_res,
        observed_deltas=obs_corrupt,
        knockdown_masks=kd_mask,
        ridge_alpha=2.0,
        include_knockdown_prior=True,
    )
    np.testing.assert_allclose(preds_kd[0], preds_corrupt[0])
    assert models_kd[0] == models_corrupt[0]

    # Direct fit/predict sanity check
    cal = CalibratedResidualHybrid.fit(
        mean_shifts=mean_shift,
        wiener_residuals=wiener_res[:4],
        observed_deltas=obs[:4],
        knockdown_masks=kd_mask[:4],
        ridge_alpha=2.0,
        include_knockdown_prior=True,
    )
    zeroshot = cal.predict_lfc(mean_shift=mean_shift, wiener_residual=wiener_res[4], knockdown_mask=kd_mask[4])
    assert score_lfc_predictions(zeroshot, obs[4], target_gene_idx=4)["pearson_delta"] > 0.90


def test_deg50_pearson_excl_target_separates_downstream_from_target() -> None:
    rng = np.random.default_rng(7)
    n_genes = 80
    obs = np.zeros(n_genes, dtype=np.float64)
    pred = np.zeros(n_genes, dtype=np.float64)
    # Huge target knockdown dominates top-50 Pearson when included
    obs[0] = -8.0
    pred[0] = -8.0
    # Downstream top-49 DEGs are negatively correlated with truth
    downstream_true = np.linspace(0.5, -0.5, 49)
    obs[1:50] = downstream_true + rng.normal(0.0, 0.02, size=49)
    pred[1:50] = -downstream_true

    scores = score_lfc_predictions(pred, obs, target_gene_idx=0)
    assert "deg50_pearson_excl_target" in scores
    assert scores["deg50_pearson"] > 0.70
    assert scores["deg50_pearson_excl_target"] < -0.80

    no_tgt = score_lfc_predictions(pred, obs, target_gene_idx=None)
    assert no_tgt["deg50_pearson_excl_target"] == no_tgt["deg50_pearson"]


def test_paired_bootstrap_ci_deterministic_and_bounded() -> None:
    a = [0.35, 0.42, 0.28, 0.51, 0.39, 0.44]
    b = [0.30, 0.36, 0.25, 0.45, 0.35, 0.40]
    res1 = paired_bootstrap_ci(a, b, n_boot=2000, seed=42)
    res2 = paired_bootstrap_ci(a, b, n_boot=2000, seed=42)
    assert res1 == res2
    assert res1["n"] == 6 and res1["wins"] == 6
    assert res1["ci_low"] > 0.0
    assert res1["ci_low"] <= res1["mean"] <= res1["ci_high"]


def test_nested_loo_audit_no_outer_leakage_and_recovers_config() -> None:
    from cellgemma_plus import evaluate_nested_loo_audit

    rng = np.random.default_rng(42)
    n_perts, n_genes = 6, 48
    ctrl = rng.uniform(0.3, 2.0, size=n_genes).astype(np.float32)
    mean_shift = rng.normal(0.0, 0.08, size=n_genes).astype(np.float32)
    tidx = [i for i in range(n_perts)]
    w_550_t05 = rng.normal(0.0, 0.14, size=(n_perts, n_genes)).astype(np.float32)
    w_none_t1 = rng.normal(0.0, 0.14, size=(n_perts, n_genes)).astype(np.float32)

    # Plant truth cleanly matching (floor=550, tau=0.5, alpha=0.20)
    obs = np.zeros((n_perts, n_genes), dtype=np.float32)
    for i in range(n_perts):
        obs[i] = 0.60 * mean_shift + 0.45 * w_550_t05[i] + rng.normal(0.0, 0.01, size=n_genes)
        x0 = float(ctrl[tidx[i]])
        obs[i, tidx[i]] = float(np.log1p(0.20 * np.expm1(x0)) - x0)

    res = evaluate_nested_loo_audit(
        control_expression=ctrl,
        mean_shifts=mean_shift,
        wiener_residuals_by_config={(550, 0.5): w_550_t05, (None, 1.0): w_none_t1},
        observed_deltas=obs,
        target_indices=tidx,
        residual_weights=(0.25, 0.5),
        kd_alphas=(0.20, 0.40),
        cal_alphas=(0.20, 0.40),
        ridge_alphas=(0.5, 2.0),
    )
    assert res["zero_fit_preds"].shape == (n_perts, n_genes)
    assert res["calibrated_preds"].shape == (n_perts, n_genes)
    assert all(c[0] == 550 and c[1] == 0.5 for c in res["zero_fit_choices"])
    assert all(c[0] == 550 and c[1] == 0.5 for c in res["calibrated_choices"])
    assert score_lfc_predictions(res["calibrated_preds"][0], obs[0], target_gene_idx=0)["pearson_delta"] > 0.90

    # Strict non-leakage check: corrupting held-out outer fold 0 must NOT change fold 0 choices or predictions!
    obs_bad = obs.copy()
    obs_bad[0] += 50.0
    res_bad = evaluate_nested_loo_audit(
        control_expression=ctrl,
        mean_shifts=mean_shift,
        wiener_residuals_by_config={(550, 0.5): w_550_t05, (None, 1.0): w_none_t1},
        observed_deltas=obs_bad,
        target_indices=tidx,
        residual_weights=(0.25, 0.5),
        kd_alphas=(0.20, 0.40),
        cal_alphas=(0.20, 0.40),
        ridge_alphas=(0.5, 2.0),
    )
    assert res["zero_fit_choices"][0] == res_bad["zero_fit_choices"][0]
    assert res["calibrated_choices"][0] == res_bad["calibrated_choices"][0]
    np.testing.assert_allclose(res["zero_fit_preds"][0], res_bad["zero_fit_preds"][0])
    np.testing.assert_allclose(res["calibrated_preds"][0], res_bad["calibrated_preds"][0])


def test_reproducibility_manifest_and_check_bundle_only() -> None:
    import json
    import re
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "benchmarks" / "perturbation_splits.json").read_text(encoding="utf-8"))
    replay = json.loads((root / "benchmarks" / "stage1_replay_cache.json").read_text(encoding="utf-8"))
    cohorts = manifest["cohorts"]
    c1 = cohorts["k562_discovery_c1"]["perturbations"]
    c2 = cohorts["k562_confirmatory_c2"]["perturbations"]
    assert len(c1) == 8 and len(c2) == 6
    assert set(c1).isdisjoint(set(c2))
    assert set(c1 + c2).issubset(set(replay["k562_512"].keys()))
    assert set(cohorts["k562_budget_2048"]["perturbations"]).issubset(set(replay["k562_2048"].keys()))
    mc_keys = {f"{ds}:{g}" for ds, genes in cohorts["cross_cell_transfer"]["datasets"].items() for g in genes}
    assert len(mc_keys) == 12 and mc_keys.issubset(set(replay["multicell_512"].keys()))

    # Verify zero hardcoded local machine paths or email addresses in reproducibility files
    leak_pat = re.compile(r"(?:[A-Za-z]:\\\\|/Users/|/home/|@gmail\.)", re.I)
    for rel in ("benchmarks/perturbation_splits.json", "benchmarks/stage1_replay_cache.json", "scripts/reproduce_benchmarks.py"):
        assert not leak_pat.findall((root / rel).read_text(encoding="utf-8")), f"Leak pattern found in {rel}"

    proc = subprocess.run(
        [sys.executable, str(root / "scripts" / "reproduce_benchmarks.py"), "--check-bundle-only"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "VERIFIED" in proc.stdout
