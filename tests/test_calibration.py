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
