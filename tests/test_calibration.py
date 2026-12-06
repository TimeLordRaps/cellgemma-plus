from __future__ import annotations

import numpy as np

from cellgemma_plus import (
    CalibratedResidualHybrid,
    evaluate_leave_one_out_hybrid,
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
