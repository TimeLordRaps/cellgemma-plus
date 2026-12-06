from __future__ import annotations

import numpy as np

from cellgemma_plus import (
    CalibratedResidualHybrid,
    ContextPoly2ResidualCalibrator,
    ManifoldWienerDenoiser,
    build_knockdown_prior_matrix,
    delta_g_to_kd_um,
    evaluate_leave_one_out_hybrid,
    hill_fractional_occupancy,
    paired_bootstrap_ci,
    scale_delta_by_affinity,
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


def test_manifold_wiener_denoiser_filters_off_manifold_noise_and_keeps_oof_zero_leakage() -> None:
    rng = np.random.default_rng(17)
    n_ref, n_genes, true_rank = 32, 60, 5
    U_ref = rng.normal(0.0, 1.0, size=(n_ref, true_rank))
    B_ref = np.linalg.qr(rng.normal(0.0, 1.0, size=(n_genes, true_rank)))[0].T  # [5, 60]
    ref_deltas = (U_ref @ B_ref + rng.normal(0.0, 0.01, size=(n_ref, n_genes))).astype(np.float32)

    denoiser = ManifoldWienerDenoiser.fit(ref_deltas, n_components=8, eta=0.05)
    assert denoiser.n_components == 8
    assert denoiser.components.shape == (8, n_genes)

    # Pure biological signal + heavy off-manifold decoding noise on target perturbations
    U_tgt = rng.normal(0.0, 1.0, size=(6, true_rank))
    clean_sig = (U_tgt @ B_ref).astype(np.float32)
    off_noise = rng.normal(0.0, 0.35, size=(6, n_genes)).astype(np.float32)
    noisy = clean_sig + off_noise

    filt_1 = denoiser.denoise(noisy, blend=1.0)
    filt_half = denoiser.denoise(noisy, blend=0.5)
    assert filt_1.shape == noisy.shape
    assert float(np.mean((filt_1 - clean_sig) ** 2)) < float(np.mean((noisy - clean_sig) ** 2))
    assert float(np.mean((filt_half - clean_sig) ** 2)) < float(np.mean((noisy - clean_sig) ** 2))

    # 1D vector and blend=0.0 return unaliased identical values
    v0 = denoiser.denoise(noisy[0], blend=0.0)
    assert v0.shape == (n_genes,)
    np.testing.assert_allclose(v0, noisy[0])
    assert v0 is not noisy[0]

    # Verify zero OOF leakage when coupled into evaluate_leave_one_out_hybrid
    ms = np.zeros(n_genes, dtype=np.float32)
    obs = clean_sig.copy()
    kd = np.zeros_like(obs)
    preds, models = evaluate_leave_one_out_hybrid(
        mean_shifts=ms,
        wiener_residuals=noisy,
        observed_deltas=obs,
        knockdown_masks=kd,
        ridge_alpha=2.0,
        include_knockdown_prior=False,
        manifold_denoiser=denoiser,
        manifold_blend=0.5,
    )
    obs_corrupt = obs.copy()
    obs_corrupt[0] += 500.0
    preds_corrupt, models_corrupt = evaluate_leave_one_out_hybrid(
        mean_shifts=ms,
        wiener_residuals=noisy,
        observed_deltas=obs_corrupt,
        knockdown_masks=kd,
        ridge_alpha=2.0,
        include_knockdown_prior=False,
        manifold_denoiser=denoiser,
        manifold_blend=0.5,
    )
    np.testing.assert_allclose(preds[0], preds_corrupt[0])
    assert models[0] == models_corrupt[0]


def test_context_poly2_calibrator_captures_bilinear_gating_with_analytical_loo() -> None:
    rng = np.random.default_rng(99)
    n_tr, n_te, d_x, n_genes = 64, 20, 6, 12
    X_tr = rng.normal(0.0, 1.0, size=(n_tr, d_x))
    X_te = rng.normal(0.0, 1.0, size=(n_te, d_x))
    # Pure bilinear interaction residual (zero linear signal!): y_g = sum_k W_gk * x_{2k} * x_{2k+1}
    W_true = rng.normal(0.0, 1.0, size=(3, n_genes))
    Y_tr = np.column_stack([X_tr[:, 0] * X_tr[:, 1], X_tr[:, 2] * X_tr[:, 3], X_tr[:, 4] * X_tr[:, 5]]) @ W_true
    Y_te = np.column_stack([X_te[:, 0] * X_te[:, 1], X_te[:, 2] * X_te[:, 3], X_te[:, 4] * X_te[:, 5]]) @ W_true

    cal = ContextPoly2ResidualCalibrator.fit_loo(
        features=X_tr,
        residuals=Y_tr,
        gammas=(0.1, 0.5, 1.0),
        alphas=(0.01, 0.1, 1.0, 10.0),
    )
    pred_te = cal.predict_residual(X_te)
    assert pred_te.shape == (n_te, n_genes)
    pearsons = [score_lfc_predictions(pred_te[i], Y_te[i])["pearson_delta"] for i in range(n_te)]
    assert float(np.mean(pearsons)) > 0.90


def test_hill_occupancy_and_affinity_response_scaling() -> None:
    assert hill_fractional_occupancy(0.0, 1.0) == 0.0
    assert abs(hill_fractional_occupancy(2.5, 2.5) - 0.5) < 1e-9
    assert hill_fractional_occupancy(10.0, 1.0) > hill_fractional_occupancy(1.0, 1.0)
    kd_strong = delta_g_to_kd_um(-11.0)
    kd_weak = delta_g_to_kd_um(-6.0)
    assert kd_strong < kd_weak < 100.0

    ctrl = np.array([2.0, 0.1, 4.0], dtype=np.float32)
    sat_delta = np.array([0.5, -1.5, 0.2], dtype=np.float32)
    pred_lfc, pred_expr = scale_delta_by_affinity(
        ctrl, sat_delta, concentration_um=kd_strong, kd_um=kd_strong, hill_n=1.0
    )
    np.testing.assert_allclose(pred_lfc, 0.5 * sat_delta, atol=1e-5)
    assert float(pred_expr.min()) >= 0.0
