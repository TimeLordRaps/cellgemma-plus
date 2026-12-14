from __future__ import annotations

import numpy as np
import pytest

from cellgemma_plus import (
    CalibratedResidualHybrid,
    build_knockdown_prior_matrix,
    evaluate_leave_one_out_hybrid,
    paired_bootstrap_ci,
    safe_pearson,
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


@pytest.mark.parametrize("alpha", [0.0, 1.0, 1.5, -0.5, float("nan"), float("inf")])
def test_paired_bootstrap_ci_rejects_invalid_alpha(alpha: float) -> None:
    # Regression: alpha=1.5 used to return an inverted CI (ci_low > ci_high).
    with pytest.raises(ValueError, match="alpha must lie in"):
        paired_bootstrap_ci([0.1, 0.2, 0.3], alpha=alpha)


@pytest.mark.parametrize("n_boot", [0, -1, -100])
def test_paired_bootstrap_ci_rejects_nonpositive_n_boot(n_boot: int) -> None:
    with pytest.raises(ValueError, match="n_boot must be positive"):
        paired_bootstrap_ci([0.1, 0.2, 0.3], n_boot=n_boot)


@pytest.mark.parametrize(
    "seed,match",
    [
        (True, "seed must be a non-negative integer"),
        (1.9, "seed must be a non-negative integer"),
        ("42", "seed must be a non-negative integer"),
        (float("nan"), "seed must be a non-negative integer"),
        (-1, "seed must lie in"),
        (2**63, "seed must lie in"),
    ],
)
def test_paired_bootstrap_ci_rejects_invalid_seed(seed, match: str) -> None:
    # Regression: bool/float/str seeds used to be silently coerced via
    # int(seed), changing reproducibility; oversized seeds were accepted.
    with pytest.raises(ValueError, match=match):
        paired_bootstrap_ci([0.1, 0.2, 0.3], seed=seed)


def test_paired_bootstrap_ci_rejects_malformed_alpha_and_n_boot_types() -> None:
    from decimal import Decimal
    from fractions import Fraction

    a = [0.1, 0.2, 0.3, 0.4]
    # Regression: bool/string/complex alpha and bool/float/str n_boot were
    # silently coerced (True -> 1 bootstrap, 200.9 -> 200, "0.05" -> 0.05,
    # np.complex discarding its imaginary part).
    for bad_alpha, match in [
        (True, "alpha must be a real numeric value, got bool"),
        (np.bool_(True), "alpha must be a real numeric value, got bool"),
        ("0.05", "alpha must be a real numeric value, got str"),
        (0.05 + 1j, "alpha must be a real numeric value, got complex"),
        (np.complex128(0.05 + 1j), "alpha must be a real numeric value, got complex"),
        (None, "alpha must be a real numeric value, got NoneType"),
        ([0.05], "alpha must be a real numeric value, got list"),
    ]:
        with pytest.raises(TypeError, match=match):
            paired_bootstrap_ci(a, alpha=bad_alpha)  # type: ignore[arg-type]

    for bad_n_boot, match in [
        (True, "n_boot must be a non-boolean integer, got bool"),
        (np.bool_(True), "n_boot must be a non-boolean integer, got bool"),
        (200.0, "n_boot must be a non-boolean integer, got float"),
        (200.9, "n_boot must be a non-boolean integer, got float"),
        ("200", "n_boot must be a non-boolean integer, got str"),
        (None, "n_boot must be a non-boolean integer, got NoneType"),
        ([200], "n_boot must be a non-boolean integer, got list"),
        (200 + 0j, "n_boot must be a non-boolean integer, got complex"),
    ]:
        with pytest.raises(TypeError, match=match):
            paired_bootstrap_ci(a, n_boot=bad_n_boot)  # type: ignore[arg-type]

    # Genuine real numerics/integers keep working (incl. NumPy scalars,
    # Decimal/Fraction alpha) and remain deterministic.
    res = paired_bootstrap_ci(
        a,
        n_boot=np.int64(200),
        alpha=Decimal("0.05"),
        seed=np.int64(42),
    )
    assert res["n_boot"] == 200 and type(res["n_boot"]) is int
    res2 = paired_bootstrap_ci(a, n_boot=200, alpha=Fraction(1, 20), seed=42)
    assert res == res2


def test_paired_bootstrap_ci_rejects_malformed_value_arrays() -> None:
    good = [1.0, 2.0, 3.0, 4.0]
    # Regression: values_a/values_b were cast with np.asarray(dtype=float64),
    # so bool/string/complex samples silently produced plausible CIs.
    for bad, match in [
        (np.array([True, False, True, False]), "values_a must be a real numeric array, got dtype bool"),
        (["1", "2", "3", "4"], "values_a must be a real numeric array"),
        (np.array([1 + 1j, 2.0, 3.0, 4.0]), "values_a must be real-valued, got complex dtype"),
        (np.array(["1", "2", "3", "4"], dtype=object), "values_a must be real-valued"),
        ("abcd", "values_a must be a real numeric array, got str"),
    ]:
        with pytest.raises(TypeError, match=match):
            paired_bootstrap_ci(bad, n_boot=50)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=match.replace("values_a", "values_b")):
            paired_bootstrap_ci(good, bad, n_boot=50)  # type: ignore[arg-type]
    res = paired_bootstrap_ci([1.0, 2.0, 3.0, 4.0], n_boot=50, seed=42)
    assert res["n"] == 4 and res["mean"] == 2.5
    # Regression: non-finite samples were silently dropped from the diff,
    # shrinking n and biasing the CI (all-non-finite returned NaN stats).
    for bad in ([1.0, float("nan"), 3.0], [1.0, float("inf"), 3.0], [1.0, float("-inf"), 3.0], [float("nan")] * 3):
        with pytest.raises(ValueError, match="values_a must contain only finite values"):
            paired_bootstrap_ci(bad, n_boot=50)
        with pytest.raises(ValueError, match="values_b must contain only finite values"):
            paired_bootstrap_ci(good[:3], bad, n_boot=50)


def test_paired_bootstrap_ci_deterministic_and_bounded() -> None:
    a = [0.35, 0.42, 0.28, 0.51, 0.39, 0.44]
    b = [0.30, 0.36, 0.25, 0.45, 0.35, 0.40]
    res1 = paired_bootstrap_ci(a, b, n_boot=2000, seed=42)
    res2 = paired_bootstrap_ci(a, b, n_boot=2000, seed=42)
    assert res1 == res2
    assert res1["n"] == 6 and res1["wins"] == 6
    assert res1["ci_low"] > 0.0
    assert res1["ci_low"] <= res1["mean"] <= res1["ci_high"]


def test_build_knockdown_prior_matrix_1d_baseline_shared() -> None:
    # One baseline vector shared across perturbations: each row's magnitude
    # comes from that same vector at the target locus.
    ctrl = np.array([0.0, 10.0, 100.0])
    mat = build_knockdown_prior_matrix(ctrl, [1, 2, None], mode="biophysical")
    assert mat.shape == (3, 3)
    assert mat[0, 1] > 0.0
    assert mat[1, 2] > mat[0, 1]  # higher baseline expression -> larger depletion
    assert np.all(mat[2] == 0.0)  # None target -> empty row
    assert mat[0, 0] == 0.0 and mat[0, 2] == 0.0


def test_build_knockdown_prior_matrix_2d_aligned_rows() -> None:
    # 2-D baseline with one row per perturbation uses each row's own baseline.
    ctrl = np.array([[10.0, 0.0], [0.0, 100.0]])
    mat = build_knockdown_prior_matrix(ctrl, [0, 1], mode="biophysical")
    assert mat.shape == (2, 2)
    assert mat[0, 0] > 0.0 and mat[1, 1] > mat[0, 0]
    assert mat[0, 1] == 0.0 and mat[1, 0] == 0.0


def test_build_knockdown_prior_matrix_2d_misaligned_rows_rejected() -> None:
    # Regression: a 2-D baseline with fewer rows than perturbations used to
    # crash with a raw IndexError (or silently misindex when rows happened
    # to be >= perturbations). It must now raise a clear ValueError.
    ctrl = np.ones((2, 4)) * 10.0
    with pytest.raises(ValueError, match="one baseline row per perturbation"):
        build_knockdown_prior_matrix(ctrl, [0, 1, 2], mode="biophysical")

    with pytest.raises(ValueError, match="one baseline row per perturbation"):
        build_knockdown_prior_matrix(np.ones((3, 4)), [0, 1], mode="biophysical")


def test_build_knockdown_prior_matrix_rejects_higher_dims() -> None:
    with pytest.raises(ValueError, match="1-D or 2-D"):
        build_knockdown_prior_matrix(np.ones((2, 2, 2)), [0, 1], mode="biophysical")


@pytest.mark.parametrize("target_idx", [-1, -3, 3, 99])
def test_build_knockdown_prior_matrix_rejects_out_of_range_targets(target_idx: int) -> None:
    ctrl = np.array([1.0, 2.0, 3.0])
    # Regression: -1 used to silently alias the last gene as the target,
    # corrupting the knockdown-prior column; +out-of-range raised raw IndexError.
    with pytest.raises(ValueError, match="target index .* out of range"):
        build_knockdown_prior_matrix(ctrl, [target_idx], mode="binary")
    with pytest.raises(ValueError, match="target index .* out of range"):
        build_knockdown_prior_matrix(ctrl, [target_idx], mode="biophysical")


@pytest.mark.parametrize("target_gene_idx", [-1, 3, 99])
def test_score_lfc_predictions_rejects_out_of_range_target(target_gene_idx: int) -> None:
    pred = np.array([1.0, 2.0, 3.0])
    obs = np.array([1.0, 2.0, 3.0])
    # Regression: -1 used to silently score the last gene as the target.
    with pytest.raises(ValueError, match="target_gene_idx .* out of range"):
        score_lfc_predictions(pred, obs, target_gene_idx=target_gene_idx)


@pytest.mark.parametrize("target_idx", [1.9, True, "1", float("nan"), -0.5])
def test_build_knockdown_prior_matrix_rejects_noninteger_targets(target_idx) -> None:
    ctrl = np.array([1.0, 2.0, 3.0])
    # Regression: int(t_idx) silently truncated/coerced 1.9, True, "1", and
    # -0.5 into valid gene indices instead of failing at the boundary.
    with pytest.raises(ValueError, match="target index .* must be an integer or None"):
        build_knockdown_prior_matrix(ctrl, [target_idx], mode="binary")


@pytest.mark.parametrize("bad_indices", [None, 123, "x", b"x", {0: 1}])
def test_build_knockdown_prior_matrix_rejects_nonsequence_targets(bad_indices) -> None:
    ctrl = np.array([1.0, 2.0, 3.0])
    # Regression: len(target_indices) crashed with a raw TypeError for
    # None/int, and a string iterated character-by-character.
    with pytest.raises(TypeError, match="target_indices must be a sequence"):
        build_knockdown_prior_matrix(ctrl, bad_indices, mode="binary")  # type: ignore[arg-type]
    # A genuine 1-D integer numpy array still works.
    mat = build_knockdown_prior_matrix(ctrl, np.array([0, 2], dtype=np.int64), mode="binary")
    assert mat.shape == (2, 3) and mat[0, 0] == 1.0 and mat[1, 2] == 1.0


@pytest.mark.parametrize("target_gene_idx", [1.9, True, "1", float("nan")])
def test_score_lfc_predictions_rejects_noninteger_target(target_gene_idx) -> None:
    pred = np.array([1.0, 2.0, 3.0])
    obs = np.array([1.0, 2.0, 3.0])
    # Regression: non-integer targets surfaced as raw NumPy IndexError/TypeError.
    with pytest.raises(ValueError, match="target_gene_idx must be an integer or None"):
        score_lfc_predictions(pred, obs, target_gene_idx=target_gene_idx)


def test_score_lfc_predictions_rejects_misaligned_or_empty_inputs() -> None:
    with pytest.raises(ValueError, match="identical shapes"):
        score_lfc_predictions(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="must be 1-D"):
        score_lfc_predictions(np.array([[1.0], [2.0]]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="non-empty"):
        score_lfc_predictions(np.array([]), np.array([]))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_score_lfc_predictions_rejects_nonfinite_inputs(bad: float) -> None:
    good = np.array([0.1, 0.2, 0.3])
    bad_pred = good.copy()
    bad_pred[1] = bad
    bad_obs = good.copy()
    bad_obs[0] = bad

    # Regression: non-finite values used to poison most metrics to NaN while
    # sign accuracy and precision still returned plausible-looking numbers.
    with pytest.raises(ValueError, match="pred_lfc must contain only finite values"):
        score_lfc_predictions(bad_pred, good)
    with pytest.raises(ValueError, match="obs_delta must contain only finite values"):
        score_lfc_predictions(good, bad_obs)


def test_calibrated_hybrid_predict_rejects_misaligned_or_nonfinite_inputs() -> None:
    model = CalibratedResidualHybrid(
        intercept=0.0,
        mean_shift_weight=1.0,
        wiener_residual_weight=1.0,
        knockdown_target_weight=1.0,
        ridge_alpha=2.0,
        include_knockdown_prior=True,
    )
    good = np.ones(3)

    # Regression: length-1 inputs used to broadcast silently to all genes,
    # and NaN inputs produced NaN predictions without any signal.
    with pytest.raises(ValueError, match="identical shapes"):
        model.predict_lfc(mean_shift=np.array([1.0]), wiener_residual=np.ones((2, 3)))
    with pytest.raises(ValueError, match="identical shapes"):
        model.predict_lfc(mean_shift=np.ones(4), wiener_residual=good)
    with pytest.raises(ValueError, match="mean_shift must contain only finite values"):
        model.predict_lfc(mean_shift=np.full(3, np.nan), wiener_residual=good)
    with pytest.raises(ValueError, match="wiener_residual must contain only finite values"):
        model.predict_lfc(mean_shift=good, wiener_residual=np.full(3, np.inf))
    with pytest.raises(ValueError, match="knockdown_mask must match prediction shape"):
        model.predict_lfc(mean_shift=good, wiener_residual=good, knockdown_mask=np.ones(4))
    with pytest.raises(ValueError, match="knockdown_mask must contain only finite values"):
        model.predict_lfc(
            mean_shift=good, wiener_residual=good, knockdown_mask=np.full(3, np.nan)
        )


def test_calibrated_hybrid_predict_expression_rejects_misaligned_or_nonfinite_control() -> None:
    model = CalibratedResidualHybrid(
        intercept=0.0,
        mean_shift_weight=1.0,
        wiener_residual_weight=1.0,
        knockdown_target_weight=0.0,
        ridge_alpha=2.0,
        include_knockdown_prior=False,
    )
    zeros = np.zeros(3)

    # Regression: a length-1 control used to broadcast silently to every
    # gene, and a NaN control produced a NaN "non-negative" prediction.
    with pytest.raises(ValueError, match="control_expression must match prediction shape"):
        model.predict_expression(
            np.array([5.0]), mean_shift=zeros, wiener_residual=zeros
        )
    with pytest.raises(ValueError, match="control_expression must contain only finite values"):
        model.predict_expression(
            np.full(3, np.nan), mean_shift=zeros, wiener_residual=zeros
        )


def test_calibrated_hybrid_fit_rejects_malformed_scalars() -> None:
    from decimal import Decimal
    from fractions import Fraction

    rng = np.random.default_rng(0)
    obs = rng.normal(size=(3, 4))
    ms = np.zeros(4)
    wr = rng.normal(size=(3, 4))
    kd = np.zeros((3, 4))
    # Regression: fit() checked ridge_alpha with raw np.isfinite/<, so bool
    # (True -> 1.0) and np.complex values silently coerced, Decimal/Fraction
    # crashed with raw ufunc errors, and truthy string/int/None values for
    # include_knockdown_prior changed the fitted model shape silently.
    for bad, typename in [
        (True, "bool"),
        (np.bool_(True), "bool"),
        ("2", "str"),
        (None, "NoneType"),
        ([2.0], "list"),
        (2 + 1j, "complex"),
        (np.complex128(2 + 1j), "complex"),
    ]:
        with pytest.raises(TypeError, match=f"ridge_alpha must be a real numeric value, got {typename}"):
            CalibratedResidualHybrid.fit(
                mean_shifts=ms, wiener_residuals=wr, observed_deltas=obs,
                knockdown_masks=kd, ridge_alpha=bad,
            )
    for bad, typename in [("yes", "str"), (1, "int"), (1.0, "float"), (None, "NoneType"), ([True], "list")]:
        with pytest.raises(TypeError, match=f"include_knockdown_prior must be a bool, got {typename}"):
            CalibratedResidualHybrid.fit(
                mean_shifts=ms, wiener_residuals=wr, observed_deltas=obs,
                knockdown_masks=kd, include_knockdown_prior=bad,
            )
    # Genuine real numerics (incl. Decimal/Fraction) still fit.
    for good in [2.0, Decimal("2"), Fraction(2, 1), np.float64(2.0)]:
        model = CalibratedResidualHybrid.fit(
            mean_shifts=ms, wiener_residuals=wr, observed_deltas=obs,
            knockdown_masks=kd, ridge_alpha=good,
        )
        assert model.ridge_alpha == 2.0


def test_calibrated_hybrid_rejects_malformed_construction() -> None:
    from decimal import Decimal

    base = {
        "intercept": 0.0,
        "mean_shift_weight": 1.0,
        "wiener_residual_weight": 1.0,
        "knockdown_target_weight": 1.0,
        "ridge_alpha": 2.0,
        "include_knockdown_prior": True,
    }
    # Regression: direct construction stored bool/string/complex/NaN
    # weights verbatim (and truthy non-bool flags), so predict_lfc could
    # poison predictions silently despite fit() validating its inputs.
    for name in ("intercept", "mean_shift_weight", "wiener_residual_weight", "knockdown_target_weight", "ridge_alpha"):
        for bad, typename in [
            (True, "bool"),
            (np.bool_(True), "bool"),
            ("0", "str"),
            (None, "NoneType"),
            ([0.0], "list"),
            (1j, "complex"),
            (np.complex128(1j), "complex"),
        ]:
            with pytest.raises(TypeError, match=f"{name} must be a real numeric value, got {typename}"):
                CalibratedResidualHybrid(**{**base, name: bad})
        with pytest.raises(ValueError, match=f"{name} must be finite"):
            CalibratedResidualHybrid(**{**base, name: float("nan")})

    with pytest.raises(ValueError, match="ridge_alpha must be finite and non-negative"):
        CalibratedResidualHybrid(**{**base, "ridge_alpha": -1.0})
    for bad, typename in [("yes", "str"), (1, "int"), (1.0, "float"), (None, "NoneType")]:
        with pytest.raises(TypeError, match=f"include_knockdown_prior must be a bool, got {typename}"):
            CalibratedResidualHybrid(**{**base, "include_knockdown_prior": bad})

    model = CalibratedResidualHybrid(**{**base, "intercept": Decimal("0"), "include_knockdown_prior": np.bool_(True)})
    assert type(model.intercept) is float
    assert model.include_knockdown_prior is True


def test_predict_lfc_rejects_malformed_arrays() -> None:
    hybrid = CalibratedResidualHybrid(
        intercept=0.1, mean_shift_weight=1.0, wiener_residual_weight=1.0,
        knockdown_target_weight=0.5, ridge_alpha=1.0, include_knockdown_prior=True,
    )
    ms = np.array([0.1, -0.2, 0.3])
    wr = np.array([0.05, 0.0, -0.1])
    # Regression: predict_lfc cast bool/string/complex arrays silently via
    # np.asarray(dtype=float64), and ignored malformed knockdown masks when
    # the prior was disabled.
    for _arg, kwargs, match in [
        ("mean_shift", {"mean_shift": np.array([True, False, True]), "wiener_residual": wr}, "mean_shift must be a real numeric array, got dtype bool"),
        ("mean_shift", {"mean_shift": ["1", "2", "3"], "wiener_residual": wr}, "mean_shift must be a real numeric array, got dtype <U1"),
        ("mean_shift", {"mean_shift": np.array([1 + 1j, 0.0, 0.0]), "wiener_residual": wr}, "mean_shift must be real-valued, got complex dtype"),
        ("wiener_residual", {"mean_shift": ms, "wiener_residual": np.array([True, False, True])}, "wiener_residual must be a real numeric array, got dtype bool"),
        ("wiener_residual", {"mean_shift": ms, "wiener_residual": "abc"}, "wiener_residual must be a real numeric array, got str"),
        ("knockdown_mask", {"mean_shift": ms, "wiener_residual": wr, "knockdown_mask": np.array([True, False, True])}, "knockdown_mask must be a real numeric array, got dtype bool"),
        ("knockdown_mask", {"mean_shift": ms, "wiener_residual": wr, "knockdown_mask": np.array([1 + 1j, 0.0, 0.0])}, "knockdown_mask must be real-valued, got complex dtype"),
    ]:
        with pytest.raises(TypeError, match=match):
            hybrid.predict_lfc(**kwargs)
    no_prior = CalibratedResidualHybrid(
        intercept=0.1, mean_shift_weight=1.0, wiener_residual_weight=1.0,
        knockdown_target_weight=0.5, ridge_alpha=1.0, include_knockdown_prior=False,
    )
    with pytest.raises(TypeError, match="knockdown_mask must be a real numeric array, got dtype bool"):
        no_prior.predict_lfc(mean_shift=ms, wiener_residual=wr, knockdown_mask=np.array([True, False, True]))
    # Genuine numeric lists still predict.
    out = hybrid.predict_lfc(mean_shift=[0.1, -0.2, 0.3], wiener_residual=[0.05, 0.0, -0.1])
    assert np.allclose(out, [0.25, -0.1, 0.3])


def test_scoring_and_loo_reject_malformed_arrays() -> None:
    # Regression: score_lfc_predictions cast bool/string/complex arrays
    # silently, and evaluate_leave_one_out_hybrid crashed raw on .ndim access
    # for non-array inputs before fit()'s guards could run.
    pred = np.linspace(-1, 1, 60)
    obs = pred * 0.9
    for bad in [np.array([True] * 60), ["1"] * 60, np.array([1 + 1j] * 60), np.array(["1"] * 60, dtype=object)]:
        with pytest.raises(TypeError):
            score_lfc_predictions(bad, obs)
        with pytest.raises(TypeError):
            score_lfc_predictions(pred, bad)
    # Genuine numeric lists still score.
    assert score_lfc_predictions(list(pred), list(obs))["pearson_delta"] == pytest.approx(1.0)

    o = np.zeros((3, 60))
    o[:] = obs
    wr = np.zeros((3, 60))
    with pytest.raises(TypeError, match="observed_deltas must be a real numeric array"):
        evaluate_leave_one_out_hybrid(mean_shifts=np.zeros(60), wiener_residuals=wr, observed_deltas=np.array([[True] * 60] * 3))
    with pytest.raises(TypeError, match="wiener_residuals must be a real numeric array"):
        evaluate_leave_one_out_hybrid(mean_shifts=np.zeros(60), wiener_residuals=np.array([[True] * 60] * 3), observed_deltas=o)
    with pytest.raises(TypeError, match="mean_shifts must be a real numeric array"):
        evaluate_leave_one_out_hybrid(mean_shifts=["1"] * 60, wiener_residuals=wr, observed_deltas=o)
    with pytest.raises(TypeError, match="knockdown_masks must be real-valued, got complex dtype"):
        evaluate_leave_one_out_hybrid(mean_shifts=np.zeros(60), wiener_residuals=wr, observed_deltas=o, knockdown_masks=np.array([[1 + 1j] * 60] * 3))
    preds, models = evaluate_leave_one_out_hybrid(mean_shifts=list(np.zeros(60)), wiener_residuals=wr.tolist(), observed_deltas=o.tolist(), knockdown_masks=None, include_knockdown_prior=False)
    assert preds.shape == (3, 60) and len(models) == 3


def test_calibration_entry_points_reject_malformed_arrays() -> None:
    # Regression: fit/safe_pearson/build_knockdown_prior_matrix/predict_expression
    # cast bool/string/complex arrays silently, and fit crashed raw on lists.
    good = np.array([1.0, 2.0, 3.0])
    for _name, arr in [("bool", np.array([True, False, True])), ("str", ["1", "2", "3"]), ("complex", np.array([1 + 1j, 0.0, 0.0]))]:
        with pytest.raises(TypeError):
            safe_pearson(arr, good)
        with pytest.raises(TypeError):
            build_knockdown_prior_matrix(arr, [0], mode="binary")
        hybrid = CalibratedResidualHybrid(intercept=0.0, mean_shift_weight=1.0, wiener_residual_weight=1.0, knockdown_target_weight=0.0, ridge_alpha=1.0, include_knockdown_prior=False)
        with pytest.raises(TypeError):
            hybrid.predict_expression(arr, mean_shift=np.zeros(3), wiener_residual=np.zeros(3))
    obs = np.zeros((2, 3))
    bad2 = np.array([[True, False, True]] * 2)
    with pytest.raises(TypeError, match="observed_deltas must be a real numeric array"):
        CalibratedResidualHybrid.fit(mean_shifts=np.zeros((2, 3)), wiener_residuals=np.zeros((2, 3)), observed_deltas=bad2, knockdown_masks=np.zeros((2, 3)))
    with pytest.raises(TypeError, match="wiener_residuals must be a real numeric array"):
        CalibratedResidualHybrid.fit(mean_shifts=np.zeros((2, 3)), wiener_residuals=bad2, observed_deltas=obs, knockdown_masks=np.zeros((2, 3)))
    with pytest.raises(TypeError, match="knockdown_masks must be a real numeric array"):
        CalibratedResidualHybrid.fit(mean_shifts=np.zeros((2, 3)), wiener_residuals=np.zeros((2, 3)), observed_deltas=obs, knockdown_masks=bad2)
    with pytest.raises(TypeError, match="mean_shifts must be a real numeric array"):
        CalibratedResidualHybrid.fit(mean_shifts=[["1", "2", "3"]] * 2, wiener_residuals=np.zeros((2, 3)), observed_deltas=obs, knockdown_masks=np.zeros((2, 3)))
    with pytest.raises(ValueError, match="control_expression must contain only finite values"):
        build_knockdown_prior_matrix(np.array([np.nan, 1.0, 2.0]), [0], mode="binary")
    # Genuine numeric lists now fit through the shared validator.
    model = CalibratedResidualHybrid.fit(mean_shifts=[[0.0, 0.0, 0.0]] * 2, wiener_residuals=[[0.0, 0.0, 0.0]] * 2, observed_deltas=[[0.1, 0.2, 0.3], [0.0, 0.1, -0.1]], knockdown_masks=[[0.0, 0.0, 0.0]] * 2)
    assert model.ridge_alpha == 2.0


def test_safe_pearson_rejects_mismatched_or_nonfinite_inputs() -> None:
    # Regression: public safe_pearson silently returned NaN for non-finite
    # inputs and raised a raw NumPy shape error for mismatched inputs.
    with pytest.raises(ValueError, match="pearson inputs must have identical shapes"):
        safe_pearson(np.arange(3.0), np.arange(4.0))
    with pytest.raises(ValueError, match="pearson first input must contain only finite values"):
        safe_pearson(np.array([np.nan, 1.0, 2.0]), np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="pearson second input must contain only finite values"):
        safe_pearson(np.array([1.0, 2.0, 3.0]), np.array([np.inf, 2.0, 3.0]))
    assert safe_pearson(np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 6.0])) == pytest.approx(1.0)


def test_evaluate_leave_one_out_hybrid_rejects_non_2d_observed() -> None:
    # Regression: 1-D observed_deltas used to surface as a confusing
    # boolean-index IndexError instead of a clear shape error.
    with pytest.raises(ValueError, match="observed_deltas must be 2-D"):
        evaluate_leave_one_out_hybrid(
            mean_shifts=np.zeros(4),
            wiener_residuals=np.zeros((3, 4)),
            observed_deltas=np.zeros(4),
        )


def test_calibrated_hybrid_fit_rejects_misaligned_shapes() -> None:
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(3, 4))
    wiener = rng.normal(size=(3, 4))
    kd = np.zeros((3, 4))

    # Regression: a transposed 2-D mean_shifts matrix has the same element
    # count and used to fit successfully on scrambled gene pairings.
    with pytest.raises(ValueError, match="2-D mean_shifts must match observed_deltas shape"):
        CalibratedResidualHybrid.fit(
            mean_shifts=rng.normal(size=(4, 3)),
            wiener_residuals=wiener,
            observed_deltas=obs,
            knockdown_masks=kd,
        )
    with pytest.raises(ValueError, match="1-D mean_shifts must have one entry per gene"):
        CalibratedResidualHybrid.fit(
            mean_shifts=rng.normal(size=5),
            wiener_residuals=wiener,
            observed_deltas=obs,
            knockdown_masks=kd,
        )
    with pytest.raises(ValueError, match="wiener_residuals must match observed_deltas shape"):
        CalibratedResidualHybrid.fit(
            mean_shifts=rng.normal(size=(3, 4)),
            wiener_residuals=rng.normal(size=(4, 4)),
            observed_deltas=obs,
            knockdown_masks=kd,
        )
    with pytest.raises(ValueError, match="knockdown_masks must match observed_deltas shape"):
        CalibratedResidualHybrid.fit(
            mean_shifts=rng.normal(size=(3, 4)),
            wiener_residuals=wiener,
            observed_deltas=obs,
            knockdown_masks=np.zeros((3, 5)),
        )


@pytest.mark.parametrize("ridge_alpha", [float("nan"), float("inf"), float("-inf"), -1.0])
def test_calibrated_hybrid_rejects_invalid_ridge_alpha(ridge_alpha: float) -> None:
    rng = np.random.default_rng(0)
    ms = rng.normal(size=(4, 5)).astype(np.float32)
    wr = rng.normal(size=(4, 5)).astype(np.float32)
    y = (ms + 0.5 * wr).astype(np.float32)
    kd = np.eye(4, 5, dtype=np.float32)
    # Regression: NaN alpha used to silently produce an all-NaN model.
    with pytest.raises(ValueError, match="ridge_alpha must be finite and non-negative"):
        CalibratedResidualHybrid.fit(
            mean_shifts=ms,
            wiener_residuals=wr,
            observed_deltas=y,
            knockdown_masks=kd,
            ridge_alpha=ridge_alpha,
        )


def test_calibrated_hybrid_rejects_empty_or_nonfinite_fit_inputs() -> None:
    zeros = np.zeros((4, 5), dtype=np.float32)
    empty = np.zeros((0, 5), dtype=np.float32)

    # Regression: empty fit inputs used to return an all-NaN model.
    with pytest.raises(ValueError, match="must be non-empty"):
        CalibratedResidualHybrid.fit(
            mean_shifts=empty,
            wiener_residuals=empty,
            observed_deltas=empty,
            include_knockdown_prior=False,
        )

    # Regression: NaN training values used to poison every coefficient.
    with pytest.raises(ValueError, match="mean_shifts must contain only finite values"):
        CalibratedResidualHybrid.fit(
            mean_shifts=np.full((4, 5), np.nan, dtype=np.float32),
            wiener_residuals=zeros,
            observed_deltas=zeros,
            include_knockdown_prior=False,
        )
    with pytest.raises(ValueError, match="wiener_residuals must contain only finite values"):
        CalibratedResidualHybrid.fit(
            mean_shifts=zeros,
            wiener_residuals=np.full((4, 5), np.inf, dtype=np.float32),
            observed_deltas=zeros,
            include_knockdown_prior=False,
        )
    with pytest.raises(ValueError, match="observed_deltas must contain only finite values"):
        CalibratedResidualHybrid.fit(
            mean_shifts=zeros,
            wiener_residuals=zeros,
            observed_deltas=np.full((4, 5), np.nan, dtype=np.float32),
            include_knockdown_prior=False,
        )
