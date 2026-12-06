"""Scale-normalized linear calibration, leave-one-out CV, and expression metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .assets import compute_biophysical_kd_delta


def build_knockdown_prior_matrix(
    control_expression: np.ndarray,
    target_indices: Sequence[Optional[int]],
    *,
    mode: str = "biophysical",
    remaining_fraction: float = 0.20,
) -> np.ndarray:
    """Construct target-locus prior matrix [n_perts, n_genes] for knockdown calibration.

    ``mode='biophysical'`` weights each target by its positive CP10k depletion magnitude
    ``|log1p(alpha * expm1(x0)) - x0|``, so a ridge weight near ``-1.0`` preserves both
    fractional attenuation on low-expression targets and log-space saturation on high targets.
    ``mode='binary'`` uses a flat ``1.0`` indicator at each target locus.
    """
    ctrl = np.asarray(control_expression, dtype=np.float64)
    n_genes = ctrl.shape[-1]
    n_perts = len(target_indices)
    mat = np.zeros((n_perts, n_genes), dtype=np.float32)
    if mode not in ("biophysical", "binary"):
        raise ValueError(f"Unsupported knockdown prior mode {mode!r}; expected 'biophysical' or 'binary'")

    for row_i, t_idx in enumerate(target_indices):
        if t_idx is None:
            continue
        if mode == "binary":
            mat[row_i, int(t_idx)] = 1.0
        else:
            x0 = float(ctrl[row_i, int(t_idx)] if ctrl.ndim == 2 else ctrl[int(t_idx)])
            mat[row_i, int(t_idx)] = float(abs(compute_biophysical_kd_delta(x0, remaining_fraction=remaining_fraction)))
    return mat


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Pearson correlation safely, returning 0.0 on zero-variance arrays."""
    af = np.asarray(a, dtype=np.float64)
    bf = np.asarray(b, dtype=np.float64)
    if af.size < 2 or bf.size < 2:
        return 0.0
    ac = af - af.mean()
    bc = bf - bf.mean()
    denom = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(ac, bc) / denom, -1.0, 1.0))


def score_lfc_predictions(
    pred_lfc: np.ndarray,
    obs_delta: np.ndarray,
    target_gene_idx: Optional[int] = None,
) -> Dict[str, float]:
    """Compute whole-panel Pearson, Top-50/200 DEG Pearson, sign acc, Prec@50, and RMSE."""
    p = np.asarray(pred_lfc, dtype=np.float64)
    y = np.asarray(obs_delta, dtype=np.float64)
    rmse = float(np.sqrt(np.mean((p - y) ** 2)))
    pearson_all = safe_pearson(p, y)

    k50 = min(50, y.size)
    true_top50_idx = np.argsort(np.abs(y))[::-1][:k50]
    pred_top50_idx = np.argsort(np.abs(p))[::-1][:k50]
    deg50_pearson = safe_pearson(p[true_top50_idx], y[true_top50_idx])
    if target_gene_idx is not None:
        excl_idx = np.array([int(i) for i in true_top50_idx if int(i) != int(target_gene_idx)], dtype=np.int64)
        deg50_pearson_excl_target = safe_pearson(p[excl_idx], y[excl_idx])
    else:
        deg50_pearson_excl_target = deg50_pearson
    deg50_sign_acc = float(np.mean(np.sign(p[true_top50_idx]) == np.sign(y[true_top50_idx])))
    precision_at_50 = float(len(set(true_top50_idx.tolist()) & set(pred_top50_idx.tolist())) / k50)

    k200 = min(200, y.size)
    true_top200_idx = np.argsort(np.abs(y))[::-1][:k200]
    deg200_pearson = safe_pearson(p[true_top200_idx], y[true_top200_idx])

    target_pred = float(p[target_gene_idx]) if target_gene_idx is not None else float("nan")
    target_true = float(y[target_gene_idx]) if target_gene_idx is not None else float("nan")

    return {
        "pearson_delta": round(pearson_all, 6),
        "deg50_pearson": round(deg50_pearson, 6),
        "deg50_pearson_excl_target": round(deg50_pearson_excl_target, 6),
        "deg200_pearson": round(deg200_pearson, 6),
        "deg50_sign_acc": round(deg50_sign_acc, 6),
        "precision_at_50": round(precision_at_50, 6),
        "rmse": round(rmse, 6),
        "target_gene_pred_lfc": round(target_pred, 6),
        "target_gene_true_lfc": round(target_true, 6),
    }


def paired_bootstrap_ci(
    values_a: Sequence[float],
    values_b: Optional[Sequence[float]] = None,
    *,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute percentile bootstrap CI for mean(a) or paired difference mean(a - b)."""
    a = np.asarray(values_a, dtype=np.float64)
    if values_b is not None:
        b = np.asarray(values_b, dtype=np.float64)
        if a.shape != b.shape:
            raise ValueError(f"Paired arrays must match in shape, got {a.shape} vs {b.shape}")
        diff = a - b
        wins = int(np.sum(a > b))
    else:
        diff = a
        wins = None
    valid = diff[np.isfinite(diff)]
    n = int(valid.size)
    if n == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0, "n_boot": 0}
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = valid[idx].mean(axis=1)
    lo_q = 100.0 * (float(alpha) / 2.0)
    hi_q = 100.0 * (1.0 - float(alpha) / 2.0)
    out: Dict[str, Any] = {
        "mean": round(float(np.mean(valid)), 6),
        "ci_low": round(float(np.percentile(boot_means, lo_q)), 6),
        "ci_high": round(float(np.percentile(boot_means, hi_q)), 6),
        "n": n,
        "n_boot": int(n_boot),
    }
    if wins is not None:
        out["wins"] = wins
    return out


@dataclass(frozen=True)
class CalibratedResidualHybrid:
    """Scale-normalized ridge calibrator combining mean_shift, Wiener residual, and KD prior."""

    intercept: float
    mean_shift_weight: float
    wiener_residual_weight: float
    knockdown_target_weight: float
    ridge_alpha: float
    include_knockdown_prior: bool

    @classmethod
    def fit(
        cls,
        *,
        mean_shifts: np.ndarray,
        wiener_residuals: np.ndarray,
        observed_deltas: np.ndarray,
        knockdown_masks: Optional[np.ndarray] = None,
        ridge_alpha: float = 2.0,
        include_knockdown_prior: bool = True,
    ) -> "CalibratedResidualHybrid":
        """Fit strictly on held-in perturbations with column-norm-scaled ridge penalty."""
        n_rows, n_genes = observed_deltas.shape
        ms_mat = np.broadcast_to(mean_shifts[None, :], (n_rows, n_genes)) if mean_shifts.ndim == 1 else mean_shifts
        cols: List[np.ndarray] = [
            np.ones(n_rows * n_genes, dtype=np.float64),
            ms_mat.reshape(-1).astype(np.float64),
            wiener_residuals.reshape(-1).astype(np.float64),
        ]
        if include_knockdown_prior:
            if knockdown_masks is None:
                raise ValueError("knockdown_masks is required when include_knockdown_prior=True")
            cols.append(knockdown_masks.reshape(-1).astype(np.float64))

        X = np.column_stack(cols)
        y = observed_deltas.reshape(-1).astype(np.float64)
        col_norm = np.sqrt(np.mean(X ** 2, axis=0))
        P = np.diag(float(ridge_alpha) * (col_norm ** 2 + 1e-6))
        P[0, 0] = 1e-4
        beta = np.linalg.solve(X.T @ X + P, X.T @ y)

        return cls(
            intercept=float(beta[0]),
            mean_shift_weight=float(beta[1]),
            wiener_residual_weight=float(beta[2]),
            knockdown_target_weight=float(beta[3]) if include_knockdown_prior else 0.0,
            ridge_alpha=float(ridge_alpha),
            include_knockdown_prior=bool(include_knockdown_prior),
        )

    def predict_lfc(
        self,
        *,
        mean_shift: np.ndarray,
        wiener_residual: np.ndarray,
        knockdown_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict calibrated log-fold change relative to baseline control."""
        out = (
            self.intercept
            + self.mean_shift_weight * np.asarray(mean_shift, dtype=np.float64)
            + self.wiener_residual_weight * np.asarray(wiener_residual, dtype=np.float64)
        )
        if self.include_knockdown_prior and knockdown_mask is not None:
            out = out + self.knockdown_target_weight * np.asarray(knockdown_mask, dtype=np.float64)
        return out.astype(np.float32)

    def predict_expression(
        self,
        control_expression: np.ndarray,
        *,
        mean_shift: np.ndarray,
        wiener_residual: np.ndarray,
        knockdown_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict calibrated non-negative post-perturbation expression."""
        ctrl = np.asarray(control_expression, dtype=np.float32)
        lfc = self.predict_lfc(
            mean_shift=mean_shift,
            wiener_residual=wiener_residual,
            knockdown_mask=knockdown_mask,
        )
        return np.maximum(0.0, ctrl + lfc).astype(np.float32)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_leave_one_out_hybrid(
    *,
    mean_shifts: np.ndarray,
    wiener_residuals: np.ndarray,
    observed_deltas: np.ndarray,
    knockdown_masks: Optional[np.ndarray] = None,
    ridge_alpha: float = 2.0,
    include_knockdown_prior: bool = True,
    manifold_denoiser: Optional["ManifoldWienerDenoiser"] = None,
    manifold_blend: float = 0.5,
) -> Tuple[np.ndarray, Tuple[CalibratedResidualHybrid, ...]]:
    """Run strictly Out-of-Fold (Leave-One-Perturbation-Out) hybrid calibration."""
    n_perts = observed_deltas.shape[0]
    if n_perts < 2:
        raise ValueError("Need at least 2 perturbations for Leave-One-Out evaluation")
    eff_residuals = (
        manifold_denoiser.denoise(wiener_residuals, blend=manifold_blend)
        if manifold_denoiser is not None
        else wiener_residuals
    )
    preds = np.zeros_like(observed_deltas, dtype=np.float32)
    models: List[CalibratedResidualHybrid] = []
    for te_idx in range(n_perts):
        tr_mask = np.ones(n_perts, dtype=bool)
        tr_mask[te_idx] = False
        ms_tr = mean_shifts[tr_mask] if mean_shifts.ndim == 2 else mean_shifts
        ms_te = mean_shifts[te_idx] if mean_shifts.ndim == 2 else mean_shifts
        kd_tr = knockdown_masks[tr_mask] if knockdown_masks is not None else None
        kd_te = knockdown_masks[te_idx] if knockdown_masks is not None else None
        model = CalibratedResidualHybrid.fit(
            mean_shifts=ms_tr,
            wiener_residuals=eff_residuals[tr_mask],
            observed_deltas=observed_deltas[tr_mask],
            knockdown_masks=kd_tr,
            ridge_alpha=ridge_alpha,
            include_knockdown_prior=include_knockdown_prior,
        )
        preds[te_idx] = model.predict_lfc(
            mean_shift=ms_te,
            wiener_residual=eff_residuals[te_idx],
            knockdown_mask=kd_te,
        )
        models.append(model)
    return preds, tuple(models)


R_KCAL_MOL_K = 1.98720425864083e-3


@dataclass(frozen=True)
class ManifoldWienerDenoiser:
    """Cross-context orthogonal gene-eigenmanifold Wiener filter ``C(C + eta I)^-1``.

    Fit strictly on non-target/reference perturbation deltas to suppress incoherent
    residual decoding noise along biological co-expression modes without target leakage.
    """

    components: np.ndarray
    mode_filter: np.ndarray
    n_genes: int
    n_components: int
    eta: float
    ridge_cov: float

    @classmethod
    def fit(
        cls,
        reference_deltas: np.ndarray,
        *,
        n_components: int = 128,
        eta: float = 0.1,
        ridge_cov: float = 0.05,
    ) -> "ManifoldWienerDenoiser":
        """Learn orthogonal perturbation eigenmodes and covariance Wiener shrinkage weights."""
        deltas = np.asarray(reference_deltas, dtype=np.float64)
        if deltas.ndim != 2 or deltas.shape[0] < 2 or deltas.shape[1] < 1:
            raise ValueError(f"reference_deltas must be 2D with >=2 rows, got shape {deltas.shape}")
        if int(n_components) < 1:
            raise ValueError("n_components must be >= 1")
        if float(eta) < 0.0 or float(ridge_cov) < 0.0:
            raise ValueError("eta and ridge_cov must be non-negative")

        n_genes = int(deltas.shape[1])
        centered = deltas - deltas.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        k = min(int(n_components), int(vt.shape[0]))
        v_mat = vt[:k, :]

        proj = centered @ v_mat.T
        cov = np.atleast_2d(np.cov(proj.T)) + float(ridge_cov) * np.eye(k, dtype=np.float64)
        evals, evecs = np.linalg.eigh(cov)
        evals = np.maximum(evals, 0.0)
        shrink = evals / np.maximum(evals + float(eta), 1e-12)
        mode_filter = (evecs * shrink[None, :]) @ evecs.T
        return cls(
            components=v_mat.astype(np.float32),
            mode_filter=mode_filter.astype(np.float32),
            n_genes=n_genes,
            n_components=k,
            eta=float(eta),
            ridge_cov=float(ridge_cov),
        )

    def denoise(self, wiener_residuals: np.ndarray, *, blend: float = 0.5) -> np.ndarray:
        """Apply convex blend ``(1 - blend) * W + blend * W V^T F V`` to 1D or 2D residuals."""
        b = float(blend)
        if not (0.0 <= b <= 1.0):
            raise ValueError(f"blend must lie in [0.0, 1.0], got {b}")
        arr = np.asarray(wiener_residuals, dtype=np.float64)
        was_1d = arr.ndim == 1
        if was_1d:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self.n_genes:
            raise ValueError(f"Expected residuals with width {self.n_genes}, got shape {arr.shape}")
        if b == 0.0:
            out = arr.astype(np.float32, copy=True)
            return out[0] if was_1d else out

        v64 = self.components.astype(np.float64)
        f64 = self.mode_filter.astype(np.float64)
        filtered = ((arr @ v64.T) @ f64) @ v64
        out = ((1.0 - b) * arr + b * filtered).astype(np.float32)
        return out[0] if was_1d else out


@dataclass(frozen=True)
class ContextPoly2ResidualCalibrator:
    """Closed-form degree-2 polynomial kernel ridge calibrator ``(1 + gamma <x,y>)^2``."""

    feature_mean: np.ndarray
    feature_std: np.ndarray
    train_features_norm: np.ndarray
    dual_weights: np.ndarray
    gamma: float
    ridge_alpha: float
    loo_mse: float

    @staticmethod
    def _kernel(X1: np.ndarray, X2: np.ndarray, gamma: float) -> np.ndarray:
        return (1.0 + float(gamma) * (X1 @ X2.T)) ** 2

    @classmethod
    def fit_loo(
        cls,
        *,
        features: np.ndarray,
        residuals: np.ndarray,
        gammas: Sequence[float] = (0.05, 0.2, 0.5, 1.0, 2.0, 5.0),
        alphas: Sequence[float] = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0),
    ) -> "ContextPoly2ResidualCalibrator":
        """Fit dual weights with exact Rifkin-Lippert closed-form analytical LOO selection."""
        X = np.asarray(features, dtype=np.float64)
        R = np.asarray(residuals, dtype=np.float64)
        if X.ndim != 2 or R.ndim != 2 or X.shape[0] != R.shape[0] or X.shape[0] < 3:
            raise ValueError(f"Incompatible shapes for fit_loo: features={X.shape}, residuals={R.shape}")
        mu = X.mean(axis=0)
        sd = np.maximum(X.std(axis=0), 1e-6)
        scale = np.sqrt(float(X.shape[1]))
        Z = ((X - mu) / sd) / scale
        n = Z.shape[0]
        eye = np.eye(n, dtype=np.float64)

        best_mse = float("inf")
        best_state: Optional[Tuple[float, float, np.ndarray]] = None
        gram = Z @ Z.T
        for g in gammas:
            K = (1.0 + float(g) * gram) ** 2
            for a in alphas:
                inv_k = np.linalg.inv(K + float(a) * eye)
                dual = inv_k @ R
                loo_err = dual / np.maximum(np.diag(inv_k)[:, None], 1e-12)
                mse = float(np.mean(loo_err ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_state = (float(g), float(a), dual)
        assert best_state is not None
        return cls(
            feature_mean=mu,
            feature_std=sd,
            train_features_norm=Z,
            dual_weights=best_state[2],
            gamma=best_state[0],
            ridge_alpha=best_state[1],
            loo_mse=best_mse,
        )

    def predict_residual(self, features: np.ndarray) -> np.ndarray:
        """Predict bilinear/quadratic residual correction for new perturbation+context vectors."""
        X = np.asarray(features, dtype=np.float64)
        was_1d = X.ndim == 1
        if was_1d:
            X = X[None, :]
        if X.ndim != 2 or X.shape[1] != self.feature_mean.size:
            raise ValueError(f"Expected feature width {self.feature_mean.size}, got {X.shape}")
        Z = ((X - self.feature_mean) / self.feature_std) / np.sqrt(float(self.feature_mean.size))
        K = self._kernel(Z, self.train_features_norm, self.gamma)
        out = (K @ self.dual_weights).astype(np.float32)
        return out[0] if was_1d else out

    def predict_lfc(self, base_predictions: np.ndarray, features: np.ndarray) -> np.ndarray:
        """Add predicted quadratic context residual onto a base prediction matrix or vector."""
        return (np.asarray(base_predictions, dtype=np.float32) + self.predict_residual(features)).astype(np.float32)


def delta_g_to_kd_um(delta_g_kcal: float, *, temp_k: float = 298.15) -> float:
    """Convert binding free energy (kcal/mol, 1M standard state) to Kd in micromolar."""
    if float(temp_k) <= 0.0:
        raise ValueError("temp_k must be positive")
    rt = R_KCAL_MOL_K * float(temp_k)
    return float(1e6 * np.exp(float(delta_g_kcal) / rt))


def hill_fractional_occupancy(
    concentration_um: float,
    kd_um: float,
    *,
    hill_n: float = 1.0,
) -> float:
    """Compute fractional target binding occupancy ``[L]^n / ([L]^n + Kd^n)``."""
    conc = float(concentration_um)
    kd = float(kd_um)
    n_h = float(hill_n)
    if conc < 0.0 or kd <= 0.0 or n_h <= 0.0:
        raise ValueError("Require concentration_um >= 0, kd_um > 0, and hill_n > 0")
    if conc == 0.0:
        return 0.0
    ratio = (conc / kd) ** n_h
    return float(ratio / (1.0 + ratio))


def scale_delta_by_affinity(
    control_expression: np.ndarray,
    saturated_delta: np.ndarray,
    *,
    concentration_um: float,
    kd_um: float,
    hill_n: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Scale saturated perturbation LFC by thermodynamic target occupancy and clamp expression >= 0."""
    ctrl = np.asarray(control_expression, dtype=np.float32)
    delta = np.asarray(saturated_delta, dtype=np.float32)
    if ctrl.shape != delta.shape:
        raise ValueError(f"Shape mismatch between control {ctrl.shape} and delta {delta.shape}")
    theta = hill_fractional_occupancy(concentration_um, kd_um, hill_n=hill_n)
    pred_lfc = (theta * delta).astype(np.float32)
    pred_expr = np.maximum(0.0, ctrl + pred_lfc).astype(np.float32)
    return pred_lfc, pred_expr
