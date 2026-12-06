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
) -> Tuple[np.ndarray, Tuple[CalibratedResidualHybrid, ...]]:
    """Run strictly Out-of-Fold (Leave-One-Perturbation-Out) hybrid calibration."""
    n_perts = observed_deltas.shape[0]
    if n_perts < 2:
        raise ValueError("Need at least 2 perturbations for Leave-One-Out evaluation")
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
            wiener_residuals=wiener_residuals[tr_mask],
            observed_deltas=observed_deltas[tr_mask],
            knockdown_masks=kd_tr,
            ridge_alpha=ridge_alpha,
            include_knockdown_prior=include_knockdown_prior,
        )
        preds[te_idx] = model.predict_lfc(
            mean_shift=ms_te,
            wiener_residual=wiener_residuals[te_idx],
            knockdown_mask=kd_te,
        )
        models.append(model)
    return preds, tuple(models)
