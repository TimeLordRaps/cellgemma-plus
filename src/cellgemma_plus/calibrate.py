"""Scale-normalized linear calibration, leave-one-out CV, and expression metrics."""

from __future__ import annotations

import math
import numbers
from dataclasses import asdict, dataclass
from decimal import Decimal
from typing import Any
from collections.abc import Sequence

import numpy as np

from .assets import compute_biophysical_kd_delta


def _require_real_array(value: Any, label: str) -> np.ndarray:
    """Return ``value`` as a float64 array, rejecting bool/string/complex inputs."""
    if isinstance(value, (str, bytes)) or value is None:
        raise TypeError(f"{label} must be a real numeric array, got {type(value).__name__}")
    try:
        arr = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{label} must be a real numeric array, got {type(value).__name__}") from exc
    if arr.dtype == object:
        flat = arr.reshape(-1)
        if flat.size and all(
            isinstance(v, (numbers.Real, Decimal)) and not isinstance(v, (bool, np.bool_))
            for v in flat
        ):
            arr = np.array([float(v) for v in flat], dtype=np.float64).reshape(arr.shape)
        else:
            raise TypeError(f"{label} must be real-valued, got complex/object values")
    elif np.issubdtype(arr.dtype, np.complexfloating):
        raise TypeError(f"{label} must be real-valued, got complex dtype")
    if np.issubdtype(arr.dtype, np.bool_) or not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"{label} must be a real numeric array, got dtype {arr.dtype}")
    return arr.astype(np.float64, copy=False)


def build_knockdown_prior_matrix(
    control_expression: np.ndarray,
    target_indices: Sequence[int | None],
    *,
    mode: str = "biophysical",
    remaining_fraction: float = 0.20,
) -> np.ndarray:
    """Construct target-locus prior matrix [n_perts, n_genes] for knockdown calibration.

    ``mode='biophysical'`` weights each target by its positive CP10k depletion magnitude
    ``|log1p(alpha * expm1(x0)) - x0|``, so a ridge weight near ``-1.0`` preserves both
    fractional attenuation on low-expression targets and log-space saturation on high targets.
    ``mode='binary'`` uses a flat ``1.0`` indicator at each target locus.

    ``control_expression`` may be 1-D (one baseline vector shared by all
    perturbations) or 2-D with one baseline row per perturbation. A 2-D array
    whose row count differs from ``len(target_indices)`` is rejected rather
    than silently misindexed.
    """
    ctrl = _require_real_array(control_expression, "control_expression")
    if not np.all(np.isfinite(ctrl)):
        raise ValueError("control_expression must contain only finite values")
    if ctrl.ndim not in (1, 2):
        raise ValueError(
            f"control_expression must be 1-D or 2-D, got shape {ctrl.shape}"
        )
    n_genes = ctrl.shape[-1]
    if isinstance(target_indices, (str, bytes, np.ndarray)):
        if isinstance(target_indices, np.ndarray) and target_indices.ndim == 1:
            target_indices = target_indices.tolist()
        else:
            raise TypeError(
                "target_indices must be a sequence of integer/None values, got "
                f"{type(target_indices).__name__}"
            )
    elif not isinstance(target_indices, Sequence):
        raise TypeError(
            "target_indices must be a sequence of integer/None values, got "
            f"{type(target_indices).__name__}"
        )
    n_perts = len(target_indices)
    if ctrl.ndim == 2 and ctrl.shape[0] != n_perts:
        raise ValueError(
            "2-D control_expression must have one baseline row per perturbation "
            f"(rows={ctrl.shape[0]}, perturbations={n_perts}); pass a 1-D baseline "
            "vector to share one control across perturbations"
        )
    mat = np.zeros((n_perts, n_genes), dtype=np.float32)
    if mode not in ("biophysical", "binary"):
        raise ValueError(f"Unsupported knockdown prior mode {mode!r}; expected 'biophysical' or 'binary'")

    for row_i, t_idx in enumerate(target_indices):
        if t_idx is None:
            continue
        if isinstance(t_idx, bool) or not isinstance(t_idx, (int, np.integer)):
            raise ValueError(
                f"target index at row {row_i} must be an integer or None, got {t_idx!r}"
            )
        if not (0 <= int(t_idx) < n_genes):
            raise ValueError(
                f"target index {t_idx} out of range for {n_genes} genes at row {row_i}"
            )
        if mode == "binary":
            mat[row_i, int(t_idx)] = 1.0
        else:
            x0 = float(ctrl[row_i, int(t_idx)] if ctrl.ndim == 2 else ctrl[int(t_idx)])
            mat[row_i, int(t_idx)] = float(abs(compute_biophysical_kd_delta(x0, remaining_fraction=remaining_fraction)))
    return mat


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Pearson correlation safely, returning 0.0 on zero-variance arrays."""
    af = _require_real_array(a, "pearson first input")
    bf = _require_real_array(b, "pearson second input")
    if af.shape != bf.shape:
        raise ValueError(f"pearson inputs must have identical shapes, got {af.shape} and {bf.shape}")
    if not np.all(np.isfinite(af)):
        raise ValueError("pearson first input must contain only finite values")
    if not np.all(np.isfinite(bf)):
        raise ValueError("pearson second input must contain only finite values")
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
    target_gene_idx: int | None = None,
) -> dict[str, float]:
    """Compute whole-panel Pearson, Top-50/200 DEG Pearson, sign acc, Prec@50, and RMSE."""
    p = _require_real_array(pred_lfc, "pred_lfc")
    y = _require_real_array(obs_delta, "obs_delta")
    if p.ndim != 1 or y.ndim != 1:
        raise ValueError(f"pred_lfc and obs_delta must be 1-D, got shapes {p.shape} and {y.shape}")
    if p.shape != y.shape:
        raise ValueError(f"pred_lfc and obs_delta must have identical shapes, got {p.shape} and {y.shape}")
    if p.size == 0:
        raise ValueError("pred_lfc and obs_delta must be non-empty")
    if not np.all(np.isfinite(p)):
        raise ValueError("pred_lfc must contain only finite values")
    if not np.all(np.isfinite(y)):
        raise ValueError("obs_delta must contain only finite values")
    if target_gene_idx is not None:
        if isinstance(target_gene_idx, bool) or not isinstance(
            target_gene_idx, (int, np.integer)
        ):
            raise ValueError(
                f"target_gene_idx must be an integer or None, got {target_gene_idx!r}"
            )
        if not (0 <= int(target_gene_idx) < p.size):
            raise ValueError(f"target_gene_idx {target_gene_idx} is out of range for {p.size} genes")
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
    values_b: Sequence[float] | None = None,
    *,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute percentile bootstrap CI for mean(a) or paired difference mean(a - b)."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    if not (0 <= int(seed) < 2**63):
        raise ValueError(f"seed must lie in [0, 2^63), got {seed}")
    seed = int(seed)
    if isinstance(alpha, (bool, np.bool_)):
        raise TypeError("alpha must be a real numeric value, got bool")
    if isinstance(alpha, (complex, np.complexfloating)):
        raise TypeError("alpha must be a real numeric value, got complex")
    if not isinstance(alpha, (numbers.Real, Decimal)):
        raise TypeError(
            f"alpha must be a real numeric value, got {type(alpha).__name__}"
        )
    alpha = float(alpha)
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)):
        raise TypeError(
            f"n_boot must be a non-boolean integer, got {type(n_boot).__name__}"
        )
    n_boot = int(n_boot)
    if n_boot < 1:
        raise ValueError(f"n_boot must be positive, got {n_boot}")
    a = _require_real_array(values_a, "values_a")
    if not np.all(np.isfinite(a)):
        raise ValueError("values_a must contain only finite values")
    if values_b is not None:
        b = _require_real_array(values_b, "values_b")
        if not np.all(np.isfinite(b)):
            raise ValueError("values_b must contain only finite values")
        if a.shape != b.shape:
            raise ValueError(f"Paired arrays must match in shape, got {a.shape} vs {b.shape}")
        diff = a - b
        wins = int(np.sum(a > b))
    else:
        diff = a
        wins = None
    valid = diff
    n = int(valid.size)
    if n == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0, "n_boot": 0}
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = valid[idx].mean(axis=1)
    lo_q = 100.0 * (float(alpha) / 2.0)
    hi_q = 100.0 * (1.0 - float(alpha) / 2.0)
    out: dict[str, Any] = {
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

    def __post_init__(self) -> None:
        def _real(name: str, value: Any) -> float:
            if isinstance(value, (bool, np.bool_)):
                raise TypeError(f"{name} must be a real numeric value, got bool")
            if isinstance(value, (complex, np.complexfloating)):
                raise TypeError(f"{name} must be a real numeric value, got complex")
            if not isinstance(value, (numbers.Real, Decimal)):
                raise TypeError(
                    f"{name} must be a real numeric value, got {type(value).__name__}"
                )
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(f"{name} must be finite, got {number}")
            return number

        object.__setattr__(self, "intercept", _real("intercept", self.intercept))
        object.__setattr__(
            self, "mean_shift_weight", _real("mean_shift_weight", self.mean_shift_weight)
        )
        object.__setattr__(
            self,
            "wiener_residual_weight",
            _real("wiener_residual_weight", self.wiener_residual_weight),
        )
        object.__setattr__(
            self,
            "knockdown_target_weight",
            _real("knockdown_target_weight", self.knockdown_target_weight),
        )
        ridge_alpha = _real("ridge_alpha", self.ridge_alpha)
        if ridge_alpha < 0.0:
            raise ValueError(
                f"ridge_alpha must be finite and non-negative, got {ridge_alpha}"
            )
        object.__setattr__(self, "ridge_alpha", ridge_alpha)
        if not isinstance(self.include_knockdown_prior, (bool, np.bool_)):
            raise TypeError(
                "include_knockdown_prior must be a bool, got "
                f"{type(self.include_knockdown_prior).__name__}"
            )
        object.__setattr__(
            self, "include_knockdown_prior", bool(self.include_knockdown_prior)
        )

    @classmethod
    def fit(
        cls,
        *,
        mean_shifts: np.ndarray,
        wiener_residuals: np.ndarray,
        observed_deltas: np.ndarray,
        knockdown_masks: np.ndarray | None = None,
        ridge_alpha: float = 2.0,
        include_knockdown_prior: bool = True,
    ) -> CalibratedResidualHybrid:
        """Fit strictly on held-in perturbations with column-norm-scaled ridge penalty."""
        if isinstance(ridge_alpha, (bool, np.bool_)):
            raise TypeError("ridge_alpha must be a real numeric value, got bool")
        if isinstance(ridge_alpha, (complex, np.complexfloating)):
            raise TypeError("ridge_alpha must be a real numeric value, got complex")
        if not isinstance(ridge_alpha, (numbers.Real, Decimal)):
            raise TypeError(
                f"ridge_alpha must be a real numeric value, got {type(ridge_alpha).__name__}"
            )
        ridge_alpha = float(ridge_alpha)
        if not math.isfinite(ridge_alpha) or ridge_alpha < 0.0:
            raise ValueError(f"ridge_alpha must be finite and non-negative, got {ridge_alpha}")
        if not isinstance(include_knockdown_prior, (bool, np.bool_)):
            raise TypeError(
                "include_knockdown_prior must be a bool, got "
                f"{type(include_knockdown_prior).__name__}"
            )
        include_knockdown_prior = bool(include_knockdown_prior)
        observed_deltas = _require_real_array(observed_deltas, "observed_deltas")
        mean_shifts = _require_real_array(mean_shifts, "mean_shifts")
        wiener_residuals = _require_real_array(wiener_residuals, "wiener_residuals")
        if knockdown_masks is not None:
            knockdown_masks = _require_real_array(knockdown_masks, "knockdown_masks")
        if observed_deltas.ndim != 2:
            raise ValueError(
                f"observed_deltas must be 2-D (n_perturbations, n_genes), "
                f"got shape {observed_deltas.shape}"
            )
        n_rows, n_genes = observed_deltas.shape
        if n_rows == 0 or n_genes == 0:
            raise ValueError(
                f"observed_deltas must be non-empty, got shape {observed_deltas.shape}"
            )
        for name, arr in (
            ("mean_shifts", mean_shifts),
            ("wiener_residuals", wiener_residuals),
            ("observed_deltas", observed_deltas),
            ("knockdown_masks", knockdown_masks),
        ):
            if arr is not None and not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} must contain only finite values")
        if mean_shifts.ndim not in (1, 2):
            raise ValueError(
                f"mean_shifts must be 1-D or 2-D, got shape {mean_shifts.shape}"
            )
        if mean_shifts.ndim == 2 and mean_shifts.shape != observed_deltas.shape:
            raise ValueError(
                "2-D mean_shifts must match observed_deltas shape "
                f"{observed_deltas.shape}, got {mean_shifts.shape}"
            )
        if mean_shifts.ndim == 1 and mean_shifts.shape[0] != n_genes:
            raise ValueError(
                f"1-D mean_shifts must have one entry per gene ({n_genes}), got {mean_shifts.shape[0]}"
            )
        if wiener_residuals.shape != observed_deltas.shape:
            raise ValueError(
                "wiener_residuals must match observed_deltas shape "
                f"{observed_deltas.shape}, got {wiener_residuals.shape}"
            )
        if include_knockdown_prior and knockdown_masks is not None and knockdown_masks.shape != observed_deltas.shape:
            raise ValueError(
                "knockdown_masks must match observed_deltas shape "
                f"{observed_deltas.shape}, got {knockdown_masks.shape}"
            )
        ms_mat = np.broadcast_to(mean_shifts[None, :], (n_rows, n_genes)) if mean_shifts.ndim == 1 else mean_shifts
        cols: list[np.ndarray] = [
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
        knockdown_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict calibrated log-fold change relative to baseline control."""
        ms = _require_real_array(mean_shift, "mean_shift")
        wr = _require_real_array(wiener_residual, "wiener_residual")
        if ms.shape != wr.shape:
            raise ValueError(f"mean_shift and wiener_residual must have identical shapes, got {ms.shape} and {wr.shape}")
        if not np.all(np.isfinite(ms)):
            raise ValueError("mean_shift must contain only finite values")
        if not np.all(np.isfinite(wr)):
            raise ValueError("wiener_residual must contain only finite values")
        out = self.intercept + self.mean_shift_weight * ms + self.wiener_residual_weight * wr
        if knockdown_mask is not None:
            kd = _require_real_array(knockdown_mask, "knockdown_mask")
            if kd.shape != out.shape:
                raise ValueError(f"knockdown_mask must match prediction shape {out.shape}, got {kd.shape}")
            if not np.all(np.isfinite(kd)):
                raise ValueError("knockdown_mask must contain only finite values")
            if self.include_knockdown_prior:
                out = out + self.knockdown_target_weight * kd
        return out.astype(np.float32)

    def predict_expression(
        self,
        control_expression: np.ndarray,
        *,
        mean_shift: np.ndarray,
        wiener_residual: np.ndarray,
        knockdown_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict calibrated non-negative post-perturbation expression."""
        ctrl = _require_real_array(control_expression, "control_expression").astype(np.float32)
        lfc = self.predict_lfc(
            mean_shift=mean_shift,
            wiener_residual=wiener_residual,
            knockdown_mask=knockdown_mask,
        )
        if ctrl.shape != lfc.shape:
            raise ValueError(
                f"control_expression must match prediction shape {lfc.shape}, got {ctrl.shape}"
            )
        if not np.all(np.isfinite(ctrl)):
            raise ValueError("control_expression must contain only finite values")
        return np.maximum(0.0, ctrl + lfc).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_leave_one_out_hybrid(
    *,
    mean_shifts: np.ndarray,
    wiener_residuals: np.ndarray,
    observed_deltas: np.ndarray,
    knockdown_masks: np.ndarray | None = None,
    ridge_alpha: float = 2.0,
    include_knockdown_prior: bool = True,
) -> tuple[np.ndarray, tuple[CalibratedResidualHybrid, ...]]:
    """Run strictly Out-of-Fold (Leave-One-Perturbation-Out) hybrid calibration."""
    observed_deltas = _require_real_array(observed_deltas, "observed_deltas")
    mean_shifts = _require_real_array(mean_shifts, "mean_shifts")
    wiener_residuals = _require_real_array(wiener_residuals, "wiener_residuals")
    if knockdown_masks is not None:
        knockdown_masks = _require_real_array(knockdown_masks, "knockdown_masks")
    if observed_deltas.ndim != 2:
        raise ValueError(
            f"observed_deltas must be 2-D (n_perturbations, n_genes), "
            f"got shape {observed_deltas.shape}"
        )
    n_perts = observed_deltas.shape[0]
    if n_perts < 2:
        raise ValueError("Need at least 2 perturbations for Leave-One-Out evaluation")
    preds = np.zeros_like(observed_deltas, dtype=np.float32)
    models: list[CalibratedResidualHybrid] = []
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
