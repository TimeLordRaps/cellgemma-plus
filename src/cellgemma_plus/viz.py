"""Publication-grade SVG plots, Jupyter cards, and standalone HTML5 Observatory export."""

from __future__ import annotations

import html
import json
import math
import numbers
from decimal import Decimal
from pathlib import Path
from typing import Any
from collections.abc import Mapping, Sequence

import numpy as np

from .assets import compute_biophysical_kd_delta
from .types import PredictionBundle, ReconstructionResult, WienerEnsembleResult

_PKG_DIR = Path(__file__).resolve().parent
_SAMPLE_BUNDLE_PATH = _PKG_DIR / "sample_benchmark.json"
_STATIC_DIR = _PKG_DIR / "static"

_THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#0b111c",
        "panel": "#111827",
        "grid": "#1f2937",
        "axis": "#334155",
        "text": "#f1f5f9",
        "muted": "#94a3b8",
        "emerald": "#10b981",
        "cyan": "#38bdf8",
        "amber": "#f59e0b",
        "rose": "#f43f5e",
        "slate": "#64748b",
        "violet": "#a78bfa",
    },
    "light": {
        "bg": "#ffffff",
        "panel": "#f8fafc",
        "grid": "#e2e8f0",
        "axis": "#94a3b8",
        "text": "#0f172a",
        "muted": "#475569",
        "emerald": "#059669",
        "cyan": "#0284c7",
        "amber": "#d97706",
        "rose": "#e11d48",
        "slate": "#64748b",
        "violet": "#7c3aed",
    },
}


def _require_string(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    return value


def _require_nonempty_string(value: Any, name: str) -> str:
    value = _require_string(value, name)
    if not value.strip():
        raise ValueError(f"{name} must be non-empty")
    return value


def _require_output_path(
    value: Any, name: str = "out_path", *, suffixes: tuple[str, ...] | None = None
) -> Path:
    if isinstance(value, (str, Path)):
        path = Path(value)
    else:
        raise TypeError(f"{name} must be a str or Path, got {type(value).__name__}")
    if not str(value).strip() or path == Path("."):
        raise ValueError(f"{name} must be a non-empty file path")
    if path.exists() and path.is_dir():
        raise ValueError(f"{name} must be a file path, got directory {str(path)!r}")
    if suffixes is not None and path.suffix.lower() not in suffixes:
        raise ValueError(
            f"{name} must have one of the suffixes {sorted(suffixes)}, got {path.suffix!r}"
        )
    return path


def _theme(name: str) -> dict[str, str]:
    if not isinstance(name, str):
        raise TypeError(f"theme must be a string, got {type(name).__name__}")
    normalized = name.strip().lower()
    if normalized not in _THEMES:
        raise ValueError(
            f"theme must be one of {sorted(_THEMES)}, got {name!r}"
        )
    return _THEMES[normalized]


def _require_top_n(value: Any) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("top_n must be a non-negative integer, got bool")
    if isinstance(value, (complex, np.complexfloating)):
        raise TypeError("top_n must be a non-negative integer, got complex")
    if not isinstance(value, (int, np.integer)):
        raise TypeError(
            f"top_n must be a non-negative integer, got {type(value).__name__}"
        )
    top_n = int(value)
    if top_n < 0:
        raise ValueError(f"top_n must be non-negative, got {top_n}")
    return top_n


def _require_size(value: Any, name: str, *, min_value: int) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, got bool")
    if isinstance(value, (complex, np.complexfloating)):
        raise TypeError(f"{name} must be an integer, got complex")
    if not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    size = int(value)
    if size < min_value:
        raise ValueError(f"{name} must be at least {min_value}, got {size}")
    return size


def _require_finite_real(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real numeric value, got bool")
    if isinstance(value, (complex, np.complexfloating)):
        raise TypeError(f"{name} must be a real numeric value, got complex")
    if not isinstance(value, (numbers.Real, Decimal)):
        raise TypeError(f"{name} must be a real numeric value, got {type(value).__name__}")
    return float(value)


def _finite(value: Any, default: float = 0.0) -> float:
    """Return ``value`` as a finite float, falling back to ``default``.

    SVG coordinates formatted from NaN/inf render as invalid ``nan``/``inf``
    attributes, so renderers sanitize numeric inputs at ingestion.
    """
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("value must be a real numeric value, got bool")
    if isinstance(value, (complex, np.complexfloating)):
        raise TypeError("value must be a real numeric value, got complex")
    if not isinstance(value, (numbers.Real, Decimal)):
        raise TypeError(
            f"value must be a real numeric value, got {type(value).__name__}"
        )
    number = float(value)
    if math.isfinite(number):
        return number
    if isinstance(default, (bool, np.bool_, complex, np.complexfloating)) or not isinstance(
        default, (numbers.Real, Decimal)
    ):
        raise TypeError("default must be a real numeric value")
    fallback = float(default)
    return fallback if math.isfinite(fallback) else 0.0


def _place_svg_labels(
    candidates: Sequence[tuple[float, float, str]],
    *,
    left: float,
    right: float,
    top: float,
    bottom: float,
    pal: Mapping[str, str],
    offsets: Sequence[tuple[float, float]] | None = None,
) -> list[str]:
    """Place SVG point labels cleanly without overlapping bounding boxes."""
    tries = offsets or (
        (8.0, 12.0), (-8.0, 12.0), (12.0, 22.0), (-12.0, 22.0),
        (8.0, -7.0), (-8.0, -7.0), (16.0, 34.0), (-16.0, 34.0),
        (22.0, -16.0), (-22.0, 16.0),
    )
    placed_boxes: list[tuple[float, float, float, float]] = []
    out_svg: list[str] = []
    for cx, cy, label in candidates:
        est_w = max(24.0, len(label) * 6.8)
        est_h = 14.0
        chosen: tuple[float, float, float, float] | None = None
        for dx, dy in tries:
            raw_x = (cx + dx - est_w) if dx < 0 else (cx + dx)
            bx = max(left, min(right - est_w - 6.0, raw_x))
            by = max(top, min(bottom - est_h, cy + dy - 11.0))
            box = (bx - 2.0, by, est_w + 4.0, est_h)
            overlaps = any(
                not (box[0] + box[2] + 3.0 < p[0] or p[0] + p[2] + 3.0 < box[0] or box[1] + box[3] + 2.0 < p[1] or p[1] + p[3] + 2.0 < box[1])
                for p in placed_boxes
            )
            if not overlaps:
                chosen = box
                break
        if chosen is None:
            continue
        placed_boxes.append(chosen)
        mid_x, mid_y = chosen[0] + chosen[2] * 0.5, chosen[1] + chosen[3] * 0.5
        if math.hypot(mid_x - cx, mid_y - cy) > 18.0:
            edge_x = chosen[0] if cx < mid_x else chosen[0] + chosen[2]
            out_svg.append(
                f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{edge_x:.1f}" y2="{mid_y:.1f}" '
                f'stroke="{pal["axis"]}" stroke-width="1"/>'
            )
        out_svg.append(
            f'<rect x="{chosen[0]:.1f}" y="{chosen[1]:.1f}" width="{chosen[2]:.1f}" height="{chosen[3]:.1f}" '
            f'rx="3" fill="{pal["bg"]}" fill-opacity="0.86"/>'
        )
        out_svg.append(
            f'<text x="{chosen[0] + 2.0:.1f}" y="{chosen[1] + 11.0:.1f}" fill="{pal["text"]}" font-size="10.5" '
            f'font-family="JetBrains Mono,Consolas,monospace">{html.escape(label)}</text>'
        )
    return out_svg


def _json_safe(obj: Any, _seen: set | None = None) -> Any:
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (np.floating, np.integer)):
        return _json_safe(obj.item(), _seen)
    if isinstance(obj, (np.complexfloating, complex)):
        raise TypeError(
            "observatory JSON payload values must be JSON-serializable, got complex"
        )
    if _seen is None:
        _seen = set()
    if isinstance(obj, np.ndarray):
        oid = id(obj)
        if oid in _seen:
            raise ValueError("observatory JSON payload contains a circular reference")
        _seen.add(oid)
        try:
            return [_json_safe(v, _seen) for v in obj.tolist()]
        finally:
            _seen.discard(oid)
    if isinstance(obj, dict):
        oid = id(obj)
        if oid in _seen:
            raise ValueError("observatory JSON payload contains a circular reference")
        _seen.add(oid)
        try:
            out: dict[str, Any] = {}
            for k, v in obj.items():
                if isinstance(k, str):
                    key = k
                elif k is None or isinstance(k, (bool, int, float)):
                    key = str(k)
                elif isinstance(k, np.bool_):
                    key = str(bool(k))
                elif isinstance(k, (np.integer, np.floating)):
                    key = str(k.item())
                else:
                    raise TypeError(
                        "observatory JSON payload keys must be strings or scalar "
                        f"values, got {type(k).__name__}"
                    )
                if key in out:
                    raise ValueError(
                        f"observatory JSON payload contains duplicate key {key!r} "
                        "after string conversion"
                    )
                out[key] = _json_safe(v, _seen)
            return out
        finally:
            _seen.discard(oid)
    if isinstance(obj, (list, tuple)):
        oid = id(obj)
        if oid in _seen:
            raise ValueError("observatory JSON payload contains a circular reference")
        _seen.add(oid)
        try:
            return [_json_safe(v, _seen) for v in obj]
        finally:
            _seen.discard(oid)
    raise TypeError(
        "observatory JSON payload values must be JSON-serializable, got "
        f"{type(obj).__name__}"
    )


def load_showcase_data() -> dict[str, Any]:
    """Load the packaged empirical benchmark showcase bundle."""
    data = json.loads(_SAMPLE_BUNDLE_PATH.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(
            f"Showcase bundle {_SAMPLE_BUNDLE_PATH} must contain a JSON object, "
            f"got {type(data).__name__}"
        )
    return data


def _require_metric_on_all_rows(
    rows: Sequence[Mapping[str, Any]], metric_key: str
) -> None:
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise TypeError(f"comparison rows must be a sequence of mappings, got {type(rows).__name__}")
    if len(rows) == 0:
        raise ValueError("comparison rows must be non-empty")
    for i, r in enumerate(rows):
        if not isinstance(r, Mapping):
            raise TypeError(f"comparison row {i} must be a mapping, got {type(r).__name__}")
    if rows and not any(metric_key in r for r in rows):
        raise ValueError(
            f"metric_key {metric_key!r} not present in any row; "
            f"available keys: {sorted({k for r in rows for k in r})}"
        )
    missing_rows = [i for i, r in enumerate(rows) if metric_key not in r]
    if missing_rows:
        raise ValueError(
            f"metric_key {metric_key!r} missing from comparison rows {missing_rows}"
        )


def render_comparison_svg(
    rows: Sequence[Mapping[str, Any]],
    *,
    metric_key: str = "pearson_delta",
    title: str = "Perturbation Model Comparison",
    subtitle: str = "Higher is better for correlation; lower is better for RMSE",
    theme: str = "dark",
    width: int = 760,
) -> str:
    """Render a crisp vector SVG horizontal bar chart comparing methods."""
    metric_key = _require_nonempty_string(metric_key, "metric_key")
    title = _require_nonempty_string(title, "title")
    subtitle = _require_string(subtitle, "subtitle")
    width = _require_size(width, "width", min_value=333)
    _require_metric_on_all_rows(rows, metric_key)
    pal = _theme(theme)
    row_h = 38
    top_pad = 72
    bot_pad = 36
    left_pad = 248
    right_pad = 84
    height = top_pad + max(1, len(rows)) * row_h + bot_pad
    plot_w = width - left_pad - right_pad
    vals = [_finite(r.get(metric_key, 0.0)) for r in rows]
    max_v = max([abs(v) for v in vals] + [0.05])
    scale_max = max_v * 1.12

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" style="max-width:{width}px;font-family:Inter,-apple-system,sans-serif;background:{pal["bg"]};border-radius:12px;">',
        f'<rect width="{width}" height="{height}" rx="12" fill="{pal["bg"]}"/>',
        f'<text x="20" y="30" fill="{pal["text"]}" font-size="15" font-weight="650">{html.escape(title)}</text>',
        f'<text x="20" y="49" fill="{pal["muted"]}" font-size="12">{html.escape(subtitle)}</text>',
    ]

    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        tx = left_pad + tick * plot_w
        tval = tick * scale_max
        lines.append(f'<line x1="{tx:.1f}" y1="{top_pad - 6}" x2="{tx:.1f}" y2="{height - bot_pad}" stroke="{pal["grid"]}" stroke-width="1"/>')
        lines.append(
            f'<text x="{tx:.1f}" y="{height - 14}" fill="{pal["muted"]}" font-size="11" '
            f'text-anchor="middle" font-family="JetBrains Mono,Consolas,monospace">{tval:.2f}</text>'
        )

    for i, row in enumerate(rows):
        y = top_pad + i * row_h
        label = row.get("label", row.get("arm", f"row_{i}"))
        if not isinstance(label, str):
            raise TypeError(f"comparison row {i} label must be a string, got {type(label).__name__}")
        if not label.strip():
            raise ValueError(f"comparison row {i} label must be non-empty")
        val = _finite(row.get(metric_key, 0.0))
        bar_w = max(2.0, (max(0.0, val) / scale_max) * plot_w)
        role = row.get("role", "system")
        if not isinstance(role, str):
            raise TypeError(f"comparison row {i} role must be a string, got {type(role).__name__}")
        if not role.strip():
            raise ValueError(f"comparison row {i} role must be non-empty")
        color = pal.get(role, pal["emerald"])
        lines.append(
            f'<text x="{left_pad - 12}" y="{y + 20}" fill="{pal["text"]}" font-size="12" '
            f'text-anchor="end">{html.escape(label)}</text>'
        )
        lines.append(
            f'<rect x="{left_pad}" y="{y + 6}" width="{plot_w}" height="18" rx="4" fill="{pal["panel"]}"/>'
        )
        lines.append(
            f'<rect x="{left_pad}" y="{y + 6}" width="{bar_w:.1f}" height="18" rx="4" fill="{color}"/>'
        )
        lines.append(
            f'<text x="{left_pad + bar_w + 8:.1f}" y="{y + 19}" fill="{pal["text"]}" font-size="12" '
            f'font-family="JetBrains Mono,Consolas,monospace" font-weight="600">{val:+.4f}</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines)


def render_volcano_wiener_svg(
    gene_rows: Sequence[Mapping[str, Any]],
    *,
    tau: float = 1.0,
    residual_weight: float = 0.5,
    title: str = "Wiener Empirical-Bayes Residual Gate",
    theme: str = "dark",
    width: int = 760,
    height: int = 420,
) -> str:
    """Render a vector SVG Volcano/SNR scatter showing mu_res vs Wiener confidence gate."""
    title = _require_nonempty_string(title, "title")
    tau = _require_finite_real(tau, "tau")
    residual_weight = _require_finite_real(residual_weight, "residual_weight")
    if not math.isfinite(tau) or tau < 0.0:
        raise ValueError(f"tau must be finite and non-negative, got {tau}")
    if not math.isfinite(residual_weight):
        raise ValueError(f"residual_weight must be finite, got {residual_weight}")
    width = _require_size(width, "width", min_value=93)
    height = _require_size(height, "height", min_value=115)
    pal = _theme(theme)
    pad_l, pad_r, pad_t, pad_b = 64, 28, 66, 48
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    if isinstance(gene_rows, (str, bytes)) or not isinstance(gene_rows, Sequence):
        raise TypeError(f"volcano gene_rows must be a sequence of mappings, got {type(gene_rows).__name__}")
    if len(gene_rows) == 0:
        raise ValueError("volcano gene_rows must be non-empty")
    pts = []
    for row_i, row in enumerate(gene_rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"volcano gene row {row_i} must be a mapping, got {type(row).__name__}")
        missing = [k for k in ("gene", "mu_res", "var_res") if k not in row]
        if missing:
            raise ValueError(
                f"volcano gene row {row_i} is missing required fields: {missing}"
            )
        if not isinstance(row["gene"], str):
            raise TypeError(f"volcano gene row {row_i} gene must be a string, got {type(row['gene']).__name__}")
        if not row["gene"].strip():
            raise ValueError(f"volcano gene row {row_i} gene must be non-empty")
        if not isinstance(row.get("is_target", False), bool):
            raise TypeError(f"volcano gene row {row_i} is_target must be a bool, got {type(row.get('is_target')).__name__}")
        mu = _finite(row.get("mu_res", 0.0))
        var = max(0.0, _finite(row.get("var_res", 0.0)))
        gate = (mu * mu) / (mu * mu + float(tau) * var + 1e-8)
        eff = float(residual_weight) * mu * gate
        pts.append((row, mu, gate, eff))

    max_abs_mu = max([abs(p[1]) for p in pts] + [0.1]) * 1.08

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" style="max-width:{width}px;font-family:Inter,-apple-system,sans-serif;background:{pal["bg"]};border-radius:12px;">',
        f'<rect width="{width}" height="{height}" rx="12" fill="{pal["bg"]}"/>',
        f'<text x="20" y="28" fill="{pal["text"]}" font-size="15" font-weight="650">{html.escape(title)}</text>',
        f'<text x="20" y="47" fill="{pal["muted"]}" font-size="12">X: Ensemble mean residual (mu) · Y: Wiener gate w = mu^2 / (mu^2 + {tau:.2f}*var)</text>',
    ]

    for gtick in (0.0, 0.25, 0.5, 0.75, 1.0):
        gy = pad_t + (1.0 - gtick) * ph
        lines.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l + pw}" y2="{gy:.1f}" stroke="{pal["grid"]}" stroke-width="1"/>')
        lines.append(
            f'<text x="{pad_l - 8}" y="{gy + 4:.1f}" fill="{pal["muted"]}" font-size="11" '
            f'text-anchor="end" font-family="JetBrains Mono,Consolas,monospace">{gtick:.2f}</text>'
        )

    mid_x = pad_l + 0.5 * pw
    lines.append(f'<line x1="{mid_x:.1f}" y1="{pad_t}" x2="{mid_x:.1f}" y2="{pad_t + ph}" stroke="{pal["axis"]}" stroke-dasharray="4 4"/>')

    ordered_pts = sorted(pts, key=lambda item: (-int(bool(item[0].get("is_target", False))), -abs(item[3])))
    for row, mu, gate, _eff in pts:
        cx = pad_l + ((mu + max_abs_mu) / (2.0 * max_abs_mu)) * pw
        cy = pad_t + (1.0 - gate) * ph
        is_target = bool(row.get("is_target", False))
        if is_target:
            fill, rad, op = pal["cyan"], 6.0, 0.95
        elif gate >= 0.65 and abs(mu) > 0.05:
            fill, rad, op = pal["emerald"], 4.4, 0.9
        elif gate < 0.35 and abs(mu) > 0.01:
            fill, rad, op = pal["amber"], 3.6, 0.75
        else:
            fill, rad, op = pal["slate"], 3.0, 0.55
        gene = str(row.get("gene", ""))
        lines.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad}" fill="{fill}" fill-opacity="{op}">'
            f'<title>{html.escape(gene)}: mu={mu:+.3f}, gate={gate:.2f}</title></circle>'
        )

    vol_labels: list[tuple[float, float, str]] = []
    for row, mu, gate, _eff in ordered_pts:
        if len(vol_labels) >= 12:
            break
        if bool(row.get("is_target", False)) or (gate >= 0.6 and abs(mu) > max_abs_mu * 0.25):
            cx = pad_l + ((mu + max_abs_mu) / (2.0 * max_abs_mu)) * pw
            cy = pad_t + (1.0 - gate) * ph
            vol_labels.append((cx, cy, str(row.get("gene", ""))))

    lines.extend(
        _place_svg_labels(
            vol_labels,
            left=float(pad_l + 4),
            right=float(width - pad_r - 4),
            top=float(pad_t),
            bottom=float(height - pad_b),
            pal=pal,
        )
    )

    lines.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{height - 12}" fill="{pal["muted"]}" font-size="11" text-anchor="middle">'
        f'Residual Magnitude mu_res (log1p CP10k)</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def render_waterfall_svg(
    genes: Sequence[str],
    pred_lfc: Sequence[float],
    *,
    obs_lfc: Sequence[float] | None = None,
    raw_lfc: Sequence[float] | None = None,
    top_n: int = 20,
    title: str = "Top Regulated Genes (Predicted Differential Expression)",
    theme: str = "dark",
    width: int = 760,
) -> str:
    """Render vector SVG diverging waterfall bars for top-|pred_lfc| or top-|obs_lfc| genes."""
    title = _require_nonempty_string(title, "title")
    top_n = _require_top_n(top_n)
    width = _require_size(width, "width", min_value=211)
    if isinstance(genes, np.ndarray):
        if genes.ndim != 1:
            raise TypeError("genes must be a 1-D sequence of strings")
        genes = genes.tolist()
    if isinstance(genes, (str, bytes)) or not isinstance(genes, Sequence):
        raise TypeError(f"genes must be a sequence of strings, got {type(genes).__name__}")
    if len(genes) == 0:
        raise ValueError("genes must be non-empty")
    for gene in genes:
        if not isinstance(gene, str):
            raise TypeError(f"genes entries must be strings, got {type(gene).__name__}")
        if not gene.strip():
            raise ValueError("genes entries must be non-empty strings")
    def _require_lfc(values, name):
        if isinstance(values, np.ndarray):
            if values.ndim != 1:
                raise TypeError(f"{name} must be a 1-D sequence of numbers")
            values = values.tolist()
        if isinstance(values, (str, bytes)) or values is None or not isinstance(values, Sequence):
            raise TypeError(f"{name} must be a sequence of numbers, got {type(values).__name__}")
        return [_finite(v) for v in values]
    pred_lfc = _require_lfc(pred_lfc, "pred_lfc")
    obs_lfc = None if obs_lfc is None else _require_lfc(obs_lfc, "obs_lfc")
    raw_lfc = None if raw_lfc is None else _require_lfc(raw_lfc, "raw_lfc")
    if len(pred_lfc) != len(genes):
        raise ValueError(
            f"pred_lfc length {len(pred_lfc)} must match genes length {len(genes)}"
        )
    if obs_lfc is not None and len(obs_lfc) != len(genes):
        raise ValueError(
            f"obs_lfc length {len(obs_lfc)} must match genes length {len(genes)}"
        )
    if raw_lfc is not None and len(raw_lfc) != len(genes):
        raise ValueError(
            f"raw_lfc length {len(raw_lfc)} must match genes length {len(genes)}"
        )
    pal = _theme(theme)
    n_tot = len(genes)
    if n_tot == 0:
        return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 80"><text x="16" y="40">No genes</text></svg>'

    rank_basis = np.nan_to_num(
        np.asarray(obs_lfc if obs_lfc is not None else pred_lfc, dtype=np.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    sel_idx = np.argsort(np.abs(rank_basis))[::-1][: min(top_n, n_tot)]

    top_pad, bot_pad, left_pad, right_pad, row_h = 68, 32, 118, 92, 24
    height = top_pad + len(sel_idx) * row_h + bot_pad
    pw = width - left_pad - right_pad
    mid_x = left_pad + 0.5 * pw

    vals_to_bound = [abs(_finite(pred_lfc[i])) for i in sel_idx]
    if obs_lfc is not None:
        vals_to_bound.extend(abs(_finite(obs_lfc[i])) for i in sel_idx)
    if raw_lfc is not None:
        vals_to_bound.extend(abs(_finite(raw_lfc[i])) for i in sel_idx)
    lim = max(vals_to_bound + [0.1]) * 1.15

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" style="max-width:{width}px;font-family:Inter,-apple-system,sans-serif;background:{pal["bg"]};border-radius:12px;">',
        f'<rect width="{width}" height="{height}" rx="12" fill="{pal["bg"]}"/>',
        f'<text x="20" y="28" fill="{pal["text"]}" font-size="15" font-weight="650">{html.escape(title)}</text>',
        f'<text x="20" y="47" fill="{pal["muted"]}" font-size="12">Bars: CellGemma+ LFC · Diamonds: Wet-lab Truth · Rings: Raw CellGemma</text>',
        f'<line x1="{mid_x:.1f}" y1="{top_pad - 6}" x2="{mid_x:.1f}" y2="{height - bot_pad}" stroke="{pal["axis"]}" stroke-width="1"/>',
    ]

    for rank, idx in enumerate(sel_idx):
        y = top_pad + rank * row_h
        g = str(genes[int(idx)])
        pv = _finite(pred_lfc[int(idx)])
        bar_len = (abs(pv) / lim) * (0.5 * pw)
        bx = mid_x if pv >= 0 else mid_x - bar_len
        color = pal["emerald"] if pv >= 0 else pal["cyan"]
        lines.append(
            f'<text x="{left_pad - 10}" y="{y + 15}" fill="{pal["text"]}" font-size="11.5" '
            f'text-anchor="end" font-family="JetBrains Mono,Consolas,monospace">{html.escape(g)}</text>'
        )
        lines.append(
            f'<rect x="{bx:.1f}" y="{y + 4}" width="{max(1.5, bar_len):.1f}" height="14" rx="3" fill="{color}" fill-opacity="0.88"/>'
        )
        if raw_lfc is not None:
            rv = _finite(raw_lfc[int(idx)])
            rx = mid_x + (rv / lim) * (0.5 * pw)
            lines.append(
                f'<circle cx="{rx:.1f}" cy="{y + 11}" r="3.6" fill="none" stroke="{pal["amber"]}" stroke-width="1.6"/>'
            )
        if obs_lfc is not None:
            ov = _finite(obs_lfc[int(idx)])
            ox = mid_x + (ov / lim) * (0.5 * pw)
            lines.append(
                f'<polygon points="{ox:.1f},{y + 5} {ox + 5:.1f},{y + 11} {ox:.1f},{y + 17} {ox - 5:.1f},{y + 11}" fill="{pal["rose"]}"/>'
            )
        lines.append(
            f'<text x="{width - 14}" y="{y + 15}" fill="{pal["muted"]}" font-size="11" '
            f'text-anchor="end" font-family="JetBrains Mono,Consolas,monospace">{pv:+.3f}</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines)


def render_biophysical_curve_svg(
    target_rows: Sequence[Mapping[str, Any]],
    *,
    alpha: float = 0.20,
    title: str = "Biophysical CRISPRi Target Conservation Curve",
    theme: str = "dark",
    width: int = 760,
    height: int = 400,
) -> str:
    """Plot mass-action log1p(alpha * expm1(x0)) - x0 vs experimental & raw targets."""
    title = _require_nonempty_string(title, "title")
    alpha = _require_finite_real(alpha, "alpha")
    if not math.isfinite(alpha):
        raise ValueError(f"alpha must be finite, got {alpha}")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must lie in [0, 1], got {alpha}")
    width = _require_size(width, "width", min_value=93)
    height = _require_size(height, "height", min_value=115)
    if isinstance(target_rows, (str, bytes)) or not isinstance(target_rows, Sequence):
        raise TypeError(f"biophysical target_rows must be a sequence of mappings, got {type(target_rows).__name__}")
    if len(target_rows) == 0:
        raise ValueError("biophysical target_rows must be non-empty")
    for row_i, row in enumerate(target_rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"biophysical target row {row_i} must be a mapping, got {type(row).__name__}")
        missing = [
            k for k in ("pert", "ctrl_expr", "obs_lfc", "raw_lfc") if k not in row
        ]
        if missing:
            raise ValueError(
                f"biophysical target row {row_i} is missing required fields: {missing}"
            )
        if not isinstance(row["pert"], str):
            raise TypeError(f"biophysical target row {row_i} pert must be a string, got {type(row['pert']).__name__}")
        if not row["pert"].strip():
            raise ValueError(f"biophysical target row {row_i} pert must be non-empty")
    pal = _theme(theme)
    pad_l, pad_r, pad_t, pad_b = 64, 28, 66, 48
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    max_x = max([_finite(r.get("ctrl_expr", 1.0), default=1.0) for r in target_rows] + [1.85]) * 1.05
    y_vals = [_finite(r.get("obs_lfc", 0.0)) for r in target_rows] + [_finite(r.get("raw_lfc", 0.0)) for r in target_rows]
    min_y = min(y_vals + [-1.5]) * 1.08
    max_y = max(y_vals + [0.22]) * 1.15

    def _px(xv: float) -> float:
        return pad_l + (xv / max_x) * pw

    def _py(yv: float) -> float:
        return pad_t + ((max_y - yv) / max(1e-6, max_y - min_y)) * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" style="max-width:{width}px;font-family:Inter,-apple-system,sans-serif;background:{pal["bg"]};border-radius:12px;">',
        f'<rect width="{width}" height="{height}" rx="12" fill="{pal["bg"]}"/>',
        f'<text x="20" y="28" fill="{pal["text"]}" font-size="15" font-weight="650">{html.escape(title)}</text>',
        f'<text x="20" y="47" fill="{pal["muted"]}" font-size="12">Cyan curve: log1p({alpha:.2f}*expm1(x0)) - x0 · Circles: Wet-lab Truth · Amber X: Raw CellGemma</text>',
    ]

    for ytick in (-1.5, -1.0, -0.5, 0.0):
        if min_y <= ytick <= max_y:
            yy = _py(ytick)
            stroke = pal["axis"] if ytick == 0.0 else pal["grid"]
            lines.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + pw}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"/>')
            lines.append(
                f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" fill="{pal["muted"]}" font-size="11" '
                f'text-anchor="end" font-family="JetBrains Mono,Consolas,monospace">{ytick:+.1f}</text>'
            )

    xs = np.linspace(0.0, max_x, 80)
    ys = compute_biophysical_kd_delta(xs, remaining_fraction=alpha)
    curve_pts = " ".join(f"{_px(float(x)):.1f},{_py(float(y)):.1f}" for x, y in zip(xs, ys, strict=True))
    lines.append(f'<polyline fill="none" stroke="{pal["cyan"]}" stroke-width="2.6" points="{curve_pts}"/>')

    bio_labels: list[tuple[float, float, str]] = []
    for r in target_rows:
        x0 = _finite(r["ctrl_expr"], default=1.0)
        obs = _finite(r["obs_lfc"])
        raw = _finite(r["raw_lfc"])
        gene = str(r["pert"])
        cx, cy_obs, cy_raw = _px(x0), _py(obs), _py(raw)
        lines.append(f'<line x1="{cx:.1f}" y1="{cy_obs:.1f}" x2="{cx:.1f}" y2="{cy_raw:.1f}" stroke="{pal["grid"]}" stroke-dasharray="2 2"/>')
        raw_col = pal["rose"] if raw > 0 else pal["amber"]
        lines.append(
            f'<text x="{cx:.1f}" y="{cy_raw + 4:.1f}" fill="{raw_col}" font-size="12" font-weight="700" text-anchor="middle">'
            f'✕<title>{html.escape(gene)} raw={raw:+.3f}</title></text>'
        )
        lines.append(
            f'<circle cx="{cx:.1f}" cy="{cy_obs:.1f}" r="4.8" fill="{pal["emerald"]}" stroke="{pal["bg"]}" stroke-width="1.2">'
            f'<title>{html.escape(gene)}: ctrl={x0:.3f}, obs={obs:+.3f}</title></circle>'
        )
        bio_labels.append((cx, cy_obs, gene))

    lines.extend(
        _place_svg_labels(
            bio_labels,
            left=float(pad_l + 4),
            right=float(width - pad_r - 4),
            top=float(pad_t),
            bottom=float(height - pad_b),
            pal=pal,
            offsets=(
                (8.0, 12.0), (-8.0, 14.0), (12.0, 24.0), (-14.0, 24.0),
                (8.0, -8.0), (-12.0, -8.0), (18.0, 36.0), (-22.0, 36.0),
                (24.0, -16.0), (-28.0, 12.0),
            ),
        )
    )

    lines.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{height - 12}" fill="{pal["muted"]}" font-size="11" text-anchor="middle">'
        f'Basal Control Abundance x0 (log1p CP10k)</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def render_prediction_card_html(
    bundle: PredictionBundle | WienerEnsembleResult | ReconstructionResult,
    *,
    theme: str = "dark",
    top_n: int = 16,
) -> str:
    """Render a compact interactive HTML summary card (used by Jupyter _repr_html_)."""
    top_n = _require_top_n(top_n)
    pal = _theme(theme)
    if isinstance(bundle, WienerEnsembleResult):
        pred = bundle.prediction
        recon = pred.reconstruction
        title = f"Wiener Ensemble ({pred.control.dataset.upper()})"
        subtitle = (
            f"n={pred.telemetry.get('n_samples', '?')} · Jaccard@20={_finite(bundle.mean_jaccard_topk):.3f} · "
            f"suppressed_noise={bundle.suppressed_noisy_genes}"
        )
        genes = pred.control.genes
        lfc = recon.predicted_lfc
        res = bundle.wiener_residual
        gates = bundle.shrinkage_weights
    elif isinstance(bundle, PredictionBundle):
        recon = bundle.reconstruction
        title = f"CellGemma+ Prediction ({bundle.control.dataset.upper()})"
        subtitle = (
            f"clean={recon.parse_audit.is_clean} · up={len(recon.parse_audit.up_genes)} · "
            f"down={len(recon.parse_audit.down_genes)}"
        )
        genes = bundle.control.genes
        lfc = recon.predicted_lfc
        res = recon.residual_from_mean
        gates = None
    elif isinstance(bundle, ReconstructionResult):
        recon = bundle
        title = "Stage-2 Reconstruction"
        subtitle = f"up={len(recon.parse_audit.up_genes)} · down={len(recon.parse_audit.down_genes)}"
        genes = tuple(f"G{i}" for i in range(len(recon.predicted_lfc)))
        lfc = recon.predicted_lfc
        res = recon.residual_from_mean
        gates = None
    else:
        raise TypeError(
            "bundle must be a PredictionBundle, WienerEnsembleResult, or "
            f"ReconstructionResult, got {type(bundle).__name__}"
        )

    top_idx = np.argsort(np.abs(lfc))[::-1][: min(top_n, len(genes))]
    wf_svg = render_waterfall_svg(
        genes,
        lfc,
        top_n=min(top_n, 16),
        title=f"{title} — Top Differential Responders",
        theme=theme,
        width=700,
    )
    rows_html = []
    for idx in top_idx[:10]:
        i = int(idx)
        gate_str = f"{_finite(gates[i]):.2f}" if gates is not None else "—"
        rows_html.append(
            f"<tr><td style='padding:4px 8px;font-family:monospace'>{html.escape(str(genes[i]))}</td>"
            f"<td style='padding:4px 8px;font-family:monospace;text-align:right'>{_finite(lfc[i]):+.4f}</td>"
            f"<td style='padding:4px 8px;font-family:monospace;text-align:right'>{_finite(res[i]):+.4f}</td>"
            f"<td style='padding:4px 8px;font-family:monospace;text-align:right'>{gate_str}</td></tr>"
        )

    return (
        f"<div style='background:{pal['bg']};color:{pal['text']};border:1px solid {pal['grid']};"
        f"border-radius:12px;padding:16px;font-family:Inter,-apple-system,sans-serif;max-width:740px;'>"
        f"<div style='display:flex;justify-content:space-between;align-items:baseline;margin-bottom:10px'>"
        f"<strong style='font-size:15px'>{html.escape(title)}</strong>"
        f"<span style='font-size:12px;color:{pal['muted']}'>{html.escape(subtitle)}</span></div>"
        f"{wf_svg}"
        f"<table style='width:100%;margin-top:12px;border-collapse:collapse;font-size:12px'>"
        f"<thead><tr style='color:{pal['muted']};border-bottom:1px solid {pal['grid']}'>"
        f"<th style='text-align:left;padding:4px 8px'>Gene</th>"
        f"<th style='text-align:right;padding:4px 8px'>Pred LFC</th>"
        f"<th style='text-align:right;padding:4px 8px'>Residual</th>"
        f"<th style='text-align:right;padding:4px 8px'>Wiener Gate</th></tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table></div>"
    )


def render_observatory_html(
    *,
    data: Mapping[str, Any] | None = None,
    title: str = "CellGemma+ Interactive Observatory",
) -> str:
    """Render a self-contained, offline interactive HTML5 Observatory document string."""
    if not isinstance(title, str):
        raise TypeError(f"title must be a string, got {type(title).__name__}")
    if not title.strip():
        raise ValueError("title must be non-empty")
    if data is not None and not isinstance(data, Mapping):
        raise TypeError(f"observatory data must be a mapping or None, got {type(data).__name__}")
    html_tpl = (_STATIC_DIR / "index.html").read_text(encoding="utf-8")
    css_text = (_STATIC_DIR / "styles.css").read_text(encoding="utf-8")
    js_text = (_STATIC_DIR / "app.js").read_text(encoding="utf-8")

    payload = _json_safe(dict(data) if data is not None else load_showcase_data())
    payload_json = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")

    standalone = html_tpl.replace("<title>CellGemma+ Observatory</title>", f"<title>{html.escape(title)}</title>")
    standalone = standalone.replace('<link rel="stylesheet" href="/static/styles.css" />', f"<style>\n{css_text}\n</style>")
    return standalone.replace(
        '<script src="/static/app.js"></script>',
        f'<script id="cellgemma-preloaded-data" type="application/json">{payload_json}</script>\n<script>\n{js_text}\n</script>',
    )


def export_observatory_html(
    out_path: str | Path,
    *,
    data: Mapping[str, Any] | None = None,
    title: str = "CellGemma+ Interactive Observatory",
) -> Path:
    """Export a completely self-contained, offline interactive HTML5 Observatory report."""
    out = _require_output_path(out_path, suffixes=(".html", ".htm"))
    standalone = render_observatory_html(data=data, title=title)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(standalone, encoding="utf-8")
    return out


def plot_summary_matplotlib(
    rows: Sequence[Mapping[str, Any]],
    out_path: str | Path,
    *,
    metric_key: str = "pearson_delta",
    title: str = "CellGemma+ Empirical Comparison",
) -> Path:
    """Optional 300-DPI Matplotlib publication figure exporter (requires matplotlib)."""
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for PNG/PDF raster export; install matplotlib") from exc

    metric_key = _require_nonempty_string(metric_key, "metric_key")
    title = _require_nonempty_string(title, "title")
    _require_metric_on_all_rows(rows, metric_key)
    labels = []
    for i, r in enumerate(rows):
        lab = r.get("label", r.get("arm", f"m{i}"))
        if not isinstance(lab, str):
            raise TypeError(f"comparison row {i} label must be a string, got {type(lab).__name__}")
        if not lab.strip():
            raise ValueError(f"comparison row {i} label must be non-empty")
        labels.append(lab)
    vals = [_finite(r.get(metric_key, 0.0)) for r in rows]
    fig = Figure(figsize=(8.2, max(2.8, 0.45 * len(rows) + 1.2)), dpi=300)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    colors = ["#10b981" if "wiener" in lb.lower() or "plus" in lb.lower() else "#f59e0b" for lb in labels]
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, vals, color=colors, height=0.58)
    ax.set_yticks(y_pos, labels=labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel(metric_key, fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for idx, v in enumerate(vals):
        ax.text(v + 0.004, idx, f"{v:+.4f}", va="center", fontsize=8.5, family="monospace")
    fig.tight_layout()
    out = _require_output_path(
        out_path,
        suffixes=(".png", ".pdf", ".eps", ".svg", ".ps", ".jpg", ".jpeg", ".tif", ".tiff"),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    return out
