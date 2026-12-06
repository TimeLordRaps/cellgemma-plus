"""Publication-grade SVG plots, Jupyter cards, and standalone HTML5 Observatory export."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .assets import compute_biophysical_kd_delta
from .types import PredictionBundle, ReconstructionResult, WienerEnsembleResult

_PKG_DIR = Path(__file__).resolve().parent
_SAMPLE_BUNDLE_PATH = _PKG_DIR / "sample_benchmark.json"
_STATIC_DIR = _PKG_DIR / "static"

_THEMES: Dict[str, Dict[str, str]] = {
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


def _theme(name: str) -> Dict[str, str]:
    return _THEMES["light" if str(name).lower() == "light" else "dark"]


def _place_svg_labels(
    candidates: Sequence[Tuple[float, float, str]],
    *,
    left: float,
    right: float,
    top: float,
    bottom: float,
    pal: Mapping[str, str],
    offsets: Optional[Sequence[Tuple[float, float]]] = None,
) -> List[str]:
    """Place SVG point labels cleanly without overlapping bounding boxes."""
    tries = offsets or (
        (8.0, 12.0), (-8.0, 12.0), (12.0, 22.0), (-12.0, 22.0),
        (8.0, -7.0), (-8.0, -7.0), (16.0, 34.0), (-16.0, 34.0),
        (22.0, -16.0), (-22.0, 16.0),
    )
    placed_boxes: List[Tuple[float, float, float, float]] = []
    out_svg: List[str] = []
    for cx, cy, label in candidates:
        est_w = max(24.0, len(label) * 6.8)
        est_h = 14.0
        chosen: Optional[Tuple[float, float, float, float]] = None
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


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, np.integer)):
        return _json_safe(obj.item())
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def load_showcase_data() -> Dict[str, Any]:
    """Load the packaged empirical benchmark showcase bundle."""
    return json.loads(_SAMPLE_BUNDLE_PATH.read_text(encoding="utf-8"))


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
    pal = _theme(theme)
    row_h = 38
    top_pad = 72
    bot_pad = 36
    left_pad = 248
    right_pad = 84
    height = top_pad + max(1, len(rows)) * row_h + bot_pad
    plot_w = width - left_pad - right_pad

    vals = [float(r.get(metric_key, 0.0) or 0.0) for r in rows]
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
        label = str(row.get("label", row.get("arm", f"row_{i}")))
        val = float(row.get(metric_key, 0.0) or 0.0)
        bar_w = max(2.0, (max(0.0, val) / scale_max) * plot_w)
        role = str(row.get("role", "system"))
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
    pal = _theme(theme)
    pad_l, pad_r, pad_t, pad_b = 64, 28, 66, 48
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    pts = []
    for row in gene_rows:
        mu = float(row.get("mu_res", 0.0))
        var = max(0.0, float(row.get("var_res", 0.0)))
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

    vol_labels: List[Tuple[float, float, str]] = []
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
    obs_lfc: Optional[Sequence[float]] = None,
    raw_lfc: Optional[Sequence[float]] = None,
    top_n: int = 20,
    title: str = "Top Regulated Genes (Predicted Differential Expression)",
    theme: str = "dark",
    width: int = 760,
) -> str:
    """Render vector SVG diverging waterfall bars for top-|pred_lfc| or top-|obs_lfc| genes."""
    pal = _theme(theme)
    n_tot = len(genes)
    if n_tot == 0:
        return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 80"><text x="16" y="40">No genes</text></svg>'

    rank_basis = np.asarray(obs_lfc if obs_lfc is not None else pred_lfc, dtype=np.float64)
    sel_idx = np.argsort(np.abs(rank_basis))[::-1][: min(top_n, n_tot)]

    top_pad, bot_pad, left_pad, right_pad, row_h = 68, 32, 118, 92, 24
    height = top_pad + len(sel_idx) * row_h + bot_pad
    pw = width - left_pad - right_pad
    mid_x = left_pad + 0.5 * pw

    vals_to_bound = [abs(float(pred_lfc[i])) for i in sel_idx]
    if obs_lfc is not None:
        vals_to_bound.extend(abs(float(obs_lfc[i])) for i in sel_idx)
    if raw_lfc is not None:
        vals_to_bound.extend(abs(float(raw_lfc[i])) for i in sel_idx)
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
        pv = float(pred_lfc[int(idx)])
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
            rv = float(raw_lfc[int(idx)])
            rx = mid_x + (rv / lim) * (0.5 * pw)
            lines.append(
                f'<circle cx="{rx:.1f}" cy="{y + 11}" r="3.6" fill="none" stroke="{pal["amber"]}" stroke-width="1.6"/>'
            )
        if obs_lfc is not None:
            ov = float(obs_lfc[int(idx)])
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
    pal = _theme(theme)
    pad_l, pad_r, pad_t, pad_b = 64, 28, 66, 48
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    max_x = max([float(r.get("ctrl_expr", 1.0)) for r in target_rows] + [1.85]) * 1.05
    y_vals = [float(r.get("obs_lfc", 0.0)) for r in target_rows] + [float(r.get("raw_lfc", 0.0)) for r in target_rows]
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
    curve_pts = " ".join(f"{_px(float(x)):.1f},{_py(float(y)):.1f}" for x, y in zip(xs, ys))
    lines.append(f'<polyline fill="none" stroke="{pal["cyan"]}" stroke-width="2.6" points="{curve_pts}"/>')

    bio_labels: List[Tuple[float, float, str]] = []
    for r in target_rows:
        x0 = float(r["ctrl_expr"])
        obs = float(r["obs_lfc"])
        raw = float(r["raw_lfc"])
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
    pal = _theme(theme)
    if isinstance(bundle, WienerEnsembleResult):
        pred = bundle.prediction
        recon = pred.reconstruction
        title = f"Wiener Ensemble ({pred.control.dataset.upper()})"
        subtitle = (
            f"n={pred.telemetry.get('n_samples', '?')} · Jaccard@20={bundle.mean_jaccard_topk:.3f} · "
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
    else:
        recon = bundle
        title = "Stage-2 Reconstruction"
        subtitle = f"up={len(recon.parse_audit.up_genes)} · down={len(recon.parse_audit.down_genes)}"
        genes = tuple(f"G{i}" for i in range(len(recon.predicted_lfc)))
        lfc = recon.predicted_lfc
        res = recon.residual_from_mean
        gates = None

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
        gate_str = f"{float(gates[i]):.2f}" if gates is not None else "—"
        rows_html.append(
            f"<tr><td style='padding:4px 8px;font-family:monospace'>{html.escape(str(genes[i]))}</td>"
            f"<td style='padding:4px 8px;font-family:monospace;text-align:right'>{float(lfc[i]):+.4f}</td>"
            f"<td style='padding:4px 8px;font-family:monospace;text-align:right'>{float(res[i]):+.4f}</td>"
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
    data: Optional[Mapping[str, Any]] = None,
    title: str = "CellGemma+ Interactive Observatory",
) -> str:
    """Render a self-contained, offline interactive HTML5 Observatory document string."""
    html_tpl = (_STATIC_DIR / "index.html").read_text(encoding="utf-8")
    css_text = (_STATIC_DIR / "styles.css").read_text(encoding="utf-8")
    js_text = (_STATIC_DIR / "app.js").read_text(encoding="utf-8")

    payload = _json_safe(dict(data) if data is not None else load_showcase_data())
    payload_json = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")

    standalone = html_tpl.replace("<title>CellGemma+ Observatory</title>", f"<title>{html.escape(title)}</title>")
    standalone = standalone.replace('<link rel="stylesheet" href="/static/styles.css" />', f"<style>\n{css_text}\n</style>")
    standalone = standalone.replace(
        '<script src="/static/app.js"></script>',
        f'<script id="cellgemma-preloaded-data" type="application/json">{payload_json}</script>\n<script>\n{js_text}\n</script>',
    )
    return standalone


def export_observatory_html(
    out_path: str | Path,
    *,
    data: Optional[Mapping[str, Any]] = None,
    title: str = "CellGemma+ Interactive Observatory",
) -> Path:
    """Export a completely self-contained, offline interactive HTML5 Observatory report."""
    standalone = render_observatory_html(data=data, title=title)
    out = Path(out_path)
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

    labels = [str(r.get("label", r.get("arm", f"m{i}"))) for i, r in enumerate(rows)]
    vals = [float(r.get(metric_key, 0.0) or 0.0) for r in rows]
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
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    return out
