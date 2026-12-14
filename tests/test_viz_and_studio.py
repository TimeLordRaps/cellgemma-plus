from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from cellgemma_plus import (
    ControlCellState,
    DecoderAssets,
    ExpressionDecoder,
    GeneticPerturbation,
    PredictionBundle,
    WienerEnsembleResult,
    build_prompt,
    create_studio_server,
    export_observatory_html,
    load_showcase_data,
    plot_summary_matplotlib,
    reconstruct_expression,
    reconstruct_wiener_ensemble,
    render_biophysical_curve_svg,
    render_comparison_svg,
    render_observatory_html,
    render_prediction_card_html,
    render_volcano_wiener_svg,
    render_waterfall_svg,
)
from cellgemma_plus.studio import StudioAppState


def test_observatory_rejects_unsafe_json_payloads() -> None:
    from cellgemma_plus.viz import _json_safe

    # Regression: keys colliding after str() conversion were silently
    # overwritten (last value won), and sets/bytes/complex values fell
    # through to a raw json.dumps TypeError.
    with pytest.raises(ValueError, match="duplicate key '1'"):
        _json_safe({"1": "x", 1: "y"})
    with pytest.raises(ValueError, match="duplicate key 'True'"):
        _json_safe({True: "x", "True": "y"})
    for bad in ({1, 2}, b"ab", 1 + 2j):
        with pytest.raises(TypeError, match="JSON-serializable"):
            _json_safe({"x": bad})
    with pytest.raises(TypeError, match="payload keys must be"):
        _json_safe({(1, 2): "x"})

    # Regression: circular containers recursed until RecursionError.
    circular: dict[str, Any] = {}
    circular["self"] = circular
    with pytest.raises(ValueError, match="circular reference"):
        _json_safe(circular)
    circular_list: list = []
    circular_list.append(circular_list)
    with pytest.raises(ValueError, match="circular reference"):
        _json_safe(circular_list)

    # Shared (non-circular) references and NumPy scalars still work.
    shared = {"v": 1}
    assert _json_safe({"a": shared, "b": shared}) == {"a": {"v": 1}, "b": {"v": 1}}
    assert _json_safe({"x": np.bool_(True), "y": np.int64(3)}) == {"x": True, "y": 3}
    assert _json_safe({1: "y"}) == {"1": "y"}

    # The public renderer surfaces the same clear errors.
    with pytest.raises(ValueError, match="duplicate key"):
        render_observatory_html(data={"1": "x", 1: "y"})


def _make_dummy_decoder_assets(dataset: str = "k562") -> DecoderAssets:
    decoder = ExpressionDecoder(12, [16, 16])
    with torch.no_grad():
        for p in decoder.parameters():
            p.zero_()
        last_lin = decoder.mlp[-1]
        assert isinstance(last_lin, torch.nn.Linear)
        last_lin.bias.fill_(0.2)
    decoder.eval()
    return DecoderAssets(
        dataset=dataset,
        decoder=decoder,
        mean_deltas={"G1": 0.1, "G2": -0.05, "G3": 0.02, "G4": 0.0},
        config={"input_dim": 12, "hidden_dims": [16, 16]},
        config_sha256="cfg",
        weights_sha256="w",
        mean_deltas_sha256="m",
    )


def _http_request(url: str, *, data: bytes | None = None, method: str = "GET") -> tuple[int, str, bytes]:
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return int(resp.status), str(resp.headers.get("Content-Type", "")), resp.read()
    except urllib.error.HTTPError as err:
        return int(err.code), str(err.headers.get("Content-Type", "")), err.read()


def test_load_showcase_data_rejects_non_object_bundle(tmp_path, monkeypatch) -> None:
    # Regression: load_showcase_data() returned whatever JSON was in the
    # packaged file despite its Dict annotation; a list/int/null payload
    # would fail only later, deep in studio/render code.
    import cellgemma_plus.viz as viz_mod

    fake = tmp_path / "sample_benchmark.json"
    monkeypatch.setattr(viz_mod, "_SAMPLE_BUNDLE_PATH", fake)
    for payload, tn in [("[1, 2]", "list"), ("123", "int"), ('"x"', "str"), ("null", "NoneType")]:
        fake.write_text(payload, encoding="utf-8")
        with pytest.raises(ValueError, match=f"must contain a JSON object, got {tn}"):
            viz_mod.load_showcase_data()
    fake.write_text('{"k": 1}', encoding="utf-8")
    assert viz_mod.load_showcase_data() == {"k": 1}
    # Regression: a BOM-prefixed bundle failed with a raw JSONDecodeError.
    fake.write_bytes(b"\xef\xbb\xbf" + b'{"k": 2}')
    assert viz_mod.load_showcase_data() == {"k": 2}


def test_load_showcase_data_finite_and_complete() -> None:
    data = load_showcase_data()
    raw_json = json.dumps(data, allow_nan=False)
    assert len(raw_json) > 10_000
    for key in (
        "k562_pooled_14",
        "k562_c1_to_c2_zeroshot",
        "k562_c1_per_pert",
        "k562_c2_per_pert",
        "k562_2048",
        "multicell",
        "k562_targets_biokd",
        "gene_explorers",
    ):
        assert key in data
    assert "AQR_2048" in data["gene_explorers"]
    assert len(data["k562_targets_biokd"]) >= 10


def test_svg_renderers_valid_xml_dark_and_light() -> None:
    data = load_showcase_data()
    pooled = data["k562_pooled_14"]
    rows = [
        {"label": "Raw CellGemma & <Base>", "role": "amber", **pooled["raw_cellgemma_readme_t0p7"]},
        {"label": "CellGemma+ Wiener", "role": "cyan", **pooled["system_wiener_zero_fit"]},
        {"label": "CellGemma+ LOO", "role": "emerald", **pooled["pooled14_oof_wiener_plus_kd"]},
    ]
    exp = data["gene_explorers"]["AQR_2048"]
    genes = [r["gene"] for r in exp["genes"]]
    obs = [r["obs_lfc"] for r in exp["genes"]]
    raw = [r["raw_lfc"] for r in exp["genes"]]
    pred = [
        r["mean_shift"] + 0.5 * r["mu_res"] * ((r["mu_res"] ** 2) / (r["mu_res"] ** 2 + r["var_res"] + 1e-8))
        for r in exp["genes"]
    ]

    for theme in ("dark", "light"):
        svgs = [
            render_comparison_svg(rows, metric_key="pearson_delta", theme=theme),
            render_volcano_wiener_svg(exp["genes"], tau=1.0, residual_weight=0.5, theme=theme),
            render_waterfall_svg(genes, pred, obs_lfc=obs, raw_lfc=raw, top_n=16, theme=theme),
            render_biophysical_curve_svg(data["k562_targets_biokd"], alpha=0.20, theme=theme),
        ]
        for svg in svgs:
            root = ET.fromstring(svg)
            assert root.tag.endswith("svg")
        assert "&amp;" in svgs[0]


def test_svg_renderers_sanitize_nonfinite_values() -> None:
    nan = float("nan")
    inf = float("inf")

    svgs = [
        render_comparison_svg(
            [
                {"label": "missing-a", "pearson_delta": nan},
                {"label": "missing-b", "pearson_delta": inf},
                {"label": "finite", "pearson_delta": 0.5},
            ]
        ),
        render_volcano_wiener_svg(
            [
                {"gene": "MISSING_A", "mu_res": nan, "var_res": inf},
                {"gene": "MISSING_B", "mu_res": inf, "var_res": nan, "is_target": True},
            ]
        ),
        render_waterfall_svg(
            ["MISSING_A", "MISSING_B", "FINITE"],
            [nan, inf, 0.25],
            obs_lfc=[inf, nan, -0.5],
            raw_lfc=[nan, -inf, 0.1],
        ),
        render_biophysical_curve_svg(
            [
                {
                    "pert": "MISSING_A",
                    "ctrl_expr": nan,
                    "obs_lfc": inf,
                    "raw_lfc": nan,
                },
                {
                    "pert": "FINITE",
                    "ctrl_expr": 1.5,
                    "obs_lfc": -0.75,
                    "raw_lfc": -0.25,
                },
            ]
        ),
    ]

    for svg in svgs:
        lowered = svg.lower()
        assert "nan" not in lowered
        assert "inf" not in lowered
        assert ET.fromstring(svg).tag.endswith("svg")


@pytest.mark.parametrize("tau", [float("nan"), float("inf"), float("-inf"), -1.0])
def test_volcano_renderer_rejects_invalid_tau(tau: float) -> None:
    rows = [{"gene": "G1", "mu_res": 0.5, "var_res": 0.1}]
    # Regression: non-finite/negative tau poisoned every gate value and
    # emitted literal "nan" SVG coordinates instead of failing loudly.
    with pytest.raises(ValueError, match="tau must be finite and non-negative"):
        render_volcano_wiener_svg(rows, tau=tau)


def test_svg_renderers_reject_malformed_scalar_parameters() -> None:
    # Regression: bool tau/residual_weight silently coerced (True -> 1.0),
    # while string/None/list/complex values failed raw in math.isfinite or
    # in f-string formatting (biophysical alpha).
    volc = [{"gene": "G1", "mu_res": 0.5, "var_res": 0.1}]
    bio = [{"pert": "G1", "ctrl_expr": 1.0, "obs_lfc": 0.5, "raw_lfc": 0.1}]
    for bad, typename in [(True, "bool"), (np.bool_(True), "bool"), ("1.0", "str"), (None, "NoneType"), ([1], "list"), (1 + 1j, "complex")]:
        with pytest.raises(TypeError, match=f"tau must be a real numeric value, got {typename}"):
            render_volcano_wiener_svg(volc, tau=bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=f"residual_weight must be a real numeric value, got {typename}"):
            render_volcano_wiener_svg(volc, residual_weight=bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=f"alpha must be a real numeric value, got {typename}"):
            render_biophysical_curve_svg(bio, alpha=bad)  # type: ignore[arg-type]
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="alpha must be finite"):
            render_biophysical_curve_svg(bio, alpha=bad)
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError, match=r"alpha must lie in \[0, 1\]"):
            render_biophysical_curve_svg(bio, alpha=bad)
    assert render_volcano_wiener_svg(volc, tau=0.0, residual_weight=-0.5)
    assert render_biophysical_curve_svg(bio, alpha=0.0)


@pytest.mark.parametrize(
    "row,match",
    [
        ({"var_res": 0.5}, "missing required fields: \\['gene', 'mu_res'\\]"),
        ({"gene": "G1", "var_res": 0.5}, "missing required fields: \\['mu_res'\\]"),
        ({"gene": "G1", "mu_res": 0.5}, "missing required fields: \\['var_res'\\]"),
    ],
)
def test_volcano_renderer_rejects_rows_missing_measurement_fields(
    row: dict, match: str
) -> None:
    # Regression: missing mu_res/var_res/gene used to default to 0.0/empty and
    # plot fabricated points instead of failing at the renderer boundary.
    with pytest.raises(ValueError, match=match):
        render_volcano_wiener_svg([row])


@pytest.mark.parametrize("rw", [float("nan"), float("inf"), float("-inf")])
def test_volcano_renderer_rejects_nonfinite_residual_weight(rw: float) -> None:
    rows = [{"gene": "G1", "mu_res": 0.5, "var_res": 0.1}]
    with pytest.raises(ValueError, match="residual_weight must be finite"):
        render_volcano_wiener_svg(rows, residual_weight=rw)


@pytest.mark.parametrize(
    "missing,match",
    [
        ("pert", "missing required fields: \\['pert'\\]"),
        ("ctrl_expr", "missing required fields: \\['ctrl_expr'\\]"),
        ("obs_lfc", "missing required fields: \\['obs_lfc'\\]"),
        ("raw_lfc", "missing required fields: \\['raw_lfc'\\]"),
    ],
)
def test_biophysical_renderer_rejects_rows_missing_required_fields(
    missing: str, match: str
) -> None:
    row = {"pert": "X", "ctrl_expr": 1.0, "obs_lfc": 0.1, "raw_lfc": 0.2}
    del row[missing]
    # Regression: missing row fields surfaced as raw KeyError after the axis
    # scaling pass had silently defaulted other missing values.
    with pytest.raises(ValueError, match=match):
        render_biophysical_curve_svg([row])


def test_volcano_and_biophysical_renderers_reject_malformed_row_containers() -> None:
    # Regression: None/int row containers crashed raw with TypeError
    # ('NoneType' is not iterable / not a container) instead of naming the
    # expected sequence-of-mappings boundary.
    with pytest.raises(TypeError, match="volcano gene_rows must be a sequence of mappings, got NoneType"):
        render_volcano_wiener_svg(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="volcano gene_rows must be a sequence of mappings, got int"):
        render_volcano_wiener_svg(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="volcano gene_rows must be a sequence of mappings, got str"):
        render_volcano_wiener_svg("rows")  # type: ignore[arg-type]
    for bad, typename in [(None, "NoneType"), (123, "int"), ("G1", "str")]:
        with pytest.raises(TypeError, match=f"volcano gene row 0 must be a mapping, got {typename}"):
            render_volcano_wiener_svg([bad])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="biophysical target_rows must be a sequence of mappings, got NoneType"):
        render_biophysical_curve_svg(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="biophysical target_rows must be a sequence of mappings, got int"):
        render_biophysical_curve_svg(123)  # type: ignore[arg-type]
    for bad, typename in [(None, "NoneType"), (123, "int"), ("G1", "str")]:
        with pytest.raises(TypeError, match=f"biophysical target row 0 must be a mapping, got {typename}"):
            render_biophysical_curve_svg([bad])  # type: ignore[arg-type]
    assert render_volcano_wiener_svg([{"gene": "G1", "mu_res": 1.0, "var_res": 0.1}])
    assert render_biophysical_curve_svg(
        [{"pert": "G1", "ctrl_expr": 1.0, "obs_lfc": 0.5, "raw_lfc": 0.1}]
    )


def test_comparison_renderer_rejects_rows_missing_metric() -> None:
    rows = [
        {"label": "A", "pearson_delta": 0.5},
        {"label": "B"},
    ]
    # Regression: a row missing the metric was silently plotted as +0.0000.
    with pytest.raises(ValueError, match="missing from comparison rows"):
        render_comparison_svg(rows)


def test_comparison_renderers_reject_malformed_row_containers(tmp_path: Path) -> None:
    # Regression: None/int row containers crashed raw ('NoneType' has no
    # len() / not iterable) in both comparison exporters instead of naming
    # the expected sequence-of-mappings boundary.
    for bad, typename in [(None, "NoneType"), (123, "int"), ("rows", "str")]:
        with pytest.raises(TypeError, match=f"comparison rows must be a sequence of mappings, got {typename}"):
            render_comparison_svg(bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=f"comparison rows must be a sequence of mappings, got {typename}"):
            plot_summary_matplotlib(bad, tmp_path / "x.png")  # type: ignore[arg-type]
    for bad, typename in [(None, "NoneType"), (123, "int"), ("A", "str")]:
        with pytest.raises(TypeError, match=f"comparison row 0 must be a mapping, got {typename}"):
            render_comparison_svg([bad])  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=f"comparison row 0 must be a mapping, got {typename}"):
            plot_summary_matplotlib([bad], tmp_path / "x.png")  # type: ignore[arg-type]
    assert not (tmp_path / "x.png").exists()
    assert render_comparison_svg([{"label": "A", "pearson_delta": 0.5}])


def test_matplotlib_summary_export_rejects_rows_missing_metric(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    rows = [
        {"label": "A", "pearson_delta": 0.5},
        {"label": "B"},
    ]
    with pytest.raises(ValueError, match="missing from comparison rows"):
        plot_summary_matplotlib(rows, tmp_path / "summary.png")
    assert not (tmp_path / "summary.png").exists()


@pytest.mark.parametrize("top_n", [-5, -1])
def test_waterfall_renderer_rejects_negative_top_n(top_n: int) -> None:
    # Regression: negative top_n sliced from the end of the ranking, so
    # top_n=-1 rendered every gene except the smallest instead of failing.
    with pytest.raises(ValueError, match="top_n must be non-negative"):
        render_waterfall_svg(["A", "B", "C"], [3.0, 2.0, 1.0], top_n=top_n)


@pytest.mark.parametrize(
    "top_n,typename",
    [
        (True, "bool"),
        (np.bool_(True), "bool"),
        ("2", "str"),
        (2.0, "float"),
        (2.9, "float"),
        (None, "NoneType"),
        ([2], "list"),
        (2 + 1j, "complex"),
        (np.complex128(2 + 1j), "complex"),
    ],
)
def test_waterfall_renderer_rejects_malformed_top_n(top_n, typename: str) -> None:
    # Regression: bool/fractional-float top_n silently sliced (True -> 1,
    # 2.9 -> 2 via min/truncation paths), and other malformed values crashed
    # with raw comparison/slice TypeErrors instead of failing at the boundary.
    with pytest.raises(TypeError, match=f"top_n must be a non-negative integer, got {typename}"):
        render_waterfall_svg(["A", "B", "C"], [3.0, 2.0, 1.0], top_n=top_n)


def test_svg_renderers_reject_malformed_dimensions() -> None:
    genes = ["A", "B"]
    vals = [1.0, 2.0]
    rows = [{"label": "x", "pearson_delta": 0.5, "role": "amber"}]
    bio = [{"pert": "G1", "ctrl_expr": 1.0, "obs_lfc": 0.5, "raw_lfc": 0.1}]
    volc = [{"gene": "G1", "mu_res": 0.5, "var_res": 0.1}]
    for bad, typename in [(True, "bool"), ("760", "str"), (760.0, "float"), (760.9, "float"), (None, "NoneType"), ([760], "list"), (760 + 1j, "complex"), (np.complex128(760 + 1j), "complex")]:
        with pytest.raises(TypeError, match=f"width must be an integer, got {typename}"):
            render_waterfall_svg(genes, vals, width=bad)
        with pytest.raises(TypeError, match=f"width must be an integer, got {typename}"):
            render_comparison_svg(rows, width=bad)
        with pytest.raises(TypeError, match=f"width must be an integer, got {typename}"):
            render_volcano_wiener_svg(volc, width=bad)
        with pytest.raises(TypeError, match=f"width must be an integer, got {typename}"):
            render_biophysical_curve_svg(bio, width=bad)
        with pytest.raises(TypeError, match=f"height must be an integer, got {typename}"):
            render_volcano_wiener_svg(volc, height=bad)
        with pytest.raises(TypeError, match=f"height must be an integer, got {typename}"):
            render_biophysical_curve_svg(bio, height=bad)
    for bad, minimum in [(0, 211), (10, 211), (-10, 211)]:
        with pytest.raises(ValueError, match=f"width must be at least {minimum}"):
            render_waterfall_svg(genes, vals, width=bad)
    with pytest.raises(ValueError, match="width must be at least 333"):
        render_comparison_svg(rows, width=332)
    with pytest.raises(ValueError, match="width must be at least 93"):
        render_volcano_wiener_svg(volc, width=92)
    with pytest.raises(ValueError, match="height must be at least 115"):
        render_biophysical_curve_svg(bio, height=114)
    assert 'viewBox="0 0 760 ' in render_waterfall_svg(genes, vals)
    assert "<svg" in render_comparison_svg(rows, width=333)
    assert "<svg" in render_volcano_wiener_svg(volc, width=93, height=115)
    assert "<svg" in render_biophysical_curve_svg(bio, width=93, height=115)


@pytest.mark.parametrize("metric_key", ["pearson", "nope"])
def test_comparison_renderer_rejects_unknown_metric_key(metric_key: str) -> None:
    # Regression: a misspelled metric_key silently rendered all-zero bars
    # instead of failing loudly.
    rows = [
        {"label": "A", "pearson_delta": 0.5},
        {"label": "B", "pearson_delta": 0.25},
    ]
    with pytest.raises(ValueError, match="metric_key .* not present in any row"):
        render_comparison_svg(rows, metric_key=metric_key)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"pred_lfc": [1.0]}, "pred_lfc length 1 must match genes length 2"),
        ({"pred_lfc": [1.0, 2.0, 3.0]}, "pred_lfc length 3 must match genes length 2"),
        (
            {"pred_lfc": [1.0, 2.0], "obs_lfc": [0.5]},
            "obs_lfc length 1 must match genes length 2",
        ),
        (
            {"pred_lfc": [1.0, 2.0], "raw_lfc": [0.1, 0.2, 0.3]},
            "raw_lfc length 3 must match genes length 2",
        ),
    ],
)
def test_waterfall_renderer_rejects_misaligned_lengths(kwargs: dict, match: str) -> None:
    # Regression: mismatched gene/prediction lengths silently truncated the
    # chart, crashed with a raw IndexError, or dropped the truth overlay.
    with pytest.raises(ValueError, match=match):
        render_waterfall_svg(["A", "B"], **kwargs)


def test_waterfall_renderer_rejects_malformed_containers() -> None:
    # Regression: a string genes argument was iterated per character,
    # pred_lfc=None crashed with a raw len() TypeError, and non-string
    # gene labels were silently str()-coerced into chart text.
    genes, vals = ["A", "B"], [1.0, 2.0]
    with pytest.raises(TypeError, match="genes must be a sequence of strings, got str"):
        render_waterfall_svg("AB", vals)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="genes must be a sequence of strings, got NoneType"):
        render_waterfall_svg(None, vals)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="genes entries must be strings, got int"):
        render_waterfall_svg([1, 2], vals)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="pred_lfc must be a sequence of numbers, got NoneType"):
        render_waterfall_svg(genes, None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="pred_lfc must be a sequence of numbers, got str"):
        render_waterfall_svg(genes, "ab")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="obs_lfc must be a sequence of numbers, got int"):
        render_waterfall_svg(genes, vals, obs_lfc=5)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="value must be a real numeric value, got bool"):
        render_waterfall_svg(genes, [True, 2.0])
    with pytest.raises(TypeError, match="value must be a real numeric value, got str"):
        render_waterfall_svg(genes, vals, raw_lfc=["0.5", 1.0])
    assert render_waterfall_svg(genes, vals, obs_lfc=[float("nan"), 0.5])


def test_repr_html_on_result_dataclasses() -> None:
    ctrl = ControlCellState(
        cell_id="c0",
        dataset="k562",
        genes=("G1", "G2", "G3", "G4"),
        expression=np.array([1.2, 0.8, 0.3, 0.05], dtype=np.float32),
    )
    assets = _make_dummy_decoder_assets("k562")
    prompt = build_prompt(
        ctrl,
        GeneticPerturbation("G2", mode="knockdown", kg_sentence="G2 sentence"),
        assets.mean_deltas,
    )
    preds = [
        PredictionBundle(
            prediction_id=f"p_{i}",
            control=ctrl,
            perturbation={"kind": "knockdown", "gene_symbol": "G2"},
            prompt_bundle=prompt,
            raw_text="+G1 -G2",
            reconstruction=reconstruct_expression("+G1 -G2", ctrl, prompt, assets, effective_len_floor=550),
            telemetry={"n_samples": 2},
        )
        for i in range(2)
    ]
    wiener = reconstruct_wiener_ensemble(preds, residual_weight=0.5, wiener_tau=1.0)
    pred = wiener.prediction

    for obj in (wiener.prediction.reconstruction, pred, wiener):
        html_card = obj._repr_html_()
        assert "<svg" in html_card
        assert "G1" in html_card
        assert "Wiener Gate" in html_card

    # Explicitly also test direct helper
    assert "<svg" in render_prediction_card_html(wiener, theme="light")


def test_viz_exporters_reject_malformed_output_paths(tmp_path: Path) -> None:
    # Regression: non-path output arguments failed with generic pathlib
    # TypeErrors, and ''/'.'/directory paths targeted a directory instead
    # of failing at the exporter boundary.
    rows = [{"label": "A", "pearson_delta": 0.5}]
    for bad, typename in [(None, "NoneType"), (123, "int"), (b"x", "bytes"), ([], "list")]:
        with pytest.raises(TypeError, match=f"out_path must be a str or Path, got {typename}"):
            export_observatory_html(bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=f"out_path must be a str or Path, got {typename}"):
            plot_summary_matplotlib(rows, bad)  # type: ignore[arg-type]
    for bad in ("", "   ", ".", tmp_path):
        with pytest.raises(ValueError, match="out_path must be a non-empty file path|out_path must be a file path"):
            export_observatory_html(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="out_path must be a non-empty file path|out_path must be a file path"):
            plot_summary_matplotlib(rows, bad)  # type: ignore[arg-type]
    out = export_observatory_html(tmp_path / "ok.html")
    assert out.is_file()


def test_svg_renderers_reject_malformed_row_label_fields(tmp_path: Path) -> None:
    # Regression: row label/gene/role/is_target values were silently str()/
    # bool()-coerced (123 -> '123', 'yes' -> highlighted target) instead of
    # failing at the renderer boundary.
    for bad, typename in [(123, "int"), (None, "NoneType"), (["A"], "list")]:
        with pytest.raises(TypeError, match=f"comparison row 0 label must be a string, got {typename}"):
            render_comparison_svg([{"label": bad, "pearson_delta": 0.5}])  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=f"comparison row 0 role must be a string, got {typename}"):
            render_comparison_svg([{"label": "A", "pearson_delta": 0.5, "role": bad}])  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=f"volcano gene row 0 gene must be a string, got {typename}"):
            render_volcano_wiener_svg([{"gene": bad, "mu_res": 1.0, "var_res": 0.1}])  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=f"biophysical target row 0 pert must be a string, got {typename}"):
            render_biophysical_curve_svg([{"pert": bad, "ctrl_expr": 1.0, "obs_lfc": 0.5, "raw_lfc": 0.1}])  # type: ignore[arg-type]
    for bad, typename in [("yes", "str"), (123, "int"), ([1], "list")]:
        with pytest.raises(TypeError, match=f"volcano gene row 0 is_target must be a bool, got {typename}"):
            render_volcano_wiener_svg([{"gene": "G1", "mu_res": 1.0, "var_res": 0.1, "is_target": bad}])  # type: ignore[arg-type]
    assert render_comparison_svg([{"label": "A", "pearson_delta": 0.5, "role": "system"}])
    assert render_volcano_wiener_svg([{"gene": "G1", "mu_res": 1.0, "var_res": 0.1, "is_target": True}])
    assert render_biophysical_curve_svg([{"pert": "G1", "ctrl_expr": 1.0, "obs_lfc": 0.5, "raw_lfc": 0.1}])
    # Regression: blank/whitespace labels rendered empty annotations.
    for bad in ("", "   "):
        with pytest.raises(ValueError, match="comparison row 0 label must be non-empty"):
            render_comparison_svg([{"label": bad, "pearson_delta": 0.5}])
        with pytest.raises(ValueError, match="comparison row 0 label must be non-empty"):
            plot_summary_matplotlib([{"label": bad, "pearson_delta": 0.5}], tmp_path / "x.png")
        with pytest.raises(ValueError, match="volcano gene row 0 gene must be non-empty"):
            render_volcano_wiener_svg([{"gene": bad, "mu_res": 1.0, "var_res": 0.1}])
        with pytest.raises(ValueError, match="genes entries must be non-empty"):
            render_waterfall_svg([bad], [0.5])
        with pytest.raises(ValueError, match="biophysical target row 0 pert must be non-empty"):
            render_biophysical_curve_svg([{"pert": bad, "ctrl_expr": 1.0, "obs_lfc": 0.5, "raw_lfc": 0.1}])
        with pytest.raises(ValueError, match="comparison row 0 role must be non-empty"):
            render_comparison_svg([{"label": "A", "role": bad, "pearson_delta": 0.5}])
    assert not (tmp_path / "x.png").exists()


def test_svg_renderers_reject_non_string_titles_and_metric_keys(tmp_path: Path) -> None:
    # Regression: non-string titles crashed raw in html.escape ('NoneType'
    # has no .replace / bytes required), and non-string metric_key values
    # produced misleading not-present errors or unhashable-key crashes.
    rows = [{"label": "A", "pearson_delta": 0.5}]
    volc = [{"gene": "G1", "mu_res": 1.0, "var_res": 0.1}]
    bio = [{"pert": "G1", "ctrl_expr": 1.0, "obs_lfc": 0.5, "raw_lfc": 0.1}]
    for bad, typename in [(None, "NoneType"), (123, "int"), (b"x", "bytes"), (["t"], "list")]:
        with pytest.raises(TypeError, match=f"title must be a string, got {typename}"):
            render_comparison_svg(rows, title=bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=f"title must be a string, got {typename}"):
            render_volcano_wiener_svg(volc, title=bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=f"title must be a string, got {typename}"):
            render_waterfall_svg(["A"], [1.0], title=bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=f"title must be a string, got {typename}"):
            render_biophysical_curve_svg(bio, title=bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="subtitle must be a string, got NoneType"):
        render_comparison_svg(rows, subtitle=None)  # type: ignore[arg-type]
    for bad, typename in [(None, "NoneType"), (123, "int"), (["k"], "list")]:
        with pytest.raises(TypeError, match=f"metric_key must be a string, got {typename}"):
            render_comparison_svg(rows, metric_key=bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=f"metric_key must be a string, got {typename}"):
            plot_summary_matplotlib(rows, tmp_path / "x.png", metric_key=bad)  # type: ignore[arg-type]
    assert not (tmp_path / "x.png").exists()
    assert render_comparison_svg(rows, title="T", subtitle="S")
    # Regression: blank/whitespace titles and metric keys rendered empty
    # headings / misleading not-present metric errors instead of failing
    # at the renderer boundary (subtitle may legitimately be blank).
    for bad in ("", "   "):
        with pytest.raises(ValueError, match="title must be non-empty"):
            render_comparison_svg(rows, title=bad)
        with pytest.raises(ValueError, match="title must be non-empty"):
            render_volcano_wiener_svg(volc, title=bad)
        with pytest.raises(ValueError, match="title must be non-empty"):
            render_waterfall_svg(["A"], [1.0], title=bad)
        with pytest.raises(ValueError, match="title must be non-empty"):
            render_biophysical_curve_svg(bio, title=bad)
        with pytest.raises(ValueError, match="metric_key must be non-empty"):
            render_comparison_svg(rows, metric_key=bad)
        with pytest.raises(ValueError, match="title must be non-empty"):
            plot_summary_matplotlib(rows, tmp_path / "x.png", title=bad)
        with pytest.raises(ValueError, match="metric_key must be non-empty"):
            plot_summary_matplotlib(rows, tmp_path / "x.png", metric_key=bad)
    assert not (tmp_path / "x.png").exists()
    assert render_comparison_svg(rows, subtitle="")


def test_observatory_html_rejects_malformed_data_and_title() -> None:
    # Regression: non-mapping data crashed raw ('int' is not iterable /
    # dictionary update sequence) and non-string titles crashed raw on
    # .replace / html.escape instead of naming the expected types.
    for bad, typename in [(123, "int"), ("x", "str"), (b"x", "bytes"), ([], "list"), (True, "bool")]:
        with pytest.raises(TypeError, match=f"observatory data must be a mapping or None, got {typename}"):
            render_observatory_html(data=bad)  # type: ignore[arg-type]
    for bad, typename in [(None, "NoneType"), (123, "int"), (b"x", "bytes"), (["t"], "list"), ({}, "dict")]:
        with pytest.raises(TypeError, match=f"title must be a string, got {typename}"):
            render_observatory_html(title=bad)  # type: ignore[arg-type]
    assert "<title>Custom</title>" in render_observatory_html(data={"a": 1}, title="Custom")
    assert render_observatory_html()
    # Regression: blank/whitespace titles rendered an empty <title></title>.
    for bad in ("", "   "):
        with pytest.raises(ValueError, match="title must be non-empty"):
            render_observatory_html(title=bad)


def test_prediction_card_html_rejects_wrong_typed_bundle() -> None:
    # Regression: any non-bundle value fell through to the Reconstruction
    # branch and crashed raw with AttributeError on .parse_audit.
    for bad, typename in [(None, "NoneType"), (123, "int"), ("x", "str"), ({}, "dict"), ([], "list")]:
        with pytest.raises(TypeError, match=f"bundle must be a PredictionBundle, WienerEnsembleResult, or ReconstructionResult, got {typename}"):
            render_prediction_card_html(bad)  # type: ignore[arg-type]


def test_export_observatory_html_self_contained(tmp_path: Path) -> None:
    out = export_observatory_html(tmp_path / "observatory.html", title="Custom Offline Observatory")
    assert out.is_file()
    html_text = out.read_text(encoding="utf-8")
    assert "<title>Custom Offline Observatory</title>" in html_text
    assert 'href="/static/' not in html_text
    assert 'src="/static/' not in html_text

    m = re.search(
        r'<script id="cellgemma-preloaded-data" type="application/json">(.*?)</script>',
        html_text,
        flags=re.DOTALL,
    )
    assert m is not None
    embedded = json.loads(m.group(1).replace("<\\/", "</"))
    assert embedded["k562_pooled_14"]["pooled14_oof_wiener_plus_kd"]["deg50_pearson"] > 0.5
    assert embedded["k562_pooled_14"]["pooled14_oof_wiener_plus_kd"]["pearson_delta"] > 0.31


def test_studio_http_server_endpoints_and_mocked_predict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    server = create_studio_server(host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    try:
        st, ct, body = _http_request(f"{base}/")
        assert st == 200 and "text/html" in ct and b"CellGemma+" in body

        st, ct, body = _http_request(f"{base}/static/styles.css")
        assert st == 200 and "text/css" in ct and b"--emerald" in body

        st, ct, body = _http_request(f"{base}/static/app.js")
        assert st == 200 and "javascript" in ct and b"redrawActiveTab" in body

        # Path traversal attempt must fail closed cleanly
        st, _, _ = _http_request(f"{base}/static/../studio.py")
        assert st == 404

        st, ct, body = _http_request(f"{base}/api/bootstrap")
        assert st == 200 and "application/json" in ct
        boot = json.loads(body.decode("utf-8"))
        assert "k562_pooled_14" in boot

        st, _, body = _http_request(f"{base}/api/model_status")
        assert st == 200
        status_json = json.loads(body.decode("utf-8"))
        assert status_json["model_ready"] is False

        for kind in ("overview", "volcano", "waterfall", "biophysics"):
            payload = json.dumps({"kind": kind, "explorer_key": "AQR_2048", "theme": "dark"}).encode("utf-8")
            st, ct, body = _http_request(f"{base}/api/export_svg", data=payload, method="POST")
            assert st == 200 and "image/svg+xml" in ct
            assert ET.fromstring(body.decode("utf-8")).tag.endswith("svg")

        st, ct, body = _http_request(f"{base}/api/export_html", data=b"{}", method="POST")
        assert st == 200 and "text/html" in ct
        assert b"cellgemma-preloaded-data" in body

        # Without a mounted checkpoint, /api/predict returns clean HTTP 400
        st, _, body = _http_request(
            f"{base}/api/predict",
            data=json.dumps({"dataset": "k562", "kind": "knockdown", "gene_symbol": "SMC3"}).encode("utf-8"),
            method="POST",
        )
        assert st == 400
        err_json = json.loads(body.decode("utf-8"))
        assert err_json["ok"] is False
        assert "--model-dir" in err_json["error"]

        # Regression: non-object / undecodable / invalid-JSON bodies used to
        # surface as raw dict() conversion errors instead of clear messages.
        for raw_body, fragment in [
            (b"[1, 2]", "Request body must be a JSON object, got list"),
            (b'"x"', "Request body must be a JSON object, got str"),
            (b"\xff\xfe{}", "Request body is not valid UTF-8"),
            (b"{nope", "Request body is not valid JSON"),
        ]:
            st, _, body = _http_request(f"{base}/api/export_svg", data=raw_body, method="POST")
            assert st == 400
            assert fragment in json.loads(body.decode("utf-8"))["error"]

        # A BOM-prefixed valid body is accepted.
        st, _, body = _http_request(
            f"{base}/api/export_html", data=b"\xef\xbb\xbf{}", method="POST"
        )
        assert st == 200
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    # Also test mocked StudioAppState live inference path cleanly without loading multi-GB weights
    assets = _make_dummy_decoder_assets("k562")
    ctrl = ControlCellState(
        cell_id="pb_k562",
        dataset="k562",
        genes=("G1", "G2", "G3", "G4"),
        expression=np.array([1.2, 0.8, 0.3, 0.05], dtype=np.float32),
    )

    class _DummyEngine:
        def __init__(self, model_dir: Path) -> None:
            self.model_dir = model_dir
            self.model = object()

        def predict_wiener(self, c: ControlCellState, pert: GeneticPerturbation, **kwargs: Any) -> WienerEnsembleResult:
            prompt = build_prompt(
                c,
                GeneticPerturbation(pert.gene_symbol, mode=pert.mode, kg_sentence=f"{pert.gene_symbol} kg"),
                assets.mean_deltas,
            )
            preds = [
                PredictionBundle(
                    prediction_id=f"mock_{i}",
                    control=c,
                    perturbation={"kind": "knockdown", "gene_symbol": pert.gene_symbol},
                    prompt_bundle=prompt,
                    raw_text="+G1 -G2",
                    reconstruction=reconstruct_expression("+G1 -G2", c, prompt, assets, effective_len_floor=550),
                    telemetry={"n_samples": kwargs.get("k", 4), "vetoed_top1_steps": 3, "constraint_outcome": "POST_VALIDATED"},
                )
                for i in range(2)
            ]
            return reconstruct_wiener_ensemble(preds, residual_weight=0.5, wiener_tau=1.0)

    fake_ckpt = tmp_path / "ckpt"
    fake_ckpt.mkdir()
    import cellgemma_plus.studio as studio_mod

    monkeypatch.setattr(studio_mod, "build_pseudobulk_control", lambda ds, model_dir=None: ctrl)
    state = StudioAppState(model_dir=fake_ckpt)
    state._engine = _DummyEngine(fake_ckpt)  # type: ignore[assignment]
    res = state.run_live_prediction({"dataset": "k562", "kind": "knockdown", "gene_symbol": "G2", "k": 4})
    assert res["ok"] is True
    assert res["fsm_vetoes"] == 6
    assert res["constraint_outcome"] == "POST_VALIDATED"
    assert "<svg" in res["card_html"]


def test_matplotlib_summary_export(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    rows = [
        {"label": "Raw CellGemma", "pearson_delta": 0.4484},
        {"label": "CellGemma+ LOO", "pearson_delta": 0.7279},
    ]
    out = plot_summary_matplotlib(rows, tmp_path / "summary.png")
    assert out.is_file() and out.stat().st_size > 1000


def test_matplotlib_summary_export_rejects_unknown_metric_key(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    rows = [
        {"label": "Raw CellGemma", "pearson_delta": 0.4484},
        {"label": "CellGemma+ LOO", "pearson_delta": 0.7279},
    ]
    # Regression: a misspelled metric_key used to silently write a PNG of
    # zero-valued bars instead of failing loudly.
    with pytest.raises(ValueError, match="metric_key .* not present in any row"):
        plot_summary_matplotlib(rows, tmp_path / "summary.png", metric_key="pearson")
    assert not (tmp_path / "summary.png").exists()


def test_studio_security_guards_and_no_k562_fallback(tmp_path: Path) -> None:
    import http.client

    server = create_studio_server(host="127.0.0.1", port=0, max_request_bytes=512)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"

    try:
        # 1. Host header DNS-rebinding rejection (403)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/api/model_status", headers={"Host": "evil.rebind.org:8765"})
        resp = conn.getresponse()
        resp.read()
        conn.close()
        assert resp.status == 403

        # 2. Cross-origin Origin rejection (403)
        req_origin = urllib.request.Request(
            f"{base}/api/export_svg",
            data=json.dumps({"kind": "overview"}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json", "Origin": "https://attacker.example"},
        )
        try:
            urllib.request.urlopen(req_origin, timeout=5)
            pytest.fail("Expected HTTP 403 for cross-origin POST")
        except urllib.error.HTTPError as err:
            assert err.code == 403
        except (ConnectionError, OSError):
            # The server may drop the socket instead of replying; a refused request either way.
            pass

        # 3. Non-JSON POST Content-Type rejection (415) against simple-form CSRF
        req_ctype = urllib.request.Request(
            f"{base}/api/predict",
            data=b'{"dataset":"k562"}',
            method="POST",
            headers={"Content-Type": "text/plain"},
        )
        try:
            urllib.request.urlopen(req_ctype, timeout=5)
            pytest.fail("Expected HTTP 415 for text/plain POST")
        except urllib.error.HTTPError as err:
            assert err.code == 415
        except (ConnectionError, OSError):
            pass

        # 4. Oversized request body rejection (413)
        req_big = urllib.request.Request(
            f"{base}/api/export_svg",
            data=json.dumps({"kind": "overview", "pad": "x" * 1024}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            urllib.request.urlopen(req_big, timeout=5)
            pytest.fail("Expected HTTP 413 for oversized POST payload")
        except urllib.error.HTTPError as err:
            assert err.code == 413
        except (ConnectionError, OSError):
            pass
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    # 5. Non-loopback bind emits explicit security warning
    with pytest.warns(UserWarning, match="loopback|0\\.0\\.0\\.0"):
        lan_srv = create_studio_server(host="0.0.0.0", port=0)
        lan_srv.server_close()

    # 6. Unknown/unmounted control dataset must fail closed (no silent fallback to k562 cell0)
    ctrl_dir = tmp_path / "ckpt_k562_only"
    ctrl_dir.mkdir()
    (ctrl_dir / "controls_sample.json").write_text(
        json.dumps({"k562": {"genes": ["G1", "G2"], "cells": [{"cell_id": "c0", "expression": [1.0, 2.0]}]}}),
        encoding="utf-8",
    )

    class _SentinelEngine:
        def __init__(self, model_dir: Path) -> None:
            self.model_dir = model_dir
            self.model = object()

        def predict_wiener(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Should never reach predict_wiener via silent K562 fallback")

    st = StudioAppState(model_dir=ctrl_dir)
    st._engine = _SentinelEngine(ctrl_dir)  # type: ignore[assignment]
    with pytest.raises((KeyError, ValueError), match="hepg2|controls"):
        st.run_live_prediction({"dataset": "hepg2", "kind": "knockdown", "gene_symbol": "G1"})


@pytest.mark.parametrize(
    "kd_frac", [float("nan"), float("inf"), -0.5, 2.0]
)
def test_studio_live_prediction_rejects_out_of_range_knockdown_fraction(kd_frac: float) -> None:
    # Regression: an out-of-range knockdown_remaining_fraction used to sail
    # through request parsing and only fail (or be ignored) deep inside
    # prediction, instead of failing at the request boundary.
    state = StudioAppState(showcase_override={})
    with pytest.raises(ValueError, match="knockdown_remaining_fraction must lie in \\[0, 1\\]"):
        state.run_live_prediction(
            {
                "dataset": "k562",
                "kind": "knockdown",
                "gene_symbol": "G1",
                "knockdown_remaining_fraction": kd_frac,
            }
        )


@pytest.mark.parametrize(
    "req,match",
    [
        ({"kind": "waterfall", "tau": float("nan")}, "tau must be finite and non-negative"),
        ({"kind": "waterfall", "tau": -1.0}, "tau must be finite and non-negative"),
        (
            {"kind": "waterfall", "residual_weight": float("inf")},
            "residual_weight must be finite",
        ),
        (
            {"kind": "biophysics", "alpha": float("nan")},
            "alpha must lie in \\[0, 1\\]",
        ),
        ({"kind": "biophysics", "alpha": 2.0}, "alpha must lie in \\[0, 1\\]"),
    ],
)
def test_studio_export_svg_rejects_invalid_parameters(req: dict, match: str) -> None:
    # Regression: non-finite tau/residual_weight used to poison the waterfall
    # prediction formula and silently render mean-shift-only bars.
    state = StudioAppState()
    with pytest.raises(ValueError, match=match):
        state.export_svg(req)


def test_studio_rejects_malformed_numeric_request_fields() -> None:
    # Regression: bool/string/complex JSON-adjacent values were silently
    # float()-converted (True -> 1.0, "0.5" -> 0.5, np.complex discarding
    # its imaginary part) in concentration, knockdown fraction, and SVG
    # export parameters instead of failing at the request boundary.
    from decimal import Decimal
    from fractions import Fraction

    state = StudioAppState(showcase_override={})
    bad_values = [
        (True, "bool"),
        (np.bool_(True), "bool"),
        ("1.5", "str"),
        ("abc", "str"),
        (None, "NoneType"),
        ([1.5], "list"),
        ({"a": 1.5}, "dict"),
        (1.5 + 1j, "complex"),
        (np.complex128(1.5 + 1j), "complex"),
    ]
    for bad, typename in bad_values:
        with pytest.raises(TypeError, match=f"concentration must be a real numeric value, got {typename}"):
            state.run_live_prediction(
                {
                    "dataset": "k562",
                    "kind": "small_molecule",
                    "drug_name": "Drug",
                    "smiles": "CCO",
                    "concentration": bad,
                }
            )
        # None is the documented "knockdown prior off" sentinel (the
        # frontend sends null for a blank field), so it passes through.
        if bad is not None:
            with pytest.raises(TypeError, match=f"knockdown_remaining_fraction must be a real numeric value, got {typename}"):
                state.run_live_prediction(
                    {
                        "dataset": "k562",
                        "kind": "knockdown",
                        "gene_symbol": "G1",
                        "knockdown_remaining_fraction": bad,
                    }
                )

    # Genuine real numerics pass the request boundary and only fail later
    # because this state has no checkpoint mounted.
    for good in [1.5, 2, np.float64(1.5), np.float32(1.5), np.int64(2), Decimal("1.5"), Fraction(3, 2)]:
        with pytest.raises(FileNotFoundError, match="No local CellGemma checkpoint"):
            state.run_live_prediction(
                {
                    "dataset": "k562",
                    "kind": "small_molecule",
                    "drug_name": "Drug",
                    "smiles": "CCO",
                    "concentration": good,
                }
            )

    # Regression: k/max_new_tokens used raw int(...) so bool/string/float
    # and NumPy complex values silently coerced (True->1, "3"->3, 3.9->3)
    # instead of failing at the request boundary.
    int_bad = [
        (True, "bool"),
        (np.bool_(True), "bool"),
        ("3", "str"),
        (3.0, "float"),
        (3.9, "float"),
        (None, "NoneType"),
        ([3], "list"),
        (3 + 1j, "complex"),
        (np.complex128(3 + 1j), "complex"),
        (Decimal("3"), "Decimal"),
        (Fraction(3, 1), "Fraction"),
    ]
    for bad, typename in int_bad:
        with pytest.raises(TypeError, match=f"k must be an integer, got {typename}"):
            state.run_live_prediction(
                {"dataset": "k562", "kind": "knockdown", "gene_symbol": "G1", "k": bad}
            )
        with pytest.raises(TypeError, match=f"max_new_tokens must be an integer, got {typename}"):
            state.run_live_prediction(
                {"dataset": "k562", "kind": "knockdown", "gene_symbol": "G1", "max_new_tokens": bad}
            )
    for good in [3, np.int64(3), np.int32(3)]:
        with pytest.raises(FileNotFoundError, match="No local CellGemma checkpoint"):
            state.run_live_prediction(
                {"dataset": "k562", "kind": "knockdown", "gene_symbol": "G1", "k": good, "max_new_tokens": good}
            )
    with pytest.raises(TypeError, match="bound_port must be an integer, got str"):
        StudioAppState(showcase_override={}, bound_port="8765")
    with pytest.raises(TypeError, match="max_request_bytes must be an integer, got float"):
        StudioAppState(showcase_override={}, max_request_bytes=1.5)

    svg_state = StudioAppState()
    for field, typename in [("tau", "bool"), ("residual_weight", "str"), ("alpha", "complex")]:
        bad = {"tau": True, "residual_weight": "0.5", "alpha": 0.2 + 0.1j}[field]
        kind = "biophysics" if field == "alpha" else "waterfall"
        with pytest.raises(TypeError, match=f"{field} must be a real numeric value, got {typename}"):
            svg_state.export_svg({"kind": kind, field: bad})


def test_viz_theme_rejects_unknown_or_malformed_values() -> None:
    from cellgemma_plus.viz import _theme, render_volcano_wiener_svg

    rows = [{"gene": "G1", "mu_res": 1.0, "var_res": 0.1, "is_target": True}]
    assert _theme("dark")["bg"] == "#0b111c"
    assert _theme("light")["bg"] == "#ffffff"
    assert _theme(" DARK ")["bg"] == "#0b111c"
    assert _theme("Light")["bg"] == "#ffffff"
    assert "ffffff" in render_volcano_wiener_svg(rows, theme="light")
    for bad in ["drak", "darkk", "", "   ", "auto"]:
        with pytest.raises(ValueError, match="theme must be one of"):
            _theme(bad)
        with pytest.raises(ValueError, match="theme must be one of"):
            render_volcano_wiener_svg(rows, theme=bad)
    for bad, typename in [(None, "NoneType"), (123, "int"), (True, "bool"), (["dark"], "list")]:
        with pytest.raises(TypeError, match=f"theme must be a string, got {typename}"):
            _theme(bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=f"theme must be a string, got {typename}"):
            render_volcano_wiener_svg(rows, theme=bad)  # type: ignore[arg-type]


def test_viz_finite_rejects_malformed_numeric_values() -> None:
    from decimal import Decimal
    from fractions import Fraction

    from cellgemma_plus.viz import _finite, render_comparison_svg, render_volcano_wiener_svg

    # Regression: _finite float() coerced "1.5"/True and crashed raw on
    # complex/None/list, making renderer ingestion inconsistent.
    assert _finite(1.5) == 1.5
    assert _finite(np.int64(2)) == 2.0
    assert _finite(Decimal("1.5")) == 1.5
    assert _finite(Fraction(1, 2)) == 0.5
    assert _finite(float("nan"), default=0.25) == 0.25
    assert _finite(float("inf"), default=float("nan")) == 0.0
    for bad, match in [
        ("1.5", "value must be a real numeric value, got str"),
        (True, "value must be a real numeric value, got bool"),
        (np.bool_(True), "value must be a real numeric value, got bool"),
        (1 + 1j, "value must be a real numeric value, got complex"),
        (None, "value must be a real numeric value, got NoneType"),
        ([1.0], "value must be a real numeric value, got list"),
    ]:
        with pytest.raises(TypeError, match=match):
            _finite(bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="default must be a real numeric value"):
        _finite(float("nan"), default="0")  # type: ignore[arg-type]
    rows = [{"gene": "G1", "mu_res": "1.5", "var_res": 0.1}]
    with pytest.raises(TypeError, match="value must be a real numeric value, got str"):
        render_volcano_wiener_svg(rows)
    with pytest.raises(TypeError, match="value must be a real numeric value, got bool"):
        render_comparison_svg([{"label": "A", "pearson_delta": True}])


def test_studio_entry_points_reject_non_mapping_requests() -> None:
    # Regression: non-mapping requests crashed raw with AttributeError
    # ('... object has no attribute get') in both studio entry points.
    state = StudioAppState()
    for bad, typename in [(None, "NoneType"), (123, "int"), ("x", "str"), ([], "list")]:
        with pytest.raises(TypeError, match=f"req must be a mapping, got {typename}"):
            state.export_svg(bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=f"req must be a mapping, got {typename}"):
            state.run_live_prediction(bad)  # type: ignore[arg-type]


def test_studio_export_svg_rejects_unknown_explorer_key() -> None:
    # Regression: an unknown explorer_key used to silently fall back to the
    # first explorer, rendering another gene's plot under the requested label.
    state = StudioAppState()
    with pytest.raises(ValueError, match="Unknown explorer_key 'NOPE_XYZ'"):
        state.export_svg({"kind": "volcano", "explorer_key": "NOPE_XYZ"})
    # Regression: invalid kinds previously fell through to the explorer
    # lookup and reported an unknown explorer_key instead of the bad kind;
    # case/whitespace variants missed the overview/kind dispatch entirely.
    for bad_kind in ("bogus", "", "  ", "WATERFALL_X"):
        with pytest.raises(ValueError, match="SVG export kind|kind must be non-empty"):
            state.export_svg({"kind": bad_kind})
    with pytest.raises(ValueError, match="Unknown SVG export kind"):
        state.export_svg({"kind": "bogus", "explorer_key": "NOPE_XYZ"})


def test_studio_state_and_server_reject_malformed_bind_arguments() -> None:
    # Regression: bad host/port crashed raw in socket binding (OverflowError
    # for out-of-range ports, TypeError for non-string hosts), and bad
    # dtype/showcase_override/model_dir were silently stored.
    from cellgemma_plus.studio import create_studio_server

    for kwargs, match in [
        ({"host": None}, "host must be a string, got NoneType"),
        ({"host": 123}, "host must be a string, got int"),
        ({"host": b"127.0.0.1"}, "host must be a string, got bytes"),
        # Regression: blank host bound all interfaces (0.0.0.0) behind only
        # a warning, exposing unauthenticated endpoints on every NIC.
        ({"host": ""}, "host must be non-empty"),
        ({"host": "   "}, "host must be non-empty"),
        ({"port": -1}, r"bound_port must lie in \[0, 65535\]"),
        ({"port": 70000}, r"bound_port must lie in \[0, 65535\]"),
        ({"port": "8765"}, "bound_port must be an integer, got str"),
        ({"port": True}, "bound_port must be an integer, got bool"),
    ]:
        with pytest.raises((TypeError, ValueError), match=match):
            create_studio_server(**kwargs)  # type: ignore[arg-type]
    for kwargs, exc, match in [
        ({"dtype": 123}, TypeError, "dtype must be a string, got int"),
        ({"dtype": "float64"}, ValueError, "dtype must be one of"),
        ({"showcase_override": []}, TypeError, "showcase_override must be a mapping or None, got list"),
        ({"allow_cpu": "yes"}, TypeError, "allow_cpu must be a bool, got str"),
        ({"allow_cpu": 1}, TypeError, "allow_cpu must be a bool, got int"),
        ({"allow_cpu": None}, TypeError, "allow_cpu must be a bool, got NoneType"),
        ({"bind_host": None}, TypeError, "bind_host must be a string, got NoneType"),
        ({"bound_port": -1}, ValueError, r"bound_port must lie in \[0, 65535\]"),
        ({"model_dir": 123}, TypeError, "model_dir must be a str or Path, got int"),
        # Regression: blank model_dir became Path('.') (the cwd), so the
        # studio reported a mounted checkpoint and loaded from the cwd.
        ({"model_dir": ""}, ValueError, "model_dir must be non-empty"),
        ({"model_dir": "   "}, ValueError, "model_dir must be non-empty"),
    ]:
        with pytest.raises(exc, match=match):
            StudioAppState(**kwargs)  # type: ignore[arg-type]
    assert StudioAppState().bound_port == 8765


def test_studio_rejects_malformed_request_string_fields() -> None:
    # Regression: non-string request fields were stringified ('123',
    # 'None') and flowed to path/engine construction instead of failing
    # at the request boundary.
    st = StudioAppState(showcase_override={
        "k562_pooled_14": {"raw_cellgemma_readme_t0p7": {"pearson_delta": .5}, "mean_shift_baseline": {"pearson_delta": .4}, "system_wiener_zero_fit": {"pearson_delta": .6}, "pooled14_oof_wiener_plus_kd": {"pearson_delta": .7}},
        "gene_explorers": {}, "k562_targets_biokd": [],
    })
    for field, bad, tn in [("dataset", 123, "int"), ("dataset", None, "NoneType"), ("kind", [], "list"), ("gene_symbol", 123, "int"), ("gene_symbol", None, "NoneType")]:
        req = {"kind": "knockdown", "gene_symbol": "G1", "dataset": "k562"}
        req[field] = bad
        with pytest.raises(TypeError, match=f"{field} must be a string, got {tn}"):
            st.run_live_prediction(req)
    for req, field, tn in [
        ({"kind": "small_molecule", "drug_name": 123}, "drug_name", "int"),
        ({"kind": "small_molecule", "smiles": 123}, "smiles", "int"),
        ({"kind": "clinical", "gene_symbol": None}, "gene_symbol", "NoneType"),
    ]:
        with pytest.raises(TypeError, match=f"{field} must be a string, got {tn}"):
            st.run_live_prediction(req)
    for field, bad, tn in [("kind", 123, "int"), ("theme", None, "NoneType"), ("metric", 123, "int")]:
        req = {"kind": "overview", "theme": "dark"}
        req[field] = bad
        with pytest.raises(TypeError, match=f"{field} must be a string, got {tn}"):
            st.export_svg(req)
    with pytest.raises(TypeError, match="explorer_key must be a string, got int"):
        st.export_svg({"kind": "volcano", "explorer_key": 123})
    # Regression: blank dataset/kind passed the string check, normalized to
    # '', and only failed after engine/model loading instead of up front.
    for field in ("dataset", "kind"):
        for bad in ("", "   "):
            req = {"kind": "knockdown", "gene_symbol": "G1", "dataset": "k562"}
            req[field] = bad
            with pytest.raises(ValueError, match=f"{field} must be non-empty"):
                st.run_live_prediction(req)


def test_comparison_renderers_reject_falsy_malformed_metrics(tmp_path) -> None:
    # Regression: `r.get(metric_key, 0.0) or 0.0` silently plotted None/''
    # (and any falsy non-number) as a +0.0000 bar instead of failing.
    rows = [{"label": "A", "pearson_delta": None}]
    with pytest.raises(TypeError, match="value must be a real numeric value, got NoneType"):
        render_comparison_svg(rows)
    with pytest.raises(TypeError, match="value must be a real numeric value, got str"):
        render_comparison_svg([{"label": "A", "pearson_delta": ""}])

    mpl_rows = [{"label": "A", "pearson_delta": None}]
    out = tmp_path / "x.png"
    with pytest.raises(TypeError, match="value must be a real numeric value, got NoneType"):
        plot_summary_matplotlib(mpl_rows, out)
    assert not out.exists()

    # Genuine zero still renders.
    assert "+0.0000" in render_comparison_svg([{"label": "A", "pearson_delta": 0}])


def test_launch_studio_rejects_malformed_open_browser(monkeypatch) -> None:
    # Regression: open_browser was consumed by truthiness, so 'yes'/1/None
    # silently toggled browser opening instead of failing at launch.
    from cellgemma_plus import studio as studio_mod

    class _FakeServer:
        server_address = ("127.0.0.1", 9999)
        def serve_forever(self): pass
        def server_close(self): pass

    monkeypatch.setattr(studio_mod, "create_studio_server", lambda **kw: _FakeServer())
    for bad, typename in [("yes", "str"), (1, "int"), (None, "NoneType"), ([], "list")]:
        with pytest.raises(TypeError, match=f"open_browser must be a bool, got {typename}"):
            studio_mod.launch_studio(open_browser=bad)  # type: ignore[arg-type]
    assert studio_mod.launch_studio(open_browser=False) == 0


def test_studio_server_refuses_shared_port_binding(monkeypatch):
    """On Windows SO_REUSEADDR lets a second server bind an in-use port silently; the studio
    server must disable address reuse there (and fail loudly) instead."""
    import socket
    from cellgemma_plus import studio as studio_mod

    # Simulate the Windows branch on any host.
    monkeypatch.setattr(studio_mod, "_is_windows", lambda: True)
    s1 = studio_mod.create_studio_server(host="127.0.0.1", port=0, showcase_override={})
    try:
        assert s1.allow_reuse_address is False
        port = s1.server_address[1]
        with pytest.raises(OSError):
            s2 = studio_mod.create_studio_server(host="127.0.0.1", port=port, showcase_override={})
            s2.server_close()
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            assert s1.socket.getsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE) == 1
    finally:
        s1.server_close()


def test_svg_renderers_reject_empty_rows(tmp_path) -> None:
    # Regression: empty inputs silently rendered blank charts.
    with pytest.raises(ValueError, match="comparison rows must be non-empty"):
        render_comparison_svg([], metric_key="pearson_delta")
    with pytest.raises(ValueError, match="volcano gene_rows must be non-empty"):
        render_volcano_wiener_svg([])
    with pytest.raises(ValueError, match="biophysical target_rows must be non-empty"):
        render_biophysical_curve_svg([])
    with pytest.raises(ValueError, match="genes must be non-empty"):
        render_waterfall_svg([], pred_lfc=np.array([]))
    png = tmp_path / "empty.png"
    with pytest.raises(ValueError, match="comparison rows must be non-empty"):
        plot_summary_matplotlib([], png)
    assert not png.exists()


def test_file_exporters_reject_wrong_suffix(tmp_path) -> None:
    # Regression: observatory export silently wrote HTML into .json/.txt
    # files; the Matplotlib exporter failed only after rendering.
    for bad in ("o.json", "o.txt", "o"):
        target = tmp_path / bad
        with pytest.raises(ValueError, match=r"out_path must have one of the suffixes"):
            export_observatory_html(target)
        assert not target.exists()
    txt = tmp_path / "o.txt"
    with pytest.raises(ValueError, match=r"out_path must have one of the suffixes"):
        plot_summary_matplotlib([{"label": "a", "pearson_delta": 1.0}], txt)
    assert not txt.exists()
    assert export_observatory_html(tmp_path / "ok.htm").exists()
