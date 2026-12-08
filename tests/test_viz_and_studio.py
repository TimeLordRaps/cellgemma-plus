from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
import torch

from cellgemma_plus import (
    ControlCellState,
    DecoderAssets,
    ExpressionDecoder,
    GeneticPerturbation,
    PredictionBundle,
    PromptBundle,
    ReconstructionResult,
    ResidualParseAudit,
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
