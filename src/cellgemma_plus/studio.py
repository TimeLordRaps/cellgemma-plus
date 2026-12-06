"""Local GUI web server and REST API for CellGemma+ Observatory (`cellgemma-plus-ui`)."""

from __future__ import annotations

import argparse
import functools
import ipaddress
import json
import mimetypes
import os
import sys
import threading
import time
import warnings
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlparse

import torch

from .assets import build_pseudobulk_control, load_control_sample
from .fsm import CellGemmaPlusEngine
from .types import (
    ClinicalPerturbation,
    GeneticPerturbation,
    SmallMoleculePerturbation,
)
from .viz import (
    export_observatory_html,
    load_showcase_data,
    render_biophysical_curve_svg,
    render_comparison_svg,
    render_observatory_html,
    render_prediction_card_html,
    render_volcano_wiener_svg,
    render_waterfall_svg,
)

_STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_REQUEST_BYTES = 16 * 1024 * 1024


class _PayloadTooLargeError(ValueError):
    """Raised when an HTTP POST body exceeds the configured byte limit."""


def _is_windows() -> bool:
    return sys.platform == "win32"


class _ExclusiveThreadingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer that refuses to share a port.

    The stdlib default sets SO_REUSEADDR, which on Windows lets a second process bind a port
    that is already being listened on, so the studio could report "running" while requests
    reach another application. Disable reuse and, on Windows, request exclusive use.
    """

    def server_bind(self) -> None:
        import socket

        if _is_windows():
            # POSIX keeps SO_REUSEADDR (fast restart; it cannot steal a live listener there).
            self.allow_reuse_address = False
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def _is_loopback_host(host: str) -> bool:
    h = str(host or "").strip().lower().strip("[]")
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _parse_host_header(raw_host: str) -> Optional[Tuple[str, Optional[int]]]:
    val = str(raw_host or "").strip()
    if not val:
        return None
    if val.startswith("["):
        end = val.find("]")
        if end < 0:
            return None
        host = val[1:end].lower()
        rest = val[end + 1 :]
        if not rest:
            return host, None
        if rest.startswith(":") and rest[1:].isdigit():
            return host, int(rest[1:])
        return None
    if ":" in val:
        host_part, port_part = val.rsplit(":", 1)
        if not port_part.isdigit():
            return None
        return host_part.lower(), int(port_part)
    return val.lower(), None


class StudioAppState:
    """Thread-safe container for Observatory datasets and lazy-loaded CellGemma engine."""

    def __init__(
        self,
        *,
        model_dir: Optional[str | Path] = None,
        dtype: str = "bfloat16",
        allow_cpu: bool = True,
        showcase_override: Optional[Dict[str, Any]] = None,
        max_request_bytes: int = MAX_REQUEST_BYTES,
        bind_host: str = "127.0.0.1",
        bound_port: int = 8765,
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.dtype = dtype
        self.allow_cpu = allow_cpu
        self.max_request_bytes = max(1, int(max_request_bytes))
        self.bind_host = str(bind_host)
        self.bound_port = int(bound_port)
        self._lock = threading.Lock()
        self._engine: Optional[CellGemmaPlusEngine] = None
        self._data: Dict[str, Any] = showcase_override if showcase_override is not None else load_showcase_data()

    def status_payload(self) -> Dict[str, Any]:
        model_ready = bool(self.model_dir is not None and self.model_dir.exists())
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        return {
            "ok": True,
            "model_ready": model_ready,
            "model_loaded": self._engine is not None and self._engine.model is not None,
            "device": device,
            "dtype": self.dtype,
        }

    def _get_engine(self) -> CellGemmaPlusEngine:
        if self.model_dir is None or not self.model_dir.exists():
            raise FileNotFoundError(
                "No local CellGemma checkpoint mounted. Restart studio with --model-dir <path>."
            )
        if self._engine is None:
            self._engine = CellGemmaPlusEngine(
                self.model_dir, dtype=self.dtype, allow_cpu=self.allow_cpu
            )
        return self._engine

    def run_live_prediction(self, req: Mapping[str, Any]) -> Dict[str, Any]:
        dataset = str(req.get("dataset", "k562")).strip().lower()
        kind = str(req.get("kind", "knockdown")).strip().lower()
        k = max(1, min(8, int(req.get("k", 4))))
        max_new_tokens = max(32, min(4096, int(req.get("max_new_tokens", 512))))
        kd_frac = req.get("knockdown_remaining_fraction", 0.20)
        kd_alpha = float(kd_frac) if kd_frac is not None and kind == "knockdown" else None

        if kind in ("knockdown", "cytokine"):
            pert = GeneticPerturbation(str(req.get("gene_symbol", "SMC3")), mode=kind)
            label = f"{dataset.upper()} · {pert.gene_symbol} ({kind})"
        elif kind == "small_molecule":
            pert = SmallMoleculePerturbation(
                str(req.get("drug_name", "")),
                str(req.get("smiles", "")),
                float(req.get("concentration", 0.5)),
            )
            label = f"{dataset.upper()} · {pert.drug_name}"
        elif kind == "clinical":
            pert = ClinicalPerturbation(str(req.get("gene_symbol", "treatment")))
            label = f"{dataset.upper()} · {pert.treatment_name}"
        else:
            raise ValueError(f"Unsupported perturbation kind {kind!r}")

        with self._lock:
            engine = self._get_engine()
            try:
                ctrl = build_pseudobulk_control(dataset, model_dir=engine.model_dir)
            except KeyError as exc:
                raise ValueError(
                    f"Dataset {dataset!r} has no reference control cells in controls_sample.json; "
                    "refusing silent K562 fallback."
                ) from exc
            t0 = time.perf_counter()
            res = engine.predict_wiener(
                ctrl,
                pert,
                k=k,
                max_new_tokens=max_new_tokens,
                effective_len_floor=550 if max_new_tokens < 1024 else None,
                knockdown_remaining_fraction=kd_alpha,
            )
            wall_s = round(time.perf_counter() - t0, 2)

        return {
            "ok": True,
            "label": label,
            "wall_time_s": wall_s,
            "mean_jaccard_topk": round(res.mean_jaccard_topk, 4),
            "suppressed_noisy_genes": res.suppressed_noisy_genes,
            "fsm_vetoes": res.prediction.telemetry.get("vetoed_top1_steps", 0),
            "constraint_outcome": res.prediction.telemetry.get("constraint_outcome", "UNKNOWN"),
            "card_html": render_prediction_card_html(res),
        }

    def export_svg(self, req: Mapping[str, Any]) -> str:
        kind = str(req.get("kind", "overview"))
        theme = str(req.get("theme", "dark"))
        if kind == "overview":
            s = self._data["k562_pooled_14"]
            metric = str(req.get("metric", "pearson_delta"))
            rows = [
                {"label": "Raw CellGemma (T=0.7)", "role": "amber", **s["raw_cellgemma_readme_t0p7"]},
                {"label": "Mean-Shift Baseline", "role": "slate", **s["mean_shift_baseline"]},
                {"label": "CellGemma+ Wiener (0-Fit)", "role": "cyan", **s["system_wiener_zero_fit"]},
                {"label": "CellGemma+ LOO (+KD)", "role": "emerald", **s["pooled14_oof_wiener_plus_kd"]},
            ]
            return render_comparison_svg(rows, metric_key=metric, theme=theme)
        ex_key = str(req.get("explorer_key", "AQR_2048"))
        exp = self._data["gene_explorers"].get(ex_key) or next(iter(self._data["gene_explorers"].values()))
        tau = float(req.get("tau", 1.0))
        rw = float(req.get("residual_weight", 0.5))
        alpha = float(req.get("alpha", 0.20))
        if kind == "volcano":
            return render_volcano_wiener_svg(exp["genes"], tau=tau, residual_weight=rw, title=f"{exp['gene']} Wiener SNR Gate", theme=theme)
        if kind == "waterfall":
            genes = [r["gene"] for r in exp["genes"]]
            obs = [r["obs_lfc"] for r in exp["genes"]]
            raw = [r["raw_lfc"] for r in exp["genes"]]
            pred = [
                r["mean_shift"] + rw * r["mu_res"] * ((r["mu_res"] ** 2) / (r["mu_res"] ** 2 + tau * r["var_res"] + 1e-8))
                for r in exp["genes"]
            ]
            return render_waterfall_svg(genes, pred, obs_lfc=obs, raw_lfc=raw, top_n=20, title=f"{exp['gene']} Top-20 DEGs", theme=theme)
        if kind == "biophysics":
            return render_biophysical_curve_svg(self._data["k562_targets_biokd"], alpha=alpha, theme=theme)
        raise ValueError(f"Unknown SVG export kind {kind!r}")


def _make_handler(app_state: StudioAppState) -> type[BaseHTTPRequestHandler]:
    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_bytes(self, payload: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(obj, allow_nan=False).encode("utf-8")
            self._send_bytes(raw, "application/json; charset=utf-8", status=status)

        def _validate_host_and_origin(self) -> bool:
            parsed_host = _parse_host_header(self.headers.get("Host", ""))
            if parsed_host is None:
                self._send_json({"ok": False, "error": "Missing or malformed Host header"}, HTTPStatus.FORBIDDEN)
                return False
            hdr_host, hdr_port = parsed_host
            expected_port = int(getattr(self.server, "server_address", (None, app_state.bound_port))[1])
            is_loopback = _is_loopback_host(app_state.bind_host)

            if is_loopback:
                if not _is_loopback_host(hdr_host):
                    self._send_json({"ok": False, "error": f"Disallowed Host {hdr_host!r}"}, HTTPStatus.FORBIDDEN)
                    return False
                if hdr_port is not None and hdr_port != expected_port:
                    self._send_json({"ok": False, "error": "Host port mismatch"}, HTTPStatus.FORBIDDEN)
                    return False
            else:
                allowed = {app_state.bind_host.lower().strip("[]"), "127.0.0.1", "localhost", "::1"}
                if app_state.bind_host not in ("0.0.0.0", "::", "") and hdr_host not in allowed:
                    self._send_json({"ok": False, "error": f"Disallowed Host {hdr_host!r}"}, HTTPStatus.FORBIDDEN)
                    return False

            sec_fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sec_fetch_site == "cross-site":
                self._send_json({"ok": False, "error": "Cross-site requests are forbidden"}, HTTPStatus.FORBIDDEN)
                return False

            raw_origin = self.headers.get("Origin")
            if raw_origin is not None:
                orig = raw_origin.strip()
                if not orig or orig.lower() == "null":
                    self._send_json({"ok": False, "error": "Null or empty Origin forbidden"}, HTTPStatus.FORBIDDEN)
                    return False
                po = urlparse(orig)
                o_host = (po.hostname or "").lower()
                if po.scheme not in ("http", "https") or not o_host:
                    self._send_json({"ok": False, "error": "Malformed Origin"}, HTTPStatus.FORBIDDEN)
                    return False
                if is_loopback:
                    if not _is_loopback_host(o_host) or (po.port is not None and po.port != expected_port):
                        self._send_json({"ok": False, "error": f"Disallowed Origin {orig!r}"}, HTTPStatus.FORBIDDEN)
                        return False
                elif o_host != hdr_host or (po.port is not None and po.port != expected_port):
                    self._send_json({"ok": False, "error": f"Origin mismatch {orig!r}"}, HTTPStatus.FORBIDDEN)
                    return False
            return True

        def _read_json(self) -> Dict[str, Any]:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                return {}
            try:
                length = int(raw_len.strip())
            except ValueError as exc:
                raise ValueError("Invalid Content-Length header") from exc
            if length < 0:
                raise ValueError("Negative Content-Length header")
            if length > app_state.max_request_bytes:
                raise _PayloadTooLargeError(
                    f"Request body {length} bytes exceeds limit of {app_state.max_request_bytes} bytes"
                )
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return dict(json.loads(raw.decode("utf-8")))

        def do_GET(self) -> None:
            if not self._validate_host_and_origin():
                return
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send_bytes((_STATIC_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
                return
            if path.startswith("/static/"):
                rel = path[len("/static/"):]
                target = (_STATIC_DIR / rel).resolve()
                if not target.is_relative_to(_STATIC_DIR.resolve()) or not target.is_file():
                    self._send_json({"ok": False, "error": "Not found"}, HTTPStatus.NOT_FOUND)
                    return
                ctype, _ = mimetypes.guess_type(str(target))
                if target.suffix == ".js":
                    ctype = "application/javascript; charset=utf-8"
                elif target.suffix == ".css":
                    ctype = "text/css; charset=utf-8"
                self._send_bytes(target.read_bytes(), ctype or "application/octet-stream")
                return
            if path == "/api/bootstrap":
                self._send_json(app_state._data)
                return
            if path == "/api/model_status":
                self._send_json(app_state.status_payload())
                return
            self._send_json({"ok": False, "error": "Unknown endpoint"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if not self._validate_host_and_origin():
                return
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":
                self._send_json(
                    {"ok": False, "error": "Content-Type must be application/json"},
                    HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                )
                return
            path = urlparse(self.path).path
            try:
                req = self._read_json()
                if path == "/api/predict":
                    self._send_json(app_state.run_live_prediction(req))
                elif path == "/api/export_svg":
                    svg = app_state.export_svg(req)
                    self._send_bytes(svg.encode("utf-8"), "image/svg+xml; charset=utf-8")
                elif path == "/api/export_html":
                    doc = render_observatory_html(data=req.get("data") or app_state._data)
                    self._send_bytes(doc.encode("utf-8"), "text/html; charset=utf-8")
                else:
                    self._send_json({"ok": False, "error": "Unknown endpoint"}, HTTPStatus.NOT_FOUND)
            except _PayloadTooLargeError as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            except Exception as exc:
                self._send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, HTTPStatus.BAD_REQUEST)

    return StudioHandler


def create_studio_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    model_dir: Optional[str | Path] = None,
    dtype: str = "bfloat16",
    showcase_override: Optional[Dict[str, Any]] = None,
    max_request_bytes: int = MAX_REQUEST_BYTES,
) -> ThreadingHTTPServer:
    """Instantiate a local ThreadingHTTPServer serving CellGemma+ Observatory."""
    if not _is_loopback_host(host):
        msg = (
            f"SECURITY WARNING: Binding CellGemma+ Studio to non-loopback address {host!r}:{port}. "
            "Endpoints are unauthenticated and expose local GPU inference."
        )
        warnings.warn(msg, UserWarning, stacklevel=2)
        print(msg, file=sys.stderr, flush=True)
    state = StudioAppState(
        model_dir=model_dir,
        dtype=dtype,
        showcase_override=showcase_override,
        max_request_bytes=max_request_bytes,
        bind_host=host,
        bound_port=port,
    )
    handler = _make_handler(state)
    srv = _ExclusiveThreadingHTTPServer((host, port), handler)
    state.bound_port = int(srv.server_address[1])
    return srv


def launch_studio(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    model_dir: Optional[str | Path] = None,
    dtype: str = "bfloat16",
    open_browser: bool = True,
) -> int:
    """Start interactive CellGemma+ Observatory web server."""
    server = create_studio_server(host=host, port=port, model_dir=model_dir, dtype=dtype)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    print(f"CellGemma+ Observatory running at {url} (Ctrl+C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.4, functools.partial(webbrowser.open, url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down CellGemma+ Observatory.")
    finally:
        server.server_close()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Launch CellGemma+ Interactive Observatory GUI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model-dir", default=os.environ.get("CELLGEMMA_MODEL_DIR"))
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    return launch_studio(
        host=args.host,
        port=args.port,
        model_dir=args.model_dir,
        dtype=args.dtype,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    raise SystemExit(main())
