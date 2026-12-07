"""Verify the bundled Apache-2.0 CellGemma Space files and CellGemma+ hook."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPACE_DIR = ROOT / "space"


def test_bundled_space_files_present_and_valid_python() -> None:
    for rel in (
        "app.py",
        "engine.py",
        "gene_catalog.json",
        "requirements.txt",
        "NOTICE",
        "README.md",
        "static/index.html",
        "static/app.js",
        "static/styles.css",
    ):
        assert (SPACE_DIR / rel).is_file(), f"Missing bundled Space file: {rel}"

    for py_file in (SPACE_DIR / "app.py", SPACE_DIR / "engine.py", ROOT / "scripts/launch_space.py"):
        ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))


def test_space_engine_has_adapter_hook_and_apache_notice() -> None:
    engine_src = (SPACE_DIR / "engine.py").read_text(encoding="utf-8")
    assert "CELLGEMMA_PLUS_ADAPTER" in engine_src
    assert "apply_adapter_patch" in engine_src

    notice_src = (ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "google/cellgemma Space (Apache-2.0)" in notice_src
