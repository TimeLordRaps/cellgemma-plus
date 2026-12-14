"""Guard against package-version drift between pyproject and __init__."""

from __future__ import annotations

import tomllib
from pathlib import Path

import cellgemma_plus


def test_package_version_matches_pyproject() -> None:
    root = Path(__file__).resolve().parents[1]
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    assert cellgemma_plus.__version__ == data["project"]["version"]


def test_package_version_matches_citation() -> None:
    root = Path(__file__).resolve().parents[1]
    text = (root / "CITATION.cff").read_text(encoding="utf-8")
    version_line = next(
        line for line in text.splitlines() if line.startswith("version:")
    )
    citation_version = version_line.split(":", 1)[1].strip().strip('"')
    assert cellgemma_plus.__version__ == citation_version
