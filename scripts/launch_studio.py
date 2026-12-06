"""Convenience launcher for CellGemma+ Interactive Observatory GUI (`cellgemma-plus-ui`)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cellgemma_plus.studio import main


if __name__ == "__main__":
    raise SystemExit(main())
