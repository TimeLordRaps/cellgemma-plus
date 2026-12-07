"""Launch the bundled Apache-2.0 CellGemma Perturbation Studio Space locally."""

from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the bundled CellGemma Gradio Space locally.")
    parser.add_argument("--model-id", default=os.environ.get("CELLGEMMA_MODEL_ID", "google/cellgemma-e4b"))
    parser.add_argument(
        "--cellputer",
        default=os.environ.get("CELLPUTER_ADAPTER", ""),
        help="Optional Cellputer adapter repo/path (e.g. TimeLordRaps/cellputer-v1).",
    )
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7860")))
    args = parser.parse_args()

    os.environ["CELLGEMMA_MODEL_ID"] = args.model_id
    if args.cellputer:
        os.environ["CELLPUTER_ADAPTER"] = args.cellputer
    os.environ["PORT"] = str(args.port)

    space_dir = Path(__file__).resolve().parent.parent / "space"
    if str(space_dir) not in sys.path:
        sys.path.insert(0, str(space_dir))
    runpy.run_path(str(space_dir / "app.py"), run_name="__main__")


if __name__ == "__main__":
    main()
