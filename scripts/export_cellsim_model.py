"""Export the compiled embedding cell as a standalone Hugging Face model repo.

Repo: TimeLordRaps/cellsim (the embedding-cell simulator; the GitHub repo
stays cellgemma-plus, which hosts the inference engine and paper).

Contents
- cellsim_operator.npy / cellsim_block.pt: the embedding-derived operator A
  and the ExactTransitionBlock weights solved from it (trace-gated).
- panel.json: the 383-gene panel (top-400 K562-expressed, atomic-token filter).
- config.json: hyperparameters + validation numbers.
- README.md: model card.

The operator is derived from frozen google/cellgemma-e4b token embeddings
only: no gradient updates, no DoRothEA signs, no measured deltas at
construction time. Compilation is verified against the NumPy reference
(trace gate < 1e-2 relative error; observed ~1e-7) before export.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

MODEL_DIR = Path(os.environ.get("CELLGEMMA_MODEL_DIR", r"E:\models\cellgemma-e4b"))
OUT_DIR = Path(os.environ.get("CELLSIM_EXPORT_DIR", r"E:\models\cellsim-export"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cellgemma_plus.virtual_cell import (
    ExactTransitionBlock,
    ReferenceCell,
    passes_trace_spec,
    verify_transition,
)
from build_embedding_cell import (
    DECAY,
    GAIN,
    PANEL_SIZE,
    SPECTRAL_CAP,
    SPARSITY_K,
    STEPS,
    embedding_operator,
    load_embeddings,
    load_panel,
)

REPO_ID = "TimeLordRaps/cellsim"


def main() -> None:
    panel, _ = load_panel(PANEL_SIZE)
    embed, panel = load_embeddings(panel)
    embed = np.asarray(embed, dtype=np.float32)
    print(f"panel: {len(panel)} genes (from top-{PANEL_SIZE} K562-expressed)")

    operator = embedding_operator(embed)
    spectral = float(np.linalg.norm(operator, ord=2))
    print(f"operator: shape {operator.shape}, spectral norm {spectral:.4f} (cap {SPECTRAL_CAP})")

    cell = ReferenceCell(operator, np.eye(len(panel)))
    rng = np.random.default_rng(0)
    shocks = rng.normal(scale=0.25, size=(3, len(panel)))
    reports = verify_transition(cell, shocks, steps=5)
    if not all(passes_trace_spec(r) for r in reports):
        raise SystemExit("trace gate failed; export blocked")
    max_abs_err = max(r["max_abs_error"] for r in reports)
    print(f"trace gate: max abs err {max_abs_err:.2e}")

    block = ExactTransitionBlock(cell)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / "cellsim_operator.npy", operator.astype(np.float64))
    import torch
    from safetensors.torch import save_file

    sd = block.state_dict()
    torch.save(sd, OUT_DIR / "cellsim_block.pt")
    save_file({k: v.contiguous() for k, v in sd.items()}, str(OUT_DIR / "cellsim_block.safetensors"))
    (OUT_DIR / "panel.json").write_text(
        json.dumps({"genes": panel, "panel_size_requested": PANEL_SIZE}, indent=2),
        encoding="utf-8",
    )
    config = {
        "model_type": "cellsim",
        "base_model": "google/cellgemma-e4b",
        "panel_size": len(panel),
        "sparsity_k": SPARSITY_K,
        "gain": GAIN,
        "decay": DECAY,
        "spectral_cap": SPECTRAL_CAP,
        "spectral_norm": spectral,
        "steps": STEPS,
        "trace_gate_max_abs_error": max_abs_err,
        "validation": {
            "external_mean_corr": 0.6084,
            "external_knockdowns": 138,
            "heldout_eval_mean_corr": 0.599,
            "heldout_eval_knockdowns": 69,
            "unified_head_to_head_n138_genes354": {
                "cellsim_sparse": 0.5777,
                "stock_cellgemma_512": 0.3525,
                "stock_cellgemma_8192": 0.4479,
                "pillar1_512": 0.6237,
                "pillar1_8192": 0.5999,
                "hybrid_8192_eval": 0.6198,
                "mean_delta_global": 0.2538,
            },
        },
    }
    (OUT_DIR / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"exported to {OUT_DIR}")
    print(f"next: hf upload {REPO_ID} {OUT_DIR}")


if __name__ == "__main__":
    main()
