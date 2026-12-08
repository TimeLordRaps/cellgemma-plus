# Contributing

Independent research project by Tyler Roost. Contributions are welcome,
particularly biology validation (additional cell lines/datasets, signed-edge
structure, pathway-level checks) and reproducibility improvements.

## Setup

```bash
pip install -e ".[hf,dev]"
python -m pytest tests/ -q
```

GPU experiments require a CUDA-capable Python. On the maintainer's machine:
`C:\Users\tyler\miniforge3\python.exe` (torch cu128) with
`PYTHONPATH` set to `src/`. The default system Python may be CPU-only torch.

## Environment variables

Scripts read paths from the environment (local defaults in parentheses):

| Variable | Purpose |
|---|---|
| `CELLGEMMA_MODEL_DIR` | Local `google/cellgemma-e4b` checkpoint (`E:\models\cellgemma-e4b`) |
| `PIE_REPLOGLE_DIR` | PIE Replogle preprocessing (`E:\models\benchmarks\pie_replogle\preprocessed`) |
| `FAIR_HEAD_TO_HEAD_OUT` | Fair head-to-head cache JSON |
| `CELLSIM_VALIDATION_OUT` | Biology validation results JSON |
| `CELLSIM_EXPORT_DIR` | CellSim HF export directory |

## Ground rules

- **Fail-closed compilation.** Any change to the compiled block must pass
  the trace gate (`verify_transition`: relative error < 1e-2, correlation
  > 0.99) before biological scoring. No override flags.
- **No leakage.** Operators are built from frozen embeddings only.
  Hyperparameters are selected on fit splits; eval splits stay untouched.
- **Report controls.** New biological claims should ship with the
  negative controls in `scripts/validate_cellsim_biology.py` (random
  Gaussian embeddings, shuffled labels) and target-excluded scoring.
- **Tests.** Add tests for behavior changes; keep the suite green
  (`python -m pytest tests/ -q`).

## Data provenance

- Base model: `google/cellgemma-e4b` (Apache-2.0), used locally.
- Measured data: PIE Replogle preprocessing (`delta_p.npy`, `ctrl_means.npy`,
  `meta.json`). Preprocessing follows Google's revised model card:
  pseudobulk raw counts → protein-coding subset → library-size
  normalization → `log1p`.
- Curated regulons (DoRothEA) are used for validation comparisons only,
  never for operator construction.
