# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-08

### Added
- **CellSim**: in-weights embedding cell simulator. Operator extracted from
  frozen `google/cellgemma-e4b` token embeddings (cosine minus median
  baseline, top-k sparsified, spectrally capped), compiled into an exact
  transformer block with a fail-closed trace gate (observed error ~1e-7).
- Hugging Face model repo `TimeLordRaps/cellsim` (operator, compiled block
  weights, panel, config, model card).
- Paper: `paper/cellsim.tex` / `paper/cellsim.pdf` with architecture diagram.
- Biology validation suite (`scripts/validate_cellsim_biology.py`):
  negative controls (random Gaussian, shuffled labels), PC1-signed operator,
  cross-line transfer (HepG2/Jurkat/RPE1), family recovery, stratification.
- `CITATION.cff`, `CHANGELOG.md`, `CONTRIBUTING.md`.

### Changed
- Spectral-cap enforcement in `embedding_operator` now rescales the whole
  operator so the cap binds for any decay (previously only the interaction
  block was scaled, which could not bind when the diagonal alone exceeded
  the cap).
- Script data/model paths parameterized via environment variables
  (`CELLGEMMA_MODEL_DIR`, `PIE_REPLOGLE_DIR`, `FAIR_HEAD_TO_HEAD_OUT`,
  `CELLSIM_VALIDATION_OUT`, `CELLSIM_EXPORT_DIR`) with local defaults.

### Fixed
- Scoring-leg index bugs in `fair_head_to_head.py` (index-space mismatch;
  unbound `cg_g2i` on fully cached reruns).
- GPU-load gate in `fsm.py` now measures actual safetensors weight bytes
  instead of the inflated index total, so a free GPU loads fully on-device.

## [0.1.0] - 2026

### Added
- **CellGemma+** inference engine: pseudobulk conditioning, O(1) GPU
  5-state grammar FSM, Empirical-Bayes Wiener shrinkage, biophysical
  CRISPRi target prior, scale-normalized ridge calibration.
- Pillar II weight-programmed dynamical adapter (21.02 MB factorized patch).
- Exact-compilation machinery (`virtual_cell.py`): NumPy reference cell,
  exact transition block, Hill/mass-action variants, trace verification.
- Test suite (51 tests), CI on Python 3.11/3.12, Gradio Studio bundle.
