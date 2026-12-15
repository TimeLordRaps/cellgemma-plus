# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Corrected
- **512-token cap was ours, not Google's.** Their model card specifies
  `max_new_tokens=8192` (the 512 in `config.json` is the sliding-window
  attention size). The completed full-138 stock@8192 run scores +0.448
  full-profile / +0.487 DEG50-excl (vs +0.352/+0.361 at our 512 cap);
  the earlier paired n=10 subset (+0.351) was unrepresentative. Pillar I
  at 8192 (`scripts/score_pillar8192_full.py`) has also completed: +0.600
  pooled (DEG50-excl +0.549, sign 0.833, RMSE 0.181), with the CellSim
  residual hybrid reaching +0.620 on the eval half (paired CI [+0.017, +0.024]).

### Added
- **Hybrid measured** (`hybrid_offline.py`, `hybrid_pillar.py`,
  `hybrid_pillar_ci.py`): CellSim (dense cap-0.99 + mass-action) as a
  residual corrector on generative predictions. On Pillar I vectors
  (eval half, α fit on disjoint half): full-profile +0.671 vs +0.624
  (paired bootstrap CI [+0.036, +0.057]), DEG50-excl +0.489 vs +0.485.
  On stock CellGemma vectors: +0.367 → +0.615. Post-hoc residual
  correction on cached vectors; in-decoder integration is future work.
- `scripts/audit_readme_numbers.py`: traces README headline numbers
  to their source JSONs (0.578/0.352/0.254 in arm summaries; +0.167
  in reviewer_baselines.json).
- `CompiledCell` unified Program-As-Weights machine (`virtual_cell.py`):
  linear + mass-action + factorized bilinear Hill behind one fail-closed
  trace gate; `factorize_bilinear` (ALS) with construction-time relative
  error check.
- Gain/cap/panel sweep (`scripts/sweep_gain_cap_panel.py`, split-half
  fit/eval): spectral cap 0.99 beats 0.8 for the dense operator on
  target-excluded K562 (eval 0.159 vs 0.132) and every other line
  (HepG2 0.126 vs 0.093, Jurkat 0.127 vs 0.101, RPE1 0.057 vs 0.029);
  panel 400 beats 1000/2000 on the common measured subset. Fine sweep
  (`sweep_cap_decay_fine.py`): cap gains flatten past 0.99 while the
  resolvent condition number explodes (108 → 1080 at 0.999).
- Sparse-vs-dense protocol A/B (`ab_sparse_vs_dense_full.py`): the two
  scoring protocols disagree — sparse k=8 (shipped) wins full-profile
  (0.586 vs 0.396), dense wins target-excluded (0.169 vs 0.036).

### Changed
- `SPECTRAL_CAP` 0.8 → 0.99 in `build_embedding_cell.py` and
  `generalization_sweep.py`. No behavior change for the shipped sparse
  operator (its norm ~0.73 never reaches the cap; verified identical
  scores). Dense replay at cap 0.99 needs ~2000 steps or the resolvent.
- Operator-shape sweeps at cap 0.99 (`sweep_operator_shape.py`,
  `sweep_shape_round2.py`): target-excluded rises with density k,
  zero-baseline dense peaks (eval +0.169), sparse k=8 cross-line
  transfer is ~0. Mass-action recheck (`evaluate_massaction_cap099.py`):
  dense + r=0.05 is the single-machine protocol hedge (full +0.592,
  excl +0.173 fit, cross +0.095), trace-gated via `CompiledCell`.
  New preset `build_embedding_cell.dense_embedding_operator`
  (bit-exact vs the sweep operator); shipped sparse default unchanged.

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
