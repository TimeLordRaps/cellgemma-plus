---
title: CellGemma+ Perturbation Studio
emoji: 🧬
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.30.0
python_version: '3.12'
app_file: app.py
pinned: false
license: apache-2.0
models:
  - TimeLordRaps/cellgemma-plus
  - TimeLordRaps/cellsim
short_description: Single-cell drug & CRISPR predictions with CellGemma+
---

# CellGemma+ · Single-Cell Perturbation Studio

[![Sponsor TimeLordRaps](https://img.shields.io/badge/Sponsor-TimeLordRaps-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/TimeLordRaps)

Interactive visual studio demonstrating **CellGemma+** (`google/cellgemma-e4b` + `TimeLordRaps/cellgemma-plus` adapter + pseudobulk conditioning + $O(1)$ GPU FSM + biophysical CRISPRi prior, with a **CellGemma+ | Basic** toggle) for:

- **Small-molecule compounds** on single **A549** lung carcinoma control cells (SMILES structure + concentration in µM)
- **CRISPRi gene knockdowns** on single **K562** chronic myeloid leukemia control cells (target human gene + STRING functional interaction network)

## Measured results (unified n=138 knockdown cohort, 354 shared genes)

All numbers below are traced to scored JSONs in the
[cellgemma-plus repo](https://github.com/TimeLordRaps/cellgemma-plus); see the
papers (`paper/cellsim.tex`, `paper/cellgemma_plus.tex`) for protocols.

| System | Pearson (mean) | DEG50-excluded | Sign acc. |
|---|---|---|---|
| CellGemma+ Pillar I @512 tok | +0.624 | +0.500 | 0.823 |
| CellGemma+ Pillar I @8192 tok | +0.600 | +0.549 | 0.833 |
| Stock CellGemma @8192 tok | +0.448 | +0.487 | 0.814 |
| CellSim (extracted simulator, CPU, ~37 ms/query) | +0.578 | +0.013 | 0.414 |

- **Hybrid (CellSim residual on Pillar @8192):** +0.620 vs +0.600, paired
  bootstrap CI [+0.017, +0.024] excludes zero. Post-hoc residual on cached
  vectors, not in-decoder.
- **CellSim v2 Jacobian operator:** target-excluded +0.235 vs embedding
  operator +0.156 (n=141). Caveat: Jacobian probed on scored knockdowns
  (surrogate fidelity, not generalization).
- **Verifier signal:** corr(CellSim↔generated agreement, generated accuracy)
  = +0.547 (n=138) — CellSim ranks generation quality; token-level prefix
  verifier is the next build.
- **Blind selection:** shipped CellSim config ranks 1/74 under K562-blind
  re-selection (pooled +0.1010).

Honest limits: CellSim's DEG50-excluded score (+0.013) shows the linear
operator carries little signal beyond the strongest-response genes; the
8192-token cap is worth +0.096 over 512 for the base model; seed variance
for CellGemma+ generation is unquantified.

## Configuration

By default, the Space loads weights and assets from `google/cellgemma-e4b`. You can optionally configure:

- `CELLGEMMA_MODEL_ID`: Hugging Face model repository ID (defaults to `google/cellgemma-e4b`).
- `HF_TOKEN`: Optional Hugging Face access token secret if reading from a gated or private repository.

## Running Locally

```bash
pip install -r requirements.txt
python app.py
```

Then open `http://127.0.0.1:7860` in your browser.
