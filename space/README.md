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
short_description: Single-cell drug & CRISPR predictions with CellGemma+
---

# CellGemma+ · Single-Cell Perturbation Studio

[![Sponsor TimeLordRaps](https://img.shields.io/badge/Sponsor-TimeLordRaps-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/TimeLordRaps)

Interactive visual studio demonstrating **CellGemma+** (`google/cellgemma-e4b` + `TimeLordRaps/cellgemma-plus` adapter + pseudobulk conditioning + $O(1)$ GPU FSM + biophysical CRISPRi prior, with a **CellGemma+ | Basic** toggle) for:

- **Small-molecule compounds** on single **A549** lung carcinoma control cells (SMILES structure + concentration in µM)
- **CRISPRi gene knockdowns** on single **K562** chronic myeloid leukemia control cells (target human gene + STRING functional interaction network)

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
