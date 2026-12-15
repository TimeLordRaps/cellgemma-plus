<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="space/static/cellgemma_logo_dark.png" />
  <source media="(prefers-color-scheme: light)" srcset="space/static/cellgemma_logo_light.png" />
  <img src="space/static/cellgemma_logo_light.png" alt="CellGemma+" width="260" />
</picture>

<h3>Zero-SGD Inference-Time Invariants &amp; Weight-Programmed Dynamical Cell Simulation for <code>google/cellgemma-e4b</code></h3>

[![CI](https://github.com/TimeLordRaps/cellgemma-plus/actions/workflows/ci.yml/badge.svg)](https://github.com/TimeLordRaps/cellgemma-plus/actions/workflows/ci.yml)
[![Technical Paper (PDF)](https://img.shields.io/badge/Paper%20(PDF)-CellSim-2563eb?logo=readthedocs&logoColor=white)](paper/cellsim.pdf)
[![Hugging Face Adapter](https://img.shields.io/badge/HuggingFace-TimeLordRaps%2Fcellgemma--plus-ffd21e?logo=huggingface&logoColor=black)](https://huggingface.co/TimeLordRaps/cellgemma-plus)
[![CellSim Model](https://img.shields.io/badge/Model-TimeLordRaps%2Fcellsim-0f766e?logo=huggingface&logoColor=white)](https://huggingface.co/TimeLordRaps/cellsim)
[![Live Space](https://img.shields.io/badge/Space-CellGemma%2B%20Studio-0ea5e9?logo=huggingface&logoColor=white)](https://huggingface.co/spaces/TimeLordRaps/cellgemma-plus)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-10b981.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab?logo=python&logoColor=white)](pyproject.toml)
[![Sponsor TimeLordRaps](https://img.shields.io/badge/Sponsor-TimeLordRaps-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/TimeLordRaps)

[Highlights](#highlights) · [Benchmarks](#empirical-validation) · [Architecture](#architecture) · [Quickstart](#installation--quickstart) · [Local Space](#local-perturbation-studio-space) · [Citation](#citation)

</div>

---

> **Disclaimer:** `cellgemma-plus` is an independent open-source inference and calibration wrapper for Google DeepMind's Apache-2.0 [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) model. It is not affiliated with, maintained by, or endorsed by Google DeepMind. This software is for computational research only and is not validated for clinical diagnosis or treatment selection.

---

## What this repository does (30-second version)

**CellSim — a fast virtual-cell model extracted from CellGemma's own embeddings.** Without any training, we read a sparse regulatory operator out of the frozen `google/cellgemma-e4b` token embeddings (cosine geometry, top-$k$ sparsified, spectrally capped), compile it into an exact transformer block (trace-gated against a NumPy specification at $\sim\!10^{-7}$ before any biology is scored), and replay it to its fixed point per knockdown. On measured K562 CRISPRi data (PIE Replogle, 138 panel knockdowns, identical gene coordinates for every arm):

| System | Full-profile Pearson $r$ | Target-excluded $r$ | Cost per knockdown |
|---|---|---|---|
| **CellSim (embedding operator, CPU)** | **+0.578** | +0.040 unsigned / **+0.167 PC1-signed** | ~30 ms CPU |
| Stock CellGemma (512-token cap, our choice) | +0.352 | — | ~65 s GPU |
| Stock CellGemma (8192-token cap, Google's card recipe, full $n{=}138$) | +0.448 | — | minutes GPU |
| `mean_delta_global` (zero-LLM baseline) | +0.254 | — | constant |

CellSim beats the mean-shift baseline by $\sim\!2.3\times$ and stock generation by $\sim\!1.6\times$ at roughly three orders of magnitude less compute. Target-excluded scores (downstream response only, target coordinate removed) are the scientifically meaningful numbers: random-embedding and shuffled-label controls score $\approx 0$; a co-regulation operator estimated from other cell lines' measured data scores +0.078 vs. CellSim's +0.167 (PC1-signed). Full details, CIs, and limitations (panel bias, pretraining-contamination caveat) are in [`paper/cellsim.tex`](paper/cellsim.tex).

**Operator-cap A/B (measured, split-half fit/eval):** the spectral cap was a fixed constant (0.8) in all prior runs. Sweeping it (`scripts/sweep_gain_cap_panel.py`) shows cap **0.99** beats 0.8 for the dense PC1-signed operator on target-excluded K562 (eval +0.159 vs +0.132) and on every other line (HepG2 +0.126 vs +0.093, Jurkat +0.127 vs +0.101, RPE1 +0.057 vs +0.029); panel 400 beats 1000/2000 on the common measured subset. Gains flatten past 0.99 while the resolvent condition number explodes (~108 → ~1080 at 0.999), so 0.99 is the operating point. The shipped sparse builder (k=8) is unaffected — its operator norm (~0.73) never reaches either cap. Note the protocol tradeoff this exposes (`scripts/ab_sparse_vs_dense_full.py`): sparse wins full-profile (+0.586 vs +0.396) while dense wins target-excluded (+0.169 vs +0.036) — the shipped default remains sparse, and dense+cap-0.99 is available via `generalization_sweep.build_operator`.

**Operator-shape setup (measured):** sweeping sparsity, baseline, edge weighting, and mass-action at the cap-0.99 point (`scripts/sweep_operator_shape.py`, `sweep_shape_round2.py`, `evaluate_massaction_cap099.py`) maps the full tradeoff. Target-excluded rises monotonically with density k (0.039 @k=8 → 0.178 @dense, fit) while full-profile falls (0.600 → 0.406); zero-baseline dense is the target-excluded peak (eval +0.169) at full-profile cost (+0.292). Sparse k=8 has near-zero cross-line transfer (HepG2 +0.006, RPE1 −0.009) — its full-profile strength is target-dominated. The best single-machine hedge is **dense + mass-action r=0.05**: full-profile +0.592/+0.546 (fit/eval, ≈ sparse) with target-excluded +0.173/+0.150 and cross-line mean +0.095, trace-gated through `CompiledCell` (max err 2.8e-7). Presets live in `build_embedding_cell.dense_embedding_operator`; the shipped sparse default is unchanged.

**CellGemma+ — inference-time fixes for the generative pathway.** Pseudobulk conditioning, an $O(1)$ grammar mask, Empirical-Bayes shrinkage, and a CRISPRi target prior recover most of the gap the shipped example code loses (K562 stratified $N{=}50$: +0.2282 → +0.2807 zero-fit, 95% CI [+0.0348, +0.0714]; see [`paper/cellgemma_plus.tex`](paper/cellgemma_plus.tex)).

**Hybrid (measured):** combining the CellSim embedding operator with CellGemma+'s constrained generative pathway — the compiled operator as a residual corrector on Pillar I predictions, `pred = pred_pillar + α·pred_cellsim` with α fit by least squares on a disjoint half — improves on Pillar I alone. On the held-out eval half (n=69): full-profile Pearson **+0.671 vs +0.624** (paired bootstrap 95% CI for the difference [+0.036, +0.057], excludes zero; 84% of knockdowns improve, median Δ +0.041), DEG50-excl-target +0.489 vs +0.485, sign accuracy unchanged (0.818). Full-138 at the fit α: +0.667 vs +0.624. The same correction on stock CellGemma vectors lifts +0.367 → +0.615 (eval). Scripts: `hybrid_offline.py`, `hybrid_pillar.py`, `hybrid_pillar_ci.py`; results in `hybrid_pillar.json`. Note the correction is applied to cached prediction vectors (post-hoc residual), not inside decoding — in-decoder integration remains future work. **Hybrid @8192 (measured):** Pillar I at Google's 8192-token recipe scores +0.600 pooled (DEG50-excl +0.549, sign 0.833, RMSE 0.181) vs +0.624/+0.500/0.823/0.254 at our 512 cap — the longer budget trades a little full-profile correlation for better target-excluded accuracy and much lower RMSE. The hybrid on top of Pillar@8192 (α=0.179 fit on disjoint half) still improves: eval +0.620 vs +0.600, paired bootstrap 95% CI [+0.017, +0.024] excludes zero. Scripts: `score_pillar8192_full.py`; results in `pillar8192_full_scored.json`, `hybrid8192_pillar_ci.json`.

---

## Bio-to-ML in 30 Seconds

If you know PyTorch and LLMs but zero biology, here is the entire problem setup:

| Biology Term | ML Equivalent |
|---|---|
| **Transcriptome (`x ∈ R^{20,000}`)** | A 20,000-dim continuous state vector measuring how active each gene is in a cell (`log1p(CP10k)` = length-normalized log counts, like TF-IDF). |
| **CRISPRi Knockdown (`Perturb-seq`)** | Turning down one chosen coordinate ("gene") by ~80% and measuring the resulting 20,000-dim shift `Δ = x_after - x_before` across the cell's regulatory network. |
| **Single-Cell Dropout vs. Pseudobulk** | Single-cell measurements drop 70–90% of coordinates to zero randomly (`r = 0.927`); averaging 100 control cells (**pseudobulk**) denoises the input (`r = 0.997`). |
| **Cell Lines (`K562`, `HepG2`, `Jurkat`, `RPE1`)** | Different cell types (blood, liver, T-cell, retina) = **domain generalization** splits testing out-of-distribution transfer. |
| **Small Molecules (`PIE_tahoe`)** | Chemical drug treatments (specified by SMILES string + dose) instead of turning down a single gene knob. |
| **`Mean-Shift Baseline` & `DEG50`** | Predicting the dataset-wide average shift (ignores which gene was perturbed!) and Pearson correlation on the **top-50** true moving coordinates. |

---

## Highlights

Auditing stock `google/cellgemma-e4b` against wet-lab CRISPRi (`PIE_replogle_nadig_essential`) and chemical (`PIE_tahoe`) perturbation screens reveals inference-time failure modes (unconstrained loops, NumPy last-write-wins overwrite of repeated genes, decoder count skew from truncation, and `9/14` wrong-sign target predictions) that made `CellGemma` trail the zero-LLM `mean_shift_baseline` **under our 512- and 2048-token generation caps**. **Caveat:** the model card recommends `max_new_tokens=8192`; a paired 10-knockdown run at 8192 scored essentially the same as the 512 cap (+0.351 vs. +0.344), so these results still do not show that the card's recommended configuration trails the mean shift at full scale. The card's guidance also says to pseudobulk the baseline (pseudobulk raw counts → protein-coding subset → library-size normalization → `log1p`), while its example code defaults to a single control cell (`cell_idx=0`); we follow the guidance. The grammar mask, shrinkage, and target prior below are additions of this work, since the card describes plain sampling. **CellGemma+** uses **zero gradient updates (`0 SGD`)**:

- **Pillar I — Inference-Time Invariants (`0` Weight Edits, Primary Generative Engine):**
  - **Pseudobulk Conditioning (`build_pseudobulk_control`):** Replaces `cell_idx=0` dropout (`r = 0.9273`) with 100-cell pseudobulk averages (`r = 0.9971`) and transfers cleanly to external control matrices (`HepG2`, `Jurkat`, `RPE1`, `CVCL_0023`). This now matches the vendor's documented preprocessing specification (arithmetic mean of per-cell `log1p` profiles, which is not identical to `log1p` of raw-count averages).
  - **$O(1)$ GPU 5-State Grammar FSM (`ConstrainedStepProcessor`):** Eliminates duplicate genes, sign contradictions, out-of-panel tokens, and `2048`-token infinite loops at `-0.7%` net runtime overhead (`batch=4 × 512`).
  - **Empirical-Bayes Wiener SNR Shrinkage (`reconstruct_wiener_ensemble`):** Shrinks per-gene sampling variance across $K=4$ batched draws using `mu_i^2 / (mu_i^2 + tau * sigma_i^2 + eps)` with **zero fitted parameters**.
  - **Biophysical CRISPRi Mass-Action Prior (`compute_biophysical_kd_delta`):** Enforces $\Delta_{\text{target}} = \mathrm{clip}(\log(1 + \alpha(e^{x_0} - 1)) - x_0, -x_0, 0)$ with $\alpha = 0.20$ for genetic knockdowns (`None` for small molecules/cytokines).
  - **Scale-Normalized 4-Parameter Ridge (`CalibratedResidualHybrid`):** Optional lightweight calibration fitting cleanly on `6–14` conditions and transferring zero-shot across cell lineages.
- **Pillar II — Weight-Programmed Dynamical GRN (`TimeLordRaps/cellgemma-plus`, `21.02 MB`, `0 SGD`):**
  - Compiles a 5-step contractive Neumann Gene Regulatory Network with spectral norm $\lVert A_{\text{GRN}} \rVert_2 = 0.45$ into dormant `kv=1` heads (`L35 H5/H6`) and dormant MLP channels (`Layers 36..41`) with `0` embedding edits and `0.999779` 32-prompt Pearson reload parity.

---

## Architecture

```mermaid
flowchart LR
    A["Pseudobulk + Perturbation"] --> B["CellGemma-E4B"]
    B -->|"Pillar I: O(1) FSM (K=4)"| C["+GENE / -GENE"]
    C -->|"len_floor=550"| D["Decoder + Wiener SNR"]
    D -->|"alpha=0.20 / None"| E["Calibrated LFC"]
    B -.->|"Pillar II (0-gen): L23 -> L35 -> L36..41 GRN"| E
```

---

## Empirical Validation

| Benchmark | Regime | Best `CellGemma+` Arm | Pearson Δ (vs. Comparator) | Paired Δ `[95% CI]` | Wins |
|---|---|---|---|---|---|
| **`K562 unseen_ctx_pert` (`N=50` stratified)** | `512` tok, `6,083` genes | `calibrated_biokd_loo` | **`+0.2965`** vs. `+0.2282` raw | **`+0.0684 [+0.0475, +0.0895]`** | **`46/50`** (`41/50` vs. MS) |
| **`K562` Zero-Fit (`N=50` stratified)** | `512` tok, **0 fit** | `wiener_biokd_zero_fit` | **`+0.2807`** vs. `+0.2282` raw | **`+0.0525 [+0.0348, +0.0714]`** | **`44/50`** (`38/50` vs. MS) |
| **`PIE_tahoe` Small Molecules (`N=20`, `5.0 uM`)** | `512` tok, `17,984` genes, **0 fit** | `wiener_zero_fit` (`biokd=None`) | **`+0.3921`** vs. `+0.3619` pb raw | **`+0.0302 [+0.0203, +0.0411]`** | **`19/20`** (`17/20` vs. MS) |
| **`K562` Discovery + Cold Cohort (`N=14`)** | `512` tok, `Nested LOO-CV` | `nested_loo_calibrated_biokd` | **`+0.3179`** vs. `+0.2683` raw | **`+0.0496 [+0.0323, +0.0668]`** | **`13/14`** |
| **`K562` Full Token Budget (`N=4` exploratory)** | `2048` tok, **0 fit** | `system_wiener_floor550_biokd` | **`+0.4981`** vs. `+0.3810` raw | `+0.1171` *(exploratory)* | **`4/4`** |
| **Cross-Cell Transfer (`HepG2`/`Jurkat`/`RPE1`, `N=12`)** | `512` tok, `K562 → Target` | `k562_fit_zeroshot_biokd` | **`+0.3901`** vs. `+0.3469` pb raw | **`+0.0432 [+0.0253, +0.0665]`** | **`12/12` (`100%`)** |
| **Full `K562` Pillar II (`N=430`, `6,642` genes)** | `0-gen` single pass, **0 SGD** | `CellGemma+-ROM+` | **`+0.2373`** vs. `+0.2344` frozen | **`+0.0029 [+0.0022, +0.0036]`** | `Stage 1–4 > M41-ONLY` |

The repository has two papers. [`paper/cellgemma_plus.tex`](paper/cellgemma_plus.tex) is the CellGemma+ paper: inference-time constraints and a compiled adapter, with the tables above. [`paper/cellsim.tex`](paper/cellsim.tex) is the CellSim paper: an embedding-derived operator executed in an exact, trace-gated block (operator extracted from frozen embedding geometry, compiled exactly, trace-gated at about 1e-7), held-out validation (+0.599 vs +0.239 mean shift, full-profile; target-excluded +0.040 unsigned / +0.167 PC1-signed), and a same-split head-to-head on all 138 knockdowns against stock CellGemma capped at 512 tokens (+0.578 vs +0.352 full-profile). The 512-token cap in our stock arm was **our choice, not Google's**: their model card specifies `max_new_tokens=8192` (the 512 in their `config.json` is the sliding-window attention size). The full 138-knockdown 8192 run has now completed and scores **+0.448** full-profile (DEG50-excl +0.487, sign acc 0.814; `scripts/score_stock8192_full.py`) — the earlier paired $n{=}10$ subset (+0.351) was unrepresentative. So the token cap explains part of the stock-vs-CellSim gap (0.352 → 0.448), but CellSim's +0.578 still leads stock generation; and Pillar I (also run at 512) would likely score higher at 8192 — that run is future work.

---

## Installation & Quickstart

```bash
pip install -e ".[hf,dev]"
# Optional: enable verifier-standard trace digests and bitmask backend
pip install -e ".[hf,verifier,dev]"
```

```python
from cellgemma_plus import (
    CellGemmaPlusEngine,
    GeneticPerturbation,
    build_pseudobulk_control,
)

ctrl = build_pseudobulk_control("k562", model_dir="google/cellgemma-e4b")
engine = CellGemmaPlusEngine("google/cellgemma-e4b", dtype="bfloat16")
res = engine.predict_wiener(
    ctrl,
    GeneticPerturbation("SMC3", mode="knockdown"),
    k=4,
    max_new_tokens=512,
    effective_len_floor=550,
    knockdown_remaining_fraction=0.20,  # set None for small molecules / cytokines
)
print(res.prediction.reconstruction.predicted_lfc[:10])
```

### Applying the Weight-Programmed GRN Adapter (`TimeLordRaps/cellgemma-plus`)

```python
import torch
from transformers import AutoModelForCausalLM
from cellgemma_plus import apply_adapter_patch

model = AutoModelForCausalLM.from_pretrained(
    "google/cellgemma-e4b",
    dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
).to("cuda").eval()

# Downloads & applies TimeLordRaps/cellgemma-plus (21.02 MB pure-Linear patch)
apply_adapter_patch(model, "TimeLordRaps/cellgemma-plus")
```

### CellSim v2 (`GeneralCellSim`): Arbitrary Panels, Directed Jacobians & Cross-Line OOD (`src/cellgemma_plus/general_cellsim.py`)

While CellSim v1 (`cellsim_block.safetensors`) compiled a symmetric, 150-gene K562 operator, **CellSim v2 (`GeneralCellSim`)** generalizes the trace-gated compiler (`CompiledCell`) to arbitrary gene panels, asymmetric directed perturbation Jacobians, combo knockdowns, overexpression, custom vector shocks, and `hybrid_predict`:

- **Arbitrary gene panels from embeddings (`GeneralCellSim.from_embeddings`):** Validated zero-shot on non-150 panels drawn directly from frozen `google/cellgemma-e4b` embeddings (`HepG2-400`: `trace_err = 2.13e-07`, `full r = +0.4823`, `deg50excl = +0.0597`; `K562-1000`: `trace_err = 3.48e-07`, `full r = +0.3957`, `deg50excl = +0.0656`).
- **Directed asymmetric vs symmetric Jacobian (`GeneralCellSim.from_jacobian`, `||J - J^T|| / ||J|| = 1.3274`):** Extracted solely from K562 single-gene knockdowns (`scripts/validate_cellsim_v2_ood.py`, `169`-gene common panel) and transferred zero-shot across unseen lineages:

| Arm (Operator from K562 unless noted) | K562 `deg50excl` | HepG2 OOD `deg50excl` | Jurkat OOD `deg50excl` | RPE1 OOD `deg50excl` |
|---|---:|---:|---:|---:|
| `v1_sparse_k8` (symmetric, unsigned) | +0.0325 | -0.0066 | +0.0054 | -0.0417 |
| `v1_dense_massaction` (symmetric, `signed_pc1`) | +0.1230 | +0.0747 | +0.0278 | +0.0277 |
| **`v2_jacobian_asym`** (directed K562 Jacobian) | **+0.3846** (`full +0.6190`) | **+0.2287** (`+0.4692`) | **+0.2089** (`+0.5709`) | **+0.2251** (`+0.4470`) |
| **`v2_jacobian_sym`** (symmetrized K562 Jacobian) | +0.2502 (`+0.5700`) | **+0.2666** (`+0.4361`) | +0.1751 (`+0.5233`) | **+0.2559** (`+0.4234`) |

- **Measured generality boundary (strict column-LOO & Jacobian data provenance):** Holding out a gene's entire column in an asymmetric response Jacobian (`v2_jacobian_asym`) yields **`0.0` downstream `deg50_excl_target`** because no indirect pathway can reconstruct an unmeasured outgoing column in one step; symmetrizing (`v2_jacobian_sym`) recovers **`+0.2218` `deg50_excl_target`** (`+0.5732` `full_pearson`) via row symmetry. Thus, **arbitrary unseen-panel simulation** comes from the embedding prior (`signed_pc1` + mass action), whereas higher-accuracy **directed regulatory simulation** relies on response-Jacobian extraction (hybridized via `hybrid_predict`).

---

## Local Perturbation Studio Space

`cellgemma-plus` bundles Google DeepMind's Apache-2.0 [`google/cellgemma`](https://huggingface.co/spaces/google/cellgemma) Studio under [`space/`](space/) (see [`space/NOTICE`](space/NOTICE)), wired with **`CellGemma+`** (adapter patch, pseudobulk conditioning, $O(1)$ GPU FSM, BioKD) and an interactive **`CellGemma+` / `Basic`** toggle:

```bash
pip install -e ".[hf,space]"
python scripts/launch_space.py --model-id google/cellgemma-e4b --port 7860
```

## Observatory GUI & Vector Visualization

```bash
pip install -e ".[dev]"
cellgemma-plus-ui   # Offline observatory with sample_benchmark.json (no GPU needed)
```

---

## Repository Structure

```text
cellgemma-plus/
├── paper/cellgemma_plus.tex              # CellGemma+ paper: inference-time constraints + adapter
├── paper/cellsim.tex                     # CellSim paper: in-weights embedding cell simulator
├── src/cellgemma_plus/                   # Core package (FSM, Wiener, BioKD, calibration, adapter, viz)
├── space/                                # Bundled Apache-2.0 Gradio Studio with CellGemma+ toggle
├── scripts/
│   ├── adapter_prep/                     # Reproducible non-K562 feature cache extraction scripts
│   ├── compile_cellgemma_plus_adapter.py # CLI-parameterized Pillar II pure-Linear compiler
│   ├── benchmark_scale_and_tahoe.py      # K562 N=50 stratified & PIE_tahoe N=20 drug benchmarks
│   ├── benchmark_multicell_and_length.py # 2048-token & cross-lineage HepG2/Jurkat/RPE1 benchmarks
│   ├── probe_grn_in_weights.py           # Embedding/response geometry probes
│   ├── race_embedding_vs_regulon.py      # Embedding prior vs DoRothEA prior race
│   ├── build_embedding_cell.py           # CellSim operator + trace gate + validation
│   ├── validate_cellsim_v2_ood.py        # GeneralCellSim arbitrary panels, LOO & cross-line OOD
│   ├── head_to_head_embedding_cell.py    # Held-out sweep vs baselines
│   ├── fair_head_to_head.py              # Same-split GPU head-to-head vs stock CellGemma
│   ├── validate_cellsim_biology.py       # Negative controls, signed operator, cross-line
│   ├── export_cellsim_model.py           # Export to HF TimeLordRaps/cellsim
│   └── launch_space.py                   # Local Gradio Space launcher
└── tests/                                # Pytest suite (588 unit & integration tests)
```

---

## Zero-SGD Simulator Extraction Family

| Domain | Base Model | GitHub Repo | Hugging Face Model | Live Space |
|---|---|---|---|---|
| **Single-Cell GRN (CellSim / CellGemma+)** | `google/cellgemma-e4b` | [`cellgemma-plus`](https://github.com/TimeLordRaps/cellgemma-plus) | [`TimeLordRaps/cellsim`](https://huggingface.co/TimeLordRaps/cellsim) · [`cellgemma-plus`](https://huggingface.co/TimeLordRaps/cellgemma-plus) | [CellGemma+ Studio](https://huggingface.co/spaces/TimeLordRaps/cellgemma-plus) |
| **Protein Structure (ESM-Sim)** | `biohub/ESMFold2.1-Cutoff2025` | [`esmfold2-simulator`](https://github.com/TimeLordRaps/esmfold2-simulator) | [`TimeLordRaps/esm-sim`](https://huggingface.co/TimeLordRaps/esm-sim) | [ESM-Sim v2 Demo](https://huggingface.co/spaces/TimeLordRaps/esm-sim-demo) |
| **Materials (MACE-Materials-Sim)** | `mace_mp` (small) | [`mace-materials-sim`](https://github.com/TimeLordRaps/mace-materials-sim) | [`TimeLordRaps/mace-materials-sim`](https://huggingface.co/TimeLordRaps/mace-materials-sim) | [MACE EOS Explorer](https://huggingface.co/spaces/TimeLordRaps/mace-materials-sim-demo) |
| **Human Connectome (Universal Brain Sim)** | `facebook/universal-brain-*` | [`universal-brain-sim`](https://github.com/TimeLordRaps/universal-brain-sim) | [`TimeLordRaps/universal-brain-sim`](https://huggingface.co/TimeLordRaps/universal-brain-sim) | [3D Connectome Lab](https://huggingface.co/spaces/TimeLordRaps/universal-brain-sim) |

---

## Provenance & Reproducibility

- **Base model:** `google/cellgemma-e4b` (Apache-2.0), used locally; never trained or edited.
- **Measured data:** PIE Replogle preprocessing. Expression scale follows Google's revised model card: pseudobulk raw counts → protein-coding subset → library-size normalization → `log1p`.
- **CellSim model:** [`TimeLordRaps/cellsim`](https://huggingface.co/TimeLordRaps/cellsim) on Hugging Face (operator, compiled block, panel, config).
- **Paths:** scripts read `CELLGEMMA_MODEL_DIR` / `PIE_REPLOGLE_DIR` (see [`CONTRIBUTING.md`](CONTRIBUTING.md)).
- **Seeds:** all sampling/probe RNGs are seeded (`default_rng(0)` unless stated); the fair head-to-head subset is a deterministic `rng(0)` permutation.
- **Hardware:** RTX 4090 (24 GB) for GPU legs; CPU-only paths verified for the Colab example.

---

## License, Provenance & Citation

- **Provenance:** Weight-compiled neural execution builds on prior literature including *Program-As-Weights* (Zhang et al., 2026, `arXiv:2607.02512`), *RASP* (Weiss et al., ICML 2021), *Tracr* (Lindner et al., NeurIPS 2023), *Learning Transformer Programs* (Friedman et al., NeurIPS 2023), and *Looped Transformers as Programmable Computers* (Giannou et al., ICML 2023). This repository's contribution is **zero-SGD, specification-first, fail-closed trace-gated simulator extraction and exact-replay compilation** from frozen foundation model weights (`google/cellgemma-e4b`).
- **License:** Apache License 2.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). See [`CITATION.cff`](CITATION.cff) for the machine-readable citation (GitHub's "Cite this repository" button).

```bibtex
@software{roost2026cellgemmaplus,
  author       = {Tyler Roost},
  title        = {CellGemma+: Inference-Time Invariants and Weight-Programmed Dynamical Cell Simulation for CellGemma-E4B},
  year         = {2026},
  url          = {https://github.com/TimeLordRaps/cellgemma-plus}
}

@misc{roost2026cellsim,
  author = {Tyler Roost},
  title  = {CellSim: An In-Weights Embedding Cell Simulator for CellGemma},
  year   = {2026},
  url    = {https://huggingface.co/TimeLordRaps/cellsim}
}
```
