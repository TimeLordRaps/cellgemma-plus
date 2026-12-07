# cellgemma-plus

**O(1) grammar-constrained decoding, pseudobulk conditioning, Empirical-Bayes Wiener SNR shrinkage, biophysical CRISPRi priors, and weight-programmed dynamical GRN simulation for `google/cellgemma-e4b`.**

* **Technical Paper (`CellGemma+`):** [`paper/cellgemma_plus_paper.md`](paper/cellgemma_plus_paper.md)
* **Public Adapter Repo (Hugging Face Hub):** [`TimeLordRaps/cellgemma-plus`](https://huggingface.co/TimeLordRaps/cellgemma-plus) (`21.02 MB` pure-Linear patch; `google/cellgemma-e4b` stays unmodified on disk)
* **Sponsor:** [![Sponsor TimeLordRaps](https://img.shields.io/badge/Sponsor-TimeLordRaps-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/TimeLordRaps)

> **Disclaimer:** `cellgemma-plus` is an independent open-source inference and calibration wrapper designed for Google DeepMind's Apache-2.0 [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) model. It is not affiliated with, maintained by, or endorsed by Google DeepMind. This software is for computational research only and is not validated for clinical diagnosis or treatment selection.

---

## Core Techniques

Without modifying a single checkpoint weight of `google/cellgemma-e4b`, `cellgemma-plus` addresses four bottlenecks in the stock inference recipe (`README.md`) across Stage-1 decoding and Stage-2 reconstruction:

1. **Pseudobulk Reference Conditioning (`build_pseudobulk_control` / `build_pseudobulk_from_mapping`):**
   Replaces sparse single-cell `cell_idx=0` inputs (`0.9273` Pearson with experimental K562 control means) with the arithmetic mean of per-cell `log1p(CP10k)` expression values (`0.9971` Pearson with K562 control means; note this averages `log1p` profiles rather than taking `log1p` of mean raw counts), stabilizing top-1,000 `Source:` and `Mean Global prediction:` prompt rankings and transferring directly across cell types from external control matrices (recording `coverage=k/n` in provenance with optional `max_missing_fraction`).
2. **O(1) GPU Incremental 5-State Non-Repeating Grammar Mask (`ConstrainedStepProcessor`):**
   Enforces valid `+GENE` / `-GENE` syntax and clears already-emitted gene IDs from a pre-unpacked `[batch, vocab]` GPU boolean mask at zero net wall-time overhead (`-0.7%` vs unconstrained at `batch=4 x 512`), eliminating duplicate gene emissions, opposite-sign contradictions, out-of-panel tokens, and infinite repeat loops at `2048` tokens (intervenes up to `193–270` times per run). Supports `verifier-standard` (`verifier.constraints`) traces or falls back automatically to pure eager PyTorch.
3. **Empirical-Bayes Wiener SNR Shrinkage + Truncation Compensation (`reconstruct_wiener_ensemble` — Zero Fitted Parameters):**
   Samples `K` constrained trajectories in one batched pass and applies per-gene shrinkage in residual space:
   $$\hat{r}_i^{\text{wiener}} = \mu_i \cdot \frac{\mu_i^2}{\mu_i^2 + \tau \sigma_i^2 + \epsilon}$$
   paired with `effective_len_floor=550` when truncated (`512` tokens). High-consensus genes stay intact while Monte Carlo tail noise shrinks cleanly toward the prior.
4. **Biophysical CRISPRi Mass-Action Target Prior (`compute_biophysical_kd_delta` — Optional for Genetic Knockdowns):**
   Stock CellGemma predicted the wrong **positive** expression delta at the directly perturbed target gene on `9/14` held-out K562 CRISPRi perturbations. Modeling ~80% fractional silencing in linear CP10k space before `log1p`:
   $$\Delta_{\text{target}} = \operatorname{clip}\!\left(\log\bigl(1 + \alpha (e^{x_0} - 1)\bigr) - x_0,\; -x_0,\; 0\right), \quad \alpha = 0.20$$
   preserves positivity and accurately tracks both low-expression (`PLK4`, `PALB2`, `HAUS1`, `AQR`) and high-expression (`TCP1`, `SMC3`, `PSMB5`) loci zero-shot without constant-offset overshooting.
5. **Scale-Normalized Cross-Cohort / Cross-Cell Calibration (`CalibratedResidualHybrid`):**
   Optional 4-parameter ridge head aligning CellGemma's global dispersion to CP10k differential-expression scale, fitting cleanly on 6–14 examples and transferring zero-shot across perturbations and human cell lineages.

---

## Empirical Validation on Wet-Lab Perturb-seq (`arcinstitute/PIE_replogle_nadig_essential`)

All benchmarks compare unmodified `google/cellgemma-e4b` weights against experimental differential expression over `6,083` exact shared genes.

### 1. Held-Out `K562 unseen_ctx_pert` (`N=14`, `max_new_tokens=512`, `K=4`)

Discovery Cohort 1 (`N=8`: `AQR`, `TCP1`, `COPS3`, `AIFM1`, `PRMT5`, `MRPS35`, `GTF3C1`, `BUB1`) and strictly disjoint Cold Cohort 2 (`N=6`: `SMC3`, `PLK4`, `HAUS1`, `USP37`, `PALB2`, `RAC3`). Because `deg50_pearson` includes the directly knocked-down CRISPRi locus (where `biokd` applies an analytic prior), we report **`DEG50 (Excl. Target)`** alongside `DEG50` plus **10,000-resample paired bootstrap 95% CIs**:

| Method | Pearson Δ (`N=14`) | Paired Δ vs Raw [95% CI] | DEG50 | DEG50 (Excl. Target) | Prec@50 | RMSE | Wins vs Raw | C1 → C2 Zero-Shot (`N=6`) |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `raw_cellgemma_readme_t0p7` (`cell0`, free) | `+0.2683` | `—` | `+0.3287` | `+0.3663` | `0.140` | `0.0740` | `—` | `+0.2286` (`exclT +0.3070`) |
| `mean_shift_baseline` (zero LLM prior) | `+0.2810` | `+0.0127 [-0.0002, +0.0249]` | `+0.3581` | `+0.3967` | `0.120` | `0.0713` | `10/14` | `+0.2469` (`exclT +0.3576`) |
| `wiener_zero_fit` (**0 fit**, fixed defaults) | `+0.3022` | `+0.0339 [+0.0145, +0.0549]` | `+0.4205` | **`+0.4536`** | `0.164` | `0.0754` | `12/14` | `+0.2607` (`exclT +0.3881`, `6/6`) |
| **`wiener_biokd_zero_fit`** (**0 fit**, fixed $\alpha=0.20$) | **`+0.3132`** | `+0.0450 [+0.0266, +0.0644]` | `+0.5271` | **`+0.4536`** | `0.171` | `0.0751` | **`13/14`** | `+0.2660` (`6/6`) |
| `calibrated_no_kd` (LOO / C1→C2) | `+0.3014` | `+0.0331 [+0.0138, +0.0541]` | `+0.4192` | `+0.4524` | `0.166` | `0.0669` | `12/14` | `+0.2598` (`exclT +0.3866`, `6/6`) |
| `calibrated_binary_kd` (LOO / C1→C2) | `+0.3168` | `+0.0486 [+0.0324, +0.0645]` | **`+0.5391`** | `+0.4526` | **`0.180`** | `0.0666` | **`13/14`** | **`+0.2698`** (`exclT +0.3869`, `6/6`) |
| **`calibrated_biophysical_kd`** (LOO / C1→C2) | `+0.3170` | `+0.0488 [+0.0327, +0.0648]` | `+0.5311` | `+0.4527` | **`0.180`** | **`0.0665`** | **`13/14`** | `+0.2671` (`6/6`) |
| `nested_loo_wiener_biokd_zero_fit` (**Nested LOO-CV**) | `+0.3100` | `+0.0417 [+0.0239, +0.0602]` | `+0.5312` | `+0.4449` | `0.164` | `0.0804` | **`13/14`** | `—` *(nested outer LOO)* |
| **`nested_loo_calibrated_biokd`** (**Nested LOO-CV**) | **`+0.3179`** | **`+0.0496 [+0.0323, +0.0668]`** | `+0.5342` | **`+0.4550`** | **`0.180`** | **`0.0665`** | **`13/14`** | `—` *(nested outer LOO)* |

> **Paired CIs & Hyperparameter Transparency:** Paired 95% CIs vs `mean_shift_baseline` on `K562 N=14` are `[-0.0000, +0.0449]` (`wiener_zero_fit`, `10/14` wins), `[+0.0117, +0.0552]` (`wiener_biokd_zero_fit`, `11/14`), `[+0.0169, +0.0556]` (`calibrated_biophysical_kd`, `11/14`), and `[+0.0166, +0.0574]` (`nested_loo_calibrated_biokd`, `11/14`). Note that `tau=1.0`, `residual_weight=0.5`, `effective_len_floor=550`, and `alpha=0.20` are **fixed heuristic defaults** (not independently cross-validated on each external cohort); the **Nested LOO-CV** rows tune `(floor, tau, residual_weight/ridge_alpha, alpha)` strictly inside each 13-perturbation training fold (`floor=550`, `tau=0.5`, `alpha=0.10–0.30`) and obtain closely consistent out-of-fold gains.

### 2. Full Token Budget Test (`max_new_tokens=2048` on K562: `AQR`, `SMC3`, `BUB1`, `USP37` — Exploratory `N=4`)

Longer unconstrained generation amplifies Raw CellGemma's repetition/tail errors (`31–35` overwritten slots on `AQR`/`SMC3`/`USP37`, failing to hit EOS on `AQR` and `SMC3`), widening `cellgemma-plus`'s lead without any length-floor tricks or fitted weights (`N=4` is exploratory and therefore reported without bootstrap CIs):

| Method (`max_new_tokens=2048`, `N=4`) | Pearson Δ | DEG50 | DEG50 (Excl. Target) | RMSE | Wins vs Raw |
|---|---:|---:|---:|---:|---:|
| `raw_cellgemma_readme_t0p7_2048` | `+0.3810` | `+0.5490` | `+0.5842` | `0.1030` | `—` |
| `mean_shift_baseline` | `+0.4449` | `+0.5954` | `+0.6600` | **`0.0905`** | `3/4` |
| `system_pb_fsm_single_t0p7_2048` | `+0.4292` | `+0.6134` | `+0.6545` | `0.0975` | **`4/4`** |
| **`system_wiener_native_len_2048`** (no floor, 0 fit) | **`+0.4858`** | `+0.6372` | **`+0.6932`** | `0.0906` | **`4/4` (`+0.1048`)** |
| `system_wiener_floor550_2048` (0 fit) | `+0.4892` | `+0.6324` | `+0.6874` | `0.0923` | **`4/4` (`+0.1081`)** |
| **`system_wiener_floor550_biokd_2048`** (0 fit, fixed $\alpha=0.20$) | **`+0.4981`** | **`+0.7067`** | `+0.6874` | `0.0921` | **`4/4` (`+0.1171`)** |

### 3. Cross-Cell Generalization & Zero-Shot `K562 → HepG2 / Jurkat / RPE1` Transfer (`N=12`, `max_new_tokens=512`)

Evaluated on 12 unseen perturbations across **HepG2** (`PSMB5`, `TPT1`, `LYRM4`, `SLC1A5`), **Jurkat** (`BUD13`, `GTPBP4`, `DBF4`, `SLC1A5`), and **RPE1** (`PSMB3`, `BTF3`, `UBR4`, `SLC1A5`), where even the Raw baseline receives identical pseudobulk control conditioning:

| Method (Pooled across HepG2 + Jurkat + RPE1, `N=12`) | Pearson Δ | Paired Δ vs Raw [95% CI] | DEG50 | DEG50 (Excl. Target) | Prec@50 | RMSE | Wins vs Raw |
|---|---:|---|---:|---:|---:|---:|---:|
| `mean_shift_baseline` | `+0.3190` | `-0.0279 [-0.0429, -0.0129]` | `+0.3357` | `+0.3360` | `0.257` | `0.1109` | `2/12` |
| `raw_t0p7_pseudobulk_unconstrained` | `+0.3469` | `—` | `+0.4620` | `+0.4163` | `0.292` | `0.1127` | `—` |
| `system_wiener_zero_fit` (0 fit) | `+0.3700` | `+0.0231 [+0.0025, +0.0432]` | `+0.4729` | **`+0.4471`** | `0.323` | `0.1110` | `9/12` |
| `system_wiener_biokd_zero_fit` (0 fit, fixed $\alpha=0.20$) | `+0.3803` | `+0.0334 [+0.0125, +0.0552]` | `+0.5660` | **`+0.4471`** | **`0.332`** | `0.1103` | `10/12` |
| `k562_fit_zeroshot_no_kd` (**fit on K562 only**) | `+0.3690` | `+0.0222 [+0.0019, +0.0419]` | `+0.4703` | `+0.4451` | `0.320` | `0.1017` | `9/12` |
| **`k562_fit_zeroshot_biokd`** (**fit on K562 only**) | **`+0.3901`** | **`+0.0432 [+0.0253, +0.0665]`** | **`+0.6248`** | `+0.4439` | `0.330` | **`0.1007`** | **`12/12` (`100%`)** |

> Notice `DEG50 (Excl. Target)` separates downstream accuracy from direct target silencing: removing the single target gene leaves `DEG50` gains over Pseudobulk Raw (`+0.4471` / `+0.4439` vs `+0.4163`) and Mean-Shift (`+0.3360`) intact while showing that the larger jump from `+0.47` to `+0.62` in unmasked `DEG50` is target-locus driven. Paired 95% CIs vs `mean_shift_baseline` are `[+0.0223, +0.0809]` (`system_wiener_zero_fit`, `11/12`) and `[+0.0416, +0.1072]` (`k562_fit_zeroshot_biokd`, `12/12`).

---

## Scope & Honest Limits

* Zero-shot and multi-cell results are established on `PIE_replogle` (`K562`, `HepG2`, `Jurkat`, `RPE1` CRISPRi knockdowns). External small-molecule (`tahoe`, `sciplex`, `l1000`) and cytokine (`parse`, `dong`) benchmarks are not yet run in this repository.
* On weak perturbations (`SLC1A5`, `DBF4`, `COPS3`), correlation stays near or below zero for all zero-LLM and LLM arms alike; `biokd` only stabilizes direct target silencing (`knockdown_remaining_fraction=0.20`) and should be left `None` for non-knockdown perturbations (drugs/cytokines).
* **Independent rerun (2026-12-06, RTX 4090, unmodified `google/cellgemma-e4b`, repo at `e9bead2`, K562 `N=14`, `K=4`, 6,083 shared genes):** pooled Pearson reproduced to within about 0.003 of the table above (e.g. `wiener_biokd` `+0.3144` vs `+0.3132`; raw and mean-shift exact). The rerun drew its own stochastic `T=0.7` samples and seeded the two cohorts itself, so per-perturbation win counts differ: `wiener_biokd` won `14/14` vs raw there (table: `13/14`).
* **`C1 → C2` win counts are fragile.** The "`6/6`" entries are against a single temperature-0.7 raw draw with margins as small as `+0.002` (`HAUS1`, `PALB2`); the independent rerun saw `4–5/6`, and against `mean_shift_baseline` the cached run itself is `4/6`. Treat `N=6` win counts as indicative only.
* **`biokd` adds no off-target accuracy.** `wiener_zero_fit` and `wiener_biokd_zero_fit` have identical `DEG50 (Excl. Target)` (`+0.4536`); the `DEG50` gain from `biokd` comes entirely from the directly perturbed gene. Off-target gains over raw and mean-shift come from pseudobulk conditioning, the grammar, and Wiener shrinkage.
* **The raw baseline is a single `T=0.7` draw**, a weak comparator; mean-shift alone beats it on `10/14`. "Wins vs Raw" is therefore less informative than the paired CIs.
* **Not shipped:** the cached Stage-1 samples and the perturbation split manifest behind these tables, and the nested-LOO / cross-cell audit script. Until they are checked in, those rows are not reproducible from this repository alone.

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

ctrl = build_pseudobulk_control("k562", model_dir="/path/to/cellgemma-e4b")
engine = CellGemmaPlusEngine("/path/to/cellgemma-e4b", dtype="bfloat16")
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

Reproduce benchmarks:

```bash
cellgemma-plus-bench \
  --model-dir /path/to/cellgemma-e4b \
  --pie-dir /path/to/pie_replogle/preprocessed \
  --split-file /path/to/pie_splits/replogle_wdataset/unseen_ctx_pert/k562/test.json \
  --n-perts 8 --max-new-tokens 512 --k-ensemble 4 \
  --outfile k562_report.json
```

---

## Interactive Observatory GUI & Visualization Suite

`cellgemma-plus` includes a zero-bloat interactive web GUI (`cellgemma-plus-ui`), publication-grade vector SVG renderers, rich Jupyter HTML cards, and single-file offline HTML5 report exports backed by packaged benchmark data (`sample_benchmark.json`).

### 1. Launch the Local Observatory Web GUI

```bash
# Instant showcase exploration (zero weights required):
cellgemma-plus-ui
# Or directly from source:
python scripts/launch_studio.py

# Mount google/cellgemma-e4b for live GPU predictions alongside the benchmark observatory:
cellgemma-plus-ui --model-dir /path/to/cellgemma-e4b --dtype bfloat16 --port 8765
```

Features across its 5 workspaces:
* **Empirical Proof:** Interactive cohort/metric switcher (`K562 Pooled N=14`, `C1→C2 Zero-Shot`, `2048-Token N=4`, `Cross-Cell N=12`) with hover crosshairs.
* **Wiener & Volcano Lab:** 60fps interactive controls for noise penalty $\tau$, residual blend weight, and CRISPRi fraction $\alpha$, with collision-free SNR volcano and DEG waterfall plots.
* **Biophysics & FSM:** Interactive CRISPRi saturation curve over all 14 K562 targets plus a side-by-side raw duplicate vs. O(1) FSM token stream and top-1 veto inspector.
* **Cross-Lineage Transfer:** Slopegraph tracking zero-shot `K562 → HepG2 / Jurkat / RPE1` generalization across all 12 unseen perturbations.
* **Live Studio & Export:** Run live ensemble predictions when a checkpoint is mounted, export publication `.svg` / `.csv` / standalone offline `.html` files, load custom `.json` benchmark bundles, or jump anywhere with `Cmd/Ctrl+K`.

### 2. Python SVG, Offline HTML, and Jupyter Card API

```python
from cellgemma_plus import (
    export_observatory_html,
    load_showcase_data,
    render_biophysical_curve_svg,
    render_comparison_svg,
    render_volcano_wiener_svg,
    render_waterfall_svg,
)

# Export a completely self-contained offline HTML5 Observatory report
export_observatory_html("observatory_report.html")

# Render publication vector SVGs ("dark" or "light" theme)
data = load_showcase_data()
exp = data["gene_explorers"]["AQR_2048"]
volcano_svg = render_volcano_wiener_svg(exp["genes"], tau=1.0, residual_weight=0.5, theme="light")
biokd_svg = render_biophysical_curve_svg(data["k562_targets_biokd"], alpha=0.20, theme="dark")

# In Jupyter/IPython, ReconstructionResult, PredictionBundle, and WienerEnsembleResult
# automatically render an interactive SVG waterfall card & shrinkage table via _repr_html_().
```

---

## In-Weights Dynamical GRN Adapter (`TimeLordRaps/cellgemma-plus`)

**CellGemma+** compiles a zero-SGD, 5-step contractive Neumann Gene Regulatory Network (GRN) simulator directly into `google/cellgemma-e4b`'s linear layers (`Layers 23, 35, 36–41`) without touching `kv=0` contrastive retrieval heads or embedding tables, then factorizes the deltas into a **`21.02 MB`** pure-Linear patch (`TimeLordRaps/cellgemma-plus`):

| Model (`0 SGD`, Full `K562 unseen_ctx_pert`, `N=430`, `6,642` genes) | Pearson Δ | Δ vs Frozen `[95% CI]` | DEG50 | DEG50 (Excl. Target) | RMSE |
|---|---:|---|---:|---:|---:|
| `Frozen 0gen + biokd` | `+0.2344` | `—` | `+0.4376` | `+0.3282` | `0.0694` |
| **`CellGemma+-Core`** (`100% CellGemma-internal`) | **`+0.2372`** | **`+0.0027 [+0.0020, +0.0035]`** | **`+0.4414`** | **`+0.3323`** | **`0.0691`** |
| **`CellGemma+-ROM+`** (`+ ESM2 + STRING`, 0 DepMap) | **`+0.2373`** | **`+0.0029 [+0.0022, +0.0036]`** | **`+0.4419`** | **`+0.3328`** | **`0.0691`** |

```python
import torch
from transformers import AutoModelForCausalLM
from cellgemma_plus import apply_adapter_patch

model = AutoModelForCausalLM.from_pretrained(
    "google/cellgemma-e4b",
    dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
).to("cuda").eval()

# Downloads & applies TimeLordRaps/cellgemma-plus (or pass a local directory path)
apply_adapter_patch(model, "TimeLordRaps/cellgemma-plus")
```

See [`paper/cellgemma_plus_paper.md`](paper/cellgemma_plus_paper.md) (Section 6.5) for the full mechanistic derivation, Gate 1 hardware telemetry, Gate 2 bootstrap CIs, and Gate 3 reload parity (`0.999779` across 32 K562 prompts).

---

## Local Hugging Face Space (`space/`, Apache-2.0)

For convenience, `cellgemma-plus` ships Google DeepMind's Apache-2.0 [`google/cellgemma`](https://huggingface.co/spaces/google/cellgemma) Perturbation Studio Space under [`space/`](space/) (see [`space/NOTICE`](space/NOTICE)) wired with **`CellGemma+`** (adapter patch, pseudobulk conditioning, O(1) FSM grammar mask, and BioKD) plus an in-UI **`CellGemma+` / `Basic CellGemma`** toggle:

```bash
pip install -e ".[hf,space]"

# Run locally on http://127.0.0.1:7860 (CellGemma+ active by default):
python scripts/launch_space.py

# Or disable the weight-programmed adapter:
python scripts/launch_space.py --no-adapter
```

---

## License

Apache License 2.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

## Citation

```bibtex
@software{roost2026cellgemmaplus,
  author       = {Tyler Roost},
  title        = {CellGemma+: Inference-Time Invariants and Weight-Programmed Dynamical Cell Simulation for CellGemma-E4B},
  year         = {2026},
  url          = {https://github.com/TimeLordRaps/cellgemma-plus}
}
```

[![Sponsor TimeLordRaps](https://img.shields.io/badge/Sponsor-TimeLordRaps-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/TimeLordRaps)
