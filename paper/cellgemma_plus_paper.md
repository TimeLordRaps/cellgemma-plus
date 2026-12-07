# CellGemma+: Inference-Time Invariants and Weight-Programmed Dynamical Cell Simulation for Perturbation Transcriptomics

**Code Repository:** [`TimeLordRaps/cellgemma-plus`](https://github.com/TimeLordRaps/cellgemma-plus) (Apache 2.0)  
**Target Architecture:** `google/cellgemma-e4b` (unmodified checkpoint weights on disk; optional `21.02 MB` pure-Linear adapter in public HF Hub repo [`TimeLordRaps/cellgemma-plus`](https://huggingface.co/TimeLordRaps/cellgemma-plus))  
**Benchmark Substrate:** Experimental Perturb-seq screens (`arcinstitute/PIE_replogle_nadig_essential` across K562, HepG2, Jurkat, and RPE1) and chemical perturbation transcriptomics (`PIE_tahoe`, `CVCL_0023` `5.0 uM` small molecules)

---

## Abstract

Predicting how a living cell's gene activity shifts when you turn down a specific gene is a high-dimensional causal inference problem over roughly $20{,}000$ continuous outputs. `google/cellgemma-e4b` (`CellGemma`) tackles this by recasting transcriptomics into an autoregressive language-modeling problem: an LLM emits a ranked sequence of upregulated and downregulated gene tokens (`+GENE`, `-GENE`), and a lightweight MLP (`ExpressionDecoder`) translates those rank positions into continuous gene expression changes relative to a dataset-wide baseline shift.

We audit `CellGemma`'s reference inference pipeline against experimental wet-lab CRISPR interference (`Perturb-seq`) data and uncover a surprising failure mode: under its documented setup (`cell_idx=0` conditioning, unconstrained `T=0.7` sampling, overwriting Stage-2 indexing), stock `CellGemma` actually **underperforms** the zero-LLM dataset mean-shift baseline on held-out K562 perturbations—both at `max_new_tokens=512` (`+0.2683` vs. `+0.2810` pooled Pearson $\Delta$ over $N=14$ unseen perturbations) and even more severely at `max_new_tokens=2048` (`+0.3810` vs. `+0.4449` over $N=4$), where unconstrained decoding fails to terminate, emits up to $35$ duplicate/contradicting gene slots per trajectory, and degrades `RMSE` (`0.1030` vs. `0.0905`).

We present **CellGemma+**, combining two complementary zero-SGD pillars to improve `CellGemma-E4B` without gradient retraining:

* **Pillar I — Inference-Time Structural, Statistical & Biophysical Invariants (0 Weight Modifications):**
  1. **Pseudobulk baseline conditioning**, replacing single-cell dropout noise ($r=0.9273$ control accuracy) with an averaged reference population ($r=0.9971$).
  2. **An $O(1)$-per-step GPU incremental 5-state finite-state automaton (FSM)** mask that blocks duplicates, sign contradictions, and out-of-panel tokens at zero net runtime cost (`-0.7%` vs. unconstrained on `batch=4 x 512`), eliminating loop failures up to `193–270` times per run at `2048` tokens.
  3. **Batched multi-sample Empirical-Bayes Wiener signal-to-noise shrinkage**, attenuating per-gene sampling noise proportionally to cross-sample variance $\sigma_i^2 / (\mu_i^2 + \tau \sigma_i^2)$ with **zero fitted parameters**.
  4. **A biophysical CRISPRi mass-action conservation prior** ($\Delta_{\text{target}} = \log(1 + \alpha(e^{x_0} - 1)) - x_0$, $\alpha = 0.20$) plus optional **4-parameter scale calibration**, fixing `CellGemma`'s tendency to predict the wrong sign on `9/14` directly silenced K562 target genes.

* **Pillar II — Weight-Programmed Dynamical Cell Simulation (0 SGD, `21.02 MB` Pure-Linear Patch):**
  Through mechanistic interpretability of `CellGemma-E4B`'s 42-layer Gemma-4 architecture, we show that native differential retrieval operates via sign-asymmetric queries at the final `' +'` / `' -'` token (`L29 H6(kv1)`, `L29 H2(kv0)`, `L35 H0..H3(kv0)`) reading Layer 23 Shared KV RAM, while **`L35 H5(kv1)`** and **`L35 H6(kv1)`** sit dormant (`r = 0.99917–0.99918`). Routing through those dormant `kv=1` heads and dormant `Layers 36..40` MLP channels, we compile a **5-step contractive Neumann Gene Regulatory Network (GRN) equilibrium solver** ($\|A_{\text{GRN}}\|_2 = 0.45$) plus lineage-orthogonal `P_perp(M41_diff)` modulation directly into linear weights (`0` embedding edits), then factorize the deltas into a `21.02 MB` patch (`TimeLordRaps/cellgemma-plus`, `0.999779` 32-prompt Pearson reload parity).

Evaluated without leakage across the full **`N=430` `K562 unseen_ctx_pert`** split (`6,642` genes, zero K562 leakage), a **signal-stratified `N=50` `K562`** generative cohort (`512` tokens), a discovery cohort ($N=8$ K562), a cold disjoint confirmatory cohort ($N=6$ K562), an exploratory `2048`-token ablation ($N=4$ K562), a zero-shot cross-cell-line test ($N=12$ across **HepG2**, **Jurkat**, and **RPE1** fit solely on K562), and **`N=20` held-out non-CRISPRi small molecules** (`PIE_tahoe`, `CVCL_0023`, `5.0 uM`, `17,984` genes):
* On full **`K562 unseen_ctx_pert` (`N=430`, `6,642` genes)**, Pillar II yields a modest but statistically significant single-pass `0-gen` improvement over `Frozen 0gen + biokd` (`+0.2344`) across **`CellGemma+-Core`** (`+0.2372`, 95% CI `[+0.0020, +0.0035]`, 100% `CellGemma`-internal, beating `Standalone Ridge (h_pert)` `+0.2306`) and **`CellGemma+-ROM+`** (`+0.2373`, 95% CI `[+0.0022, +0.0036]`, `+ ESM2 + STRING`, zero DepMap), with ablation confirming strictly positive incremental value from the multi-layer `Stage 1–4` GRN circuit over `Stage-5 M41-ONLY` (`+0.0015 [+0.0009, +0.0021]`). However, `+ROM+` adds only `+0.0001` in-weights over `Core`, and a standalone external ridge head (`Standalone Ridge (ROM+)`, `+0.2473`) outperforms the compiled `64`-regulon adapter.
* On generative Stage-2 evaluation—where the primary accuracy gains of **CellGemma+** reside—Pillar I outperforms stock `CellGemma` on **`44/50`** (`wiener_biokd_zero_fit`, `+0.2807` vs. `+0.2282` raw, `+0.0525 [+0.0348, +0.0714]`) and **`46/50`** (`calibrated_biokd_loo`, **`+0.2965`** vs. `+0.2282` raw, `+0.0684 [+0.0475, +0.0895]`; **`41/50`** vs. `mean_shift_k562`, `+0.0549 [+0.0308, +0.0803]`) on stratified **`K562 N=50`**; **`13/14`** on the `N=14` K562 split (`+0.3170` vs. `+0.2683` Pearson; `+0.5311` vs. `+0.3287` DEG50); **`4/4`** exploratory perturbations at `2048` tokens (**`+0.4981`** zero-fit / `+0.4858` without length floor vs. `+0.3810` raw); **`12/12`** perturbations across three unseen human cell lineages (`+0.3901` vs. `+0.3469` pseudobulk raw; `+0.6248` vs. `+0.4620` DEG50); and **`19/20`** held-out small molecules in **`PIE_tahoe`** (`+0.3921` vs. `+0.3619` pseudobulk raw, `+0.0302 [+0.0203, +0.0411]`; `17/20` vs. `mean_shift`, `+0.0615 [+0.0213, +0.0991]`, with `knockdown_remaining_fraction=None`). Directly bridging `N=14` (`6,083` genes), `512`-token Pillar I (`+0.3108`) outperforms single-pass `0-gen` (`+0.2420–0.2436`) by `+0.067–0.069` Pearson; composing the Pillar II adapter with `512`-token Pillar I nudges `DEG50` (`+0.5243` vs. `+0.5189`) and `RMSE` (`0.0731` vs. `0.0748`) while leaving whole-panel Pearson statistically unchanged (`-0.0066 [-0.0253, +0.0100]`).

> **Scope note:** For machine learning researchers unfamiliar with wet-lab genomics, Sections 1–3 build every biological data structure, physical assay, and evaluation metric from first principles (assuming only high-school-level DNA/RNA dogma and standard ML/PyTorch familiarity).

---

## 1. The Problem Explained for Machine Learning Practitioners

Forget wet-lab terminology for a moment. Computationally, every human cell in your body runs the same static source-code repository—the genome, containing roughly **20,000 protein-coding functions ("genes")**. A liver cell, a T-cell lymphocyte, and a retinal cell do not have different codebases; they differ in *which functions are currently running and at what call frequency*.

Inside a real cell, the Central Dogma works like a compilation and logging pipeline:

$$\text{DNA (read-only code on disk)} \xrightarrow{\text{transcription}} \text{mRNA transcripts (active runtime counters)} \xrightarrow{\text{translation}} \text{Proteins (executing workers)}$$

We cannot easily measure all protein activities inside thousands of individual cells at once, so single-cell transcriptomics (**scRNA-seq**) sequences the **mRNA transcript counts** of every gene inside a single cell. Think of the output for one cell as a sparse nonnegative integer vector:

$$c \in \mathbb{Z}_{\ge 0}^{G}, \quad G \approx 20{,}000$$

where entry $c_g$ counts how many mRNA molecules belonging to gene $g$ were captured from that individual cell.

### What Is Perturb-seq and CRISPRi?

Suppose you want to build a forward simulator $f(\text{cell state}, \text{intervention}) \mapsto \Delta \text{cell state}$. You need input-output training pairs `(before perturbation, after perturbation)` at genome-wide scale.

Two experimental tools created the datasets used here:

1. **CRISPRi (CRISPR interference — "gene knockdown", not DNA editing):** Standard CRISPR-Cas9 acts like scissors that cut DNA permanently. **CRISPRi** uses a catalytically *dead* version of the Cas9 protein (`dCas9`) fused to a transcriptional repressor domain. Guided by a short RNA sequence (`sgRNA`) targeted to gene $g$'s promoter (its start switch on DNA), `dCas9` sits directly on DNA like a roadblock without cutting it. RNA polymerase cannot read gene $g$ efficiently, so **the cell produces ~70–85% fewer mRNA copies of gene $g$**. Think of CRISPRi as turning down a specific knob $g$ in the cell's runtime configuration and watching how the other $19{,}999$ genes react through regulatory feedback loops.
2. **Perturb-seq:** Historically, you could test one perturbation in one dish, or sequence single cells without knowing which perturbation each cell received. Perturb-seq combines pooled CRISPRi barcoding with single-cell RNA-seq: researchers infect millions of cells with thousands of different guide RNAs (`sgRNA`, at ~1 knockdown per cell), wait several days for cellular homeostasis to settle, and read **both** the guide barcode (`target_gene`, or `non-targeting` dummy control guide) **and** the whole-transcriptome mRNA vector $c \in \mathbb{Z}_{\ge 0}^{G}$ for every cell.

Because real experiments are messy and stochastic at the single-cell level, a Perturb-seq screen collects **hundreds of cells per perturbation** alongside thousands of **`non-targeting` control cells** (cells given a dummy guide RNA that binds nowhere in the human genome, capturing baseline state plus experimental stress of viral transduction).

### What Are K562, HepG2, Jurkat, and RPE1?

The benchmarks studied here come from the curated `arcinstitute/PIE_replogle_nadig_essential` collection combining two landmark CRISPRi Perturb-seq screens (Replogle et al., 2022; Nadig et al., 2025) across **four distinct immortalized human cell lines** (`5,459` total perturbation–context conditions spanning $G = 6{,}642$ consistently quantified genes):

| Cell Line | Plain-English Identity (Lineage) | PIE Dataset Size | Perturbed Essential Genes | Mean Response $\ell_2$ Norm |
|---|---|---:|---:|---:|
| **K562** | Chronic myelogenous leukemia lymphoblasts (bone marrow blood lineage; classic ENCODE workhorse) | `179,753` cells | `1,314` | `5.2304` |
| **HepG2** | Hepatoblastoma cells (human liver epithelial cancer line; metabolic/secretory pathways) | `90,826` cells | `1,253` | `7.1936` |
| **Jurkat** | Acute T-cell leukemia lymphocytes (immune T-cell signaling line) | `173,260` cells | `1,439` | `6.3620` |
| **RPE1** | Retinal pigment epithelial cells (`hTERT`-immortalized **non-cancerous** near-diploid human epithelial line) | `167,372` cells | `1,453` | `8.2252` |

Why test multiple cell lines? Knocking down the same gene `g` in a blood cell (`K562`), a liver cell (`HepG2`), and a healthy retinal cell (`RPE1`) tests whether improvements over stock `CellGemma` hold across different baseline transcriptional states, gene interaction topologies, and response amplitudes.

---

## 2. How Biological Measurements Become ML Tensors

Understanding why small inference bugs severely distort downstream biology scores requires tracing exact data units from microscope/sequencer counts to floating-point tensors.

### Step 1: Sequencing Depth Normalization (`CP10k`)

When sequencing a cell, the number of captured mRNA molecules $S = \sum_{g=1}^G c_g$ ("sequencing depth" or "library size") varies randomly by $2\text{--}10\times$ purely due to microfluidic droplet efficiency. Just as TF-IDF normalizes word counts by document length, single-cell RNA-seq divides each raw gene count by total molecules in that cell and multiplies by $10{,}000$ (**Counts Per 10,000, or `CP10k`**):

$$y_g = 10{,}000 \cdot \frac{c_g}{\sum_{j=1}^G c_j} \in \mathbb{R}_{\ge 0}$$

Notice the physical constraint: $y_g \ge 0$ strictly, and $\sum_{g} y_g = 10{,}000$ over all measured transcripts.

### Step 2: Variance-Stabilizing Compression (`log1p`)

A handful of housekeeping/ribosomal genes sit at $y_g \approx 1{,}000$ CP10k while critical transcription factors (regulatory knobs) sit at $y_g \approx 0.5\text{--}10$ CP10k. Standard MSE or dot products on linear CP10k would ignore every transcription factor in favor of two ribosomal proteins. Therefore, both `PIE_replogle` and `CellGemma` work in natural **`log1p`** coordinates:

$$x_g = \log(1 + y_g) = \ln\!\left(1 + 10{,}000 \cdot \frac{c_g}{\sum_j c_j}\right) \ge 0$$

Zero counts stay zero ($\log(1+0)=0$), high counts compress logarithmically, and differences in $x_g$ approximate log fold changes (multiplicative shifts in transcriptional activity).

### Step 3: Single-Cell Dropout vs. Pseudobulk Averaging

A physical limit of droplet single-cell sequencing is **dropout**: out of hundreds of thousands of real mRNA molecules inside a cell, sequencing captures only ~10–30%. For any moderately expressed gene, a *single* cell's measured vector `cell0` often reads $x_g = 0$ purely by Poisson sampling failure—looking identically inactive when it is really nonzero.

Averaging over $M$ identically conditioned cells (**pseudobulking**, e.g. $M=100$ control cells in `CellGemma`'s `controls_sample.json`, or hundreds of cells per guide in `PIE`) drives sampling variance down by $1/M$:

$$\bar{x}^{\text{ctrl}} = \frac{1}{M} \sum_{m=1}^{M} x^{(m)}, \qquad x^{(m)}_g = \log\!\bigl(1 + c^{(m)}_g\bigr)$$

> **Normalization definition:** Because `controls_sample.json` stores per-cell `log1p(CP10k)` values $x^{(m)}$, `build_pseudobulk_control` computes the **arithmetic mean of per-cell `log1p` profiles**, *not* the `log1p` of averaged raw linear counts $\log(1 + \frac{1}{M}\sum_m c^{(m)})$ (by Jensen's inequality these differ on skewed genes, and `build_pseudobulk_control` follows CellGemma's shipped `log1p` scale directly). Likewise, `build_pseudobulk_from_mapping` records panel `coverage=k/n` in `ControlCellState.provenance` and supports `max_missing_fraction` to avoid silent zero-filling on incomplete gene panels.

Directly checking `CellGemma`'s shipped `k562` `controls_sample.json` against `PIE_replogle`'s experimental `ctrl_means.npy` over their `6,083` shared genes reveals how dramatic this difference is:
* **Single cell `cell_idx=0` (CellGemma `README.md` default):** Pearson $r = 0.9273$ with `PIE` K562 control means.
* **100-cell pseudobulk average (`build_pseudobulk_control`):** Pearson $r = 0.9971$ with `PIE` K562 control means.

### Step 4: Differential Expression ($\Delta$) and the Mean-Shift Trap

Suppose we predict post-perturbation expression vector $\hat{x}^{\text{pert}} \in \mathbb{R}_{\ge 0}^{G}$ from control baseline $x^{\text{ctrl}}$. Why never evaluate Pearson correlation directly on $x^{\text{pert}}$ vs. $x^{\text{ctrl}}$?

Because most genes do not move cleanly! If housekeepingly active gene `ACTB` sits at `5.0` before and `4.9` after perturbation, predicting zero change everywhere yields Pearson $r > 0.96$ cleanly while learning zero causal biology.

Instead, Perturb-seq benchmarks evaluate **differential expression** (here referred to interchangeably as **delta** $\Delta_p$ or **log-fold change**, **LFC**, in natural `log1p` CP10k units):

$$\Delta^{\text{true}}_p = x^{\text{pert}}_p - x^{\text{ctrl}}, \qquad \hat{\Delta}_p = \hat{x}^{\text{pert}}_p - x^{\text{ctrl}}$$

Yet there is a *second* baseline trap well known in Perturb-seq literature: **the mean-shift baseline**. When you knock down *any* essential gene in K562 cells, cells slow down proliferation, stress pathways turn on, and ribosomal expression shifts in a shared generic direction regardless of which gene you knocked down! Let $\bar{\Delta}_{\text{global}}$ be the average response across all training perturbations (`decoders/<dataset>/mean_delta_global.json`). Even a dummy predictor that ignores the perturbation identity completely and predicts $\hat{\Delta}_p = \bar{\Delta}_{\text{global}}$ scores `+0.2810` Pearson across unseen K562 perturbations (`+0.3581` on top-50 moving genes)!

Consequently, **`CellGemma` is formulated to predict only the *residual* departure $\Delta^{\text{res}}_p$ from the global mean shift**:

$$\Delta_p = \underbrace{\bar{\Delta}_{\text{global}}}_{\text{shared dataset response}} + \underbrace{\Delta^{\text{res}}_p}_{\text{perturbation-specific signal predicted by LLM}}$$

This framing makes benchmarks crystal clear: any ML system wrapped around `CellGemma` must beat **both**:
1. Stock `CellGemma` (`README.md` setup), **and**
2. The zero-LLM **`mean_shift_baseline`** (otherwise running an 8B language model loses to a constant lookup vector!).

---

## 3. Complete Guide to Every Evaluation Metric

Every table in Section 6 reports six metrics over the exact `6,083` genes present in both `CellGemma`'s `18,238`-gene decoder vocabulary and `PIE_replogle`'s `6,642`-gene assay matrix. Let $y = \Delta^{\text{true}}_p \in \mathbb{R}^{6083}$ be experimental ground truth and $\hat{y} = \hat{\Delta}_p \in \mathbb{R}^{6083}$ be model prediction.

### 1. Whole-Panel Pearson Delta (`pearson_delta`, denoted Pearson $\Delta$)

$$\text{Pearson}\,\Delta(\hat{y}, y) = \frac{\sum_{g=1}^{G} (\hat{y}_g - \bar{\hat{y}})(y_g - \bar{y})}{\sqrt{\sum_{g=1}^{G}(\hat{y}_g - \bar{\hat{y}})^2}\sqrt{\sum_{g=1}^{G}(y_g - \bar{y})^2}} \in [-1, 1]$$

* **ML intuition:** Mean-centered cosine similarity across all $6{,}083$ genes. It is scale-invariant (multiplying $\hat{y}$ by $2$ does not change Pearson $\Delta$, even though it doubles RMSE!).
* **Why typical scores look like `+0.25` to `+0.50`:** Out of $6{,}083$ genes in a real biological experiment, ~5,800 genes do not change meaningfully under a single knockdown and carry single-cell assay sampling noise. Only strong perturbations (proteasome subunits, spliceosome factors) drive large coherent global shifts (`Pearson Δ ~ 0.6–0.85`). Weak perturbations have low signal-to-noise ratio in the ground truth itself.

### 2. Top-$K$ Differentially Expressed Genes Pearson (`deg50_pearson` and `deg200_pearson`)

Let $S_{50}(y) = \text{argsort}(|y|)_{\text{desc}}[:50]$ be the indices of the **$50$ genes that moved the most in magnitude in the real wet-lab experiment** (the strongest true responders, up or down). Then:

$$\text{DEG50 Pearson} = \text{Pearson}\,\Delta\bigl(\hat{y}_{S_{50}(y)},\; y_{S_{50}(y)}\bigr)$$

(`deg200_pearson` uses the top $200$ true moving genes $S_{200}(y)$.)

* **ML intuition:** Whole-panel Pearson can be noisy or diluted by $5{,}800$ background housekeeping genes. `DEG50` asks strictly: *On the $50$ genes where biology actually happened, does our model get their relative magnitudes and signs right?*
* **Target-Exclusion Control (`deg50_pearson_excl_target`):** On CRISPRi knockdowns, the directly perturbed target gene $g^*$ often exhibits a huge negative $\Delta$ that falls inside $S_{50}(y)$. Because `biokd` explicitly sets $g^*$'s delta by construction, raw `DEG50` conflates direct target imposition with downstream gene-network accuracy. Reporting **`deg50_pearson_excl_target`** alongside `DEG50` evaluates correlation strictly over $S_{50}(y) \setminus \{g^*\}$ so downstream propagation can be verified independently.

### 3. Top-50 Sign Accuracy (`deg50_sign_acc`)

$$\text{SignAcc}@50 = \frac{1}{50} \sum_{g \in S_{50}(y)} \mathbb{I}\!\left[\operatorname{sign}(\hat{y}_g) = \operatorname{sign}(y_g)\right]$$

* **ML intuition:** Pure binary classification accuracy on upregulated vs. downregulated direction among the $50$ true most-responsive genes (random baseline $= 0.50$). Notice it requires zero magnitude calibration—only getting `+` vs. `-` right.

### 4. Precision@50 (`precision_at_50`)

Let $S_{50}(\hat{y}) = \text{argsort}(|\hat{y}|)_{\text{desc}}[:50]$ be the model's top-50 predicted largest movers. Precision@50 measures retrieval overlap:

$$\text{Prec}@50 = \frac{\left| S_{50}(\hat{y}) \cap S_{50}(y) \right|}{50}$$

* **ML intuition:** If a biologist can only afford to validate $50$ follow-up targets flagged by your model, what fraction are genuinely among the top-50 true wet-lab hits? Random chance over $6{,}083$ genes is $50 / 6083 \approx 0.0082$. Going from `0.210` to `0.320` means **+52% more real hits** in the top-50 budget.

### 5. Root Mean Squared Error (`rmse`)

$$\text{RMSE}(\hat{y}, y) = \sqrt{\frac{1}{G}\sum_{g=1}^{G} (\hat{y}_g - y_g)^2}$$

* **ML intuition:** Standard $\ell_2$ regression loss in `log1p` CP10k units. Unlike Pearson $\Delta$, **RMSE punishes amplitude mismatch and unshrunk tail noise brutally**. For example, if `mean_delta_global` has $2\times$ larger dispersion than experimental CP10k (`0.0417` vs. `0.0199` on K562), an uncalibrated predictor can have decent correlation while suffering bad RMSE—or vice versa if you scale down noisy predictions.

### 6. Perturbed Target-Gene Self-Expression (`target_gene_pred_lfc` vs. `target_gene_true_lfc`)

In a CRISPRi experiment knocking down gene $g^*$, we directly check $\hat{y}_{g^*}$ vs. $y_{g^*}$. Since CRISPRi explicitly blocks transcription of $g^*$, $y_{g^*}$ should always be strongly negative unless the perturbation failed experimentally. Inspecting all `14` held-out K562 knockdowns revealed true $y_{g^*} \in [-1.4025, -0.1263]$ on **14/14** cases, yet raw `CellGemma` predicted **positive (`> 0`) self-delta on 9/14 targets**!

---

## 4. Architecture of Stock `CellGemma` and Four Root-Cause Inference Defects

Understanding `cellgemma-plus` requires seeing how `google/cellgemma-e4b` translates cell biology into token prediction and back:

1. **Tokenizer (`282,240` tokens):** Extends Gemma 4 E4B (`8B` total / `4.5B` effective parameters via Per-Layer Embeddings, `42` layers, `512`-token sliding window interleaved with global layers, `16K` context) with $\sim 20{,}000$ atomic human gene symbol tokens (`>= 262144`). Verified across all `19,881` genes in `kg_sentences.json` and `controls_sample.json`: zero gene symbols split into subwords, and signed residuals tokenize cleanly as two tokens: `['+' | '-', GENE]` (`236862` / `236772`, or spaced `' +'` / `' -'` = `900` / `753` followed by `GENE`).
2. **Stage-1 Prompt ("Cell Sentence"):** The model receives four blocks:
   * Word-for-word task preamble (`PREAMBLE`),
   * Structured perturbation description (`Gene knockdown: <knowledge-graph sentence>`),
   * `Source:`: top `1,000` positive genes in the baseline control ranked highest to lowest,
   * `Mean Global prediction:`: top `1,000` genes of `max(0, control + mean_delta_global)`, ranked highest to lowest.
3. **Stage-1 Output:** Autoregressive token sequence `Target: +GENE1 -GENE2 +GENE3 ... <turn|>` ordered from largest predicted residual departure from the mean shift to smallest.
4. **Stage-2 Reconstruction (`ExpressionDecoder`):** A dataset-specific MLP with `BatchNorm1d(13)`, two hidden `ReLU` layers, and a **Soft-ELU lower bound** taking `[is_up, rank, n_up, n_down, task_onehot(8), baseline_expr]` to produce residual vector $r \in \mathbb{R}^{18238}$ such that `baseline + r >= 1e-6`, returning $\hat{x} = x_{\text{baseline}} + r$.

Auditing this pipeline against live RTX 4090 inference and `PIE_replogle` ground truth exposed **four compounding defects** in the stock inference loop:

### Defect 1: Sparse Single-Cell Conditioning (`README.md` Skew)
Even though `CellGemma`'s Model Card notes pre-training/fine-tuning on pseudobulked counts, its `README.md` inference recipe sets `cell_idx=0`, prompting the LLM with one noisy sparse cell (`0.9273` correlation with experimental control means instead of `0.9971`). Downstream, every gene missing by dropout shifts ranks in `Source:` and `Mean Global prediction:` and supplies wrong baseline inputs into `ExpressionDecoder`.

### Defect 2: Unconstrained Decoding Loops + Silent Rank-Overwrite Bug
Unconstrained autoregressive sampling violates output invariants in three ways: emitting duplicate `+GENE1 ... +GENE1`, emitting direct sign contradictions `+GENE1 ... -GENE1`, or emitting out-of-panel tokens. Worse, the `README.md` reconstruction snippet runs:
```python
residual_vec[idxs] = deltas.cpu().numpy().flatten()
```
In NumPy fancy indexing, repeating an index silently **overwrites earlier high-confidence top ranks with later low-confidence tail values**.
* Over `14` held-out K562 runs at `max_new_tokens=512`, raw unconstrained `T=0.7` silently overwrote **`40`** duplicate/contradiction slots (`26` overwrites + `1` malformed under greedy `T=0.0`).
* Over `4` K562 perturbations at `max_new_tokens=2048`, unconstrained `T=0.7` **failed to terminate cleanly (`raw_stopped_by_eos=False`) on both `AQR` and `SMC3`**, burning all `2048` tokens and silently overwriting **`35`, `31`, and `34` duplicate/contradiction slots** on `AQR`, `SMC3`, and `USP37` (`RMSE` blew up from `0.0905` mean-shift to `0.1030`, with `AQR` predicted at `+0.4930` vs. true `-0.2655`).

### Defect 3: Truncation Length Conditioning & High Single-Draw Variance
`ExpressionDecoder` feeds global counts `(len(up), len(down))` into every row of `BatchNorm1d`, so truncated `512`-token decodes (`~128` genes instead of `~550+`) down-scale residuals. Yet naively bumping `len(up)/len(down)` with a floor of `550` without filtering variance amplifies Monte Carlo hallucinations when single stochastic `T=0.7` draws disagree (across `K=4` K562 runs, mean pairwise top-20 Jaccard similarity is only `0.2023`, and naive `floor=550` inflated pooled `RMSE` to `0.0903`). Additionally, `CellGemma`'s `mean_delta_global.json` has ~$2\times$ larger dispersion than `PIE` CP10k targets across datasets (K562 `std=0.0417` vs. `0.0199`; HepG2 `0.0841` vs. `0.0392`).

### Defect 4: Missing Direct-Target Knockdown Silencing
Because Stage 1 outputs ranked *residual departures* rather than explicitly enforcing causal perturbation boundaries, Stock `CellGemma` failed to predict negative target-locus expression on **`9/14` (`64%`)** held-out K562 CRISPRi targets (`+0.0049` to `+0.1305` when true targets dropped by `-0.1263` to `-0.7150`), sacrificing massive accuracy on the top-50 moving genes (`DEG50`).

---

## 5. Methods: The Six Components of `cellgemma-plus`

Every component below wraps `google/cellgemma-e4b` purely at inference / post-processing time with zero gradient updates.

### 5.1 Pseudobulk Conditioning and External Matrix Projection

`build_pseudobulk_control` averages all shipped control cells (`n=100` for K562) before ranking `Source:` (`0.9971` Pearson with `PIE ctrl_means`). When evaluating cell lineages omitted from `controls_sample.json` (HepG2, Jurkat, RPE1), `build_pseudobulk_from_mapping` projects any external `log1p CP10k` pseudobulk dictionary onto the decoder's `18,238`-gene universe cleanly (`931/1000` top-1000 rank overlap verified on K562). Ties in top-1,000 gene selection are broken deterministically by uppercase gene symbol.

### 5.2 $O(1)$ GPU Incremental 5-State Non-Repeating Grammar Mask

We compile the exact signed-gene residual grammar into pre-packed bitmasks over the tokenizer vocabulary, enforcing:

$$\text{start} \to (\text{SIGN}\;\text{GENE}\; (\text{SEP}\;\text{SIGN}\;\text{GENE})^*)?\; \text{STOP}$$

with **five finite automaton states**:
* `INITIAL`: allows `{'+', '-', ' +', ' -'}` or stop tokens (`<eos>`, `<turn|>`).
* `EXPECT_GENE`: allows *only* single-token dataset gene IDs not yet present in `seen_gene_ids`.
* `EXPECT_SEP_OR_STOP`: allows `{' ', ' +', ' -'}` or stop tokens (preventing dangling whitespace/signs before EOS).
* `EXPECT_BARE_SIGN`: after `' '`, allows `{'+', '-'}`.
* `STOPPED`: allows only stop or pad tokens (ensuring padded rows in batched early stopping remain valid).

**Why naive bitmasking slows down `generate()` and how we fixed it:** Unpacking a `35 KB` byte bitmask via Python `list(bytes)` and re-scanning prefix tokens (`O(T)` per step = `O(T^2)` total) added `+2.03s` (`+5.7%`) overhead on `batch=4 x 512`. `ConstrainedStepProcessor` instead:
1. Unpacks the 5 static state masks once per session into cached CUDA `torch.bool` `[vocab_size]` buffers (`~1.4 MB` total).
2. Maintains an incremental FSM state `(state_b, seen_b)` advancing over only newly generated tokens per step (`O(1)`).
3. Maintains a cloned `[batch, vocab_size]` boolean gene tensor `_row_gene_masks`, flipping `_row_gene_masks[b, tid] = False` directly in GPU memory whenever a gene token is emitted, and masks all logits in one vectorized `scores.masked_fill_(~buf, -inf)` kernel call.

**Measured speed:** On RTX 4090 (`SMC3`, `batch=4 x 512`), O(1) GPU FSM runtime is **`69.05s` vs. `69.57s` unconstrained (`-0.7%`)**—effectively zero overhead while guaranteeing 100% grammatical validity and bit-exact parity against the stateless FSM oracle.

### 5.3 Truncation Floor + Empirical-Bayes Wiener SNR Shrinkage (Zero Fit)

Instead of generating one noisy trajectory or discarding Stage-2 uncertainty, we decode $K=4$ constrained sequences in a single batched `model.generate(..., num_return_sequences=4)` forward pass. Because autoregressive decoding is memory-bandwidth-bound at small batch sizes, `batch=4 x 256` runs in `35.19s` vs. `33.61s` for `batch=1 x 256` (~$4\times$ effective throughput for $+5\%$ wall time).

When truncated (`max_new_tokens=512`), Stage-2 runs with `effective_len_floor=550` (`max(len, 550)`). Let $r^{(1)}, \dots, r^{(K)} \in \mathbb{R}^{G}$ be the resulting Stage-2 residual vectors. For each gene $i$ independently, let $\mu_i = \frac{1}{K}\sum_{k=1}^K r_i^{(k)}$ and $\sigma_i^2 = \frac{1}{K}\sum_{k=1}^K (r_i^{(k)} - \mu_i)^2$. Under a classic Empirical-Bayes / Wiener linear minimum-MSE denoiser treating $\mu_i$ as signal plus zero-mean estimation noise variance $\propto \sigma_i^2$, we gate each gene's residual by its empirical signal-to-noise ratio:

$$w_i^{\text{SNR}} = \frac{\mu_i^2}{\mu_i^2 + \tau \sigma_i^2 + \epsilon}, \qquad \hat{r}_i^{\text{wiener}} = \mu_i \cdot w_i^{\text{SNR}}$$

with **fixed heuristic defaults** `tau=1.0`, `eps=1e-8`, and residual blend weight `residual_weight=0.5` (paired with `effective_len_floor=550` at `512`-token truncation; checked under strict Nested LOO-CV below):

$$\hat{\Delta}_p^{\text{Wiener}} = \max\!\bigl(-x^{\text{ctrl}},\; \bar{\Delta}_{\text{global}} + 0.5\,\hat{r}^{\text{wiener}}\bigr)$$

**Zero training labels are used.** If all $K$ draws agree on gene $i$ ($\sigma_i^2 \ll \mu_i^2$), $w_i^{\text{SNR}} \to 1$; if a gene appeared spuriously in only 1 of 4 trajectories, $\sigma_i^2 = 3 \mu_i^2 \implies w_i^{\text{SNR}} = 0.25$, cleanly shrinking tail noise back toward the mean-shift prior.

### 5.4 First-Principles Biophysical CRISPRi Conservation Prior

Inspecting raw CRISPRi target expression across Cohort 1 (`8/8` genes: `AQR`, `TCP1`, `COPS3`, `AIFM1`, `PRMT5`, `MRPS35`, `GTF3C1`, `BUB1`) revealed a tight quantitative invariant: every experimental CRISPRi perturbation silenced its target gene to **`11.8%–23.5%`** (mean $\approx 20\%$) of basal CP10k transcript abundance, yielding negative `log1p` ratios between `-72.2%` and `-83.7%` of `ctrl_pb[target]`.

This follows directly from the `log1p` transformation of fractional transcriptional attenuation. If a cell's baseline linear CP10k mRNA count is $y_0 = e^{x_0} - 1$ and CRISPRi reduces steady-state mRNA by a remaining fraction $\alpha \in (0, 1)$, linear abundance becomes $y_1 = \alpha y_0$, giving the exact conserved `log1p` delta:

$$\Delta_{\text{target}}(x_0; \alpha) = \operatorname{clip}\!\Bigl(\log\bigl(1 + \alpha\,(e^{x_0} - 1)\bigr) - x_0,\; -x_0,\; 0\Bigr)$$

With fixed heuristic **$\alpha = 0.20$** ($\sim 80\%$ knockdown):
* At low basal expression (`AQR`, $x_0 = 0.3589$), $\Delta_{\text{target}} = -0.2761$ (true $-0.2655$), avoiding below-zero overshooting.
* At high basal expression (`TCP1`, $x_0 = 1.7657$), log-space nonlinear saturation gives $-1.0881$ instead of diverging linearly (`obs = -1.4025`).

This prior has **zero free regression weights** (optional parameter `knockdown_remaining_fraction=0.20` for genetic knockdowns; kept `None` for small molecules and cytokines).

### 5.5 Scale-Normalized Cross-Cohort / Cross-Cell Calibration

When a small held-in set of perturbations ($6\text{--}14$ conditions) is available, residual amplitudes can be calibrated via a **4-parameter linear ridge model** (`CalibratedResidualHybrid`) over $[1, \bar{\Delta}_{\text{global}, g}, \hat{r}^{\text{wiener}}_{p,g}, m^{\text{kd}}_{p,g}]$:

$$\hat{\Delta}_{p,g} = \beta_0 + \beta_{\text{ms}}\,\bar{\Delta}_{\text{global}, g} + \beta_{\text{w}}\,\hat{r}^{\text{wiener}}_{p,g} + \beta_{\text{kd}}\,m^{\text{kd}}_{p,g}$$

A subtle ML optimization pitfall arises here: `m_kd` is $1$ at a single gene out of $6{,}083$ and $0$ elsewhere, so standard uniform L2 regularization $\lambda I$ shrinks $\beta_{\text{kd}}$ and sparse residual coefficients far harder than dense $\bar{\Delta}_{\text{global}}$. Scaling each penalty diagonal entry by empirical column squared norm:

$$P_{jj} = \alpha_{\text{ridge}}\!\left(\frac{1}{NG}\|X_{:,j}\|_2^2 + 10^{-6}\right), \quad P_{0,0} = 10^{-4}, \quad \alpha_{\text{ridge}} = 2.0$$

keeps the `4` scalar parameters scale-invariant and stable (`beta_ms ~ 0.58, beta_w ~ 0.31`) across `6` to `14` training perturbations. We compare two variants of $m^{\text{kd}}$: `"binary"` indicator (`1.0` at target) and `"biophysical"` (`|Δ_target(x0; 0.20)|` at target, so learned weight $\beta_{\text{kd}} \approx -1.0$ respects basal expression saturation).

### 5.6 Weight-Programmed Dynamical GRN Simulation (Pillar II, Zero-SGD Adapter)

While Pillar I repairs inference without changing weights, single-pass `0gen` predictions still overfit seen-lineage `Source:` shortcuts when trained or probed across cell types. Pillar II compiles a deterministic, zero-SGD dynamical Gene Regulatory Network (GRN) simulator directly into dormant linear subspaces of `CellGemma-E4B` (`Layers 23, 35, 36–41`), then factorizes the deltas into a `21.02 MB` pure-Linear patch (`scripts/compile_cellgemma_plus_adapter.py`, `0` embedding edits).

**Mechanistic Architecture Audit:** Exhaustive per-head ablation across `Layers 29, 35, 41` (`8` query heads, `2` KV heads of dim `512`, `first_kv_shared_layer_idx = 24`) established three invariants:
1. **Contrastive Retrieval (`kv=0` vs. `kv=1`):** Prefix tokens `0..T-2` are identical for `' +'` and `' -'` prompts; `CellGemma` computes differential LFC via sign-asymmetric queries at position `T-1` in `L29 H6(kv1)`, `L29 H2(kv0)`, and `L35 H0..H3(kv0)` reading Layer 23 Shared KV RAM. Leaving `kv=0` untouched and routing exclusively through dormant **`L35 H5(kv1)`** (`r=0.99917` ablation parity) and **`L35 H6(kv1)`** (`r=0.99918`) preserves base logits (`ap0_Pearson = 0.9105–0.9133`).
2. **`<bos>` Attention-Sink Norm Trap:** Average `v_raw[kv=1]` norms across prompts are inflated `7.1x` by `<bos>` (`1,278.6`), whereas real perturbation tokens (`tok[66]`, `Gene knockdown: <GENE>`) have `||v_raw[kv=1]|| ≈ 180.4` and `||k_raw[kv=1]|| ≈ 286.5–290.3`. Scaling Layer 23 writes to true `tok[66]` norms prevents `bfloat16` saturation.
3. **Residual-Bus Conservation (`99.6%`):** Gemma-4 multiplies each sublayer output by `layer_scalar[l]`. Tracking cumulative product $\Pi_l = \prod_{j=35}^{l-1} \text{layer\_scalar}[j]$ enables exact analytical step scaling across `Layers 36..40` without noisy empirical divisions.

**Five-Stage Pure-Linear Compilation (Fit Strictly on `HepG2`, `Jurkat`, `RPE1`, `N=2,893`):**
1. **Lineage-Orthogonal Varimax Regulons & Contractive GRN:** We fit 64 Varimax regulons $V_{64} \in \mathbb{R}^{64 \times 6083}$ on lineage-demeaned non-K562 expression deltas and a zero-diagonal correlation GRN $A_{\text{GRN}}$ normalized to $\|A_{\text{GRN}}\|_2 = 0.45$ ($0.45^6 = 0.0083$). Using seen-lineage centroid projector $P_\perp = I - Q_{\text{ctx}}Q_{\text{ctx}}^\top$, we fit ridge encoders from frozen perturbation prefixes $P_\perp(h_{\text{pert}}(g))$ (`CellGemma+-Core`) or `[P_perp(h_pert(g)), ESM2, STRING]` (`CellGemma+-ROM+`, zero DepMap) to $\psi_{\text{eq}}(g)$, and compute the shock $u_0(g) = (I - A_{\text{GRN}})\psi_{\text{eq}}(g)$.
2. **Shared KV RAM Writer (`layers[23].self_attn.{k_proj, v_proj}[512:1024]`):** A rank-1 pointer key targets the `1,689` bare perturbation-gene prefixes $X_p$ while zeroing `78,543` streaming non-perturbation rows (`G_neg`) and `T-1` `'+'`/`'-'` drift (`1e7 * Xl^T Xl`). A rank-64 value writer embeds $u_0(g)$ into the bottom-64 singular subspace `U_v1_null64` of `V1_pg_base` with exact background cancellation.
3. **Dormant Dual Fetch (`layers[35].self_attn` `H5`/`H6`):** `H5` fetches $u_0(g)$ (`H5_ptr_purity = 0.8922`) and `H6` fetches `Source:` cell state (`H6_src_purity = 0.9456–0.9457`) into `U_reg144 = [U_u0(64), U_psi(64), U_cell(16)]` constructed in the bottom-256 covariance nullspace of `1,042` train hidden states and bottom-144 of `lm_head`.
4. **5-Step Contractive Neumann GRN (`layers[36..40].mlp`):** On `64` dormant channels `S_l` per layer (`gate = +10 * wc_l / cmean_l`), `up_proj` and `down_proj` iterate $\psi^{(t)} = \psi^{(t-1)} + [u_0 + (A_{\text{GRN}} - I)\psi^{(t-1)}]$.
5. **Sign-Multiplexed Logit Readout (`layers[41].mlp`):** `S_41[:128]` multiplexes `' +'` / `' -'` (`+14*w_sign` / `-14*w_sign`) through gene decoder `B_gene` alongside rank-64 lineage-orthogonal `P_perp(M41_diff)` modulation (`A_m41[:, S_128] = 0`), with scalar gains `(alpha_psi, alpha_m41)` selected on `24` non-K562 `val` prompts.

**Verification Gates:** Gate 1 verifies in-weights hardware telemetry (`H5/H6` purity, `ap0_Pearson`, `cos_ddz_vs_ap0`); Gate 2 evaluates zero-leakage `K562 unseen_ctx_pert` (`N=430`, `6,642` genes) with 4,000-resample paired bootstrap CIs; Gate 3 exports `bfloat16` low-rank `(A, B)` factors and channel slices (`21.02 MB < 60 MB`) and verifies pristine restore (`> 0.9995`) and 32-prompt disk-reload parity (`0.999779`).

**Explainable Rationale for Every Programmed Weight Tensor & Subspace:**

| Patched Tensor (`CellGemma-E4B`) | Parameterization | Why This Exact Subspace / Value Was Chosen |
|---|---|---|
| `embed_tokens` / Per-Layer Embeddings | **0 edits** (frozen) | Preserves all `282,240` atomic gene/control tokens and guarantees `21.02 MB` pure-Linear factorizability + pristine restore (`> 0.9995`). |
| `layers[23].self_attn.k_proj[512:1024]` | `rank-1` `(l23_k_kv1_A, B)` | Layer 23 is the Shared KV RAM (`first_kv_shared_layer_idx=24`); slice `[512:1024]` isolates `kv=1`, leaving `kv=0` `[0:512]` untouched for native contrastive retrieval (`L29 H2`, `L35 H0..H3`). Rank-1 pointer targets $X_p$ while suppressing `78,543` non-perturbation rows (`G_neg`) and `T-1` drift (`1e7 * Xl^T Xl`). |
| `layers[23].self_attn.v_proj[512:1024]` | `rank-64` `(l23_v_kv1_A, B)` | Writes $u_0(g) = (I - A_{\text{GRN}})\psi_{\text{eq}}(g)$ into `U_v1_null64` (bottom-64 singular subspace of `V1_pg_base`) with background cancellation, scaled to real `tok[66]` norms (`≈180.4`) rather than the `7.1×` `<bos>` sink (`1,278.6`) to prevent `bfloat16` saturation. |
| `layers[35].self_attn.{q,o}_proj` (`H5`/`H6`) | Exact slice `[2560:3584]` | `L35 H5(kv1)` and `L35 H6(kv1)` are empirically dormant (`r = 0.99917–0.99918`). Routing here fetches $u_0$ (`H5_ptr_purity=0.8922`) and `Source:` (`H6_src_purity=0.9456–0.9457`) into `U_reg144` inside the bottom-256 hidden covariance nullspace and bottom-144 `lm_head` nullspace, preserving base logits (`ap0_Pearson=0.9105–0.9133`). |
| `layers[36..40].mlp` (`S_l`, `64` ch/layer) | Exact `64`-channel slice | Uses dormant MLP channels (`gate = +10 * wc_l / cmean_l` for linear-positive activation without saturation), scaled by cumulative `layer_scalar` $\Pi_l$ (`99.6%` conservation) to run 5 contractive Neumann steps ($\|A_{\text{GRN}}\|_2 = 0.45$, $0.45^6 = 0.0083$). |
| `layers[41].mlp` (`S_41[:128]` + `down_proj`) | Slice + `rank-192` `(l41_down_A, B)` | `S_41[:128]` multiplexes `' +'` / `' -'` (`±14 * w_sign`) into `B_gene` (`6,083` logits) alongside rank-64 `P_perp(M41_diff)` modulation (`A_m41[:, S_128] = 0` prevents cross-talk), with `(alpha_psi, alpha_m41)` tuned only on `24` non-K562 `val` prompts. |

---

## 6. Empirical Results

### 6.1 Experimental Protocol, Gene Universes, and Zero-Leakage Discipline

Three gene universes appear across `CellGemma` and `PIE_replogle` (`K562`/`HepG2`/`Jurkat`/`RPE1`) and are kept distinct throughout: (i) the K562 Stage-2 `ExpressionDecoder` output dimension (`18,238` genes), (ii) the full `PIE_replogle` quantified panel (`6,642` genes), and (iii) their exact intersection (`common_gene_count = 6,083` genes). Sections 6.2–6.4, 6.6, and 6.7 evaluate over the `6,083`-gene intersection, Section 6.5 evaluates over all `6,642` PIE genes (updating the `6,083` shared columns via `CellGemma` logits and applying `biokd` across all `6,642` columns), and Section 6.8 evaluates `PIE_tahoe` over the `17,984`-gene intersection between `PIE_tahoe` (`18,151` genes) and `CellGemma`'s `tahoe` decoder (`19,720` genes). To prevent hyperparameter overfitting or leakage:
1. **Discovery Cohort 1 (`N=8` K562):** `AQR`, `TCP1`, `COPS3`, `AIFM1`, `PRMT5`, `MRPS35`, `GTF3C1`, `BUB1` (stratified across signal strength from `PIE_splits/replogle_wdataset/unseen_ctx_pert/k562/test.json`, containing `430` held-out perturbations). Used for exploratory diagnostics and method design.
2. **Cold Confirmatory Cohort 2 (`N=6` K562):** `SMC3`, `PLK4`, `HAUS1`, `USP37`, `PALB2`, `RAC3` (`cohort_offset=20`, explicitly excluding Cohort 1). Never inspected during design; evaluated under both **zero-fit** (`Wiener`), **strict Cohort 1 → Cohort 2 zero-shot transfer**, and pooled Leave-One-Perturbation-Out (`LOO`) cross-validation.
3. **Full Token Budget (`N=4` K562 at `max_new_tokens=2048`):** Evaluates `AQR`, `SMC3`, `BUB1`, `USP37` at $4\times$ decode length.
4. **Unseen Multi-Cell Generalization (`N=12` across HepG2, Jurkat, RPE1):** `4` stratified unseen perturbations per cell line from `replogle_xdataset/test_unseen.json`, testing zero-fit Wiener AND **zero-shot cross-cell transfer of the K562-fit calibrator (`K562 → HepG2 / Jurkat / RPE1`)**. Crucially, here *both* Raw `CellGemma` and `cellgemma-plus` receive identical pseudobulk prompts, isolating purely the gains of FSM + Wiener + Calibration + BioKD.

---

### 6.2 Held-Out K562 (`512` Tokens): Discovery Cohort 1, Cold Cohort 2, and Nested LOO-CV + Confidence Intervals

To quantify uncertainty on modest sample sizes (`N=14` K562) and separate direct target imposition from downstream prediction, we report `DEG50 (Excl. Target)` alongside `DEG50`, **10,000-resample paired bootstrap 95% CIs**, and **Nested LOO-CV** tuning `(effective_len_floor, tau, residual_weight/ridge_alpha, alpha)` inside each 13-perturbation training fold only:

| Method | Pearson Δ (`N=14`) | Paired Δ vs Raw [95% CI] | DEG50 | DEG50 (Excl. Target) | Prec@50 | RMSE | Wins vs Raw | C1 → C2 Zero-Shot (`N=6`) |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `raw_cellgemma_readme_t0p7` (`cell0`, free) | `+0.2683` | `—` | `+0.3287` | `+0.3663` | `0.140` | `0.0740` | `—` | `+0.2286` (`exclT +0.3070`) |
| `raw_cellgemma_greedy_t0` (`cell0`, free) | `+0.2646` | `-0.0037` | `+0.3325` | `—` | `0.139` | `0.0742` | `5/14` | `+0.2280` |
| `mean_shift_baseline` (zero LLM prior) | `+0.2810` | `+0.0127 [-0.0002, +0.0249]` | `+0.3581` | `+0.3967` | `0.120` | `0.0713` | `10/14` | `+0.2469` (`exclT +0.3576`) |
| `pb + vstd_fsm_k4_mean_lfc` | `+0.2819` | `+0.0136` | `+0.4046` | `—` | `0.154` | `0.0723` | `11/14` | `+0.2455` |
| **`wiener_zero_fit`** (**0 fit**, fixed defaults) | `+0.3022` | `+0.0339 [+0.0145, +0.0549]` | `+0.4205` | **`+0.4536`** | `0.164` | `0.0754` | `12/14` | `+0.2607` (`exclT +0.3881`, `6/6`) |
| **`wiener_biokd_zero_fit`** (**0 fit**, fixed $\alpha=0.20$) | `+0.3132` | `+0.0450 [+0.0266, +0.0644]` | `+0.5271` | **`+0.4536`** | `0.171` | `0.0751` | **`13/14`** | `+0.2660` (`6/6`) |
| `calibrated_no_kd` (LOO / C1→C2) | `+0.3014` | `+0.0331 [+0.0138, +0.0541]` | `+0.4192` | `+0.4524` | `0.166` | `0.0669` | `12/14` | `+0.2598` (`exclT +0.3866`, `6/6`) |
| `calibrated_binary_kd` (LOO / C1→C2) | `+0.3168` | `+0.0486 [+0.0324, +0.0645]` | **`+0.5391`** | `+0.4526` | **`0.180`** | `0.0666` | **`13/14`** | **`+0.2698`** (`exclT +0.3869`, `6/6`) |
| **`calibrated_biophysical_kd`** (LOO / C1→C2) | `+0.3170` | `+0.0488 [+0.0327, +0.0648]` | `+0.5311` | `+0.4527` | **`0.180`** | **`0.0665`** | **`13/14`** | `+0.2671` (`6/6`) |
| `nested_loo_wiener_biokd_zero_fit` (**Nested LOO-CV**) | `+0.3100` | `+0.0417 [+0.0239, +0.0602]` | `+0.5312` | `+0.4449` | `0.164` | `0.0804` | **`13/14`** | `—` |
| **`nested_loo_calibrated_biokd`** (**Nested LOO-CV**) | **`+0.3179`** | **`+0.0496 [+0.0323, +0.0668]`** | `+0.5342` | **`+0.4550`** | **`0.180`** | **`0.0665`** | **`13/14`** | `—` |

Two crucial findings emerge from `DEG50 (Excl. Target)` and the paired CIs:
1. Removing the single CRISPRi target locus leaves downstream improvement intact (`+0.4536` for `wiener_zero_fit` vs `+0.3663` Raw and `+0.3967` Mean-Shift), while showing cleanly that the jump from `+0.4205` to `+0.5271` comes specifically from fixing wrong-sign target predictions.
2. Against `mean_shift_baseline`, paired 95% CIs are `[-0.0000, +0.0449]` (`wiener_zero_fit`), `[+0.0117, +0.0552]` (`wiener_biokd_zero_fit`), and `[+0.0169, +0.0556]` (`calibrated_biophysical_kd`), while single-arm CIs span roughly `[+0.18, +0.42]` due to perturbation-to-perturbation signal heterogeneity. Nested LOO-CV selects `tau=0.5`, `floor=550`, and `alpha=0.10–0.30` and reproduces full-cohort accuracy without leakage.

> **Methodological notes:** (i) Fixed heuristic defaults (`tau=1.0`, `residual_weight=0.5`, `floor=550`, `alpha=0.20`) were motivated on Discovery Cohort 1 (`N=8`), so `wiener_biokd_zero_fit` on pooled `N=14` is only strictly out-of-sample on `C1 → C2 Zero-Shot (N=6)` and `Nested LOO-CV`. (ii) Entries marked `—` denote metrics not stored in the original `greedy_t0`/`fsm_k4` summary records (`exT`) or inapplicable to LOO (`C1 → C2`).

**Cold Cohort 2 target-gene physical fidelity (Zero Leakage):** Even with zero training parameters, `wiener_biokd_zero_fit` eliminates the `-0.57` overshoot of binary ridge priors on mild knockdowns:

| Cold Cohort 2 Gene ($x_0$) | Experimental Truth | Raw `CellGemma` (`T=0.7`) | Zero-Fit BioKD ($\alpha=0.20$) | C1→C2 Ridge Binary | C1→C2 Ridge Biophysical |
|---|---:|---:|---:|---:|---:|
| `SMC3` ($1.074$) | `-0.7150` | `+0.0064` *(wrong sign)* | `-0.7482` | `-0.6256` | `-0.8139` |
| `PLK4` ($0.206$) | `-0.1444` | `-0.0078` | **`-0.1616`** | `-0.5791` *(4× overshoot)* | `-0.1741` |
| `HAUS1` ($0.316$) | `-0.2437` | `+0.0077` *(wrong sign)* | **`-0.2440`** | `-0.5701` *(2.3× overshoot)* | `-0.2485` |
| `USP37` ($0.236$) | `-0.1986` | `+0.0143` *(wrong sign)* | **`-0.1838`** | `-0.5663` *(2.8× overshoot)* | **`-0.1838`** |
| `PALB2` ($0.148$) | `-0.1263` | `+0.0114` *(wrong sign)* | **`-0.1169`** | `-0.5680` *(4.5× overshoot)* | `-0.1176` |
| `RAC3` ($0.710$) | `-0.4952` | `-0.0957` | **`-0.5218`** | `-0.5981` | `-0.5579` |

---

### 6.3 Full Token Budget Test (`max_new_tokens=2048` on K562, Exploratory `N=4`)

A natural hypothesis is that stock `CellGemma` only trails at `512` tokens due to truncation, and will catch up when given a larger budget (`max_new_tokens=2048`). Live evaluation on `AQR`, `SMC3`, `BUB1`, and `USP37` **falsifies** that hypothesis cleanly (reported without CIs due to small exploratory `N=4`):

| Method (`max_new_tokens=2048`, `N=4`) | Pearson Δ | DEG50 | DEG50 (Excl. Target) | DEG200 | SignAcc@50 | Prec@50 | RMSE | Wins vs Raw |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw_cellgemma_readme_t0p7_2048` | `+0.3810` | `+0.5490` | `+0.5842` | `+0.5290` | `0.840` | `0.210` | `0.1030` | `—` |
| `mean_shift_baseline` | `+0.4449` | `+0.5954` | `+0.6600` | `+0.6081` | `0.840` | `0.250` | **`0.0905`** | `3/4` |
| `system_pb_fsm_single_t0p7_2048` | `+0.4292` | `+0.6134` | `+0.6545` | `+0.6086` | `0.830` | `0.280` | `0.0975` | **`4/4`** |
| **`system_wiener_native_len_2048`** (no floor, 0 fit) | **`+0.4858`** | `+0.6372` | **`+0.6932`** | `+0.6416` | **`0.880`** | **`0.320`** | `0.0906` | **`4/4` (`+0.1048`)** |
| `system_wiener_floor550_2048` (0 fit) | `+0.4892` | `+0.6324` | `+0.6874` | `+0.6273` | `0.875` | `0.305` | `0.0923` | **`4/4` (`+0.1081`)** |
| **`system_wiener_floor550_biokd_2048`** (0 fit, $\alpha=0.20$) | **`+0.4981`** | **`+0.7067`** | `+0.6874` | **`+0.6637`** | **`0.880`** | `0.315` | `0.0921` | **`4/4` (`+0.1171`)** |

* **Why longer budgets hurt unconstrained `CellGemma`:** Without grammar constraints, Raw `CellGemma` hits the `2048` cap without stopping on `AQR` (`35` overwritten duplicates/contradictions; predicts `AQR = +0.4930` vs. true `-0.2655`) and `SMC3` (`31` overwritten; `5` malformed), and emits `34` overwrites across `2026` tokens on `USP37`. Our FSM intervened `193` times on `AQR` (draw 0) and `270` times on `USP37` (draw 0). Even **without** `effective_len_floor=550`, `system_wiener_native_len_2048` reaches `+0.4858` Pearson (`+0.7266` on `AQR`, `+0.7451` with `floor=550`, achieving `100%` DEG50 sign accuracy and `0.54` Prec@50).

---

### 6.4 Cross-Cell Generalization & Zero-Shot `K562 → HepG2 / Jurkat / RPE1` Transfer (`N=12`)

We next evaluate across 12 unseen perturbations in **HepG2** (`PSMB5`, `TPT1`, `LYRM4`, `SLC1A5`), **Jurkat** (`BUD13`, `GTPBP4`, `DBF4`, `SLC1A5`), and **RPE1** (`PSMB3`, `BTF3`, `UBR4`, `SLC1A5`) at `512` tokens, giving *both* baselines identical pseudobulk inputs:

| Cell Line & Method | Pearson Δ | Paired Δ vs Raw [95% CI] | DEG50 | DEG50 (Excl. Target) | Prec@50 | RMSE | Wins vs Raw |
|---|---:|---|---:|---:|---:|---:|---:|
| **HepG2 (`N=4`)** `raw_t0p7_pseudobulk` / `mean_shift` | `+0.3017` / `+0.2788` | `—` | `+0.4572` / `+0.2538` | `—` | `0.220` / `0.165` | `0.1202` / `0.1180` | `—` |
| **HepG2 (`N=4`)** `wiener_biokd_zero_fit` / **`k562_fit_zeroshot_biokd`** | `+0.3505` / **`+0.3656`** | `—` | `+0.5796` / **`+0.6310`** | `—` | `0.245` / `0.240` | `0.1164` / **`0.1008`** | `3/4` / **`4/4`** |
| **Jurkat (`N=4`)** `raw_t0p7_pseudobulk` / `mean_shift` | `+0.2560` / `+0.2147` | `—` | `+0.3228` / `+0.2354` | `—` | `0.250` / `0.185` | `0.0986` / `0.0973` | `—` |
| **Jurkat (`N=4`)** `wiener_biokd_zero_fit` / **`k562_fit_zeroshot_biokd`** | `+0.2853` / **`+0.2973`** | `—` | `+0.4469` / **`+0.5379`** | `—` | **`0.285`** / **`0.285`** | `0.0972` / **`0.0907`** | `3/4` / **`4/4`** |
| **RPE1 (`N=4`)** `raw_t0p7_pseudobulk` / `mean_shift` | `+0.4829` / `+0.4635` | `—` | `+0.6061` / `+0.5179` | `—` | `0.405` / `0.420` | `0.1194` / `0.1173` | `—` |
| **RPE1 (`N=4`)** `wiener_biokd_zero_fit` / **`k562_fit_zeroshot_biokd`** | `+0.5051` / **`+0.5074`** | `—` | `+0.6715` / **`+0.7055`** | `—` | **`0.465`** / **`0.465`** | `0.1174` / **`0.1106`** | **`4/4` / `4/4`** |
| **POOLED (`N=12`)** `mean_shift_baseline` | `+0.3190` | `-0.0279 [-0.0429, -0.0129]` | `+0.3357` | `+0.3360` | `0.257` | `0.1109` | `2/12` |
| **POOLED (`N=12`)** `raw_t0p7_pseudobulk_unconstrained` | `+0.3469` | `—` | `+0.4620` | `+0.4163` | `0.292` | `0.1127` | `—` |
| **POOLED (`N=12`)** `system_wiener_zero_fit` (0 fit) | `+0.3700` | `+0.0231 [+0.0025, +0.0432]` | `+0.4729` | **`+0.4471`** | `0.323` | `0.1110` | `9/12` |
| **POOLED (`N=12`)** `system_wiener_biokd_zero_fit` (0 fit, fixed $\alpha=0.20$) | `+0.3803` | `+0.0334 [+0.0125, +0.0552]` | `+0.5660` | **`+0.4471`** | **`0.332`** | `0.1103` | `10/12` |
| **POOLED (`N=12`)** `k562_fit_zeroshot_no_kd` (**fit on K562 only**) | `+0.3690` | `+0.0222 [+0.0019, +0.0419]` | `+0.4703` | `+0.4451` | `0.320` | `0.1017` | `9/12` |
| **POOLED (`N=12`)** **`k562_fit_zeroshot_biokd`** (**fit on K562 only**) | **`+0.3901`** | **`+0.0432 [+0.0253, +0.0665]`** | **`+0.6248`** | `+0.4439` | `0.330` | **`0.1007`** | **`12/12` (`100%`)** |

Zero-shot `K562`-fit calibration generalizes across completely distinct human cell types (`blood → liver / T-cell / retinal`), cutting RMSE by **`-10.6%`** (`0.1127 → 0.1007`) and winning **`12/12`** comparisons against pseudobulked raw `CellGemma`. On strong targets, `HepG2` `PSMB5` target delta (`-1.2902` true) is predicted within `0.0064` (`-1.2838`) zero-shot; `RPE1` `BTF3` hits `0.8759` Pearson / `0.9484` DEG50 / `0.74` Prec@50 under zero-fit `BioKD`. *(Cells marked `—` in the `N=4` per-lineage rows denote subgroup `N=4` CI/target-exclusion omission; full paired CIs and `DEG50 (Excl. Target)` are reported on `POOLED (N=12)`.)*

### 6.5 Weight-Programmed Dynamical GRN Simulation on Full `K562 unseen_ctx_pert` (`N=430`)

Beyond inference-time calibration, **CellGemma+**'s Pillar II adapter (`scripts/compile_cellgemma_plus_adapter.py`) was evaluated on all **`N=430`** held-out `K562 unseen_ctx_pert` perturbations (`6,642` PIE genes, `0` K562 training rows, `0` test-perturbation overlap). Gate 1 passed on 20/24 non-K562 `val` prompts (`H5_ptr_purity = +0.8922`, `H6_src_purity = +0.9456–0.9457`, `ap0_Pearson = +0.9105` Core / `+0.9133` ROM+, `cos_ddz_vs_ap0 = +0.7498` Core / `+0.6788` ROM+, `cos_u0_diff = +0.4763–0.4813`, `cos_psi5_diff = +0.1926–0.2025`).

To isolate the contribution of `Stage 1–4` (in-weights GRN) vs. `Stage 5` (`M41_diff`), and to benchmark against non-LLM baselines, we evaluate all arms on the identical `N=430` split (`n_boot=4000` paired bootstrap 95% CIs vs. `Frozen 0gen + biokd`):

| Model (`0 SGD`, Full `K562 unseen_ctx_pert`, `N=430`, `6,642` genes) | Pearson Δ | Δ vs Frozen `[95% CI]` | DEG50 | DEG50 (Excl. Target) | RMSE |
|---|---:|---|---:|---:|---:|
| `mean_shift_baseline` (zero LLM, zero biokd) | `+0.1771` | `-0.0573 [-0.0626, -0.0522]` | `+0.2553` | `+0.2736` | `0.0692` |
| `mean_shift + biokd` (zero LLM) | `+0.1956` | `-0.0389 [-0.0438, -0.0342]` | `+0.3943` | `+0.2736` | `0.0688` |
| `Standalone Ridge (h_pert, P_perp)` *(no LLM decoder)* | `+0.2306` | `-0.0038 [-0.0080, +0.0003]` | `+0.4620` | `+0.3546` | **`0.0679`** |
| `Standalone Ridge (ROM+, P_perp)` *(+ ESM2 + STRING)* | **`+0.2473`** | `+0.0129 [+0.0063, +0.0195]` | **`+0.5017`** | **`+0.3993`** | `0.0694` |
| `Frozen 0gen + biokd` | `+0.2344` | `—` | `+0.4376` | `+0.3282` | `0.0694` |
| `Stage-5 M41-ONLY` *(L41 modulation only)* | `+0.2358` | `+0.0014 [+0.0010, +0.0019]` | `+0.4403` | `+0.3313` | `0.0693` |
| `Stage-1..4 PSI-ONLY` *(in-weights GRN only)* | `+0.2361` | `+0.0016 [+0.0010, +0.0022]` | `+0.4393` | `+0.3300` | `0.0692` |
| **`CellGemma+-Core (BOTH, 0 SGD)`** (`100% CellGemma-internal`) | **`+0.2372`** | **`+0.0027 [+0.0020, +0.0035]`** | **`+0.4414`** | **`+0.3323`** | **`0.0691`** |
| **`CellGemma+-ROM+ (BOTH, 0 SGD)`** (`+ ESM2 + STRING`, 0 DepMap) | **`+0.2373`** | **`+0.0029 [+0.0022, +0.0036]`** | **`+0.4419`** | **`+0.3328`** | **`0.0691`** |

Three findings stand out from this full `N=430` ablation:
1. **Multi-layer GRN drives over half of the in-weights gain:** `Stage-1..4 PSI-ONLY` (`+0.2361`) outperforms `Stage-5 M41-ONLY` (`+0.2358`), and combining both adds **`+0.0015 [+0.0009, +0.0021]`** over `M41-ONLY` alone.
2. **Baseline difference vs. Section 6.2 explained:** `mean_shift_baseline` here is `+0.1771` because it uses `other_ms` (the non-K562 mean shift, zero K562 leakage) across all `430` held-out perturbations (including many low-SNR genes), whereas Section 6.2 uses `CellGemma`'s shipped K562-specific `mean_delta_global.json` (`+0.2810`) on the higher-SNR `N=14` subset. `CellGemma+-Core` (`+0.2372`) outperforms `other_ms` by `+0.0601` and `Standalone Ridge (h_pert, P_perp)` (`+0.2306`) while remaining a unified generative LLM.
3. **Why `Standalone Ridge (ROM+)` (`+0.2473`) outperforms `CellGemma+-ROM+` (`+0.2373`):** In-weights `CellGemma+-ROM+` compresses `ESM2 + STRING` and `h_pert` through a `64`-dim Varimax bottleneck (`Acts_nk`) and routes through `Layers 36..40` where `~11.0` units of unmodified `h_36_base` background dilute the Neumann signal, whereas `Standalone Ridge (ROM+)` regresses directly onto all `6,083` genes in `float64`. Consequently, `+ROM+` adds only `+0.0001` over `Core` inside the weights, and the practical value of Pillar II is **in-model integration** without external feature pipelines at inference time.

Greedy autoregressive decoding (`max_new_tokens=20`, `do_sample=False`) on 5 K562 prompts (`ACTL6A`, `ACTR2`, `ACTR8`, `AIFM1`, `ALG1`) remained fluent (`+GENE -GENE`). Factorizing `CellGemma+-ROM+` produces a **`21.02 MB`** patch (`TimeLordRaps/cellgemma-plus`) with **`0.999779`** 32-prompt disk-reload Pearson parity (`min = 0.999448`), leaving `google/cellgemma-e4b` untouched on disk.

### 6.6 Bridging `0-gen` vs. `512`-Token Pillar I and Composing Pillar I + Pillar II on `K562 N=14` (`6,083` Genes)

To bridge Sections 6.2 and 6.5 on the **identical `N=14` perturbations and `6,083`-gene intersection**, we evaluate single-pass `0-gen` (`Frozen` and `Adapter`, using zero-leakage `other_ms`) alongside fresh paired `seed=42` `512`-token Pillar I runs (`pseudobulk + O(1) FSM + Wiener SNR + BioKD`, `T=0.7`, `K=4`) with and without `TimeLordRaps/cellgemma-plus`:

| Pipeline (`K562 N=14`, `6,083` genes) | Regime | Pearson Δ | Paired Δ `[95% CI]` | DEG50 | DEG50 (Excl. Target) | RMSE |
|---|---|---:|---|---:|---:|---:|
| `other_ms` *(non-K562 mean shift, 0 leakage)* / `+ biokd` | `0-gen` | `+0.1975` / `+0.2115` | `—` | `+0.2282` / `+0.3748` | `+0.2486` / `+0.2486` | `0.0727` / `0.0724` |
| `Frozen 0gen + biokd` *(with `other_ms`)* | `0-gen` | `+0.2420` | `—` | `+0.4145` | `+0.3086` | `0.0733` |
| `CellGemma+-Core 0gen + biokd` | `0-gen` | `+0.2433` | `—` | `+0.4176` | `+0.3101` | `0.0727` |
| `CellGemma+-ROM+ 0gen + biokd` | `0-gen` | `+0.2436` | `+0.0015 [-0.0028, +0.0054]` *(vs Frozen)* | `+0.4178` | `+0.3100` | `0.0727` |
| **`Pristine CellGemma-E4B + Pillar I (wiener_biokd)`** | `512 tok, K=4` | **`+0.3108`** | `—` | `+0.5189` | `+0.4401` | `0.0748` |
| `Adapter (TimeLordRaps/cellgemma-plus) + Pillar I (wiener_biokd)` | `512 tok, K=4` | `+0.3043` | `-0.0066 [-0.0253, +0.0100]` *(vs Pristine+PI)* | **`+0.5243`** | **`+0.4421`** | **`0.0731`** |

*(Note: `Pristine + Pillar I` scores `+0.3108` in this fresh `seed=42` paired run vs. `+0.3132` in Section 6.2's earlier Cohort 1+2 run due to `T=0.7` sampling variance.)*

This bridge establishes two clear boundaries: (1) multi-token generative Pillar I (`+0.3108`) beats single-pass `0-gen` (`+0.2420–0.2436`) by **`+0.067–0.069` Pearson** and **`+0.130–0.132` `DEG50 (Excl. Target)`** on the exact same 14 perturbations; and (2) composing the Pillar II adapter with `512`-token Pillar I slightly improves `DEG50` (`+0.5243` vs. `+0.5189`) and `RMSE` (`0.0731` vs. `0.0748`) but does **not** improve whole-panel Pearson (`-0.0066 [-0.0253, +0.0100]`). Because Pillar II was compiled specifically for `0-gen` single-pass `' +'` vs. `' -'` logits rather than `512`-token autoregressive rollouts, **Pillar I on pristine weights** remains strongest for multi-token generative runs while **Pillar II** serves as a `0.42s/prompt` in-weights proof-of-concept for single-pass scoring.

### 6.7 Signal-Stratified `K562 unseen_ctx_pert` Benchmark (`N = 50`, `512` Tokens)

To verify that Pillar I's generative gains scale beyond `N=14`, we evaluate `50` evenly stratified perturbations across the true response $\ell_2$-norm spectrum of the `400` KG-valid `K562 unseen_ctx_pert` test perturbations (`scripts/benchmark_scale_and_tahoe.py --mode k562_n50`, `6,083` genes, `10,000`-resample paired bootstrap 95% CIs):

| Method (`K562 N=50`, `6,083` genes) | Pearson Δ | Paired Δ vs Raw `[95% CI]` | DEG50 | DEG50 (Excl. Target) | Prec@50 | RMSE | Wins vs Raw |
|---|---:|---|---:|---:|---:|---:|---:|
| `other_ms_zero_leak` *(non-K562 mean shift)* | `+0.1711` | `-0.0570 [-0.0745, -0.0403]` | `+0.2494` | `+0.2564` | `0.072` | `0.0696` | `10/50` |
| `frozen_0gen_biokd` *(with `other_ms`)* | `+0.2271` | `-0.0010 [-0.0161, +0.0143]` | `+0.4364` | `+0.3142` | `0.090` | `0.0701` | `25/50` |
| `adapter_rom_0gen_biokd` *(with `other_ms`)* | `+0.2309` | `+0.0028 [-0.0128, +0.0185]` | `+0.4465` | `+0.3252` | `0.092` | `0.0696` | `25/50` |
| `raw_cellgemma_readme_t0p7` (`cell0`, free) | `+0.2282` | `—` | `+0.3593` | `+0.3492` | `0.118` | `0.0714` | `—` |
| `mean_shift_k562` *(zero LLM prior)* | `+0.2417` | `+0.0135 [+0.0056, +0.0214]` | `+0.3639` | `+0.3793` | `0.112` | `0.0680` | `34/50` |
| `wiener_zero_fit` (**0 fit**, no `biokd`) | `+0.2676` | `+0.0395 [+0.0220, +0.0577]` | `+0.4302` | **`+0.4113`** | `0.152` | `0.0721` | `39/50` |
| `wiener_biokd_zero_fit` (**0 fit**, $\alpha=0.20$) | `+0.2807` | `+0.0525 [+0.0348, +0.0714]` | **`+0.5251`** | **`+0.4113`** | **`0.162`** | `0.0717` | `44/50` |
| **`calibrated_biokd_loo`** *(LOO ridge)* | **`+0.2965`** | **`+0.0684 [+0.0475, +0.0895]`** | `+0.5173` | `+0.4091` | **`0.162`** | **`0.0614`** | **`46/50`** |

Even across `50` perturbations spanning weak to strong responders, stock `CellGemma` (`+0.2282`) still trails `mean_shift_k562` (`+0.2417`, `34/50` wins). In contrast, `wiener_biokd_zero_fit` beats `mean_shift_k562` on **`38/50`** (`+0.0390 [+0.0186, +0.0604]`), and `calibrated_biokd_loo` beats `mean_shift_k562` on **`41/50`** (`+0.0549 [+0.0308, +0.0803]`) while cutting `RMSE` by **`-14.0%`** (`0.0714 → 0.0614`).

### 6.8 Non-CRISPRi Small-Molecule Validation on `PIE_tahoe` (`N = 20`, `5.0 uM`)

To test Pillar I outside genetic knockdowns—with `knockdown_remaining_fraction=None` and **zero fitted parameters**—we evaluate all `20` held-out (`is_train == 0`) small molecules at `5.0 uM` in `CVCL_0023` (`17,984` common genes with `decoders/tahoe`, `512` tokens, `K=4`, `scripts/benchmark_scale_and_tahoe.py --mode tahoe`):

| Method (`PIE_tahoe`, `N=20` drugs, `17,984` genes) | Pearson Δ | Paired Δ vs `raw_pb` `[95% CI]` | DEG50 | DEG200 | SignAcc@50 | Prec@50 | RMSE |
|---|---:|---|---:|---:|---:|---:|---:|
| `raw_cellgemma_readme_t0p7` (`controls_sample['tahoe'][0]`) | `+0.0008` | `-0.3611` *(cell-line mismatch)* | `-0.0485` | `-0.0260` | `0.352` | `0.001` | `0.0525` |
| `mean_shift_baseline` (`decoders/tahoe`) | `+0.3306` | `-0.0313` | `+0.6201` | `+0.5376` | `0.781` | `0.209` | `0.0487` |
| `raw_t0p7_pseudobulk` (`CVCL_0023` pb, unconstrained) | `+0.3619` | `—` | `+0.6671` | `+0.5699` | `0.809` | `0.258` | `0.0475` |
| **`wiener_zero_fit`** (`CVCL_0023` pb + FSM + Wiener, 0 fit) | **`+0.3921`** | **`+0.0302 [+0.0203, +0.0411]`** | **`+0.6899`** | **`+0.6080`** | **`0.818`** | **`0.264`** | **`0.0472`** |

Pillar I (`wiener_zero_fit`, zero `biokd`, zero fitted parameters) beats pseudobulked unconstrained `CellGemma` on **`19/20`** drugs (`+0.0302 [+0.0203, +0.0411]`), beats `mean_shift_baseline` on **`17/20`** (`+0.0615 [+0.0213, +0.0991]`), and beats `raw_cellgemma_readme_t0p7` on **`20/20`** (where `controls_sample['tahoe'][0]` mismatched `CVCL_0023` completely, highlighting the importance of cell-line-matched pseudobulk conditioning).

---

## 7. Honest Limitations and Failure Cases

Strict scientific reporting requires calling out every negative result and unverified regime:

1. **Low-SNR Perturbations Remain Hard for All Models:** Across weak perturbations where `mean_shift_baseline` itself is negative or near zero—such as `SLC1A5` in HepG2 (`-0.1044`) / Jurkat (`-0.1615`) / RPE1 (`-0.2065`), `DBF4` in Jurkat (`-0.0158`), and `COPS3` in K562 (`-0.0163` vs. raw under Cohort-1 LOO)—residual modeling cannot conjure signal absent from the foundation prior (`k562_fit_zeroshot_biokd` remains negative at `-0.0477`, `-0.1089`, `-0.1696` on `SLC1A5`, though still strictly above raw on all three).
2. **`effective_len_floor` Heuristic Sensitivity at `2048` Tokens:** On `BUB1` at `max_new_tokens=2048`, 3/4 FSM draws ran to 2048 tokens while 1 stopped early at 675 tokens; applying `effective_len_floor=550` nudged `BUB1` slightly down from `0.4014` (native) to `0.3872` (`RMSE 0.0466 → 0.0545`). In long-budget regimes (`>= 1024` tokens), native lengths perform cleanly (`+0.4858` zero-fit).
3. **`biokd` Applies Only to Genetic Knockdowns:** Setting $\Delta_{\text{target}}$ via $\alpha=0.20$ assumes CRISPRi gene silencing at a known targeted locus. For small molecules (`tahoe`, `sciplex`, `l1000`), cytokines (`parse`, `dong`), or CRISPRa (`norman`), `knockdown_remaining_fraction` must remain `None`—using `wiener_zero_fit` or `calibrated_no_kd` instead (`+0.3014–0.3022` on K562 `N=14`; `+0.2676` on K562 `N=50`; `+0.3690–0.3700` cross-cell; `+0.3921` on `PIE_tahoe` `N=20`).
4. **Unbenchmarked Regimes:** Cytokine splits (`PIE_jiang`) and full `8192`-token ceilings remain outside current runs and must be treated as untested until benchmarked directly.
5. **Small-Sample Exploratory Budgets (`N=4`, `N=6`) and Fixed Heuristic Defaults:** Exploratory subsets (`N=4` at `2048` tokens; `N=6` in Cold Cohort 2) have small sample counts without standalone CIs; and the uncalibrated default parameters (`tau=1.0`, `residual_weight=0.5`, `effective_len_floor=550`, `alpha=0.20`) are fixed heuristic defaults validated additionally via Nested LOO-CV in Section 6.2 rather than tuned per external dataset.
6. **Weight-Programmed Background Leakage, External Priors & Artifact Access:** Held-out prompts carry `~11.0` units of unmodified `h_36_base` projection onto `U_u0`/`U_psi`, diluting `Layers 36..40` Neumann signal (`cos_psi5_diff = +0.19–0.20`). On `K562 N=430`, `CellGemma+-ROM+` (`+0.2373`) adds `+0.0001` over `CellGemma+-Core` (`+0.2372`), and `Standalone Ridge (ROM+)` (`+0.2473`) outperforms the compiled adapter when external `ESM2 + STRING` embeddings are fed directly outside the model. Finally, full end-to-end compilation is reproducible from the shipped extraction scripts (`scripts/adapter_prep/`) and CLI-parameterized compiler (`scripts/compile_cellgemma_plus_adapter.py`) given `google/cellgemma-e4b` and `PIE_replogle`, and the compiled `21.02 MB` adapter is publicly hosted on Hugging Face Hub at [`TimeLordRaps/cellgemma-plus`](https://huggingface.co/TimeLordRaps/cellgemma-plus).

---

## 8. Conclusion

Autoregressive biological foundation models like `CellGemma` already encode rich gene-network representations, yet stock inference pipelines leave substantial performance on the table through single-cell prompt noise, grammar loops, unshrunk sampling noise, and violated knockdown mass conservation. **CellGemma+** demonstrates that enforcing structural, statistical, and biophysical invariants—led by **Pillar I**'s inference-time stack (`46/50` wins on stratified `K562`, `12/12` cross-lineage wins across HepG2/Jurkat/RPE1, and `19/20` wins on non-CRISPRi `PIE_tahoe` small molecules with zero weight edits), and complemented by **Pillar II**'s `21.02 MB` pure-Linear dynamical circuit as a `0.42s/prompt` proof-of-concept for single-pass `0-gen` scoring—yields reproducible, zero-SGD improvements across perturbations, modalities, and unseen human cell lineages.

---

## Appendix A: ML-to-Biology Quick Reference Glossary

| Biological Term | ML / Engineering Equivalent | Key Facts Used in This Paper |
|---|---|---|
| **Gene** (~20,000 in human) | Named output coordinate / dimension index $g \in \{1 \dots G\}$ | Encoded as atomic tokens `>= 262144` in `CellGemma`. |
| **mRNA Transcript Count** | Nonnegative integer activity counter $c_g \ge 0$ per gene | Measures active expression of gene $g$ inside one cell. |
| **scRNA-seq Dropout** | Missing-at-random zero corruption (70–90% loss per cell) | Why single-cell `cell0` correlates `0.9273` while pseudobulk correlates `0.9971`. |
| **CP10k Normalization** | L1 length normalization scaled to $10^4$: $10^4 c_g / \sum_j c_j$ | Removes microfluidic capture depth noise; non-negative conservation constraint. |
| **`log1p` Expression ($x_g$)** | $\ln(1 + \text{CP10k}_g)$ variance-stabilizing transform | Bridges housekeeping ($10^3$) and regulator ($10^0$) scales; bounded $\ge 0$. |
| **LFC / Delta ($\Delta_p$)** | Post-perturbation shift $\hat{x}_1 - x_0$ in `log1p CP10k` space | Evaluating $\Delta_p$ removes trivial static cell-identity correlation. |
| **DEGs (Top-50 / Top-200)** | Largest-$|y_g|$ coordinates under wet-lab perturbation | Tested via `deg50_pearson`, `deg50_sign_acc`, and `precision_at_50`. |
| **CRISPRi Knockdown** | Turning down transcription knob of target gene $g^*$ ($\alpha \approx 0.20$) | Non-cutting dCas9 repression; target should drop, not rise (`9/14` raw sign errors). |
| **Pseudobulk** | Averaging $M$ identically treated single cells into one denoised vector | Matches `CellGemma` training distribution (`README.md` Section 3). |
| **K562 / HepG2 / Jurkat / RPE1** | 4 distinct human cell lines (blood / liver / T-cell / normal retina) | Test cross-lineage generalization of inference + `K562`-fit calibration. |
