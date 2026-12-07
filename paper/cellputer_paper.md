# Cellputer: Compiling an Internal Dynamical Cell Simulator Directly Into `CellGemma-E4B` Weights

**Authors:** Tyler Roost (`TimeLordRaps`)  
**Code:** [`TimeLordRaps/cellgemma-plus`](https://github.com/TimeLordRaps/cellgemma-plus)  
**Adapter (Private HF Hub):** `TimeLordRaps/cellputer-v1` (`21.02 MB` pure-Linear patch; `google/cellgemma-e4b` unmodified on disk)

---

## Abstract

Single-cell perturbation foundation models routinely memorize cell-line-specific shortcuts from training contexts (`HepG2`, `Jurkat`, `RPE1`), limiting zero-shot generalization to unseen cell lines (`K562`). Standard fine-tuning (e.g., QLoRA) or single-layer weight edits yield modest gains on held-out `K562 unseen_ctx_pert` (`N=430` perturbations, `6,642` genes), while risking catastrophic interference with the pretrained model's token-level contrastive retrieval.

Inspired by the **Qwenputer** / Transformer-VM paradigm of compiling deterministic programs directly into transformer weights, we introduce **Cellputer**: a zero-SGD dynamical Gene Regulatory Network (GRN) simulator compiled directly into `google/cellgemma-e4b`'s linear layers (`param.data += delta_W` in memory) and factorized back into a **`21.02 MB`** pure-Linear patch (`0` embedding edits). Through mechanistic interpretability of `CellGemma-E4B`'s 42-layer Gemma-4 architecture, we show that native differential expression prediction relies on sign-asymmetric queries at the final `' +'` / `' -'` token (`L29 H6(kv1)`, `L29 H2(kv0)`, `L35 H0..H3(kv0)`) reading Layer 23's Shared KV RAM. By leaving `kv=0` untouched and routing Cellputer exclusively through **dormant `kv=1` heads (`L35 H5` and `L35 H6`)**, a **streaming `78,543`-row non-perturbation Gram nullspace**, a **5-step contractive Neumann GRN solver (`Layers 36..40`)**, and a **sign-multiplexed Layer 41 readout + lineage-orthogonal `P_perp(M41_diff)`**, Cellputer improves held-out `K562 unseen_ctx_pert` (`N=430`) over `Frozen 0gen + biokd` (`+0.2344`) across both **`Cellputer-Core`** (`+0.2372`, 95% CI `[+0.0020, +0.0035]`, 100% `CellGemma`-internal) and **`Cellputer-ROM+`** (`+0.2373`, 95% CI `[+0.0022, +0.0036]`, `+ ESM2 + STRING`, zero DepMap), while preserving greedy `+GENE -GENE` autoregressive fluency and achieving **`0.999779`** 32-prompt disk-reload Pearson parity.

---

## 1. Motivation: Why Naive Fine-Tuning and Single-Layer Edits Plateau on Unseen Cell Lines

In `PIE_replogle` (`unseen_ctx_pert/k562`, `N=430` held-out CRISPRi perturbations, `6,642` genes), models are trained or calibrated exclusively on `HepG2`, `Jurkat`, and `RPE1` and evaluated on both **unseen perturbations** and an **unseen cell line (`K562`)**.

Three failure modes limit prior approaches:
1. **Cell-Line Shortcut Entanglement**: By Layer 35 (`x35_sym`), native attention has already entangled the perturbation gene with seen-lineage `Source:` statistics (the 3 seen cell lines span a 2-D shortcut plane). Fitting predictors without projecting orthogonal to seen-lineage centroids ($P_\perp = I - Q_{\text{ctx}} Q_{\text{ctx}}^\top$) overfits seen contexts.
2. **Contrastive Retrieval Interference**: Overwriting active attention heads (such as `L35 H0(kv0)`) destroys `CellGemma`'s pretrained `' +'` vs `' -'` differential expression readout.
3. **Rank-Bottlenecked SGD Drift**: Gradient-based LoRA training on 2,893 seen-lineage rows drifts attention patterns toward seen cell lines (`20-min QLoRA 0gen`: `P=+0.2346` vs Frozen `+0.2344`).

Cellputer resolves all three by compiling a **closed-form, zero-SGD dynamical cell simulation circuit** directly into dormant hardware channels of `CellGemma-E4B`, then abstracting the exact linear deltas into a portable `21.02 MB` patch.

---

## 2. Mechanistic Interpretability of `CellGemma-E4B`

Exhaustive per-head ablation and RoPE layout audits of `CellGemma-E4B` (`42` layers, hidden size `2560`, `8` query heads, `2` KV heads of dim `512` with `first_kv_shared_layer_idx = 24`) established four hardware invariants:

1. **Contrastive Query Mechanism (`kv=0` vs `kv=1`)**:
   Because `' +'` and `' -'` prompts share identical prefix tokens `0..T-2`, differential expression logits arise from sign-asymmetric queries at position `T-1` (`' +'` vs `' -'`) reading `Layer 23` Shared KV RAM. Active retrieval is concentrated in `L29 H6(kv1)`, `L29 H2(kv0)`, and `L35 H0..H3(kv0)`.
2. **Dormant `Layer 35` `kv=1` Read Heads**:
   Zeroing `L35 H5(kv1)` (`2560:3072`) or `L35 H6(kv1)` (`3072:3584`) leaves base predictions virtually unchanged (`r = 0.99917` and `r = 0.99918`), providing two dedicated pointer/fetch registers with zero `kv=0` interference.
3. **`<bos>` Attention-Sink Norm Trap**:
   Average `v_raw[kv=1]` norms across prompts are inflated `7.1x` by the `<bos>` sink (`1,278.6`), whereas real perturbation tokens (`tok[66]`, `Gene knockdown: <GENE>`) have `||v_raw[kv=1]|| ≈ 180.4` and `||k_raw[kv=1]|| ≈ 286.5–290.3`. Scaling `Layer 23` writes to true `tok[66]` norms prevents `bfloat16` overflow and logit collapse.
4. **Exact Residual-Bus Conservation (`99.6%`)**:
   Across `Layers 36..41`, Gemma-4 applies scalar residual multipliers `layer_scalar[35..41]`. Analytical propagation through `(Pi * alpha_36) * (rms_mout[l] / 10.0)` and `rms_h_in[l] / (Pi * alpha_36)` preserves signal across all 5 GRN steps without noisy empirical `1 / step_ratio` division.

---

## 3. Cellputer Architecture (100% Pure-Linear Patch)

All subspaces, regulons, GRN matrices, and scalar gains are fit **strictly on non-K562 splits** (`HepG2`, `Jurkat`, `RPE1`, `N=2,893` train/val rows; `0` K562 rows, `0` perturbation overlap with the `N=430` K562 test set).

```
Prompt: [PREAMBLE] Gene knockdown: <GENE> ... Source: <CTRL_TOP300> ... ' +' / ' -'
                     │                         │
                     ▼ (Stage 1-2: L23 kv=1)   ▼ (Unmodified V23[kv=1])
           k_proj[512:1024]: rank-1 ptr        Source: cell-state KV
           v_proj[512:1024]: rank-64 u_0(g)
                     │                         │
                     └──────► L35 Dormant H5 & H6 (Stage 3) ◄──┘
                                    │
                                    ▼ Writes (u_0, u_0, c_cell) into U_reg144
                      Layers 36..40 Dormant MLPs (Stage 4)
                      5-Step Contractive Neumann GRN:
                      psi^(t) = psi^(t-1) + [u_0 + (A_GRN - I) psi^(t-1)]
                                    │
                                    ▼
                      Layer 41 Sign-Multiplexed MLP (Stage 5)
                      +14*w_sign (' +') / -14*w_sign (' -') -> B_gene @ psi^(5)
                      + Rank-64 P_perp(M41_diff) modulation -> Logit Delta
```

### 3.1 Lineage-Invariant Regulon Basis & Contractive GRN
- **64-dim Varimax Regulons (`V64_var`)**: 18-iteration float64 Varimax rotation of top-64 SVD modes of lineage-demeaned `Y_nk [2893, 6083]`.
- **Contractive GRN (`A_GRN`)**: Zero-diagonal regulon correlation matrix normalized to spectral norm `||A_GRN||_2 = 0.45` (`0.45^6 = 0.0083`), guaranteeing rapid 5-step convergence to $\psi_{\text{eq}} = (I - A_{\text{GRN}})^{-1} u_0$.
- **Two Zero-Leakage Encoders**:
  - **`Cellputer-Core`** (`100%` internal): Ridge map from lineage-projected frozen perturbation prefix $P_\perp(h_{\text{pert}}(g))$ to $\psi_{\text{eq}}(g)$, then $u_0(g) = (I - A_{\text{GRN}})\psi_{\text{eq}}(g)$.
  - **`Cellputer-ROM+`**: Augments $P_\perp(h_{\text{pert}}(g))$ with sequence/PPI priors (`ESM2` + `STRING`, **zero DepMap**).

### 3.2 Stage-by-Stage Hardware Compilation (`Layers 23, 35, 36..41`)
1. **Stage 1–2 (`layers[23].self_attn.{k_proj, v_proj}[512:1024]`)**:
   - `k_proj[512:1024]`: Rank-1 pointer `alpha_ptr * (u_k_full @ w_pg_ptr0^T)` solved against all `1,689` perturbation prefixes (`Xp`), `78,543` streaming non-perturbation rows (`G_neg`), and `1e7 * Xl^T Xl` suppressing `T-1` `'+'`/`'-'` drift.
   - `v_proj[512:1024]`: Rank-64 write into the bottom-64 singular subspace `U_v1_null64` of `V1_pg_base` with exact `- Vp_t @ U_v1_null64` background cancellation.
2. **Stage 3 (`layers[35].self_attn.{q_proj, o_proj}` on `H5` & `H6`)**:
   - `H5` (`2560:3072`) attends to `tok[66]` in the nullspace of active `kv=1` queries across `Layers 23, 29, 35, 41` and initializes `U_u0 + U_psi` inside `U_reg144` (bottom-256 nullspace of `Ch` across `1,042` train states, then bottom-144 of `w_gene`).
   - `H6` (`3072:3584`) attends to `Source:` (`H6_src_purity = 0.9456–0.9457`) and writes decoded baseline cell state into `U_cell`.
3. **Stage 4 (`layers[36..40].mlp` on `64` dormant channels `S_l`)**:
   - Constant positive carrier gate (`+10 * wc_l / cmean_l`), linear `up_proj` computing $u_0 + (A_{\text{GRN}} - I)\psi^{(t-1)}$, and `down_proj` emitting the Neumann update onto `U_psi`.
4. **Stage 5 (`layers[41].mlp`)**:
   - `S_pos` (`+14*w_sign`) and `S_neg` (`-14*w_sign`) emit sign-multiplexed gene logits through `B_gene [2560, 64]`, combined with rank-64 lineage-orthogonal `W_m41_unit` (`A_m41[:, S_128] = 0`). Scalar gains `(ap, am)` are selected on `24` non-K562 `val` prompts.

---

## 4. Experimental Verification (Gates 1, 2, and 3)

### Gate 1: In-Weights Hardware Circuit Telemetry (`20/24` Non-K562 Val Prompts)
| Metric | `Cellputer-Core` | `Cellputer-ROM+` |
| :--- | :---: | :---: |
| `L23 kv1 ROM gene_cos` | `+0.7044` | `+0.7281` |
| `ap0_Pearson` (base preservation at zero gain) | `+0.9105` | `+0.9133` |
| `H5_ptr_purity` (`tok[66]`) | `+0.8922` | `+0.8922` |
| `H6_src_purity` (`Source:`) | `+0.9457` | `+0.9456` |
| `cos_u0_diff` / `cos_psi5_diff` | `+0.4763` / `+0.2025` | `+0.4813` / `+0.1926` |
| `cos_ddz_vs_ap0` | `+0.7498` | `+0.6788` |
| `val24` Pearson (`Base` → `PSI-ONLY` → `M41-ONLY` → `BOTH`) | `→ +0.3598 → +0.3711 → +0.3720` | `→ +0.3598 → +0.3710 → +0.3717` |

### Gate 2: Full Held-Out `K562 unseen_ctx_pert` (`N=430`, `6,642` PIE Genes)
| Model (`0 SGD`) | Pearson Δ | Δ vs Frozen `[95% CI]` (`n_boot=4000`) | DEG50 | DEG50 (Excl. Target) | RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Frozen 0gen + biokd` | `+0.2344` | `—` | `+0.4376` | `+0.3282` | `0.0694` |
| **`Cellputer-Core`** (`CellGemma`-internal) | **`+0.2372`** | **`+0.0027 [+0.0020, +0.0035]`** | **`+0.4414`** | **`+0.3323`** | **`0.0691`** |
| **`Cellputer-ROM+`** (`+ ESM2 + STRING`) | **`+0.2373`** | **`+0.0029 [+0.0022, +0.0036]`** | **`+0.4419`** | **`+0.3328`** | **`0.0691`** |

Greedy autoregressive decoding (`max_new_tokens=20`, `do_sample=False`) on 5 K562 prompts (`ACTL6A`, `ACTR2`, `ACTR8`, `AIFM1`, `ALG1`) remained grammatically fluent (`+GENE -GENE` token sequences).

### Gate 3: Compact Pure-Linear Factorization (`21.02 MB`) & Reload Parity
- Factorizing `Cellputer-ROM+` into `bfloat16` low-rank `(A, B)` factors (`l23_k_kv1` rank 1 `rel_err=4.26e-3`, `l23_v_kv1` rank 64 `rel_err=3.22e-3`, `l41_down` rank 192 `rel_err=6.18e-3`), exact `L35` `H5/H6` slices (`delta_l35_q56`, `delta_l35_o56`), and `L36..40` 64-channel MLP slices yields **`21.02 MB`** total (`< 60 MB`).
- Restoring pristine weights reproduces `d_test_sp` (`mean_Pearson = 0.999794` on 4 K562 prompts).
- Reloading `cellputer_patch.safetensors` from disk onto pristine `CellGemma-E4B` achieves **`mean_Pearson = 0.999779`** (`min = 0.999448`) across 32 K562 prompts.

---

## 5. Honest Limits & Scope
1. **Background Dilution in `S_36..40`**: Held-out prompts carry `~11.0` units of unmodified `h_36_base` projection onto `U_u0`/`U_psi`; when `S_36..40` activate, `h_l_base` mixes with `dh_l` (`cos_psi5_diff ≈ +0.19–0.20`), leaving headroom for future per-prompt background cancellation.
2. **Core vs ROM+ Margin**: On `K562 N=430`, `Cellputer-ROM+` (`+0.2373`) adds `+0.0001` over `Cellputer-Core` (`+0.2372`), showing most of the gain comes from `CellGemma`'s internal representation + the lineage-orthogonal GRN rather than external priors.
3. **Private Adapter Hosting**: `TimeLordRaps/cellputer-v1` is hosted privately on Hugging Face Hub (`cellgemma_plus.apply_cellputer_patch` supports authenticated private Hub loading as well as local directory paths).
