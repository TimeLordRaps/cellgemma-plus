# CellSim v2 exploration: dynamics are not the bottleneck

Question: can a nonlinear/stochastic dynamics on the v1 operator beat the
linear resolvent (target-excluded K562 DEG50-excl, n=141 in these runs;
v1 reference +0.1557 under identical conditions)?

## Results (all vs v1 linear +0.1557)

| Variant | DEG50-excl | Full-profile |
|---|---|---|
| Soft saturation σ(x)=x/(1+|x|/s), s=0.25 | +0.1077 | 0.5747 |
| s=0.5 | +0.1092 | 0.5756 |
| s=1 | +0.1122 | 0.5770 |
| s=2 | +0.1169 | 0.5791 |
| s=5 | +0.1248 | 0.5834 |
| Hill switch σ=x²/(x²+s²), s=0.5/1/2 | +0.111/+0.118/+0.116 | ~0.578 |
| Langevin variance response | corr(dVar, \|obs\|) = +0.006 | — |

Scripts: `cellsim_v2_nonlinear.py`, `cellsim_v2_hill_langevin.py`;
results: `cellsim_v2_nonlinear.json`, `cellsim_v2_hill_langevin.json`
in E:\models\benchmarks\pie_replogle\.

## Reading

Every nonlinear dynamics hurts target-excluded accuracy monotonically in
saturation strength; sign accuracy is invariant (0.655). The Langevin
variance response carries no signal (stationary covariance ∝ τ²(I−A+rI)⁻¹
(I−A+rI)⁻ᵀ — the pattern is τ-invariant and uncorrelated with observed
deltas). Conclusion: **the linear resolvent is not the bottleneck; the
operator's information content is.** No dynamics on the same edges can
add signal that isn't in the edges.

## CellSim v2 spec (the generative upgrade)

Replace the operator's *source*, not its dynamics:

- v1 operator: cosine geometry of token embeddings (static, symmetric,
  text-trained co-occurrence).
- v2 operator: the frozen model's **response Jacobian** — finite-difference
  probes of the Pillar I generative pathway over the panel (zero SGD:
  probing, not training). The cached Pillar@8192 vectors (138 knockdowns ×
  354 genes) are exactly these columns.
- Keep the contract: NumPy spec → exact compiled block → fail-closed
  trace gate → measured scoring. The Jacobian operator is still a matrix;
  the linear resolvent dynamics stay (they're optimal for a given operator).

Test: does the Jacobian-sourced operator beat embedding-sourced +0.167
target-excluded, and does the hybrid α shrink (i.e., does v2 absorb what
the hybrid correction was adding)?
