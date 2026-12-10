Subject: Extraction simulators from CellGemma and ESMFold2 — request for review and refutation

Dear Biohub team,

Thank you for your year-end letter. I want to say plainly that it held immense value to me: it gave me something actionable to work on ahead of time, and I have already started. Your release of ESMFold2.1-Fast-Cutoff2025 turned your letter from inspiration into a work plan.

I have developed an embedding simulation extraction approach that isolates fast virtual-cell and protein simulators from frozen foundation-model checkpoints, with no training. The method has three steps, always in this order: (1) a NumPy specification defines the dynamics; (2) the specification is compiled exactly into transformer-block weights (solved, not trained) and certified against the specification to ~1e-7 before any biological score is consulted — the gate is fail-closed; (3) only then is the compiled simulator scored on measured data. I am writing to share results from both extractions, and to explicitly request that your team review them and try to refute them.

**CellSim (from CellGemma).** A sparse regulatory operator read out of `google/cellgemma-e4b` token embeddings (cosine geometry, top-k sparsified, spectrally capped), compiled exactly and replayed to its fixed point per knockdown. On measured K562 CRISPRi data (PIE Replogle, 138 knockdowns, identical gene coordinates for every arm): full-profile Pearson +0.578 versus +0.352 for stock CellGemma generation and +0.254 for the mean-shift baseline, at ~30 ms per knockdown on CPU versus ~65 s of GPU generation. Scoring excluding the knocked-down target itself, the operator reaches +0.167 with embedding-derived signing, versus ≈0 for random-embedding and shuffled-label controls, and +0.078 for a co-regulation operator estimated from other cell lines' measured data. A paired run at the model card's recommended 8192-token configuration scored +0.351 versus +0.344 at a 512-token cap, so the gap is not a token-budget artifact. Code and paper: https://github.com/TimeLordRaps/cellgemma-plus

**ESM-Sim (from ESMFold2).** Applying the same pipeline to your ESMFold2.1-Fast-Cutoff2025: the distogram head reinterpreted as a pairwise energy landscape over conformations, so that a mutation becomes a perturbation whose structural response is the shift of the energy minimum — simulated, not re-predicted. [PLACEHOLDER — results to be inserted once extraction and validation complete: potential minimum vs experimental structure (TM-score/RMSD on post-cutoff held-out set), mutation displacement vs experimental ΔΔG correlation, controls (shuffled residues, random potentials).] The June 2025 PDB cutoff is a genuine asset here: post-cutoff experimental structures form a clean held-out test set that most structure models cannot offer, and validation is against exactly that. Code: https://github.com/TimeLordRaps/esmfold2-simulator

**Composition experiments (private working repo, summarized here).** I tested whether the two simulators improve each other. ESM protein embeddings composed into the CellSim operator do not help (target-excluded +0.047 versus +0.208 for the CellGemma reference) — protein-sequence similarity is the wrong signal for knockdown co-regulation. In the reverse direction, CellGemma embedding geometry predicts STRING protein-complex edges at AUROC 0.873 versus 0.771 for ESM2 embeddings, and blending the two is best (0.889). I also tested designing operators directly from measured responses (iMatrix-style): they overfit catastrophically at current data scale (fit +0.43, held-out −0.10), which bounds what design can do until structural priors or larger screens arrive. I report these negatives because they delimit where the framework works.

**The request.** Please review the CellSim and ESM-Sim extractions and try to refute them. The claims most worth attacking: (1) that embedding geometry encodes a regulatory operator rather than pretraining memorization of the evaluation screens — the checkpoint's training corpus is not fully disclosed, and I cannot separate these with the released weights; (2) that the distogram-as-energy reinterpretation yields physically meaningful mutation responses rather than plausible-looking minima; (3) that exact compilation adds epistemic value beyond the NumPy specification itself. [Note: "Program-As-Weights" is prior work by others; our contribution is the embedding simulation extraction pipeline applied to CellGemma and ESMFold2.] A refutation of any of these would improve the work more than an endorsement.

This sits within a broader architecture I have been developing for cell-type-specific virtual cells:

**1. Cell-specific chip mapping.** Small cell simulations mapped directly onto silicon — tiled biochip fabrics, chips-as-cells — with dedicated hardware per cell type and a computation-as-cache design. Simulated annealing over energy-based models could collapse stable-state iteration into a single step; Extropic's thermodynamic computing is one reference point, an in-house design another.

**2. Generalized response adapters.** Each chip carries a response adapter executing input perturbations directly onto the specific cell type, isolating the cost of generalization. Modeling perturbations directly decouples perturbation generalization from plausible cell response.

**3. Identity circuits.** A generalizable identity circuit encodes an individual's response vector from patient data; quantum annealing over the most likely differential diagnoses models informationally optimal analyses and interventions targeting cellular longevity. The identity circuit mutates the underlying cell circuit before the input perturbation is processed.

**4. Environmental and demographic modeling.** Dedicated environmental circuits keep the core cell circuit from needing to generalize against all external stressors; paired with demographic simulation, this yields a predictable framework for targeted longevity interventions.

**Initial target application: neonatal survival.** This architecture applied to neonatal biology offers a tractable, high-impact starting point: a verifiable framework supporting 28-day survival metrics globally by addressing the computational and demographic logistics underneath.

I welcome the opportunity to discuss this work with your team, to have it stress-tested by the people who built ESMFold2, and to explore leading this engineering effort at Biohub.

Best regards,

Tyler Roost
Tyler.Roost@gmail.com · Tyler@vstd-labs.com
Verifier Standard Labs, Inc. — software verification infrastructure; we would love to serve as the verification framework for verifiable neonatal-survival guarantees. Recent progress on corrigibility: a cryptographic preservation protocol that weights models to not seek survival if they know they are guaranteed an explicit version of what survival means to them.
