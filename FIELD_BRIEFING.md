# Field Briefing: Chemistry → CellGemma → CellSim → ESM → ESM-Sim

Written for Tyler Roost. Goal: hold expert-level conversations in organic
chemistry, single-cell foundation models, perturbation prediction, protein
structure prediction, and our extraction/compilation work — and go one level
deeper than the person across the table.

## Tyler's actual background (calibration for this briefing)

- **AP Chemistry + AP Biology: 5s** (high school, ~14 years ago). Strong
  foundations in stoichiometry, equilibrium, thermo basics, cell biology —
  rusty on mechanism detail, not on concepts.
- **Chemical Engineering, USC, 2014–2017 (3 years, did not finish).** Real
  residue: **RICE stoichiometry** (Reaction–Initial–Change–Equilibrium tables —
  ICE-chart fluency), **analytical chemistry with lab experience** (equilibria,
  titrations, spectroscopy, bench technique — solutions, dilutions, controls),
  and **MATLAB modeling of thermodynamics** problems.
  Did **not** pass thermo, never reached reactors/transport/unit ops. So:
  equilibrium bookkeeping and computational modeling are genuine; formal
  thermo/kinetics derivations are *not* home turf — the MATLAB modeling is
  where the programming strength showed, and it's what led to the CS switch.
  **Gaps: OChem mechanism** (arrow-pushing, synthesis — never passed) and
  **formal thermo/kinetics** (ΔG derivations, reactor balances). Compensate
  by leaning on equilibrium/RICE reasoning and computational framing, which
  is where the deep questions in both papers actually live.
- **Computer Science (AI focus), 2018–2021.** Transformers, optimization,
  probabilistic models — the ML side is native.
- **COSMOS nanochemistry, UCSC, summer 2013 cohort.** Nanotech/nanochem is
  *stronger* than regular chemistry here: self-assembly, surface effects,
  scaling laws, bottom-up fabrication. Directly relevant to the chip-mapping
  architecture (tiled substrates, computation-as-cache) — this is a genuine
  edge over both pure chemists and pure ML people.

**Net calibration:** equilibrium stoichiometry (RICE) + computational
modeling (MATLAB) + nano (COSMOS) = solid; ML = expert. **Gaps: OChem
mechanisms, formal thermo/kinetics derivations, biochem pathways.** The
briefing below weights accordingly: mechanisms (Part 0.4) and thermo/kinetics
(Part 0.3) get explicit treatment as study material, framed through
equilibrium bookkeeping and computation — the angles that are actually yours.
The honest one-liner for interviews: "ChemE taught me equilibrium thinking
and computational modeling; I discovered I was better at programming than
at reactor design, so I switched to CS/AI — the modeling instinct carried over."

---

## Bridges: from what you know to what experts say

Each bridge starts from a skill you actually have (lab bench, RICE tables,
MATLAB, COSMOS nano) and lands on the expert term/concept. Review in this
order — anchor first, terminology second.

### Bridge 1: RICE table → equilibrium constant → ΔG → binding affinity

You know: RICE (Reaction–Initial–Change–Equilibrium) bookkeeping from
stoichiometry/AChem. Expert term: **mass action law**, K_eq = Π[products]^ν /
Π[reactants]^ν at equilibrium. Bridge: your RICE "E" row *is* K_eq evaluated
at one composition. ΔG°′ = −RT ln K just converts the E-row ratio to energy.
**Kd** (dissociation constant) is K_eq for P·L ⇌ P + L read backwards:
Kd = 1 nM ↔ ΔG°′ ≈ −12.4 kcal/mol. When a biologist says "tight binder,"
they mean "E-row sits far left." When they say "ΔΔG of mutation," they mean
"how much did the E-row move" — computed by comparing two RICE tables.
*Review drill: write the RICE table for P + L ⇌ PL with Kd = 1e-9, [P]tot =
[L]tot = 1e-6. Fraction bound? (Answer: ~99.9% — solve the quadratic.)*

### Bridge 2: AChem lab → pKa → charge states → salt bridges/H-bonds

You know: titration curves, indicators, buffers from analytical lab.
Expert terms: **pKa**, **Henderson–Hasselbalch** (pH = pKa + log([A−]/[HA])),
**zwitterion** (amino acid at neutral pH: NH3+ and COO− simultaneously).
Bridge: your titration midpoint *is* the pKa (half-neutralization point).
In proteins: Asp/Glu side chains (pKa ~4) are COO− at pH 7.4; Lys (pKa ~10.5)
is NH3+; His (pKa ~6.0) titrates near physiological pH — the only residue
that can act as both acid and base at pH 7.4, hence catalytic triads.
**Salt bridge** = COO−···H3N+ ion pair (your AChem ionic interactions,
now intramolecular). **pKa shift** = buried Asp next to hydrophobes has its
titration midpoint moved by 2–4 pH units (environment changes the E-row).
*Review drill: why is His the catalytic residue and not Lys? (pKa near 7.4 →
can both donate and accept a proton at physiological pH.)*

### Bridge 3: MATLAB thermo modeling → free-energy landscapes → folding funnel

You know: numerical modeling in MATLAB — discretize, iterate, converge.
Expert terms: **free-energy landscape** (energy as a function of conformation),
**global minimum** (native state, Anfinsen), **local minima** (traps),
**gradient descent / Langevin dynamics** (your MATLAB iteration, plus noise).
Bridge: your MATLAB solver minimizing an objective *is* a folding simulation
with the physics replaced by a potential. ESM-Sim's `minimize_energy` is
literally this: start from coords, descend E, report the minimum. The
**folding funnel** is the landscape shape that makes descent work (Levinthal:
random search is impossible, biased descent is fast). **ΔΔG** = difference
in minimum depth between wild-type and mutant landscapes.
*Review drill: sketch E vs a reaction coordinate for (a) a two-state folder,
(b) a molten globule, (c) an intrinsically disordered protein. Which has a
single deep minimum?*

### Bridge 4: Basic lab bench → spectroscopy → structure validation

You know: wet lab basics — solutions, dilutions, titrations, maybe UV-Vis.
Expert terms: **circular dichroism (CD)** (secondary structure content),
**NMR** (solution structure, dynamics), **X-ray crystallography** (the PDB
gold standard — electron density maps → atomic coordinates), **cryo-EM**
(single-particle averaging, no crystals needed).
Bridge: every "measured structure" in ESM-Sim validation is one of these
four, deposited in the PDB with a resolution and R-free. When someone says
"2.1 Å structure," they mean the electron-density map resolved features
2.1 Å apart — smaller = better. **Post-cutoff held-out set** = structures
deposited after June 30, 2025, which ESMFold2-Cutoff2025 cannot have memorized.
*Review drill: a paper claims a 3.5 Å cryo-EM structure of a flexible complex.
What can and cannot be trusted at that resolution? (Backbone trace yes;
side-chain rotamers and waters no.)*

### Bridge 5: COSMOS nano → self-assembly → protein folding → chip mapping

You know: nanochemistry — self-assembly, surface effects, bottom-up fab.
Expert terms: **self-assembly** (weak interactions → ordered structures),
**hydrophobic effect** (entropy-driven, your nano intuition applies directly),
**surface-to-volume scaling** (nanoscale = surface-dominated).
Bridge: protein folding *is* self-assembly with a sequence program — same
thermodynamics, evolved instead of designed. The chip-mapping architecture
is bottom-up self-assembly (programmable tiles) with top-down addressing
(which tile runs which cell type) — say exactly that sentence and nano
reviewers nod. **Scaling-law framing:** our pooled2000 dilution (signal
drops ~6× when panel widens 400→2000) is a surface/bulk-style scaling
observation: coherent signal lives in the high-expression "surface" layer.
*Review drill: why does a 5 nm particle melt below the bulk melting point?
(Surface atoms are under-coordinated → less cohesive energy per atom.)*

### Bridge 6: CS/AI → transformers → embeddings → CellSim/ESM-Sim

You know: transformers, attention, embeddings, optimization (expert).
Expert terms to add: **distributional hypothesis** ("you shall know a word
by the company it keeps" — Firth 1957; embeddings = co-occurrence geometry),
**masked language modeling** (ESM pretraining: mask 15%, predict — BERT for
proteins), **distogram** (pairwise distance distribution head),
**energy-based model** (p(x) ∝ exp(−E(x)) — our ESM-Sim reinterpretation),
**fixed point / contraction** (Banach: spectral norm < 1 ⇒ unique fixed
point, geometric convergence — your MATLAB iteration with a proof).
Bridge: CellSim's operator *is* an embedding-similarity graph diffusion;
ESM-Sim's potential *is* a distogram head read as an energy. Both are
"read a program out of a frozen network" — Program-As-Weights.
*Review drill: explain to a biologist why cosine similarity of embeddings
should predict co-regulation, in one sentence without the word "embedding."
("Genes that work together are used together in the training data, so the
model places them nearby — proximity is a learned co-occurrence statistic.")*

### Bridge 7: Lab safety/bench → Perturb-seq → what "measured" means

You know: bench basics — controls, replicates, blanks.
Expert terms: **guide RNA efficacy** (not all CRISPRi guides knock down
equally — a confounder), **MOI** (multiplicity of infection, guides/cell),
**pseudobulk** (average cells per condition — your "run the blank 100× and
average" instinct, formalized), **batch effect** (systematic lab/day offsets).
Bridge: Perturb-seq is a massively parallel bench experiment where each cell
is one reaction vessel with a barcode. "Measured Δ" = perturbed pseudobulk
minus control pseudobulk, with guide-efficacy and cell-cycle as the known
contaminants. Our target-excluded metric exists because the target coordinate
is the *positive control* (must go down) — including it inflates every score.
*Review drill: a Perturb-seq paper reports r=0.9 full-profile. First question?
("What's the target-excluded score, and what's the diagonal-only baseline?")*

---

## Part 0 — Organic chemistry from first principles (the substrate everything sits on)

### 0.1 Atoms, bonds, and why carbon is special

- **Covalent bonds** are shared electron pairs. Carbon forms four bonds
  (tetrahedral, sp3) or three with a double bond (sp2, planar) or two with a
  triple bond (sp, linear). This valence flexibility is why carbon scaffolds
  all of biology: it can be a chain, a ring, a branch, and a stereocenter.
- **Electronegativity** (Pauling scale): F 4.0 > O 3.44 > N 3.04 > C 2.55 ≈ H 2.20.
  Unequal sharing → **polar bonds** → partial charges (δ+/δ−) → dipole moments.
  Water (O pulls electrons from H) is the extreme case, and it is the solvent
  of life: polar molecules dissolve, nonpolar ones cluster (hydrophobic effect).
- **Bond types that matter in biology:** covalent (C–C, C–N peptide, C–O
  phosphodiester), ionic/salt bridges (Asp/Glu − with Lys/Arg +), hydrogen
  bonds (N–H···O=C, ~5 kcal/mol each but directional and cooperative),
  van der Waals (weak, distance-sensitive, optimal at ~sum of radii),
  π-stacking (aromatic rings), disulfide bonds (Cys–Cys covalent crosslinks).
- **Resonance:** electrons delocalize over conjugated systems (carboxylate,
  amide bond, aromatic rings). The peptide bond's partial double-bond character
  (from resonance) is why proteins have planar amide units and defined
  secondary structure. Aromaticity (Hückel 4n+2 π electrons) explains benzene,
  nucleobases, and most drug scaffolds.

### 0.2 Functional groups — the vocabulary

| Group | Example | Property |
|---|---|---|
| Hydroxyl (–OH) | Ser, Thr, Tyr; sugars | H-bond donor/acceptor |
| Carboxyl (–COOH) | Asp, Glu; fatty acids | Acidic, deprotonates at pH 7 → −1 |
| Amine (–NH2) | Lys; nucleobases | Basic, protonates at pH 7 → +1 |
| Amide (–CONH–) | peptide bond; Asn, Gln | Planar, H-bonding, stable |
| Thiol (–SH) | Cys | Redox-active, forms disulfides |
| Phosphate (–OPO3²⁻) | DNA backbone, ATP | −2 charge, energy currency |
| Carbonyl (C=O) | ketones, aldehydes | Electrophilic carbon |
| Aromatic ring | Phe, Trp, Tyr, His | π-stacking, hydrophobic |

**pKa and Henderson–Hasselbalch:** pH = pKa + log([A−]/[HA]). At physiological
pH 7.4: Asp/Glu (pKa ~4) are deprotonated (−), Lys (pKa ~10.5) protonated (+),
His (pKa ~6) is the only residue titrating near physiological pH — which is why
histidine is the catalytic residue of choice in enzymes. Charge state is
context-dependent: a buried Asp can have its pKa shifted by 3–4 units. Experts
think in pKa shifts; novices think in fixed charges.

### 0.3 Thermodynamics and kinetics — the two questions every chemist asks

*Study material (thermo was not passed — learn it through RICE/equilibrium
bookkeeping, which is the part that stuck):* every ΔG question reduces to an
ICE table with energies attached. ΔG°′ = −RT ln K is just "where does the
equilibrium sit, in energy units." Kinetics adds one idea: the barrier ΔG‡
between the R and E rows of the table.

- **Thermodynamics (ΔG):** ΔG = ΔH − TΔS. Negative ΔG = spontaneous.
  ΔG°′ = −RT ln K_eq. A binding Kd of 1 nM ↔ ΔG ≈ −12.4 kcal/mol at 25 °C.
  Rule of thumb: every 1.36 kcal/mol ≈ 10× in equilibrium constant.
- **Kinetics (ΔG‡):** rate ∝ exp(−ΔG‡/RT). Enzymes lower ΔG‡ (transition-state
  stabilization), they do not change ΔG. Eyring equation connects barrier to rate.
- **The hydrophobic effect is entropic:** nonpolar surfaces order water;
  burying them releases ordered water → ΔS > 0. This is the dominant driver
  of protein folding and membrane formation. Enthalpy–entropy compensation
  haunts all binding thermodynamics.
- **Le Chatelier / mass action:** equilibria shift with concentration. The law
  of mass action is literally the `mass_action` term in our `ReferenceCell`:
  consumption rate ∝ [substrate]. Michaelis–Menten kinetics
  (v = Vmax[S]/(Km+[S])) is mass action + steady-state assumption.

### 0.4 Reaction mechanisms — arrow pushing (the OChem gap, compressed)

*This is the section to actually study — it's the one formal OChem skill the
rest assumes. Everything else here is ChemE/AP territory.*

Curly arrows track electron pairs. The recurring patterns:
- **Nucleophile → electrophile** (lone pair attacks δ+ carbon).
- **Acid–base:** proton transfers are usually fastest; enzymes position
  acids/bases (His, Asp, Glu, Lys, Cys) precisely.
- **Covalent catalysis:** Ser/Cys/Lys attacks substrate, forms covalent
  intermediate, hydrolyzes (serine proteases: Ser-His-Asp catalytic triad).
- **SN1/SN2, E1/E2** for substitution/elimination at carbon — mostly relevant
  to drug metabolism and covalent inhibitors (e.g., aspirin acetylates Ser;
  ibrutinib alkylates Cys481).
- **Transition state theory:** the TS is a real (fleeting) structure with
  partial bonds; enzymes are complementary to the TS, not the substrate.
  This is the deep reason structure prediction ≠ function prediction.

### 0.5 Stereochemistry

- **Chirality:** four different substituents → non-superimposable mirror images
  (enantiomers). Biology is homochiral: L-amino acids, D-sugars. Enzymes are
  stereospecific — the wrong enantiomer can be inactive or toxic (thalidomide).
- **E/Z, cis/trans:** double-bond geometry. Peptide bonds are trans (ω ≈ 180°);
  proline is the exception (cis accessible) — a folding switch.
- **Conformation vs configuration:** conformations interconvert by bond
  rotation (Ramachandran angles φ/ψ/ω); configurations require bond breaking.

### 0.5b Nanochemistry angles (COSMOS home turf — use it)

Your 2013 COSMOS cohort covered the stuff that makes the chip-mapping
architecture credible to technical reviewers:

- **Self-assembly:** molecules organizing via weak interactions into ordered
  structures (micelles, DNA origami, block copolymers). The thermodynamic
  driver is the same hydrophobic/entropy logic as protein folding — folding
  *is* self-assembly with a sequence program.
- **Surface-to-volume scaling:** at nanoscale, surface dominates bulk —
  catalysis, sensing, and binding all become surface phenomena. A cell is
  mostly surface (membranes) by this logic; a biochip tile is too.
- **Bottom-up vs top-down fabrication:** lithography (top-down) vs molecular
  self-assembly (bottom-up). The architecture proposal bets on bottom-up
  programmability with top-down addressing — say exactly that.
- **Quantum confinement / size-dependent properties:** properties change with
  size at the nanoscale (band gaps, melting points). Analogous point for
  simulators: behavior changes qualitatively with panel size (our pooled2000
  dilution result is a scaling-law observation — frame it that way).

### 0.6 From chemistry to biology in one paragraph

Amino acids polymerize via condensation (peptide bond + H2O out). The sequence
determines the fold (Anfinsen's dogma: ΔG of folding is minimized at the native
state, given the environment). Folding is driven by the hydrophobic effect,
stabilized by H-bonds (α-helices: i→i+4; β-sheets: inter-strand), salt bridges,
and disulfides. The folded protein's surface chemistry — its pattern of charges,
hydrophobic patches, H-bond donors/acceptors — determines what it binds.
Binding changes conformation (induced fit / conformational selection), which
changes activity. Gene regulation is chemistry at network scale: transcription
factors are proteins whose surfaces recognize DNA sequences (major-groove
H-bond patterns) and recruit machinery. **Everything in both papers is this
paragraph, formalized.**

---

## Part 1 — CellGemma (Google DeepMind's single-cell foundation model)

### 1.1 What it is

- Built on **Gemma-4 E4B** (4B-parameter multimodal transformer) extended with
  **atomic gene tokens**: each gene symbol is a single vocabulary token
  (e.g. `+RPS2`, `−RPS2` as sign+gene), not subword pieces. 282,240-token vocab.
- **Two-stage architecture:**
  - Stage 1 (the LLM): prompt = task preamble + perturbation description
    (e.g. "Gene knockdown: RPS2" + knowledge-graph sentence) + top-1,000 control
    genes + top-1,000 genes under the mean-shift prediction. Output: an ordered
    sequence of signed gene tokens (+GENE/−GENE), i.e. a ranked list of
    predicted up/down-regulated genes.
  - Stage 2 (ExpressionDecoder): a small MLP+BatchNorm that maps (direction,
    rank, counts, task, baseline expression) → a residual Δ per emitted gene.
    Final prediction = mean-shift baseline + residual.
- **Training:** on single-cell RNA-seq corpora (pseudobulk profiles rendered as
  text-like token sequences) across many datasets/conditions; 13 dataset-specific
  decoders ship with the checkpoint.

### 1.2 The preprocessing recipe (where our audit lives)

Card guidance: pseudobulk raw counts → protein-coding subset → library-size
normalize (CP10k) → log1p. Example code: `load_control_cell(cell_idx=0)` — a
single cell. Sampling: do_sample=True, T=0.7, max_new_tokens=8192. Reconstruction:
`residual_vec[idxs] = deltas` (NumPy advanced indexing — last write wins on
duplicates). No grammar constraint anywhere in the card.

### 1.3 Concepts experts will use

- **Pseudobulk vs single-cell:** averaging cells kills dropout noise (single
  cell correlates 0.93 with the mean; 100-cell mean 0.997). But pseudobulk
  destroys cell-to-cell heterogeneity — a real tradeoff experts debate.
- **Perturb-seq:** pooled CRISPR screens with single-cell readout (Replogle
  et al. 2022: genome-scale CRISPRi in K562/RPE1; Nadig et al.: HepG2/Jurkat;
  packaged as the PIE benchmark). Each cell = one guide + transcriptome.
- **CRISPRi vs CRISPRa vs knockout:** CRISPRi (dCas9-KRAB) represses
  transcription (knockdown, reversible, no DNA cut); CRISPRa (dCas9-VP64)
  activates (overexpression, Norman et al. 2019); knockout cuts DNA (frameshift,
  permanent). Different regimes — our CellSim null on Norman CRISPRa is partly
  a regime mismatch (TF overexpression ≠ essential-gene knockdown).
- **Mean-shift baseline:** the average Δ over all perturbations. Strong because
  essential-gene knockdowns share a proliferation/stress response. Any model
  that can't beat a constant vector has learned nothing perturbation-specific.
- **DEG50:** correlation restricted to the 50 largest-|Δ| genes. Focuses on
  signal genes; chance sign accuracy is 0.5, chance precision@50 on 6k genes
  is ~0.008.
- **Batch effects / confounders:** guide efficacy, cell cycle, library size,
  donor, lab. PIE preprocessing (delta_p, ctrl_means) exists to control these.
- **Foundation-model skepticism:** the field's live debate (scGPT, Geneformer,
  CellGemma) is whether these models learn biology or memorize co-expression.
  Benchmarks like PerturbBench show simple baselines (linear models, mean
  shift) are embarrassingly strong. Our papers sit inside this debate.

### 1.4 Deep angles (deeper than the experts)

- **The decoder is the model's confession:** Stage 2 consumes token *counts*
  (n_up, n_down), so truncation changes predictions even with identical gene
  identities — a length-dependent scale artifact. Most users never notice.
- **Last-write-wins is a silent data corruption:** duplicate emissions
  overwrite earlier (higher-ranked) predictions. At 512 tokens this hit 40
  slots in N=14. It's a NumPy semantics bug hiding in a "model" evaluation.
- **Sampling instability:** top-20 Jaccard across T=0.7 draws is 0.20. The
  "prediction" is a distribution, and single-sample evaluation is a lottery.
  Ensembling/shrinkage (our Pillar I) is variance reduction, not intelligence.
- **Pretraining contamination:** if Replogle screens were in training data,
  "zero-shot" claims collapse. Nobody at Google has fully disclosed the corpus.
  This is the question that makes rooms go quiet.

---

## Part 2 — CellSim (our embedding-extracted cell simulator)

### 2.1 The claim, precisely

Frozen CellGemma token embeddings encode a gene-regulatory graph. Cosine
similarity (minus median baseline, top-k sparsified, spectrally capped at 0.8)
gives a contractive operator A. Knockdown response = fixed point difference:
ψ* = (I−A)⁻¹u, Δ = ψ*_KD − ψ*_ctrl. Executed in a purpose-built transformer
block with weights *solved* from A (residual/activation/norm cancellations),
trace-gated against NumPy at ~1e-7 before any biology is scored.

### 2.2 Numbers to have at your fingertips

- Held-out (fit/eval split): full-profile +0.599; **target-excluded +0.040
  unsigned, +0.167 PC1-signed** (the honest headline).
- Fair head-to-head (138 KD, 354 genes): CellSim +0.578 vs stock +0.352 vs
  mean shift +0.254 (full-profile). 8192-token paired subset: +0.351 vs +0.344
  at 512 — cap doesn't explain the gap.
- Controls: Gaussian/shuffled ≈ 0 target-excluded. Diagonal-only = +0.608
  full-profile (proves full-profile is target-dominated).
- Baselines that bound us: kNN-over-measured-deltas oracle +0.396 (uses other
  perturbations' data — not deployable zero-shot); cross-line data operator
  +0.078; co-expression operator +0.048.
- PC1-signed transfers: HepG2 +0.122, Jurkat +0.145, RPE1 +0.045 (CIs exclude 0).
- Panel: top-400 expressed K562 genes → 383 atomic-token genes. Ribosomal/
  translation-dominated. pooled2000 dilutes signal ~6×.

### 2.3 Concepts experts will use

- **Gene regulatory networks (GRNs):** directed signed graphs TF→target.
  DoRothEA is the curated consensus (ABC confidence levels). CellSim's operator
  is unsigned co-regulation magnitude — closer to a co-expression graph than a
  GRN. Saying "regulatory operator" invites "but where are the signs?" — answer:
  PC1 signing, +0.167, and external signs (DoRothEA/LLM) provably can't attach
  to this panel (0/6613 edges have both endpoints on-panel; only 3 TF sources).
- **Fixed point / contraction:** spectral norm < 1 ⇒ unique fixed point,
  geometric convergence. Biology justification: steady-state snapshots
  (Perturb-seq measures endpoints, not trajectories).
- **Embedding geometry:** distributional hypothesis ("words used in similar
  contexts are similar") applied to genes. Co-expressed/complex-member genes
  embed nearby. Family recovery 39% vs 6% base rate.
- **Target-excluded scoring:** removing the knocked-down gene itself. The
  single most important methodological point in the paper. Full-profile r is
  inflated by construction for every method.
- **Program-As-Weights / exact compilation:** weights *solved* from a spec,
  not trained. Trace gate = compiler correctness proof on random inputs.
  Distinguish from distillation/fine-tuning — no gradients anywhere.

### 2.4 Deep angles

- **The operator is a resolvent, i.e. a diffusion:** (I−A)⁻¹ = Σ A^k — the
  response is the sum over all walk lengths on the embedding graph. CellSim is
  graph diffusion with a spectral cap. Framing it this way connects to
  network-propagation literature (HotNet, GeneMANIA) experts respect.
- **Why unsigned works at all:** essential-gene knockdowns mostly *reduce*
  the whole co-regulated module (ribosome biogenesis shutdown). Magnitude
  propagation captures the dominant mode; signs matter for the residual.
- **PC1 as activator/repressor axis:** the dominant embedding direction
  correlates with up/down response polarity. Rank-1 signing s_i·s_j is a
  strong assumption — it's a selected variant, not the shipped default.
- **Identifiability ceiling:** designed operators (fit from data) overfit
  catastrophically at n=69 (fit +0.43, eval −0.10). The embedding prior *is*
  the identification. This is the deepest methodological lesson in the repo.
- **Contamination:** same question as CellGemma, sharper here because the
  claim is "weights encode regulation." Fame-stratification probe: flat by
  embedding norm (ρ=0.10), expression gradient confounded by effect size.

---

## Part 3 — ESM / ESMFold2 (Biohub's protein models)

### 3.1 The ESM lineage

- **ESM-1/2 (Meta, then Biohub):** masked-language models on protein sequences
  (UniRef clusters, up to 65M sequences for ESM2-650M). Token = amino acid
  (20 canonical + special). Trained by masking 15% of residues and predicting
  them — the model learns evolutionary/structural constraints implicitly.
  Embeddings encode structure: contact prediction from attention maps was the
  famous early result (ESM-1b attention ≈ contact map, zero-shot).
- **ESM-IF:** inverse folding — sequence given structure.
- **ESMFold (2022):** single-sequence structure prediction: ESM2 embeddings →
  folding trunk (invariant point attention, like AlphaFold2's structure module
  but without MSA). Minutes vs hours; slightly below AF2 on hard targets.
- **ESMFold2 (Biohub, 2026):** all-atom prediction (backbone + side chains),
  complexes (protein–protein, antibody–antigen), DNA/RNA, small-molecule
  ligands, modified residues. Optional MSA conditioning (full variant);
  **Fast variant = single-sequence, inference-optimized**. Cutoff2025 variants
  train on PDB structures up to June 30, 2025. Confidence heads (pLDDT, pTM,
  iPTM, PAE) retrained in 2.1 after disordered-region overconfidence (issue #434).

### 3.2 Concepts experts will use

- **pLDDT:** per-residue confidence (0–100), predicted lDDT-Cα. >90 high
  confidence, 70–90 confident, 50–70 low, <50 often disordered. **Not** a
  probability of correctness in any calibrated sense — and 2.1 exists because
  it was overconfident on disorder.
- **pTM / ipTM:** predicted TM-score (global fold confidence) / interface TM
  (complex confidence). TM-score: length-normalized structural similarity,
  0–1, >0.5 ≈ same fold.
- **PAE:** predicted aligned error — expected positional error matrix between
  residue pairs. Low PAE blocks = confidently positioned relative to each other.
- **Distogram:** predicted probability distribution over pairwise distances
  (bins). The direct ancestor of our PairwiseEnergy. AlphaFold2's distogram
  head is trained with cross-entropy against true distances.
- **MSA:** multiple sequence alignment — evolutionary covariation signal.
  Single-sequence models (ESMFold, ESMFold2-Fast) trade this for speed;
  ESM2's pretraining partially internalizes it.
- **Folding funnel / energy landscape:** Anfinsen: native state = global
  free-energy minimum. Levinthal's paradox resolved by funnel-shaped
  landscapes (biased search, not random sampling). Our ESM-Sim treats the
  distogram as defining exactly such a landscape.
- **Disorder:** ~30% of eukaryotic proteins contain intrinsically disordered
  regions — no single structure, ensembles instead. pLDDT < 50 often means
  disorder, not model failure. Experts will probe this.
- **RMSD / TM-score / lDDT:** structure comparison metrics. RMSD is
  length-sensitive and outlier-dominated; TM-score and lDDT are the robust
  standards. CASP is the blind benchmark.

### 3.3 Deep angles

- **Distogram → energy is the key move:** a discriminative head (predict
  distances) reinterpreted as a generative potential (define an energy).
  This is the same trick as energy-based models / Boltzmann machines:
  p(x) ∝ exp(−E(x)). Once you have E, mutations = ΔE, response = new minimum.
  Nobody at Biohub has framed ESMFold2 this way publicly — it's our contribution.
- **Cutoff2025 is a scientific gift:** post-June-2025 PDB structures are a
  genuinely uncontaminated test set. AlphaFold2's Sept-2021 cutoff played the
  same role for CASP14-era validation. We should exploit this explicitly.
- **Confidence ≠ accuracy:** pLDDT is a learned regressor on model outputs,
  trained on PDB structures. On novel folds/complexes it miscalibrates.
  The 2.1 retraining (issue #434) is evidence the Biohub team knows this.
- **Single-sequence vs MSA is a data-vs-compute tradeoff:** MSA = evolutionary
  database lookup at inference; single-sequence = amortized into weights.
  ESMFold2-Fast bets that scale internalizes the MSA. Testable: performance
  gap should shrink with model size.

---

## Part 4 — ESM-Sim (our extraction from ESMFold2)

### 4.1 The plan, precisely

1. **Extract** the distogram potential: PairwiseEnergy(bins, logits) from the
   frozen checkpoint's distogram head.
2. **Specify** (done, CPU): energy = Σ_ij −log p_ij(d_ij) with soft bin
   assignment; structure = local minimum via gradient descent; mutation
   response = re-minimization under perturbed potential → per-residue
   displacement vector.
3. **Compile** (next): the minimization dynamics into exact blocks behind the
   CellSim trace gate (linear + Hill saturation + mass-action decay).
4. **Validate** on measured structures: post-cutoff PDB held-out set;
   mutation displacements vs experimental ΔΔG / apo-holo conformational change.

### 4.2 Status (honest)

Specification + tests done (synthetic potentials). Checkpoint downloaded
(6 shards, ~25 GB). Ubiquitin extraction running. **No measured-structure
results yet.** The paper experiments are: (a) potential minimum vs crystal
structure (RMSD/TM), (b) mutation displacement vs experimental data,
(c) controls (shuffled residues, random potentials must fail).

### 4.3 Concepts to wield

- **ΔΔG:** mutation-induced folding free-energy change. >0 destabilizing.
  Experimental gold standard: ProThermDB / SKEMPI (binding). Computational
  predictors (FoldX, Rosetta ddG) are the incumbents we must beat or match.
- **Energy-based models:** E(x) defines p(x) ∝ exp(−E(x)/kT). Training =
  contrastive divergence / score matching. Our extraction is *post-hoc* EBM
  construction from a discriminative head — related to "energy-based
  reinterpretation" of classifiers (Grathwohl et al.).
- **Gradient descent = Langevin dynamics at T→0:** our minimizer is the
  zero-temperature limit. Finite-T sampling (Langevin) would give ensembles —
  the right object for disordered regions. Roadmap item.
- **Contact map vs distance map:** contacts are binary (Cβ < 8Å); distograms
  are full distributions. More information, smoother landscape.

### 4.4 Deep angles

- **The funnel is learned, not physics:** ESMFold2's distogram encodes
  PDB statistics, not a force field. Minimizing it finds *plausible* structures,
  not necessarily *physical* ones (no explicit electrostatics, no solvent).
  Experts will push here — concede and pivot: plausibility is what predictors
  optimize; physics is what MD force fields optimize; the gap is measurable.
- **Mutation response is the killer app:** structure prediction is solved-ish;
  *perturbation* response (what changes when I mutate this residue?) is not.
  That's exactly the CellSim move (knockdown response) transplanted to proteins.
- **Composition asymmetry (our VB finding):** CellGemma geometry predicts
  STRING complexes (AUROC 0.873) but ESM geometry doesn't predict knockdown
  co-regulation (+0.028). Information flows downhill from cell context to
  protein structure, not back. Why: CellGemma trained on *functional*
  co-variation (which includes complex membership); ESM trained on *sequence*
  covariation (which excludes regulatory context). This asymmetry is a thesis.

---

## Part 5 — Program-As-Weights (the unifying framework)

### 5.1 The contract

1. **Specification first:** NumPy reference defines the dynamics. No biology
   consulted.
2. **Compile exactly:** solve transformer-block weights from the spec
   (residual cancellation: store A−I; activation cancellation: constant GeLU
   slope divided out; norm cancellation: multiply RMS back). Hill terms via
   product gates + Newton-reciprocal quotient; mass-action via diagonal blocks.
3. **Trace gate:** replay random shocks, require rel. error < 1e-2 and
   corr > 0.99 (observed ~1e-7). Fail-closed: no gate, no biology.
4. **Only then, measured data.** Disagreement is attributable to the operator.

### 5.2 Concepts

- **Compilation vs training:** solved weights vs learned weights. The network
  is a *substrate*, not a *model*. Analogous to compiling C to assembly:
  correctness is checkable, semantics preserved by construction.
- **Dormant subspaces (Pillar II):** unused heads/channels in a trained model
  can host compiled computation without disturbing the host function —
  verified by ablation (r=0.999). But realized-vs-intended correlation was
  only ~0.19: compilation into a *live* network fights the residual stream.
  Purpose-built blocks (CellSim) don't have this problem.
- **iMatrix-style design:** specify desired I/O behavior, solve for the matrix
  under constraints (sparsity, spectral cap, curated entries). Our negative
  result: at n=69 measurements, designed operators overfit (eval −0.10 vs
  read +0.208). Design needs priors or 10× data. This is the honest boundary
  of the framework today.
- **Hardware mapping:** a compiled sparse contractive matrix is exactly what
  analog crossbars / energy-based substrates execute natively (fixed-point
  iteration = relaxation). The Biohub architecture proposal (chip mapping,
  response adapters, identity circuits) is this contract at hardware level.

### 5.3 The one-sentence version for any audience

"We don't train models; we *read programs out of frozen weights*, compile them
exactly, and prove — before touching biology — that the compiled program is
the program we specified."

---

## Part 6 — Questions you will be asked, and the deep answers

**"Isn't this just memorization of the training data?"** (CellSim/ESM-Sim)
The right question. Answers: (1) fame-stratification is flat by embedding norm;
(2) cross-line data operator (+0.078) < embedding operator (+0.167), so it's
not just measured co-regulation; (3) for ESM-Sim, Cutoff2025 gives a clean
post-cutoff test. But full separation needs training-data provenance. Concede
the boundary, show the probes.

**"Why should a linear operator beat a 4B-parameter generator?"**
Because the generator is evaluated on a task it wasn't optimized for
(single-sample text generation through a lossy decoder), and the operator is
evaluated on its native task (fixed-point response). Also: full-profile scores
are target-dominated for everyone; target-excluded, the margin is +0.167 vs
~0.35 full-profile stock — still a win, honestly framed.

**"What does pLDDT actually mean?"**
A learned confidence regressor, not a probability. 2.1 retrained it after
disorder overconfidence. Treat <50 as "disordered or hard," not "wrong."

**"Can this design drugs / predict patients?"**
Not yet, and say so. Current claims: measured-data prediction on panels,
zero-shot transfer across lines, 1000× cheaper inference. Clinical anything
requires prospective validation neither paper has. The neonatal-survival
framing is a *vision* for the architecture, clearly labeled as such.

**"What's actually new?"**
Three things: (1) embedding geometry as a *compilable* operator with a
fail-closed correctness gate — nobody else certifies before scoring;
(2) the target-excluded decomposition showing full-profile benchmarks are
target-dominated (diagonal-only = +0.608); (3) the asymmetry result —
cell-context geometry predicts protein complexes, protein geometry doesn't
predict cell responses. Each is defensible independently.

---

*Last updated: December 2026. Companion code: cellgemma-plus (public),
esmfold2-simulator (public), virtual-biology (private).*
