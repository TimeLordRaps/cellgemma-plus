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

**Definitions first.** A **ligand (L)** is any molecule that binds a target —
a drug, a metabolite, another protein. **P** is the protein (target).
**P·L** (also written PL or P:L) is the bound complex: protein and ligand
physically stuck together, non-covalently. The reaction

    P + L ⇌ PL

reads: free protein plus free ligand reversibly form the complex. The ⇌
arrow means both directions happen constantly — complexes form *and* fall
apart; equilibrium is when the rates balance, not when things stop.

**Kd (dissociation constant)** is defined from the E-row (equilibrium row)
of your RICE table:

    Kd = [P][L] / [PL]        (concentrations at equilibrium, molar units)

Small Kd = tight binding (E-row sits far left, mostly PL). Large Kd = weak
binding (mostly free P + L). Kd has units of concentration — it is literally
"the free-ligand concentration at which half the protein is bound." Check:
when [L]free = Kd, then [P][L]/[PL] = Kd ⇒ [P] = [PL] ⇒ exactly half bound.
That one sentence is the fastest way to sanity-check any Kd anyone quotes.

**Worked RICE example (the drill, done properly).** P + L ⇌ PL, Kd = 1e-9 M
(1 nM, a tight drug-like binder). Start: [P]tot = [L]tot = 1e-6 M (1 µM each),
no complex yet.

    RICE:        P        +   L        ⇌   PL
    Initial:     1e-6         1e-6          0
    Change:      −x           −x           +x
    Equilibrium: 1e-6−x       1e-6−x        x

Plug into Kd: (1e-6−x)² / x = 1e-9. Solve the quadratic:
x² − (2e-6 + 1e-9)x + 1e-12 = 0 → x ≈ 9.97e-7 M.
**Fraction bound** = x / [P]tot = 9.97e-7 / 1e-6 ≈ **99.7%**. So at 1 µM
with a 1 nM Kd, essentially everything is bound — because total ligand (1 µM)
is 1000× the Kd. The general lesson: fraction bound depends on [L] *relative
to* Kd, not on Kd alone. At [L]tot = 1 nM (= Kd), fraction bound ≈ 38%
(solve the same quadratic — ligand depletion matters at low concentrations,
which is why the simple "[L]/(Kd+[L])" formula assumes [L]free ≈ [L]tot,
valid only when ligand is in excess).

**ΔG connection.** ΔG°′ = −RT ln K_eq (for association, K_eq = 1/Kd).
Kd = 1 nM ⇒ K_eq = 1e9 ⇒ ΔG°′ = −(1.987e-3)(298)(ln 1e9) ≈ −12.3 kcal/mol.
Every 10× tighter Kd = 1.36 kcal/mol more favorable. **ΔΔG** (mutation
effect) = ΔG°′_mut − ΔG°′_wt = RT ln(Kd_mut/Kd_wt): a mutation that weakens
binding 10× costs +1.36 kcal/mol. When ESM-Sim eventually predicts mutation
effects, ΔΔG is the target quantity — and now you can derive it from a RICE
table, which is more than most ML people in the room can do.

**Expert vocabulary:** *affinity* (Kd, smaller = tighter), *association
constant* Ka = 1/Kd, *occupancy* (fraction bound), *stoichiometry* (1:1 here;
real systems: 2:1, cooperative Hill coefficient n>1 = sigmoidal binding curve),
*competitive inhibition* (another ligand competes for the same site — RICE
table with two equilibria sharing P).

### Bridge 2: AChem lab → pKa → charge states → salt bridges/H-bonds

**Definitions.** An **acid** donates H+; a **base** accepts H+. For HA ⇌ H+ + A−,
**Ka** = [H+][A−]/[HA] and **pKa** = −log10(Ka). Your AChem titration curve
plots pH vs base added; the **midpoint** (half-neutralization, [HA]=[A−]) is
exactly pH = pKa — that's not a coincidence, it's Henderson–Hasselbalch:
pH = pKa + log([A−]/[HA]), and at the midpoint the log term is 0.
**Buffer** = a solution resisting pH change near its pKa (both forms present
to absorb added H+ or OH−). Blood buffer: bicarbonate/carbonic acid, pKa 6.1,
operating at pH 7.4 (ratio ~20:1 — works because it's an *open* system, CO2
exhaled; a closed buffer at 20:1 would be nearly exhausted — good exam trap).

**The amino acid charge table (memorize this — it explains half of biochem):**

| Residue | Side chain | pKa | Charge at pH 7.4 | Role |
|---|---|---|---|---|
| Asp (D) | −CH2−COOH | ~3.9 | −1 (COO−) | acid/base catalysis, metal binding, salt bridges |
| Glu (E) | −CH2−CH2−COOH | ~4.3 | −1 (COO−) | same, one carbon longer (reach matters) |
| His (H) | imidazole ring | ~6.0 | ~10% +1 | **the** catalytic residue (see below) |
| Cys (C) | −CH2−SH | ~8.3 | ~0 (SH) | disulfides, covalent catalysis, metal sites |
| Tyr (Y) | phenol −OH | ~10 | 0 | H-bonding, phosphorylation site |
| Lys (K) | −(CH2)4−NH2 | ~10.5 | +1 (NH3+) | salt bridges, Schiff bases, ubiquitination |
| Arg (R) | guanidinium | ~12.5 | +1 (always) | strongest salt bridges, DNA binding |

**Why Asp/Glu matter so much ("why biology can function at all" — you're
right, and here's the mechanism).** Three reasons, in increasing depth:

1. **Charge at physiological pH.** pKa ~4 means at pH 7.4 they are >99.9%
   deprotonated: a guaranteed −1 charge, always on. Biology's negative
   charges are almost all Asp/Glu (plus phosphate backbones). Negative
   surface patches recruit positive partners (Lys/Arg-rich proteins, metal
   cations like Mg2+/Ca2+, positively charged drug molecules). Electrostatic
   steering: a −1 patch accelerates association of a +1 partner by orders of
   magnitude (diffusion-limited binding enhancement).
2. **They are general acid/base catalysts.** COO− can accept a proton (base);
   COOH can donate one (acid). In enzyme active sites, Asp/Glu/His triads
   shuttle protons during catalysis — e.g. the serine protease triad
   Asp102–His57–Ser195: Asp orients and polarizes His, His deprotonates Ser,
   Ser attacks the substrate carbonyl. Remove the Asp and catalysis dies
   (10^4–10^6× slower) even though the substrate still binds. This is the
   cleanest proof that *chemistry*, not just binding, is Asp/Glu's job.
3. **Metal coordination.** COO− oxygens chelate Mg2+, Ca2+, Zn2+, Fe2+/3+.
   ATP is biologically active as Mg-ATP (the Mg2+ shields phosphate charges);
   kinases position Asp/Glu carboxylates to coordinate the Mg2+ and the
   γ-phosphate simultaneously. DNA/RNA polymerases use two-metal-ion
   catalysis with Asp/Glu carboxylates holding both metals. No carboxylates,
  no phosphoryl transfer, no heredity chemistry.

**His vs Lys (the drill, answered).** Catalysis at pH 7.4 needs a residue
that can be protonated *and* deprotonated in the working range — i.e. pKa
near 7.4. His (pKa 6.0, environment-tunable to ~7) qualifies: at pH 7.4 it's
~4% protonated in water but active sites shift its pKa up, making it a
part-time acid/base. Lys (pKa 10.5) is *always* NH3+ at pH 7.4 — it can
donate a proton only by becoming neutral NH2, which costs ~4 kcal/mol uphill;
it cannot accept a proton at all (already full). Lys is a structural/electrostatic
residue (salt bridges, Schiff-base chemistry with aldehydes where the neutral
form is the reactive species — rare and special), not a general base. Rule:
**pKa near working pH ⇒ catalytic; pKa far ⇒ structural.**

**Salt bridge:** COO−···H3N+ (Asp/Glu with Lys/Arg) — an ionic H-bond pair.
Strength in water is modest (~0.5–1.5 kcal/mol net, because water competes
for both charges — your AChem solvation intuition), but *buried* salt bridges
are strong and specificity-determining. **pKa shift:** bury an Asp in a
hydrophobic core and you force a charge into a low-dielectric environment —
the titration midpoint moves up 2–4 units (the protein pays to keep it
protonated/neutral). Enzymes exploit this: a buried Asp with shifted pKa
becomes a *stronger* base when deprotonated. Environment rewrites the table —
that's the deep point experts make.

**Zwitterion:** a free amino acid at neutral pH carries NH3+ *and* COO−
simultaneously (net 0, but two charges). Inside a protein, the backbone
NH/CO are consumed by peptide bonds; only side chains titrate (table above)
plus the two termini.

### Bridge 3: MATLAB thermo modeling → free-energy landscapes → folding funnel

**Definitions.** A **free-energy landscape** is E as a function of *all*
degrees of freedom (for a protein: every bond angle, every coordinate).
**Conformation** = one point on the landscape. **Native state** = the global
minimum. **Anfinsen's dogma** (Nobel 1972): the amino-acid sequence alone
determines the native structure — all folding information is in the sequence,
given the environment (solvent, pH, temperature). **Levinthal's paradox:**
a 100-residue protein has ~10^300 possible conformations; random search
would take longer than the age of the universe, yet proteins fold in
milliseconds. Resolution: the landscape is *funneled* — biased downhill
toward the native state, so descent (not search) finds it. **Local minima**
= traps (misfolded states separated by barriers). **Molten globule** =
compact but unstructured intermediate (secondary structure formed, tertiary
packing loose). **Intrinsically disordered protein (IDP)** = no single
minimum; an ensemble of conformations is the functional state.

**Your MATLAB bridge, made precise.** When you modeled thermo problems in
MATLAB you did: define objective f(x), iterate x ← x − lr·∇f(x), check
convergence. That *is* gradient descent on a landscape. ESM-Sim's
`minimize_energy` is the identical loop with f = distogram energy and
x = 3D coordinates. Two expert refinements to know:
- **Langevin dynamics** = gradient descent + random thermal kicks
  (x ← x − lr·∇E + √(2·lr·kT)·noise). At T→0 it reduces to your MATLAB
  iteration; at finite T it samples the Boltzmann distribution
  p(x) ∝ exp(−E/kT) — ensembles instead of single minima. This is the
  roadmap from ESM-Sim v1 (minima) to v2 (ensembles, disorder-aware).
- **Barriers matter:** descent finds *a* minimum, not *the* minimum.
  Folding simulations worry about kinetic traps; structure predictors
  (ESMFold2) sidestep this by learning the funnel shape from PDB statistics.

**ΔΔG, precisely.** ΔG_fold = G_unfolded − G_folded (negative = stable).
ΔΔG_mut = ΔG_fold(mutant) − ΔG_fold(wt). Positive ΔΔG = destabilizing.
Typical values: most point mutations |ΔΔG| < 2 kcal/mol; >3 kcal/mol usually
unfolds the protein. Experimental source: ProThermDB (folding), SKEMPI
(binding). Computational incumbents: FoldX, Rosetta ddG — physics-based,
slow, ~1 kcal/mol accuracy. ESM-Sim's bet: a learned potential (distogram)
minimized twice (wt, mut) gives ΔΔG from minimum-depth difference, fast.

*Review drill (answered): (a) two-state folder — one deep narrow minimum,
high barrier to unfolded ensemble. (b) molten globule — broad shallow basin,
secondary structure without fixed tertiary packing. (c) IDP — flat landscape,
no dominant minimum; function lives in the ensemble. Only (a) has a single
deep minimum — which is why structure predictors work on (a), struggle on
(b), and should predict disorder on (c) (pLDDT < 50 is the tell).*

### Bridge 4: Basic lab bench → spectroscopy → structure validation

**Definitions.** **Spectroscopy** = measuring light absorption/emission to
infer structure/composition. Your AChem UV-Vis (Beer–Lambert: A = εbc) is the
same idea scaled up. The four structure methods, in the order experts rank
their evidence:

- **X-ray crystallography:** X-rays diffract off a protein *crystal*; the
  diffraction pattern inverts (Fourier transform) to an electron-density map;
  atoms are placed into density. **Resolution** (Å) = smallest resolvable
  feature: 1.5 Å = individual atoms clear, waters visible; 2.5 Å = backbone
  confident, some side chains ambiguous; 3.5 Å = fold trace only. **R-free**
  = cross-validation residual (held-out reflections) — crystallography's own
  fit/eval split; R-free ≪ R-work gap means overfitting. Requires crystals —
  membrane proteins and flexible complexes resist.
- **Cryo-EM:** plunge-freeze particles in ice, image thousands, average
  computationally (single-particle analysis). No crystals. Resolution race
  since 2013 ("resolution revolution"); flexible regions blur out (they move
  between particles and average away — disorder is *invisible*, not absent).
- **NMR:** solution-state, no crystals, gives dynamics + ensembles, but size
  limit ~30–40 kDa practical. Chemical shifts report local environment —
  your spectroscopy intuition, per-atom.
- **Circular dichroism (CD):** UV absorption difference for left/right
  circularly polarized light → secondary-structure fractions (α-helix has a
  signature double minimum at 208/222 nm). Low resolution, high throughput —
  the "quick check" before committing to a structure method.

**Bridge to ESM-Sim validation.** Every "measured structure" is one of these,
deposited in the **PDB** (Protein Data Bank) with method + resolution +
R-free metadata. **Post-cutoff held-out set** = PDB entries deposited after
June 30, 2025 — ESMFold2-Cutoff2025 trained on structures up to that date, so
later entries are uncontaminated test cases (the structural analog of our
CellSim fit/eval split, enforced by time instead of by us).
*Review drill (answered): 3.5 Å cryo-EM of a flexible complex — trust the
backbone trace and domain placement; distrust side-chain rotamers, waters,
and any flexible-region conformation (averaged away). If the paper shows
atomic detail in a flexible loop at 3.5 Å, be suspicious.*

### Bridge 5: COSMOS nano → self-assembly → protein folding → chip mapping

**Definitions.** **Self-assembly:** components organize into ordered
structures through weak interactions alone (H-bonds, van der Waals,
hydrophobic effect) — no external template. Examples from your COSMOS
toolkit: micelles (surfactants above the critical micelle concentration),
DNA origami (programmed base-pairing folds a scaffold strand into shapes),
block-copolymer phase separation. **Surface-to-volume scaling:** for a
sphere, surface/volume = 3/r — halve the radius, double the surface fraction.
At 5 nm most atoms *are* surface atoms. **Bottom-up fabrication:** build from
molecules up (self-assembly, synthesis). **Top-down:** carve from bulk down
(lithography). **Hydrophobic effect:** nonpolar surfaces in water force
ordered water shells (low entropy); burying them frees the water (ΔS > 0) —
the dominant driver of both micelle formation *and* protein folding.

**Bridge 1 — folding is self-assembly with a program.** A protein is a
self-assembling polymer whose assembly instructions are its sequence
(Anfinsen). Same thermodynamics as your nano systems: weak interactions,
cooperatively summed, select one structure. The difference is evolved vs
designed sequences — which is why ESMFold2 can *learn* the assembly rules
from PDB statistics.

**Bridge 2 — chip mapping is bottom-up + top-down.** The architecture
proposal: programmable tiles (bottom-up, self-assembled or synthesized
substrates) with top-down addressing (which tile executes which cell-type
simulator). One sentence for reviewers: *"Bottom-up programmable tiles with
top-down addressing — self-assembly provides the substrate, lithography
provides the routing."* That sentence is credible precisely because of COSMOS.

**Bridge 3 — scaling laws.** Why does a 5 nm particle melt below bulk?
Surface atoms have fewer neighbors → less cohesive energy per atom → the
solid is destabilized proportionally to surface fraction. Our pooled2000
result is the same shape of observation in data space: widening the panel
400→2000 dilutes target-excluded signal ~6× because coherent signal lives
in the high-expression "surface" layer and the added "bulk" genes contribute
noise faster than signal. Frame results as scaling laws and both nano and
ML reviewers recognize the pattern.

*Review drill (answered): 5 nm particle melting-point depression —
under-coordinated surface atoms, cohesive energy per atom drops with surface
fraction (∝1/r), so less thermal energy needed to disorder the solid.
Gibbs–Thomson effect. Same 1/r logic as surface/volume.*

### Bridge 6: CS/AI → transformers → embeddings → CellSim/ESM-Sim

**Definitions.** **Distributional hypothesis** (Firth, 1957): "you shall know
a word by the company it keeps" — meaning is encoded in co-occurrence
statistics. **Embedding:** a learned vector per token such that tokens used
in similar contexts land nearby (cosine similarity ≈ relatedness).
**Masked language modeling (MLM):** hide 15% of tokens, predict them from
context (BERT; ESM for proteins). The model can only succeed by learning the
constraints of the domain — grammar for text, physics/evolution for proteins.
**Distogram:** a head outputting, for every residue pair, a probability
distribution over distance bins. **Energy-based model (EBM):**
p(x) ∝ exp(−E(x)/kT) — define an energy, get a probability distribution;
sampling/minimization replaces direct prediction. **Contraction:** a map
with Lipschitz constant < 1 (for linear A: spectral norm ‖A‖₂ < 1); Banach's
theorem guarantees a unique fixed point and geometric convergence from any
start — your MATLAB iteration, with a proof attached.

**Bridge.** CellSim: embedding cosine → graph → diffusion (resolvent
(I−A)⁻¹ = ΣA^k, all walk lengths summed) → fixed-point response. ESM-Sim:
distogram head → pairwise energy → minimization → mutation response. Both
are *post-hoc reinterpretations* of frozen heads as dynamical objects —
the EBM move applied to discriminative outputs. Program-As-Weights is the
discipline that keeps the reinterpretation honest: spec first, compile
exactly, gate, then biology.

*Review drill (answered): "Genes that work together are used together in
the training data, so the model places them nearby — proximity is a learned
co-occurrence statistic." If they push ("isn't that just correlation?"):
yes — and the paper's contribution is showing the correlation, compiled
exactly and controlled properly, predicts held-out perturbation responses
better than the generator that learned it.*

### Bridge 7: Lab safety/bench → Perturb-seq → what "measured" means

**Definitions.** **Perturb-seq:** pooled CRISPR screen where each cell gets
one guide RNA (its perturbation) plus a single-cell RNA-seq readout (its
response) — millions of (intervention, response) pairs from one experiment.
**Guide efficacy:** guides vary in knockdown strength (sequence-dependent);
a weak guide looks like a weak phenotype — a confounder handled by using
multiple guides per gene and aggregating. **MOI** (multiplicity of
infection): average guides per cell; MOI ≪ 1 ensures one perturbation per
cell (Poisson statistics — your probability toolkit). **Pseudobulk:**
average cells sharing a condition into one profile — kills dropout noise
(single cells are 70–90% zeros) at the cost of heterogeneity.
**Batch effect:** systematic offsets by lab/day/library prep — handled by
controls *within* each batch (your bench instinct: never compare across
uncontrolled runs). **Positive control:** a condition that must produce a
known effect (e.g. knockdown of an essential gene must reduce its own
mRNA) — validates the assay ran correctly.

**Bridge.** Perturb-seq is your bench experiment parallelized: each cell is
a reaction vessel with a barcode (the guide). "Measured Δ" = perturbed
pseudobulk − control pseudobulk. Our target-excluded metric exists because
the target gene is the *positive control coordinate*: it goes down by
construction in every method (diagonal-only operator scores +0.608
full-profile), so including it inflates every score and hides the actual
downstream-response claim. Same logic as excluding your blank from a
calibration curve's R².

*Review drill (answered): paper reports r=0.9 full-profile. Ask: "What's
the target-excluded score, and what does a diagonal-only predictor score?"
If they can't answer, the 0.9 is the positive control talking.*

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
