"""Molecular quantum chemistry active-space MPS prototype via RDKit, PySCF, and Qiskit Aer.

This module implements an experimental frontier-orbital active-space quantum solver:
  SMILES -> RDKit 3D conformer -> PySCF SCF + CASCI(h1e, h2e, ecore)
         -> exact Jordan-Wigner qubit Hamiltonian -> particle/spin-conserving UCCSD ansatz
         -> Qiskit Aer Matrix Product State (MPS) solver with bond dimension chi.

All chemical energies are validated against exact PySCF FCI diagonalization in the same
active space. Note the scientific boundary: minimal gas-phase STO-3G active-space
energies provide molecular reactivity/correlation descriptors and supramolecular binding
trends, not standalone cellular pharmacokinetic or Perturb-seq toxicity predictions.
"""

from __future__ import annotations

import functools
import time
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .types import SmallMoleculePerturbation

HARTREE_TO_KCAL_MOL = 627.5094740631
HARTREE_TO_EV = 27.211386245988

_COVALENT_SMARTS_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("michael_acceptor", "[CX3;H2,H1:1]=[CX3:2]-[$([CX3](=[OX1])),$([CX2]#[NX1]),$([SX4](=[OX1])(=[OX1])),$([NX3+](=O)[O-])]", "addition"),
    ("alkyne_michael", "[CX2;H1,H0:1]#[CX2:2]-[$([CX3](=[OX1])),$([SX4](=[OX1])(=[OX1]))]", "alkyne_addition"),
    ("haloacetamide_sn2", "[CX4;H2,H1:1]([Cl,Br,I:2])-[CX3](=[OX1])", "substitution"),
    ("isatin_carbonyl", "[CX3:1](=[OX1:2])-[CX3](=[OX1])-[#7]", "addition_ox"),
    ("snar_halide", "[c:1]([F,Cl,Br:2]):[n]", "substitution"),
    ("nitrile", "[CX2:1]#[NX1:2]", "addition_n"),
)

_NONCOVALENT_SMARTS_SPECS: Tuple[Tuple[str, str], ...] = (
    ("hbond_carbonyl", "[CX3:1]=[OX1]"),
    ("hbond_heteroatom", "[#7,#8,#16;H2,H1,H0;!$([n+]):1]"),
)


def _require_chem_deps() -> Tuple[Any, ...]:
    """Import optional quantum chemistry dependencies with actionable error guidance."""
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
        from pyscf import ao2mo, fci, gto, mcscf, scf
        from qiskit import QuantumCircuit, transpile
        from qiskit.circuit import ParameterVector
        from qiskit.circuit.library import PauliEvolutionGate
        from qiskit.quantum_info import SparsePauliOp
        from qiskit_aer import AerSimulator
        from scipy.optimize import minimize
    except ImportError as exc:
        raise ImportError(
            "Molecular MPS chemistry requires optional [chem] dependencies "
            "(rdkit, pyscf, qiskit, qiskit-aer, scipy). Install with: pip install -e \".[chem]\""
        ) from exc
    return (
        Chem,
        AllChem,
        Descriptors,
        rdMolDescriptors,
        ao2mo,
        fci,
        gto,
        mcscf,
        scf,
        QuantumCircuit,
        transpile,
        ParameterVector,
        PauliEvolutionGate,
        SparsePauliOp,
        AerSimulator,
        minimize,
    )


@dataclass(frozen=True)
class PreparedGeometry:
    """Validated 3D molecular geometry built cleanly from SMILES."""

    smiles: str
    canonical_smiles: str
    n_atoms: int
    n_heavy_atoms: int
    n_electrons: int
    charge: int
    spin: int
    multiplicity: int
    atom_symbols: Tuple[str, ...]
    coords_angstrom: np.ndarray
    molecular_weight_g_mol: float
    force_field: str
    rdkit_descriptors: Dict[str, float]

    def to_pyscf_atom_spec(self) -> str:
        lines = []
        for sym, xyz in zip(self.atom_symbols, self.coords_angstrom):
            lines.append(f"{sym} {float(xyz[0]):.8f} {float(xyz[1]):.8f} {float(xyz[2]):.8f}")
        return "; ".join(lines)


@dataclass(frozen=True)
class ActiveSpaceHamiltonian:
    """Exact second-quantized frontier active space and Jordan-Wigner qubit operators."""

    ncas: int
    nelecas: Tuple[int, int]
    n_qubits: int
    basis: str
    ecore_ha: float
    e_hf_ha: float
    e_fci_ha: float
    homo_lumo_gap_ha: float
    dipole_debye: float
    cas_mo_indices: Tuple[int, ...]
    h1e: np.ndarray
    h2e_4index: np.ndarray
    qubit_hamiltonian: Any
    n_pauli_terms: int
    n_alpha_operator: Any
    n_beta_operator: Any
    number_operator: Any
    sz_operator: Any
    natural_occupations: Tuple[float, ...]
    active_space_entropy: float
    mulliken_charges: Tuple[float, ...]
    homo_ha: float = 0.0
    lumo_ha: float = 0.0
    electrophilicity_omega_ha: float = 0.0
    atom_lumo_weights: Tuple[float, ...] = ()


@dataclass(frozen=True)
class ReactiveSiteMatch:
    """Identified covalent warhead or noncovalent pocket interaction site on a SMILES graph."""

    canonical_smiles: str
    mechanism: str
    electrophile_atom_idx: int
    leaving_atom_idx: Optional[int]
    partner_atom_idx: Optional[int]
    is_covalent: bool


@dataclass(frozen=True)
class MpsChemistryResult:
    """Ground-state MPS active-space result verified against FCI and conserved charges."""

    canonical_smiles: str
    basis: str
    ncas: int
    nelecas: Tuple[int, int]
    n_qubits: int
    bond_dimension: int
    n_pauli_terms: int
    e_hf_ha: float
    e_mps_ha: float
    e_fci_ha: float
    correlation_energy_ha: float
    fci_error_ha: float
    homo_lumo_gap_ha: float
    dipole_debye: float
    active_space_entropy: float
    expectation_num_electrons: float
    expectation_sz: float
    max_n_error: float
    max_sz_error: float
    n_vqe_evals: int
    wall_time_s: float
    parameter_count: int
    note: str


@dataclass(frozen=True)
class DrugPairInteractionResult:
    """Gas-phase supramolecular drug-drug or electrophile-nucleophile interaction metrics."""

    smiles_a: str
    smiles_b: str
    actual_min_distance_angstrom: float
    basis: str
    ncas: int
    nelecas: Tuple[int, int]
    chi: int
    e_a_hf_ha: float
    e_b_hf_ha: float
    e_complex_hf_ha: float
    e_a_mps_ha: float
    e_b_mps_ha: float
    e_complex_mps_ha: float
    e_a_fci_ha: float
    e_b_fci_ha: float
    e_complex_fci_ha: float
    interaction_hf_kcal_mol: float
    interaction_mps_kcal_mol: float
    interaction_fci_kcal_mol: float
    correlation_interaction_mps_kcal_mol: float
    mps_vs_fci_interaction_error_kcal_mol: float
    charge_transfer_a_to_b_e: float
    note: str
    cross_frontier_gap_ev: float = 0.0
    donor_to_acceptor_ct_e: float = 0.0
    entropy_shift: float = 0.0
    site_aligned: bool = False


@dataclass(frozen=True)
class CovalentWarheadResult:
    """Electrophilic warhead reactivity, thiolate encounter, and covalent C-S adduct MPS energies."""

    warhead_smiles: str
    mechanism: str
    electrophile_atom_idx: int
    basis: str
    ncas: int
    nelecas: Tuple[int, int]
    chi: int
    homo_ev: float
    lumo_ev: float
    homo_lumo_gap_ev: float
    electrophilicity_omega_ev: float
    electrophile_mulliken_charge_e: float
    electrophile_lumo_weight: float
    warhead_entropy: float
    site_separation_angstrom: float
    encounter_hf_kcal_mol: float
    encounter_mps_kcal_mol: float
    encounter_fci_kcal_mol: float
    charge_transfer_thiolate_to_warhead_e: float
    encounter_entropy_shift: float
    adduct_smiles: Optional[str]
    leaving_ion_smiles: Optional[str]
    adduct_rxn_hf_kcal_mol: Optional[float]
    adduct_rxn_mps_kcal_mol: Optional[float]
    adduct_rxn_fci_kcal_mol: Optional[float]
    carbanion_smiles: Optional[str]
    carbanion_rxn_hf_kcal_mol: Optional[float]
    carbanion_rxn_mps_kcal_mol: Optional[float]
    carbanion_rxn_fci_kcal_mol: Optional[float]
    max_fci_error_ha: float
    wall_time_s: float
    note: str


def prepare_3d_geometry_from_smiles(
    smiles: str,
    *,
    charge: Optional[int] = None,
    spin: int = 0,
    seed: int = 42,
) -> PreparedGeometry:
    """Sanitize a single-component SMILES string and generate an optimized 3D geometry."""
    (Chem, AllChem, Descriptors, rdMolDescriptors, *_) = _require_chem_deps()
    raw = str(smiles or "").strip()
    if not raw:
        raise ValueError("SMILES string must be non-empty")

    mol0 = Chem.MolFromSmiles(raw)
    if mol0 is None:
        raise ValueError(f"Invalid SMILES string: {smiles!r}")
    if len(Chem.GetMolFrags(mol0)) != 1:
        raise ValueError(
            f"Multi-fragment or salt SMILES {smiles!r} rejected; provide a single neutral/ionic molecule"
        )

    canonical = Chem.MolToSmiles(mol0, isomericSmiles=True)
    eff_charge = int(Chem.GetFormalCharge(mol0)) if charge is None else int(charge)
    eff_spin = int(spin)
    if eff_spin < 0:
        raise ValueError(f"spin (2S = N_alpha - N_beta) must be >= 0, got {eff_spin}")

    mol_h = Chem.AddHs(mol0)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    embed_rc = AllChem.EmbedMolecule(mol_h, params)
    if embed_rc != 0:
        params.useRandomCoords = True
        embed_rc = AllChem.EmbedMolecule(mol_h, params)
    if embed_rc != 0:
        raise RuntimeError(f"RDKit 3D conformer embedding failed for SMILES {smiles!r}")

    if AllChem.MMFFHasAllMoleculeParams(mol_h):
        AllChem.MMFFOptimizeMolecule(mol_h, maxIters=400)
        ff_name = "MMFF94"
    else:
        opt_rc = AllChem.UFFOptimizeMolecule(mol_h, maxIters=400)
        if opt_rc < 0:
            raise RuntimeError(f"Neither MMFF94 nor UFF forcefield supports {smiles!r}")
        ff_name = "UFF"

    conf = mol_h.GetConformer()
    symbols = tuple(atom.GetSymbol() for atom in mol_h.GetAtoms())
    coords = np.array(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(mol_h.GetNumAtoms())],
        dtype=np.float64,
    )
    coords.setflags(write=False)

    z_total = sum(int(atom.GetAtomicNum()) for atom in mol_h.GetAtoms())
    n_electrons = z_total - eff_charge
    if n_electrons <= 0:
        raise ValueError(f"Molecule {smiles!r} has non-positive electron count {n_electrons}")
    if (n_electrons - eff_spin) % 2 != 0:
        raise ValueError(
            f"Parity mismatch for {smiles!r}: n_electrons={n_electrons} cannot have spin 2S={eff_spin}"
        )

    rdkit_desc = {
        "tpsa_a2": float(rdMolDescriptors.CalcTPSA(mol0)),
        "clogp": float(Descriptors.MolLogP(mol0)),
        "hbd": float(rdMolDescriptors.CalcNumHBD(mol0)),
        "hba": float(rdMolDescriptors.CalcNumHBA(mol0)),
        "rotatable_bonds": float(rdMolDescriptors.CalcNumRotatableBonds(mol0)),
    }

    return PreparedGeometry(
        smiles=raw,
        canonical_smiles=canonical,
        n_atoms=int(mol_h.GetNumAtoms()),
        n_heavy_atoms=int(mol0.GetNumHeavyAtoms()),
        n_electrons=int(n_electrons),
        charge=eff_charge,
        spin=eff_spin,
        multiplicity=eff_spin + 1,
        atom_symbols=symbols,
        coords_angstrom=coords,
        molecular_weight_g_mol=float(Descriptors.MolWt(mol0)),
        force_field=ff_name,
        rdkit_descriptors=rdkit_desc,
    )


def _fermion_ladder_operators(n_qubits: int) -> Tuple[List[Any], List[Any]]:
    """Build exact Jordan-Wigner annihilation and creation SparsePauliOps."""
    (*_, SparsePauliOp, _, _) = _require_chem_deps()
    a_ops: List[Any] = []
    adag_ops: List[Any] = []
    for k in range(n_qubits):
        zx = ["I"] * n_qubits
        zy = ["I"] * n_qubits
        for m in range(k):
            zx[n_qubits - 1 - m] = "Z"
            zy[n_qubits - 1 - m] = "Z"
        zx[n_qubits - 1 - k] = "X"
        zy[n_qubits - 1 - k] = "Y"
        px = "".join(zx)
        py = "".join(zy)
        a_ops.append(SparsePauliOp([px, py], coeffs=[0.5, 0.5j]))
        adag_ops.append(SparsePauliOp([px, py], coeffs=[0.5, -0.5j]))
    return a_ops, adag_ops


def build_jw_hamiltonian(
    ecore_ha: float,
    h1e: np.ndarray,
    h2e_4index: np.ndarray,
    *,
    coeff_tol: float = 1e-12,
) -> Tuple[Any, Any, Any, Any, Any]:
    """Map spatial active-space integrals (h1e, 4-index h2e) to interleaved spin-orbital qubits."""
    (*_, SparsePauliOp, _, _) = _require_chem_deps()
    ncas = int(h1e.shape[0])
    if h2e_4index.shape != (ncas, ncas, ncas, ncas):
        raise ValueError(f"Expected 4-index ERI shape {(ncas,)*4}, got {h2e_4index.shape}")

    n_qubits = 2 * ncas
    a_ops, adag_ops = _fermion_ladder_operators(n_qubits)
    terms: List[Any] = [SparsePauliOp("I" * n_qubits, coeffs=[float(ecore_ha)])]

    for p, q in np.argwhere(np.abs(h1e) > coeff_tol):
        val = float(h1e[int(p), int(q)])
        for sig in (0, 1):
            terms.append(val * (adag_ops[2 * int(p) + sig] @ a_ops[2 * int(q) + sig]))

    for p, q, r, s in np.argwhere(np.abs(h2e_4index) > 2.0 * coeff_tol):
        val = 0.5 * float(h2e_4index[int(p), int(q), int(r), int(s)])
        pi, qi, ri, si = int(p), int(q), int(r), int(s)
        for sig in (0, 1):
            for tau in (0, 1):
                if 2 * pi + sig == 2 * ri + tau or 2 * si + tau == 2 * qi + sig:
                    continue
                terms.append(
                    val * (adag_ops[2 * pi + sig] @ adag_ops[2 * ri + tau] @ a_ops[2 * si + tau] @ a_ops[2 * qi + sig])
                )

    h_op = sum(terms).simplify(atol=coeff_tol)
    imag_max = float(np.max(np.abs(np.asarray(h_op.coeffs).imag))) if len(h_op) else 0.0
    if imag_max > 1e-8:
        raise RuntimeError(f"Non-Hermitian imaginary residual {imag_max:.2e} in JW Hamiltonian")
    h_op = SparsePauliOp(h_op.paulis, np.real(h_op.coeffs).astype(np.float64)).simplify(atol=coeff_tol)

    n_alpha = sum(adag_ops[2 * p] @ a_ops[2 * p] for p in range(ncas)).simplify(atol=coeff_tol)
    n_beta = sum(adag_ops[2 * p + 1] @ a_ops[2 * p + 1] for p in range(ncas)).simplify(atol=coeff_tol)
    n_op = (n_alpha + n_beta).simplify(atol=coeff_tol)
    sz_op = (0.5 * (n_alpha - n_beta)).simplify(atol=coeff_tol)
    n_alpha = SparsePauliOp(n_alpha.paulis, np.real(n_alpha.coeffs).astype(np.float64)).simplify(atol=coeff_tol)
    n_beta = SparsePauliOp(n_beta.paulis, np.real(n_beta.coeffs).astype(np.float64)).simplify(atol=coeff_tol)
    n_op = SparsePauliOp(n_op.paulis, np.real(n_op.coeffs).astype(np.float64)).simplify(atol=coeff_tol)
    sz_op = SparsePauliOp(sz_op.paulis, np.real(sz_op.coeffs).astype(np.float64)).simplify(atol=coeff_tol)
    return h_op, n_alpha, n_beta, n_op, sz_op


def _compute_scf_and_cas_from_pyscf(
    atom_spec: str,
    *,
    charge: int,
    spin: int,
    basis: str,
    ncas: int,
    nelecas: Tuple[int, int],
) -> Tuple[ActiveSpaceHamiltonian, np.ndarray]:
    """Run PySCF SCF + frontier CASCI + exact FCI and construct Jordan-Wigner operators."""
    (*_, ao2mo, fci, gto, mcscf, scf, _, _, _, _, _, _, _) = _require_chem_deps()
    pmol = gto.M(atom=atom_spec, charge=int(charge), spin=int(spin), basis=str(basis), verbose=0)
    mf = scf.RHF(pmol) if spin == 0 else scf.ROHF(pmol)
    mf.conv_tol = 1e-10
    mf.kernel()
    if not mf.converged:
        mf = mf.newton().run()
    if not mf.converged:
        raise RuntimeError(f"PySCF SCF failed to converge for basis={basis!r}")

    nao = int(pmol.nao_nr())
    na_tot = (pmol.nelectron + spin) // 2
    nb_tot = (pmol.nelectron - spin) // 2
    na_cas, nb_cas = int(nelecas[0]), int(nelecas[1])
    if ncas < 2 or ncas > nao:
        raise ValueError(f"ncas={ncas} out of range [2, {nao}] for basis={basis!r}")
    if na_cas > na_tot or nb_cas > nb_tot or (ncas - na_cas) > (nao - na_tot):
        raise ValueError(
            f"Active electrons nelecas={nelecas} in ncas={ncas} incompatible with total "
            f"(n_alpha={na_tot}, n_beta={nb_tot}, n_mo={nao})"
        )

    cas = mcscf.CASCI(mf, ncas, (na_cas, nb_cas))
    cas.fcisolver.conv_tol = 1e-11
    e_fci_tot, _e_cas, ci_vec, _, _ = cas.kernel()
    h1e, ecore = cas.get_h1eff()
    h2e_4idx = ao2mo.restore(1, cas.get_h2eff(), ncas)

    dm1 = fci.direct_spin1.make_rdm1(ci_vec, ncas, (na_cas, nb_cas))
    nat_occ = np.clip(np.linalg.eigvalsh(dm1)[::-1], 0.0, 2.0)
    p_occ = np.clip(nat_occ / 2.0, 1e-12, 1.0 - 1e-12)
    entropy = float(-np.sum(p_occ * np.log(p_occ) + (1.0 - p_occ) * np.log(1.0 - p_occ)))

    mo_energies = np.asarray(mf.mo_energy[0] if isinstance(mf.mo_energy, tuple) else mf.mo_energy, dtype=np.float64)
    mo_coeffs = np.asarray(mf.mo_coeff[0] if isinstance(mf.mo_coeff, tuple) else mf.mo_coeff, dtype=np.float64)
    homo_idx = max(0, na_tot - 1)
    lumo_idx = min(len(mo_energies) - 1, na_tot)
    homo_ha = float(mo_energies[homo_idx])
    lumo_ha = float(mo_energies[lumo_idx]) if lumo_idx > homo_idx else homo_ha
    homo_lumo_gap = float(lumo_ha - homo_ha) if lumo_idx > homo_idx else 0.0
    mu_ha = 0.5 * (homo_ha + lumo_ha)
    eta_ha = max(1e-6, homo_lumo_gap)
    omega_ha = float((mu_ha ** 2) / (2.0 * eta_ha)) if homo_lumo_gap > 0.0 else 0.0

    c_lumo = mo_coeffs[:, lumo_idx]
    s_ao = np.asarray(mf.get_ovlp(), dtype=np.float64)
    w_ao = c_lumo * (s_ao @ c_lumo)
    atom_lumo_weights = tuple(
        float(np.sum(w_ao[int(p0) : int(p1)])) for _, _, p0, p1 in pmol.aoslice_by_atom()
    )

    dipole_debye = float(np.linalg.norm(mf.dip_moment(unit="Debye", verbose=0)))
    _, mul_chg = mf.mulliken_pop(verbose=0)
    mulliken_tuple = tuple(float(q) for q in np.asarray(mul_chg, dtype=np.float64))

    h_op, na_op, nb_op, n_op, sz_op = build_jw_hamiltonian(float(ecore), h1e, h2e_4idx)
    ncore = int(cas.ncore) if np.ndim(cas.ncore) == 0 else int(cas.ncore[0])
    cas_obj = ActiveSpaceHamiltonian(
        ncas=int(ncas),
        nelecas=(na_cas, nb_cas),
        n_qubits=2 * int(ncas),
        basis=str(basis),
        ecore_ha=float(ecore),
        e_hf_ha=float(mf.e_tot),
        e_fci_ha=float(e_fci_tot),
        homo_lumo_gap_ha=homo_lumo_gap,
        dipole_debye=dipole_debye,
        cas_mo_indices=tuple(range(ncore, ncore + int(ncas))),
        h1e=np.asarray(h1e, dtype=np.float64),
        h2e_4index=np.asarray(h2e_4idx, dtype=np.float64),
        qubit_hamiltonian=h_op,
        n_pauli_terms=int(len(h_op)),
        n_alpha_operator=na_op,
        n_beta_operator=nb_op,
        number_operator=n_op,
        sz_operator=sz_op,
        natural_occupations=tuple(float(v) for v in nat_occ),
        active_space_entropy=entropy,
        mulliken_charges=mulliken_tuple,
        homo_ha=homo_ha,
        lumo_ha=lumo_ha,
        electrophilicity_omega_ha=omega_ha,
        atom_lumo_weights=atom_lumo_weights,
    )
    return cas_obj, np.asarray(mul_chg, dtype=np.float64)


def extract_frontier_cas_hamiltonian(
    geometry: PreparedGeometry,
    *,
    basis: str = "sto-3g",
    ncas: int = 4,
    nelecas: Tuple[int, int] = (2, 2),
) -> ActiveSpaceHamiltonian:
    """Compute PySCF SCF + frontier CASCI(ncas, nelecas) + Jordan-Wigner operators."""
    cas_obj, _ = _compute_scf_and_cas_from_pyscf(
        geometry.to_pyscf_atom_spec(),
        charge=geometry.charge,
        spin=geometry.spin,
        basis=basis,
        ncas=ncas,
        nelecas=nelecas,
    )
    return cas_obj


def _build_spin_conserving_ucc_pool(ncas: int, nelecas: Tuple[int, int]) -> List[Any]:
    """Construct complete symmetry-unique particle/spin-conserving UCCSD generators."""
    (*_, SparsePauliOp, _, _) = _require_chem_deps()
    nq = 2 * ncas
    a_ops, ad_ops = _fermion_ladder_operators(nq)
    na, nb = int(nelecas[0]), int(nelecas[1])
    occ_a, vir_a = list(range(na)), list(range(na, ncas))
    occ_b, vir_b = list(range(nb)), list(range(nb, ncas))

    gens: List[Any] = []
    # 1. Spin-adapted single excitations (or separate alpha/beta when open-shell)
    if na == nb:
        for i in occ_a:
            for a in vir_a:
                op = (ad_ops[2 * a] @ a_ops[2 * i]) + (ad_ops[2 * a + 1] @ a_ops[2 * i + 1])
                g_s = (0.5j * (op - op.adjoint())).simplify(atol=1e-12)
                if len(g_s) > 0:
                    gens.append(g_s)
    else:
        for occ, vir, sig in ((occ_a, vir_a, 0), (occ_b, vir_b, 1)):
            for i in occ:
                for a in vir:
                    op = ad_ops[2 * a + sig] @ a_ops[2 * i + sig]
                    g_s = (0.5j * (op - op.adjoint())).simplify(atol=1e-12)
                    if len(g_s) > 0:
                        gens.append(g_s)

    # 2. Paired closed-shell double excitations (i_a, i_b) -> (a_a, a_b)
    common_occ = [i for i in occ_a if i in occ_b]
    common_vir = [a for a in vir_a if a in vir_b]
    for i in common_occ:
        for a in common_vir:
            op = ad_ops[2 * a] @ ad_ops[2 * a + 1] @ a_ops[2 * i + 1] @ a_ops[2 * i]
            g_p = (0.5j * (op - op.adjoint())).simplify(atol=1e-12)
            if len(g_p) > 0:
                gens.append(g_p)

    # 3. Distinct cross-spin double excitations (i_a, j_b) -> (a_a, b_b)
    seen_pairs = set()
    for i in occ_a:
        for j in occ_b:
            for a in vir_a:
                for b in vir_b:
                    if i == j and a == b:
                        continue
                    key = tuple(sorted(((i, a), (j, b))))
                    if key in seen_pairs:
                        continue
                    seen_pairs.add(key)
                    op = ad_ops[2 * a] @ ad_ops[2 * b + 1] @ a_ops[2 * j + 1] @ a_ops[2 * i]
                    if (j in occ_a) and (i in occ_b) and (b in vir_a) and (a in vir_b):
                        op = op + (ad_ops[2 * b] @ ad_ops[2 * a + 1] @ a_ops[2 * i + 1] @ a_ops[2 * j])
                    g_c = (0.5j * (op - op.adjoint())).simplify(atol=1e-12)
                    if len(g_c) > 0:
                        gens.append(g_c)

    # 4. Same-spin double excitations (i < j, a < b)
    for occ, vir, sig in ((occ_a, vir_a, 0), (occ_b, vir_b, 1)):
        for ii, i in enumerate(occ):
            for j in occ[ii + 1 :]:
                for ia, a in enumerate(vir):
                    for b in vir[ia + 1 :]:
                        op = ad_ops[2 * a + sig] @ ad_ops[2 * b + sig] @ a_ops[2 * j + sig] @ a_ops[2 * i + sig]
                        g_ss = (0.5j * (op - op.adjoint())).simplify(atol=1e-12)
                        if len(g_ss) > 0:
                            gens.append(g_ss)

    cleaned = []
    for g in gens:
        g_real = SparsePauliOp(g.paulis, np.real(g.coeffs).astype(np.float64)).simplify(atol=1e-12)
        if len(g_real) > 0:
            cleaned.append(g_real)
    return cleaned


def _rank_ucc_generators_by_hf_commutator(
    h_op: Any,
    gens: Sequence[Any],
    n_qubits: int,
    na: int,
    nb: int,
) -> List[Tuple[int, float]]:
    """Compute exact HF commutator scores |<HF|i[H, G_k]|HF>| in sparse bitstring algebra."""
    hf_bits = 0
    for p in range(na):
        hf_bits |= 1 << (2 * p)
    for p in range(nb):
        hf_bits |= 1 << (2 * p + 1)

    bit_weights = 1 << np.arange(n_qubits, dtype=object)

    def _op_to_masks(op: Any) -> Tuple[List[int], List[int], np.ndarray, np.ndarray]:
        paulis = op.paulis
        xs = np.asarray(paulis.x, dtype=bool)
        zs = np.asarray(paulis.z, dtype=bool)
        x_ints = [int(np.dot(row.astype(np.int64), bit_weights)) for row in xs]
        z_ints = [int(np.dot(row.astype(np.int64), bit_weights)) for row in zs]
        ny = np.sum(xs & zs, axis=1)
        coeffs = np.asarray(op.coeffs, dtype=np.complex128)
        return x_ints, z_ints, ny, coeffs

    h_x, h_z, h_ny, h_c = _op_to_masks(h_op)
    by_x: Dict[int, List[Tuple[int, int, complex]]] = {}
    for x_i, z_i, ny_i, c_i in zip(h_x, h_z, h_ny, h_c):
        by_x.setdefault(x_i, []).append((z_i, int(ny_i), complex(c_i)))

    scored: List[Tuple[int, float]] = []
    for k, gen in enumerate(gens):
        gx, gz, gny, gc = _op_to_masks(gen)
        ket: Dict[int, complex] = {}
        for x_i, z_i, ny_i, c_i in zip(gx, gz, gny, gc):
            out = hf_bits ^ x_i
            parity = (hf_bits & z_i).bit_count() & 1
            amp = complex(c_i) * ((1j) ** int(ny_i)) * (-1.0 if parity else 1.0)
            ket[out] = ket.get(out, 0.0j) + amp

        overlap = 0.0j
        for s_bits, s_amp in ket.items():
            if abs(s_amp) < 1e-15:
                continue
            for z_i, ny_i, c_i in by_x.get(s_bits ^ hf_bits, ()):
                parity = (s_bits & z_i).bit_count() & 1
                h_factor = complex(c_i) * ((1j) ** int(ny_i)) * (-1.0 if parity else 1.0)
                overlap += h_factor * s_amp
        scored.append((k, abs(float(2.0 * np.imag(overlap)))))
    scored.sort(key=lambda item: -item[1])
    return scored


def solve_cas_via_aer_mps(
    geometry: PreparedGeometry,
    cas: ActiveSpaceHamiltonian,
    *,
    max_bond_dimension: int = 16,
    max_iter: int = 18,
    lr: float = 0.14,
    tol: float = 2e-5,
    commutator_screen: bool = True,
    max_active_params: int = 8,
) -> MpsChemistryResult:
    """Solve the frontier active-space qubit Hamiltonian using Qiskit Aer truncated MPS VQE."""
    (*_, QuantumCircuit, transpile, ParameterVector, PauliEvolutionGate, _, AerSimulator, _) = _require_chem_deps()
    t0 = time.perf_counter()

    nq = cas.n_qubits
    na, nb = cas.nelecas
    all_gens = _build_spin_conserving_ucc_pool(cas.ncas, cas.nelecas)
    if max_iter > 0 and commutator_screen and len(all_gens) > 0:
        ranked = _rank_ucc_generators_by_hf_commutator(cas.qubit_hamiltonian, all_gens, nq, na, nb)
        active_idx = [idx for idx, score in ranked if score > 1e-4][: max(1, int(max_active_params))]
        gens = [all_gens[idx] for idx in active_idx] if active_idx else list(all_gens)
    else:
        gens = list(all_gens)
    pv = ParameterVector("theta", len(gens))

    qc = QuantumCircuit(nq)
    for p in range(na):
        qc.x(2 * p)
    for p in range(nb):
        qc.x(2 * p + 1)
    for k, gen in enumerate(gens):
        qc.append(PauliEvolutionGate(gen, time=pv[k]), range(nq))

    qc_t = transpile(qc, basis_gates=["cx", "rx", "ry", "rz", "x", "h", "sx"], optimization_level=2)
    qc_eval = qc_t.copy()
    qc_eval.save_expectation_value(cas.qubit_hamiltonian, list(range(nq)), label="energy")

    sim = AerSimulator(
        method="matrix_product_state",
        matrix_product_state_max_bond_dimension=int(max_bond_dimension),
    )

    eval_count = [0]
    n_p = len(gens)
    x_cur = np.zeros(n_p, dtype=np.float64)
    best_x = x_cur.copy()
    best_e = float("inf")

    if max_iter > 0 and n_p > 0:
        # Fixed-step batched Adam avoids Wolfe line-search stalls under low-chi MPS truncation noise.
        m = np.zeros(n_p, dtype=np.float64)
        v = np.zeros(n_p, dtype=np.float64)
        eps = 1e-3
        eye = np.eye(n_p, dtype=np.float64)
        prev_e: Optional[float] = None
        for step in range(1, int(max_iter) + 1):
            pts = [x_cur] + [x_cur + eps * eye[k] for k in range(n_p)] + [x_cur - eps * eye[k] for k in range(n_p)]
            circs = [qc_eval.assign_parameters({pv: p}) for p in pts]
            res = sim.run(circs).result()
            vals = [float(np.real(res.data(idx)["energy"])) for idx in range(len(pts))]
            eval_count[0] += len(pts)
            e0 = vals[0]
            if e0 < best_e:
                best_e = e0
                best_x = x_cur.copy()
            grad = np.array([(vals[1 + k] - vals[1 + n_p + k]) / (2.0 * eps) for k in range(n_p)], dtype=np.float64)
            if prev_e is not None and abs(e0 - prev_e) < tol and float(np.max(np.abs(grad))) < 1e-3:
                break
            prev_e = e0
            m = 0.80 * m + 0.20 * grad
            v = 0.96 * v + 0.04 * (grad ** 2)
            mh = m / (1.0 - 0.80 ** step)
            vh = v / (1.0 - 0.96 ** step)
            x_cur = x_cur - float(lr) * (0.93 ** step) * mh / (np.sqrt(vh) + 1e-8)

        # Evaluate final updated parameter vector so the last Adam step is never discarded.
        e_last = float(np.real(sim.run(qc_eval.assign_parameters({pv: x_cur})).result().data()["energy"]))
        eval_count[0] += 1
        if e_last < best_e:
            best_e = e_last
            best_x = x_cur.copy()

    # Final exact MPS verification including conserved N and Sz observables
    qc_final = qc_t.assign_parameters({pv: best_x})
    qc_final.save_expectation_value(cas.qubit_hamiltonian, list(range(nq)), label="energy")
    qc_final.save_expectation_value(cas.number_operator, list(range(nq)), label="num_e")
    qc_final.save_expectation_value(cas.sz_operator, list(range(nq)), label="sz")
    final_data = sim.run(qc_final).result().data()
    eval_count[0] += 1

    e_mps = float(np.real(final_data["energy"]))
    exp_n = float(np.real(final_data["num_e"]))
    exp_sz = float(np.real(final_data["sz"]))
    target_n = float(na + nb)
    target_sz = 0.5 * float(na - nb)

    return MpsChemistryResult(
        canonical_smiles=geometry.canonical_smiles,
        basis=cas.basis,
        ncas=cas.ncas,
        nelecas=cas.nelecas,
        n_qubits=nq,
        bond_dimension=int(max_bond_dimension),
        n_pauli_terms=cas.n_pauli_terms,
        e_hf_ha=cas.e_hf_ha,
        e_mps_ha=e_mps,
        e_fci_ha=cas.e_fci_ha,
        correlation_energy_ha=e_mps - cas.e_hf_ha,
        fci_error_ha=e_mps - cas.e_fci_ha,
        homo_lumo_gap_ha=cas.homo_lumo_gap_ha,
        dipole_debye=cas.dipole_debye,
        active_space_entropy=cas.active_space_entropy,
        expectation_num_electrons=exp_n,
        expectation_sz=exp_sz,
        max_n_error=abs(exp_n - target_n),
        max_sz_error=abs(exp_sz - target_sz),
        n_vqe_evals=int(eval_count[0]),
        wall_time_s=round(time.perf_counter() - t0, 3),
        parameter_count=len(gens),
        note=f"Gas-phase {cas.basis} CAS({na + nb}e,{cas.ncas}o) MPS(chi={max_bond_dimension}) reactivity descriptor; excludes solvent/ADME.",
    )


def _unit_vec(vec: np.ndarray, fallback: Tuple[float, float, float] = (0.0, 0.0, 1.0)) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        return vec / norm
    fb = np.asarray(fallback, dtype=np.float64)
    return fb / float(np.linalg.norm(fb))


def _rotation_matrix_from_vectors(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Return 3x3 Rodrigues rotation matrix aligning unit vector src onto unit vector dst."""
    a = _unit_vec(src)
    b = _unit_vec(dst)
    cross = np.cross(a, b)
    c = float(np.dot(a, b))
    s = float(np.linalg.norm(cross))
    if s < 1e-10:
        if c > 0.0:
            return np.eye(3, dtype=np.float64)
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = _unit_vec(np.cross(a, ortho))
        k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
        return np.eye(3, dtype=np.float64) + 2.0 * (k @ k)
    k = np.array([[0.0, -cross[2], cross[1]], [cross[2], 0.0, -cross[0]], [-cross[1], cross[0], 0.0]])
    return np.eye(3, dtype=np.float64) + k + (k @ k) * ((1.0 - c) / (s ** 2))


def identify_reactive_site(smiles: str, *, require_covalent: bool = False) -> ReactiveSiteMatch:
    """Identify the primary electrophilic covalent warhead or noncovalent H-bond site."""
    (Chem, *_) = _require_chem_deps()
    raw = str(smiles or "").strip()
    if not raw:
        raise ValueError("SMILES string must be non-empty")
    mol0 = Chem.MolFromSmiles(raw)
    if mol0 is None:
        raise ValueError(f"Invalid SMILES string: {smiles!r}")
    if len(Chem.GetMolFrags(mol0)) != 1:
        raise ValueError(f"Multi-fragment or salt SMILES {smiles!r} rejected")

    canonical = Chem.MolToSmiles(mol0, isomericSmiles=True)
    mol = Chem.MolFromSmiles(canonical)

    for mech, smarts, _ in _COVALENT_SMARTS_SPECS:
        pat = Chem.MolFromSmarts(smarts)
        hits = mol.GetSubstructMatches(pat)
        if not hits:
            continue
        hit = hits[0]
        amap = {pat.GetAtomWithIdx(j).GetAtomMapNum(): hit[j] for j in range(pat.GetNumAtoms()) if pat.GetAtomWithIdx(j).GetAtomMapNum() > 0}
        e_idx = int(amap[1])
        leaving_idx = int(amap[2]) if mech in ("haloacetamide_sn2", "snar_halide") and 2 in amap else None
        partner_idx = int(amap[2]) if leaving_idx is None and 2 in amap else None
        return ReactiveSiteMatch(
            canonical_smiles=canonical,
            mechanism=mech,
            electrophile_atom_idx=e_idx,
            leaving_atom_idx=leaving_idx,
            partner_atom_idx=partner_idx,
            is_covalent=True,
        )

    if require_covalent:
        raise ValueError(f"No recognized covalent electrophilic warhead found in {canonical!r}")

    for mech, smarts in _NONCOVALENT_SMARTS_SPECS:
        pat = Chem.MolFromSmarts(smarts)
        hits = mol.GetSubstructMatches(pat)
        if hits:
            return ReactiveSiteMatch(
                canonical_smiles=canonical,
                mechanism=mech,
                electrophile_atom_idx=int(hits[0][0]),
                leaving_atom_idx=None,
                partner_atom_idx=None,
                is_covalent=False,
            )

    return ReactiveSiteMatch(
        canonical_smiles=canonical,
        mechanism="frontier_site",
        electrophile_atom_idx=0,
        leaving_atom_idx=None,
        partner_atom_idx=None,
        is_covalent=False,
    )


def _infer_probe_atom_idx(smiles: str) -> int:
    """Pick the nucleophilic/H-bond donor atom index on partner B for site alignment."""
    (Chem, *_) = _require_chem_deps()
    mol0 = Chem.MolFromSmiles(str(smiles or "").strip())
    if mol0 is None or len(Chem.GetMolFrags(mol0)) != 1:
        raise ValueError(f"Invalid single-component SMILES {smiles!r}")
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol0, isomericSmiles=True))
    for smarts in ("[SX2H1,SX1-;!$(S=*)]", "[NX3;H2,H1]", "[OX2H1]", "[#7,#8,#16]"):
        hits = mol.GetSubstructMatches(Chem.MolFromSmarts(smarts))
        if hits:
            return int(hits[0][0])
    return 0


def _atom_counts_and_charge(Chem: Any, smiles_list: Sequence[str]) -> Tuple[Counter, int]:
    counts: Counter = Counter()
    charge = 0
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES in stoichiometry check: {smi!r}")
        charge += int(Chem.GetFormalCharge(mol))
        mol_h = Chem.AddHs(mol)
        for atom in mol_h.GetAtoms():
            counts[atom.GetSymbol()] += 1
    return counts, charge


def build_covalent_thiol_intermediates(
    warhead_smiles: str,
    *,
    thiol_smiles: str = "CS",
) -> Dict[str, Optional[str]]:
    """Construct exact stoichiometric C-S covalent adduct and carbanion/anionic intermediates."""
    (Chem, *_) = _require_chem_deps()
    site = identify_reactive_site(warhead_smiles, require_covalent=True)
    mol_w = Chem.MolFromSmiles(site.canonical_smiles)

    t_mol0 = Chem.MolFromSmiles(str(thiol_smiles or "").strip())
    if t_mol0 is None or len(Chem.GetMolFrags(t_mol0)) != 1:
        raise ValueError(f"Invalid single-component thiol SMILES {thiol_smiles!r}")
    t_can = Chem.MolToSmiles(t_mol0, isomericSmiles=True)
    t_mol = Chem.MolFromSmiles(t_can)
    s_matches = t_mol.GetSubstructMatches(Chem.MolFromSmarts("[#16;X2H1,X1-]"))
    if not s_matches:
        raise ValueError(f"Thiol SMILES {thiol_smiles!r} must contain a nucleophilic -SH or -S- sulfur")
    s_local = int(s_matches[0][0])

    # Derive canonical neutral thiol + deprotonated thiolate pair
    rw_thiol = Chem.RWMol(t_mol)
    rw_thiol.GetAtomWithIdx(s_local).SetFormalCharge(0)
    Chem.SanitizeMol(rw_thiol)
    thiol_neutral_smi = Chem.MolToSmiles(rw_thiol.GetMol(), isomericSmiles=True)

    rw_thiolate = Chem.RWMol(t_mol)
    rw_thiolate.GetAtomWithIdx(s_local).SetFormalCharge(-1)
    Chem.SanitizeMol(rw_thiolate)
    thiolate_smi = Chem.MolToSmiles(rw_thiolate.GetMol(), isomericSmiles=True)

    # Re-resolve s_local after canonicalization of t_mol
    t_mol_canon = Chem.MolFromSmiles(thiolate_smi)
    s_local_canon = int(t_mol_canon.GetSubstructMatches(Chem.MolFromSmarts("[#16X1-]"))[0][0])

    offset = mol_w.GetNumAtoms()
    combined = Chem.CombineMols(mol_w, t_mol_canon)
    e_idx = site.electrophile_atom_idx
    s_global = offset + s_local_canon

    def _finalize(rw: Any) -> str:
        mol_out = rw.GetMol()
        Chem.SanitizeMol(mol_out)
        return str(Chem.MolToSmiles(mol_out, isomericSmiles=True))

    mode = {m: kind for m, _, kind in _COVALENT_SMARTS_SPECS}[site.mechanism]
    carbanion_smi: Optional[str] = None
    leaving_ion_smi: Optional[str] = None

    if mode == "substitution":
        lg_idx = int(site.leaving_atom_idx)
        lg_sym = combined.GetAtomWithIdx(lg_idx).GetSymbol()
        leaving_ion_smi = f"[{lg_sym}-]"
        rw = Chem.RWMol(combined)
        rw.RemoveAtom(lg_idx)
        e_adj = e_idx - (1 if lg_idx < e_idx else 0)
        s_adj = s_global - (1 if lg_idx < s_global else 0)
        rw.AddBond(e_adj, s_adj, Chem.BondType.SINGLE)
        rw.GetAtomWithIdx(s_adj).SetFormalCharge(0)
        adduct_smi = _finalize(rw)
        lhs_counts, lhs_q = _atom_counts_and_charge(Chem, (site.canonical_smiles, thiolate_smi))
        rhs_counts, rhs_q = _atom_counts_and_charge(Chem, (adduct_smi, leaving_ion_smi))
        if lhs_counts != rhs_counts or lhs_q != rhs_q:
            raise ValueError(f"Stoichiometry mismatch for substitution on {site.canonical_smiles!r}")
    else:
        p_idx = int(site.partner_atom_idx)
        rw_base = Chem.RWMol(combined)
        bond = rw_base.GetBondBetweenAtoms(e_idx, p_idx)
        if bond is None:
            raise ValueError(f"Expected reactive bond between atoms {e_idx} and {p_idx}")
        new_order = Chem.BondType.DOUBLE if mode == "alkyne_addition" or bond.GetBondType() == Chem.BondType.TRIPLE else Chem.BondType.SINGLE
        bond.SetBondType(new_order)
        rw_base.AddBond(e_idx, s_global, Chem.BondType.SINGLE)
        rw_base.GetAtomWithIdx(s_global).SetFormalCharge(0)

        # Anionic intermediate (warhead + thiolate -> anionic intermediate)
        rw_anion = Chem.RWMol(rw_base.GetMol())
        rw_anion.GetAtomWithIdx(p_idx).SetFormalCharge(-1)
        carbanion_smi = _finalize(rw_anion)
        lhs_a, q_a_l = _atom_counts_and_charge(Chem, (site.canonical_smiles, thiolate_smi))
        rhs_a, q_a_r = _atom_counts_and_charge(Chem, (carbanion_smi,))
        if lhs_a != rhs_a or q_a_l != q_a_r:
            raise ValueError(f"Stoichiometry mismatch for anionic intermediate on {site.canonical_smiles!r}")

        # Neutral covalent adduct (warhead + neutral thiol -> adduct)
        rw_neut = Chem.RWMol(rw_base.GetMol())
        rw_neut.GetAtomWithIdx(p_idx).SetFormalCharge(0)
        adduct_smi = _finalize(rw_neut)
        lhs_n, q_n_l = _atom_counts_and_charge(Chem, (site.canonical_smiles, thiol_neutral_smi))
        rhs_n, q_n_r = _atom_counts_and_charge(Chem, (adduct_smi,))
        if lhs_n != rhs_n or q_n_l != q_n_r:
            raise ValueError(f"Stoichiometry mismatch for neutral adduct on {site.canonical_smiles!r}")

    return {
        "mechanism": site.mechanism,
        "warhead_smiles": site.canonical_smiles,
        "thiol_neutral_smiles": thiol_neutral_smi,
        "thiolate_smiles": thiolate_smi,
        "carbanion_smiles": carbanion_smi,
        "adduct_smiles": adduct_smi,
        "leaving_ion_smiles": leaving_ion_smi,
    }


def _place_fragments_at_site(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    target_atom_idx: int,
    probe_atom_idx: int,
    separation_angstrom: float,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Orient probe atom of fragment B toward outward attack vector of target atom on fragment A."""
    if separation_angstrom <= 0.5:
        raise ValueError(f"separation_angstrom must exceed 0.5 A, got {separation_angstrom}")
    ca = coords_a - np.mean(coords_a, axis=0, keepdims=True)
    r_t = ca[int(target_atom_idx)]
    dists_a = np.linalg.norm(ca - r_t[None, :], axis=1)
    nbrs_a = [j for j in range(len(ca)) if j != target_atom_idx and dists_a[j] < 1.95]

    if len(nbrs_a) >= 2:
        nbr_vecs = np.array([ca[j] - r_t for j in nbrs_a], dtype=np.float64)
        outward = _unit_vec(-np.mean(nbr_vecs, axis=0))
        normal = np.cross(nbr_vecs[0], nbr_vecs[1])
        if float(np.linalg.norm(normal)) > 1e-6:
            n_hat = _unit_vec(normal)
            if float(np.dot(n_hat, r_t)) < 0.0:
                n_hat = -n_hat
            u_a = _unit_vec(0.20 * outward + 0.98 * n_hat)
        else:
            u_a = outward
    elif len(nbrs_a) == 1:
        u_a = _unit_vec(r_t - ca[nbrs_a[0]])
    else:
        u_a = _unit_vec(r_t if float(np.linalg.norm(r_t)) > 1e-6 else np.array([0.0, 0.0, 1.0]))

    cb0 = coords_b - coords_b[int(probe_atom_idx)][None, :]
    dists_b = np.linalg.norm(cb0, axis=1)
    nbrs_b = [j for j in range(len(cb0)) if j != probe_atom_idx and dists_b[j] < 1.95]
    if nbrs_b:
        tail_b = _unit_vec(np.mean(cb0[nbrs_b], axis=0))
    else:
        _, _, vtb = np.linalg.svd(cb0, full_matrices=False)
        tail_b = _unit_vec(vtb[-1])
    rot = _rotation_matrix_from_vectors(tail_b, u_a)
    cb_rot = cb0 @ rot.T

    def _min_dist(shift: float) -> Tuple[float, float]:
        cb_s = cb_rot + (r_t + shift * u_a)[None, :]
        diffs = ca[:, None, :] - cb_s[None, :, :]
        dmat = np.sqrt(np.sum(diffs ** 2, axis=-1))
        return float(np.min(dmat)), float(dmat[int(target_atom_idx), int(probe_atom_idx)])

    lo, hi = float(separation_angstrom), float(separation_angstrom + 40.0)
    while _min_dist(hi)[0] < separation_angstrom:
        hi *= 1.5
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if _min_dist(mid)[0] < separation_angstrom:
            lo = mid
        else:
            hi = mid
    cb_final = cb_rot + (r_t + hi * u_a)[None, :]
    actual_min, site_dist = _min_dist(hi)
    return ca, cb_final, actual_min, site_dist


def _evaluate_species_energies(
    smiles: str,
    *,
    basis: str,
    ncas: int,
    nelecas: Tuple[int, int],
    max_bond_dimension: int,
    max_iter: int,
    seed: int,
) -> Tuple[float, float, float, float]:
    """Compute (e_hf, e_mps, e_fci, fci_err) handling atomic halide ions cleanly."""
    (*_, fci, gto, mcscf, scf, _, _, _, _, _, _, _) = _require_chem_deps()
    geom = prepare_3d_geometry_from_smiles(smiles, seed=seed)
    pmol = gto.M(atom=geom.to_pyscf_atom_spec(), charge=geom.charge, spin=geom.spin, basis=str(basis), verbose=0)
    mf = scf.RHF(pmol) if geom.spin == 0 else scf.ROHF(pmol)
    mf.conv_tol = 1e-10
    mf.kernel()
    if not mf.converged:
        mf = mf.newton().run()

    nao = int(pmol.nao_nr())
    na_tot = (pmol.nelectron + geom.spin) // 2
    nb_tot = (pmol.nelectron - geom.spin) // 2
    if (nao - na_tot) < (ncas - nelecas[0]) or (nao - nb_tot) < (ncas - nelecas[1]) or na_tot < nelecas[0] or nb_tot < nelecas[1]:
        e_hf = float(mf.e_tot)
        return e_hf, e_hf, e_hf, 0.0

    cas = extract_frontier_cas_hamiltonian(geom, basis=basis, ncas=ncas, nelecas=nelecas)
    res = solve_cas_via_aer_mps(geom, cas, max_bond_dimension=max_bond_dimension, max_iter=max_iter)
    return res.e_hf_ha, res.e_mps_ha, res.e_fci_ha, abs(res.fci_error_ha)


@functools.lru_cache(maxsize=64)
def _cached_reagent_energies(
    canonical_smiles: str,
    basis: str,
    ncas: int,
    nelecas: Tuple[int, int],
    max_bond_dimension: int,
    max_iter: int,
) -> Tuple[float, float, float, float]:
    return _evaluate_species_energies(
        canonical_smiles,
        basis=basis,
        ncas=ncas,
        nelecas=nelecas,
        max_bond_dimension=max_bond_dimension,
        max_iter=max_iter,
        seed=43,
    )


def _place_fragments_at_separation(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    separation_angstrom: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Place fragment B along fragment A's minor principal axis to hit exact min distance."""
    if separation_angstrom <= 0.5:
        raise ValueError(f"separation_angstrom must exceed 0.5 A, got {separation_angstrom}")
    ca = coords_a - np.mean(coords_a, axis=0, keepdims=True)
    cb = coords_b - np.mean(coords_b, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(ca, full_matrices=False)
    axis = vt[-1]
    axis = axis / max(1e-12, float(np.linalg.norm(axis)))

    def _min_dist(shift: float) -> float:
        cb_s = cb + shift * axis[None, :]
        diffs = ca[:, None, :] - cb_s[None, :, :]
        return float(np.min(np.sqrt(np.sum(diffs ** 2, axis=-1))))

    lo, hi = 0.0, float(separation_angstrom + 40.0)
    while _min_dist(hi) < separation_angstrom:
        hi *= 1.5
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if _min_dist(mid) < separation_angstrom:
            lo = mid
        else:
            hi = mid
    cb_final = cb + hi * axis[None, :]
    actual = _min_dist(hi)
    return ca, cb_final, actual


def evaluate_covalent_warhead_mps(
    warhead_smiles: str,
    *,
    thiol_smiles: str = "CS",
    separation_angstrom: float = 3.0,
    basis: str = "sto-3g",
    ncas: int = 4,
    nelecas: Tuple[int, int] = (2, 2),
    max_bond_dimension: int = 16,
    max_iter: int = 12,
    compute_adduct: bool = True,
    seed: int = 42,
) -> CovalentWarheadResult:
    """Evaluate frontier reactivity, thiolate encounter, and covalent adduct energetics via Aer MPS."""
    t0 = time.perf_counter()
    site = identify_reactive_site(warhead_smiles, require_covalent=True)
    rxn = build_covalent_thiol_intermediates(site.canonical_smiles, thiol_smiles=thiol_smiles)

    geom_w = prepare_3d_geometry_from_smiles(site.canonical_smiles, seed=seed)
    cas_w = extract_frontier_cas_hamiltonian(geom_w, basis=basis, ncas=ncas, nelecas=nelecas)
    res_w = solve_cas_via_aer_mps(geom_w, cas_w, max_bond_dimension=max_bond_dimension, max_iter=max_iter)

    thiolate_smi = str(rxn["thiolate_smiles"])
    thiol_smi = str(rxn["thiol_neutral_smiles"])
    geom_nuc = prepare_3d_geometry_from_smiles(thiolate_smi, seed=seed + 1)
    probe_idx = _infer_probe_atom_idx(thiolate_smi)
    e_nuc_hf, e_nuc_mps, e_nuc_fci, err_nuc = _cached_reagent_energies(
        thiolate_smi, str(basis), int(ncas), nelecas, int(max_bond_dimension), int(max_iter)
    )

    ca, cb, actual_d, site_d = _place_fragments_at_site(
        geom_w.coords_angstrom,
        geom_nuc.coords_angstrom,
        site.electrophile_atom_idx,
        probe_idx,
        separation_angstrom,
    )
    comp_coords = np.vstack([ca, cb])
    comp_syms = geom_w.atom_symbols + geom_nuc.atom_symbols
    comp_q = geom_w.charge + geom_nuc.charge
    comp_s = abs(geom_w.spin - geom_nuc.spin)
    atom_spec = "; ".join(
        f"{sym} {float(xyz[0]):.8f} {float(xyz[1]):.8f} {float(xyz[2]):.8f}"
        for sym, xyz in zip(comp_syms, comp_coords)
    )
    cas_enc, mul_enc = _compute_scf_and_cas_from_pyscf(
        atom_spec, charge=comp_q, spin=comp_s, basis=basis, ncas=ncas, nelecas=nelecas
    )
    geom_enc = PreparedGeometry(
        smiles=f"{geom_w.canonical_smiles}.{thiolate_smi}",
        canonical_smiles=f"{geom_w.canonical_smiles}.{thiolate_smi}",
        n_atoms=geom_w.n_atoms + geom_nuc.n_atoms,
        n_heavy_atoms=geom_w.n_heavy_atoms + geom_nuc.n_heavy_atoms,
        n_electrons=geom_w.n_electrons + geom_nuc.n_electrons,
        charge=comp_q,
        spin=comp_s,
        multiplicity=comp_s + 1,
        atom_symbols=comp_syms,
        coords_angstrom=comp_coords,
        molecular_weight_g_mol=geom_w.molecular_weight_g_mol + geom_nuc.molecular_weight_g_mol,
        force_field=f"{geom_w.force_field}+{geom_nuc.force_field}",
        rdkit_descriptors={},
    )
    res_enc = solve_cas_via_aer_mps(geom_enc, cas_enc, max_bond_dimension=max_bond_dimension, max_iter=max_iter)

    enc_hf = (res_enc.e_hf_ha - res_w.e_hf_ha - e_nuc_hf) * HARTREE_TO_KCAL_MOL
    enc_mps = (res_enc.e_mps_ha - res_w.e_mps_ha - e_nuc_mps) * HARTREE_TO_KCAL_MOL
    enc_fci = (res_enc.e_fci_ha - res_w.e_fci_ha - e_nuc_fci) * HARTREE_TO_KCAL_MOL
    q_nuc_on_complex = float(np.sum(mul_enc[geom_w.n_atoms :]))
    ct_nuc_to_w = float(q_nuc_on_complex - geom_nuc.charge)
    max_fci_err = max(abs(res_w.fci_error_ha), abs(res_enc.fci_error_ha), err_nuc)

    adduct_smi = rxn["adduct_smiles"]
    leaving_smi = rxn["leaving_ion_smiles"]
    carbanion_smi = rxn["carbanion_smiles"]
    add_hf = add_mps = add_fci = None
    carb_hf = carb_mps = carb_fci = None

    if compute_adduct and adduct_smi is not None:
        e_add_hf, e_add_mps, e_add_fci, err_add = _evaluate_species_energies(
            adduct_smi, basis=basis, ncas=ncas, nelecas=nelecas,
            max_bond_dimension=max_bond_dimension, max_iter=max_iter, seed=seed + 2,
        )
        max_fci_err = max(max_fci_err, err_add)
        if leaving_smi is not None:
            e_lg_hf, e_lg_mps, e_lg_fci, err_lg = _cached_reagent_energies(
                leaving_smi, str(basis), int(ncas), nelecas, int(max_bond_dimension), int(max_iter)
            )
            max_fci_err = max(max_fci_err, err_lg)
            add_hf = float((e_add_hf + e_lg_hf - res_w.e_hf_ha - e_nuc_hf) * HARTREE_TO_KCAL_MOL)
            add_mps = float((e_add_mps + e_lg_mps - res_w.e_mps_ha - e_nuc_mps) * HARTREE_TO_KCAL_MOL)
            add_fci = float((e_add_fci + e_lg_fci - res_w.e_fci_ha - e_nuc_fci) * HARTREE_TO_KCAL_MOL)
        else:
            e_th_hf, e_th_mps, e_th_fci, err_th = _cached_reagent_energies(
                thiol_smi, str(basis), int(ncas), nelecas, int(max_bond_dimension), int(max_iter)
            )
            max_fci_err = max(max_fci_err, err_th)
            add_hf = float((e_add_hf - res_w.e_hf_ha - e_th_hf) * HARTREE_TO_KCAL_MOL)
            add_mps = float((e_add_mps - res_w.e_mps_ha - e_th_mps) * HARTREE_TO_KCAL_MOL)
            add_fci = float((e_add_fci - res_w.e_fci_ha - e_th_fci) * HARTREE_TO_KCAL_MOL)

    if compute_adduct and carbanion_smi is not None:
        e_cb_hf, e_cb_mps, e_cb_fci, err_cb = _evaluate_species_energies(
            carbanion_smi, basis=basis, ncas=ncas, nelecas=nelecas,
            max_bond_dimension=max_bond_dimension, max_iter=max_iter, seed=seed + 3,
        )
        max_fci_err = max(max_fci_err, err_cb)
        carb_hf = float((e_cb_hf - res_w.e_hf_ha - e_nuc_hf) * HARTREE_TO_KCAL_MOL)
        carb_mps = float((e_cb_mps - res_w.e_mps_ha - e_nuc_mps) * HARTREE_TO_KCAL_MOL)
        carb_fci = float((e_cb_fci - res_w.e_fci_ha - e_nuc_fci) * HARTREE_TO_KCAL_MOL)

    return CovalentWarheadResult(
        warhead_smiles=site.canonical_smiles,
        mechanism=site.mechanism,
        electrophile_atom_idx=site.electrophile_atom_idx,
        basis=str(basis),
        ncas=int(ncas),
        nelecas=nelecas,
        chi=int(max_bond_dimension),
        homo_ev=cas_w.homo_ha * HARTREE_TO_EV,
        lumo_ev=cas_w.lumo_ha * HARTREE_TO_EV,
        homo_lumo_gap_ev=cas_w.homo_lumo_gap_ha * HARTREE_TO_EV,
        electrophilicity_omega_ev=cas_w.electrophilicity_omega_ha * HARTREE_TO_EV,
        electrophile_mulliken_charge_e=float(cas_w.mulliken_charges[site.electrophile_atom_idx]),
        electrophile_lumo_weight=float(cas_w.atom_lumo_weights[site.electrophile_atom_idx]),
        warhead_entropy=cas_w.active_space_entropy,
        site_separation_angstrom=site_d,
        encounter_hf_kcal_mol=float(enc_hf),
        encounter_mps_kcal_mol=float(enc_mps),
        encounter_fci_kcal_mol=float(enc_fci),
        charge_transfer_thiolate_to_warhead_e=ct_nuc_to_w,
        encounter_entropy_shift=float(cas_enc.active_space_entropy - cas_w.active_space_entropy),
        adduct_smiles=adduct_smi,
        leaving_ion_smiles=leaving_smi,
        adduct_rxn_hf_kcal_mol=add_hf,
        adduct_rxn_mps_kcal_mol=add_mps,
        adduct_rxn_fci_kcal_mol=add_fci,
        carbanion_smiles=carbanion_smi,
        carbanion_rxn_hf_kcal_mol=carb_hf,
        carbanion_rxn_mps_kcal_mol=carb_mps,
        carbanion_rxn_fci_kcal_mol=carb_fci,
        max_fci_error_ha=float(max_fci_err),
        wall_time_s=round(time.perf_counter() - t0, 3),
        note=(
            f"Gas-phase {basis} CAS({sum(nelecas)}e,{ncas}o) MPS(chi={max_bond_dimension}) site-aligned "
            f"({site.mechanism}) covalent reactivity; excludes explicit solvent and pocket conformational strain."
        ),
    )


def evaluate_drug_interaction_mps(
    smiles_a: str,
    smiles_b: str,
    *,
    separation_angstrom: float = 3.0,
    basis: str = "sto-3g",
    ncas: int = 4,
    nelecas: Tuple[int, int] = (2, 2),
    max_bond_dimension: int = 16,
    max_iter: int = 35,
    site_aware: bool = False,
    target_atom_idx: Optional[int] = None,
    probe_atom_idx: Optional[int] = None,
    seed: int = 42,
) -> DrugPairInteractionResult:
    """Evaluate gas-phase HF/MPS/FCI interaction energy and charge transfer between two molecules."""
    geom_a = prepare_3d_geometry_from_smiles(smiles_a, seed=seed)
    geom_b = prepare_3d_geometry_from_smiles(smiles_b, seed=seed + 1)

    cas_a = extract_frontier_cas_hamiltonian(geom_a, basis=basis, ncas=ncas, nelecas=nelecas)
    cas_b = extract_frontier_cas_hamiltonian(geom_b, basis=basis, ncas=ncas, nelecas=nelecas)
    res_a = solve_cas_via_aer_mps(geom_a, cas_a, max_bond_dimension=max_bond_dimension, max_iter=max_iter)
    res_b = solve_cas_via_aer_mps(geom_b, cas_b, max_bond_dimension=max_bond_dimension, max_iter=max_iter)

    if site_aware or target_atom_idx is not None or probe_atom_idx is not None:
        t_idx = int(target_atom_idx) if target_atom_idx is not None else identify_reactive_site(geom_a.canonical_smiles).electrophile_atom_idx
        p_idx = int(probe_atom_idx) if probe_atom_idx is not None else _infer_probe_atom_idx(geom_b.canonical_smiles)
        ca, cb, actual_d, _ = _place_fragments_at_site(
            geom_a.coords_angstrom, geom_b.coords_angstrom, t_idx, p_idx, separation_angstrom
        )
        was_site_aligned = True
    else:
        ca, cb, actual_d = _place_fragments_at_separation(geom_a.coords_angstrom, geom_b.coords_angstrom, separation_angstrom)
        was_site_aligned = False
    complex_coords = np.vstack([ca, cb])
    complex_symbols = geom_a.atom_symbols + geom_b.atom_symbols
    complex_charge = geom_a.charge + geom_b.charge
    complex_spin = abs(geom_a.spin - geom_b.spin)
    atom_spec = "; ".join(
        f"{sym} {float(xyz[0]):.8f} {float(xyz[1]):.8f} {float(xyz[2]):.8f}"
        for sym, xyz in zip(complex_symbols, complex_coords)
    )

    cas_ab, mul_ab = _compute_scf_and_cas_from_pyscf(
        atom_spec,
        charge=complex_charge,
        spin=complex_spin,
        basis=basis,
        ncas=ncas,
        nelecas=nelecas,
    )
    geom_ab = PreparedGeometry(
        smiles=f"{geom_a.canonical_smiles}.{geom_b.canonical_smiles}",
        canonical_smiles=f"{geom_a.canonical_smiles}.{geom_b.canonical_smiles}",
        n_atoms=geom_a.n_atoms + geom_b.n_atoms,
        n_heavy_atoms=geom_a.n_heavy_atoms + geom_b.n_heavy_atoms,
        n_electrons=geom_a.n_electrons + geom_b.n_electrons,
        charge=complex_charge,
        spin=complex_spin,
        multiplicity=complex_spin + 1,
        atom_symbols=complex_symbols,
        coords_angstrom=complex_coords,
        molecular_weight_g_mol=geom_a.molecular_weight_g_mol + geom_b.molecular_weight_g_mol,
        force_field=f"{geom_a.force_field}+{geom_b.force_field}",
        rdkit_descriptors={},
    )
    res_ab = solve_cas_via_aer_mps(geom_ab, cas_ab, max_bond_dimension=max_bond_dimension, max_iter=max_iter)

    int_hf = (res_ab.e_hf_ha - res_a.e_hf_ha - res_b.e_hf_ha) * HARTREE_TO_KCAL_MOL
    int_mps = (res_ab.e_mps_ha - res_a.e_mps_ha - res_b.e_mps_ha) * HARTREE_TO_KCAL_MOL
    int_fci = (res_ab.e_fci_ha - res_a.e_fci_ha - res_b.e_fci_ha) * HARTREE_TO_KCAL_MOL
    corr_int = int_mps - int_hf
    ct_a_to_b = float(np.sum(mul_ab[: geom_a.n_atoms])) - float(geom_a.charge)
    cross_gap = min(
        float(cas_a.lumo_ha - cas_b.homo_ha) * HARTREE_TO_EV,
        float(cas_b.lumo_ha - cas_a.homo_ha) * HARTREE_TO_EV,
    )
    entropy_shift = float(cas_ab.active_space_entropy - 0.5 * (cas_a.active_space_entropy + cas_b.active_space_entropy))

    return DrugPairInteractionResult(
        smiles_a=geom_a.canonical_smiles,
        smiles_b=geom_b.canonical_smiles,
        actual_min_distance_angstrom=actual_d,
        basis=str(basis),
        ncas=int(ncas),
        nelecas=nelecas,
        chi=int(max_bond_dimension),
        e_a_hf_ha=res_a.e_hf_ha,
        e_b_hf_ha=res_b.e_hf_ha,
        e_complex_hf_ha=res_ab.e_hf_ha,
        e_a_mps_ha=res_a.e_mps_ha,
        e_b_mps_ha=res_b.e_mps_ha,
        e_complex_mps_ha=res_ab.e_mps_ha,
        e_a_fci_ha=res_a.e_fci_ha,
        e_b_fci_ha=res_b.e_fci_ha,
        e_complex_fci_ha=res_ab.e_fci_ha,
        interaction_hf_kcal_mol=float(int_hf),
        interaction_mps_kcal_mol=float(int_mps),
        interaction_fci_kcal_mol=float(int_fci),
        correlation_interaction_mps_kcal_mol=float(corr_int),
        mps_vs_fci_interaction_error_kcal_mol=float(int_mps - int_fci),
        charge_transfer_a_to_b_e=float(ct_a_to_b),
        note=(
            f"Gas-phase {'site-aligned' if was_site_aligned else 'rigid-separation'} {basis} "
            f"CAS({sum(nelecas)}e,{ncas}o) complex without BSSE counterpoise correction, conformational "
            "docking, explicit solvent, or active-space size-extension."
        ),
        cross_frontier_gap_ev=float(cross_gap),
        donor_to_acceptor_ct_e=abs(float(ct_a_to_b)),
        entropy_shift=entropy_shift,
        site_aligned=was_site_aligned,
    )


def featurize_small_molecule_mps(
    perturbation: SmallMoleculePerturbation,
    *,
    basis: str = "sto-3g",
    ncas: int = 4,
    nelecas: Tuple[int, int] = (2, 2),
    max_bond_dimension: int = 16,
    max_iter: int = 35,
    seed: int = 42,
) -> Dict[str, Any]:
    """Featurize a SmallMoleculePerturbation with RDKit 3D + PySCF CAS-MPS quantum descriptors."""
    geom = prepare_3d_geometry_from_smiles(perturbation.smiles, seed=seed)
    cas = extract_frontier_cas_hamiltonian(geom, basis=basis, ncas=ncas, nelecas=nelecas)
    res = solve_cas_via_aer_mps(geom, cas, max_bond_dimension=max_bond_dimension, max_iter=max_iter)
    d = geom.rdkit_descriptors
    vec = np.array(
        [
            res.e_hf_ha,
            res.e_mps_ha,
            res.correlation_energy_ha,
            res.homo_lumo_gap_ha,
            res.dipole_debye,
            res.active_space_entropy,
            float(np.log1p(max(0.0, float(perturbation.concentration)))),
            geom.molecular_weight_g_mol,
            d["tpsa_a2"],
            d["clogp"],
            d["hbd"],
            d["hba"],
            d["rotatable_bonds"],
            float(geom.n_heavy_atoms),
        ],
        dtype=np.float64,
    )
    return {
        "feature_names": (
            "e_hf_ha",
            "e_mps_ha",
            "correlation_energy_ha",
            "homo_lumo_gap_ha",
            "dipole_debye",
            "active_space_entropy",
            "log1p_concentration",
            "molecular_weight_g_mol",
            "tpsa_a2",
            "clogp",
            "hbd",
            "hba",
            "rotatable_bonds",
            "n_heavy_atoms",
        ),
        "feature_vector": vec,
        "mps_result": asdict(res),
        "provenance": {
            "drug_name": perturbation.drug_name,
            "canonical_smiles": geom.canonical_smiles,
            "force_field": geom.force_field,
            "basis": res.basis,
            "ncas": res.ncas,
            "nelecas": res.nelecas,
            "bond_dimension": res.bond_dimension,
            "fci_error_ha": res.fci_error_ha,
        },
    }
