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

import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .types import SmallMoleculePerturbation

HARTREE_TO_KCAL_MOL = 627.5094740631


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
    homo_idx = max(0, na_tot - 1)
    lumo_idx = min(len(mo_energies) - 1, na_tot)
    homo_lumo_gap = float(mo_energies[lumo_idx] - mo_energies[homo_idx]) if lumo_idx > homo_idx else 0.0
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


def solve_cas_via_aer_mps(
    geometry: PreparedGeometry,
    cas: ActiveSpaceHamiltonian,
    *,
    max_bond_dimension: int = 16,
    max_iter: int = 18,
    lr: float = 0.10,
    tol: float = 2e-5,
) -> MpsChemistryResult:
    """Solve the frontier active-space qubit Hamiltonian using Qiskit Aer truncated MPS VQE."""
    (*_, QuantumCircuit, transpile, ParameterVector, PauliEvolutionGate, _, AerSimulator, _) = _require_chem_deps()
    t0 = time.perf_counter()

    nq = cas.n_qubits
    na, nb = cas.nelecas
    gens = _build_spin_conserving_ucc_pool(cas.ncas, cas.nelecas)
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
    seed: int = 42,
) -> DrugPairInteractionResult:
    """Evaluate gas-phase HF/MPS/FCI interaction energy and charge transfer between two molecules."""
    geom_a = prepare_3d_geometry_from_smiles(smiles_a, seed=seed)
    geom_b = prepare_3d_geometry_from_smiles(smiles_b, seed=seed + 1)

    cas_a = extract_frontier_cas_hamiltonian(geom_a, basis=basis, ncas=ncas, nelecas=nelecas)
    cas_b = extract_frontier_cas_hamiltonian(geom_b, basis=basis, ncas=ncas, nelecas=nelecas)
    res_a = solve_cas_via_aer_mps(geom_a, cas_a, max_bond_dimension=max_bond_dimension, max_iter=max_iter)
    res_b = solve_cas_via_aer_mps(geom_b, cas_b, max_bond_dimension=max_bond_dimension, max_iter=max_iter)

    ca, cb, actual_d = _place_fragments_at_separation(geom_a.coords_angstrom, geom_b.coords_angstrom, separation_angstrom)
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
            f"Gas-phase rigid-separation {basis} CAS({sum(nelecas)}e,{ncas}o) complex without "
            "BSSE counterpoise correction, conformational docking, explicit solvent, or active-space "
            "size-extension (monomer/dimer matching requires ncas_complex >= ncas_a + ncas_b)."
        ),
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
