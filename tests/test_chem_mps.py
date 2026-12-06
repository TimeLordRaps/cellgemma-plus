"""Scientific and conservation verification tests for RDKit + PySCF -> MPS quantum chemistry."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("rdkit")
pytest.importorskip("pyscf")
pytest.importorskip("qiskit")
pytest.importorskip("qiskit_aer")

from cellgemma_plus.types import SmallMoleculePerturbation


def test_invalid_smiles_fails_closed() -> None:
    from cellgemma_plus.chem_mps import prepare_3d_geometry_from_smiles

    for bad in ("", "   ", "not_a_real_smiles_xyz", "CC.OO"):
        with pytest.raises(ValueError):
            prepare_3d_geometry_from_smiles(bad)


def test_jw_hamiltonian_matches_pyscf_fci_to_machine_precision() -> None:
    from cellgemma_plus.chem_mps import extract_frontier_cas_hamiltonian, prepare_3d_geometry_from_smiles

    geom = prepare_3d_geometry_from_smiles("NC(=O)NO", seed=42)  # Hydroxyurea
    cas = extract_frontier_cas_hamiltonian(geom, basis="sto-3g", ncas=4, nelecas=(2, 2))
    assert cas.n_qubits == 8
    assert cas.n_pauli_terms > 10
    assert np.max(np.abs(np.asarray(cas.qubit_hamiltonian.coeffs).imag)) < 1e-10

    # Project exact sparse Hamiltonian onto (Na=2, Nb=2) sector and compare against PySCF FCI
    na_diag = np.real(np.diag(cas.n_alpha_operator.to_matrix()))
    nb_diag = np.real(np.diag(cas.n_beta_operator.to_matrix()))
    sector = np.flatnonzero((np.abs(na_diag - 2.0) < 1e-6) & (np.abs(nb_diag - 2.0) < 1e-6))
    h_mat = cas.qubit_hamiltonian.to_matrix()
    e_jw_exact = float(np.min(np.linalg.eigvalsh(h_mat[np.ix_(sector, sector)])))
    assert abs(e_jw_exact - cas.e_fci_ha) < 1e-9


def test_aer_mps_zero_params_matches_hf_and_conserves_particle_and_spin() -> None:
    from cellgemma_plus.chem_mps import (
        extract_frontier_cas_hamiltonian,
        prepare_3d_geometry_from_smiles,
        solve_cas_via_aer_mps,
    )

    geom = prepare_3d_geometry_from_smiles("C=O", seed=7)
    cas = extract_frontier_cas_hamiltonian(geom, basis="sto-3g", ncas=4, nelecas=(2, 2))
    res0 = solve_cas_via_aer_mps(geom, cas, max_bond_dimension=16, max_iter=0)
    assert abs(res0.e_mps_ha - cas.e_hf_ha) < 1e-7
    assert res0.max_n_error < 1e-8
    assert res0.max_sz_error < 1e-8


def test_aer_mps_chemical_accuracy_and_chi_monotonicity_on_hydroxyurea() -> None:
    from cellgemma_plus.chem_mps import (
        extract_frontier_cas_hamiltonian,
        prepare_3d_geometry_from_smiles,
        solve_cas_via_aer_mps,
    )

    geom = prepare_3d_geometry_from_smiles("NC(=O)NO", seed=42)
    cas = extract_frontier_cas_hamiltonian(geom, basis="sto-3g", ncas=4, nelecas=(2, 2))

    res_low = solve_cas_via_aer_mps(geom, cas, max_bond_dimension=2, max_iter=8)
    res_hi = solve_cas_via_aer_mps(geom, cas, max_bond_dimension=16, max_iter=18)

    assert res_hi.e_mps_ha < cas.e_hf_ha - 1e-3  # Captures genuine electron correlation
    assert abs(res_hi.fci_error_ha) < 1.6e-3  # Chemical accuracy (< 1 kcal/mol vs exact CAS-FCI)
    assert res_hi.max_n_error < 1e-6
    assert res_hi.max_sz_error < 1e-6
    assert res_hi.e_mps_ha <= res_low.e_mps_ha + 1e-5


def test_drug_pair_interaction_geometry_and_mps_correlation_shift() -> None:
    from cellgemma_plus.chem_mps import evaluate_drug_interaction_mps

    # Electrophile carbonyl/enal proxy + cysteine-like thiol nucleophile proxy at 3.0 A separation
    inter = evaluate_drug_interaction_mps(
        "C=CC=O",
        "CS",
        separation_angstrom=3.0,
        basis="sto-3g",
        ncas=4,
        nelecas=(2, 2),
        max_bond_dimension=16,
        max_iter=18,
    )
    assert abs(inter.actual_min_distance_angstrom - 3.0) < 1e-3
    assert np.isfinite(inter.interaction_mps_kcal_mol)
    assert np.isfinite(inter.interaction_fci_kcal_mol)
    assert abs(inter.mps_vs_fci_interaction_error_kcal_mol) < 1.5
    assert "sto-3g" in inter.note.lower()


def test_featurize_small_molecule_mps_connects_to_cellgemma_types() -> None:
    from cellgemma_plus.chem_mps import featurize_small_molecule_mps

    pert = SmallMoleculePerturbation(drug_name="hydroxyurea", smiles="NC(=O)NO", concentration=1.0)
    feat = featurize_small_molecule_mps(pert, max_bond_dimension=16, max_iter=18)
    vec = feat["feature_vector"]
    assert isinstance(vec, np.ndarray) and vec.ndim == 1 and vec.size >= 8
    assert np.all(np.isfinite(vec))
    assert feat["provenance"]["drug_name"] == "hydroxyurea"
    assert feat["provenance"]["basis"] == "sto-3g"
    assert feat["provenance"]["bond_dimension"] == 16
