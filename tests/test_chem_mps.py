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


def test_atom_lumo_weights_and_electrophilicity_conservation() -> None:
    from cellgemma_plus.chem_mps import extract_frontier_cas_hamiltonian, prepare_3d_geometry_from_smiles

    g_ewg = prepare_3d_geometry_from_smiles("C=CC#N", seed=42)
    g_amide = prepare_3d_geometry_from_smiles("C=CC(=O)N", seed=42)
    cas_ewg = extract_frontier_cas_hamiltonian(g_ewg, basis="sto-3g", ncas=4, nelecas=(2, 2))
    cas_amide = extract_frontier_cas_hamiltonian(g_amide, basis="sto-3g", ncas=4, nelecas=(2, 2))

    assert len(cas_ewg.atom_lumo_weights) == g_ewg.n_atoms
    assert abs(sum(cas_ewg.atom_lumo_weights) - 1.0) < 1e-8
    assert min(cas_ewg.atom_lumo_weights) >= -1e-4
    assert cas_ewg.electrophilicity_omega_ha > cas_amide.electrophilicity_omega_ha


def test_covalent_site_detection_and_stoichiometric_adduct_conservation() -> None:
    from collections import Counter
    from rdkit import Chem
    from cellgemma_plus.chem_mps import build_covalent_thiol_intermediates, identify_reactive_site

    with pytest.raises(ValueError):
        identify_reactive_site("CCCCCC", require_covalent=True)

    # 1. Michael acceptor + thiolate / thiol
    m_site = identify_reactive_site("C=CC(=O)Nc1ccccc1", require_covalent=True)
    assert m_site.mechanism == "michael_acceptor"
    assert m_site.electrophile_atom_idx == 0

    rxn_m = build_covalent_thiol_intermediates("C=CC(=O)NC", thiol_smiles="CS")
    assert rxn_m["carbanion_smiles"] is not None
    assert Chem.MolFromSmiles(rxn_m["adduct_smiles"]) is not None
    # Verify exact heavy-atom conservation (adduct == warhead + thiol)
    w_counts = Counter(a.GetSymbol() for a in Chem.AddHs(Chem.MolFromSmiles(rxn_m["warhead_smiles"])).GetAtoms())
    t_counts = Counter(a.GetSymbol() for a in Chem.AddHs(Chem.MolFromSmiles(rxn_m["thiol_neutral_smiles"])).GetAtoms())
    a_counts = Counter(a.GetSymbol() for a in Chem.AddHs(Chem.MolFromSmiles(rxn_m["adduct_smiles"])).GetAtoms())
    assert a_counts == w_counts + t_counts

    # 2. Chloroacetamide SN2 displacement + leaving chloride conservation
    s_site = identify_reactive_site("CNC(=O)CCl", require_covalent=True)
    assert s_site.mechanism == "haloacetamide_sn2"
    rxn_s = build_covalent_thiol_intermediates("CNC(=O)CCl", thiol_smiles="CS")
    assert rxn_s["leaving_ion_smiles"] == "[Cl-]"
    assert Chem.GetFormalCharge(Chem.MolFromSmiles(rxn_s["adduct_smiles"])) == 0
    w2 = Counter(a.GetSymbol() for a in Chem.AddHs(Chem.MolFromSmiles(rxn_s["warhead_smiles"])).GetAtoms())
    t2 = Counter(a.GetSymbol() for a in Chem.AddHs(Chem.MolFromSmiles(rxn_s["thiolate_smiles"])).GetAtoms())
    p2 = Counter(a.GetSymbol() for a in Chem.AddHs(Chem.MolFromSmiles(rxn_s["adduct_smiles"])).GetAtoms())
    l2 = Counter(a.GetSymbol() for a in Chem.AddHs(Chem.MolFromSmiles(rxn_s["leaving_ion_smiles"])).GetAtoms())
    assert p2 + l2 == w2 + t2


def test_covalent_warhead_mps_interaction_and_site_alignment() -> None:
    from cellgemma_plus.chem_mps import evaluate_covalent_warhead_mps

    res = evaluate_covalent_warhead_mps(
        "C=CC=O",
        separation_angstrom=3.0,
        basis="sto-3g",
        ncas=4,
        nelecas=(2, 2),
        max_bond_dimension=16,
        max_iter=10,
        compute_adduct=True,
    )
    assert res.mechanism == "michael_acceptor"
    assert abs(res.site_separation_angstrom - 3.0) < 0.02
    assert abs(res.electrophile_lumo_weight) >= 0.0
    assert res.charge_transfer_thiolate_to_warhead_e > 0.0
    assert np.isfinite(res.adduct_rxn_mps_kcal_mol)
    assert abs(res.max_fci_error_ha) < 2.0e-3


def test_drug_pair_interaction_reports_cross_frontier_and_site_alignment() -> None:
    from cellgemma_plus.chem_mps import evaluate_drug_interaction_mps

    inter = evaluate_drug_interaction_mps(
        "O=C1NC2=CC=CC=C2C1=O",
        "CS",
        separation_angstrom=3.0,
        basis="sto-3g",
        ncas=4,
        nelecas=(2, 2),
        max_bond_dimension=16,
        max_iter=8,
        site_aware=True,
    )
    assert inter.site_aligned is True
    assert abs(inter.actual_min_distance_angstrom - 3.0) < 1e-2
    assert np.isfinite(inter.cross_frontier_gap_ev)
    assert np.isfinite(inter.entropy_shift)

