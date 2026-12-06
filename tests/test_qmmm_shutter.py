"""Tests for closed-stream Quantum Shutter, PySCF 3D QM/MM pocket embedding, MPS backend, and CellGemma+ bridge."""

from __future__ import annotations

import numpy as np
import pytest

from cellgemma_plus.calibrate import CalibratedResidualHybrid, ManifoldWienerDenoiser


def _synthetic_pdb_pocket() -> str:
    """Minimal valid 2-residue crystal pocket PDB fragment (Cys145 + His41) for fast deterministic tests."""
    lines = [
        "ATOM      1  N   HIS A  41       2.000   4.500   0.000  1.00 20.00           N",
        "ATOM      2  CA  HIS A  41       2.500   5.800   0.300  1.00 20.00           C",
        "ATOM      3  C   HIS A  41       3.900   5.800   0.800  1.00 20.00           C",
        "ATOM      4  O   HIS A  41       4.500   6.800   0.900  1.00 20.00           O",
        "ATOM      5  CB  HIS A  41       2.400   6.700  -0.900  1.00 20.00           C",
        "ATOM      6  CG  HIS A  41       3.200   6.100  -2.000  1.00 20.00           C",
        "ATOM      7  ND1 HIS A  41       2.700   5.100  -2.800  1.00 20.00           N",
        "ATOM      8  CD2 HIS A  41       4.400   6.400  -2.500  1.00 20.00           C",
        "ATOM      9  CE1 HIS A  41       3.600   4.800  -3.700  1.00 20.00           C",
        "ATOM     10  NE2 HIS A  41       4.600   5.600  -3.600  1.00 20.00           N",
        "TER",
        "ATOM     11  N   CYS A 145      -5.000   0.000   2.000  1.00 20.00           N",
        "ATOM     12  CA  CYS A 145      -4.200   1.100   1.500  1.00 20.00           C",
        "ATOM     13  C   CYS A 145      -4.900   2.400   1.600  1.00 20.00           C",
        "ATOM     14  O   CYS A 145      -4.400   3.400   1.200  1.00 20.00           O",
        "ATOM     15  CB  CYS A 145      -2.900   1.200   2.300  1.00 20.00           C",
        "ATOM     16  SG  CYS A 145      -2.000  -0.300   2.500  1.00 20.00           S",
        "TER",
        "HETATM   17  C1  LIG C   1       1.000   0.500   0.500  1.00 20.00           C",
        "HETATM   18  O1  LIG C   1       1.500   1.400   1.200  1.00 20.00           O",
        "HETATM   19  N1  LIG C   1       0.200  -0.200   1.300  1.00 20.00           N",
        "HETATM   20  C2  LIG C   1      -0.300  -1.100   0.200  1.00 20.00           C",
        "HETATM   21  C3  LIG C   1       1.800  -0.400  -0.300  1.00 20.00           C",
        "HETATM   22  C4  LIG C   1       2.600  -1.200   0.500  1.00 20.00           C",
        "HETATM   23  C5  LIG C   1       0.800   1.200  -0.700  1.00 20.00           C",
        "HETATM   24  C6  LIG C   1       1.500   2.200  -1.400  1.00 20.00           C",
        "HETATM   25  N2  LIG C   1       2.800   0.500  -1.100  1.00 20.00           N",
        "HETATM   26  O2  LIG C   1       3.400   1.300  -0.400  1.00 20.00           O",
        "HETATM   27  C7  LIG C   1      -0.800   0.400  -1.500  1.00 20.00           C",
        "END",
    ]
    return "\n".join(lines) + "\n"


def test_shutter_readouts_deferred_gates_routing_and_hermite_gain() -> None:
    from cellgemma_plus.qmmm_shutter import ShutterSnapshot, shutter_readouts

    class _ToySpinBackend:
        def apply(self, snap: ShutterSnapshot, gates: tuple):
            psi = snap.state.copy()
            route = list(snap.logical_to_physical)
            for kind, arg in gates:
                if kind == "rx":
                    q, theta = arg
                    pq = route[q]
                    n = int(round(np.log2(len(psi))))
                    psi_t = psi.reshape([2] * n)
                    u = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
                    psi = np.moveaxis(np.tensordot(psi_t, u, axes=([pq], [1])), -1, pq).reshape(-1)
                elif kind == "route":
                    q1, q2 = arg
                    pq1, pq2 = route[q1], route[q2]
                    n = int(round(np.log2(len(psi))))
                    psi = np.swapaxes(psi.reshape([2] * n), pq1, pq2).reshape(-1)
                    route[q1], route[q2] = route[q2], route[q1]
            return ShutterSnapshot(psi, tuple(route))

        def observe_z(self, snap: ShutterSnapshot):
            n = int(round(np.log2(len(snap.state))))
            probs = (np.abs(snap.state) ** 2).reshape([2] * n)
            zs = []
            for lq in range(n):
                pq = snap.logical_to_physical[lq]
                axes = tuple(i for i in range(n) if i != pq)
                marg = probs.sum(axis=axes)
                zs.append(float(marg[0] - marg[1]))
            return tuple(zs)

    n_steps = 16
    dt = 0.08
    times = [i * dt for i in range(n_steps + 1)]
    chunks = [(("rx", (0, dt)), ("route", (0, 1))) if i == 5 else (("rx", (0, dt)),) for i in range(n_steps)]
    psi0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=complex)
    init = ShutterSnapshot(psi0, (0, 1))
    be = _ToySpinBackend()

    dense = [r for r in shutter_readouts(be, init, times, chunks, list(range(n_steps + 1)), mode="hermite") if r.kind == "I"]
    kf4 = [0, 4, 8, 12, 16]
    lin = [r for r in shutter_readouts(be, init, times, chunks, kf4, mode="linear") if r.kind in ("I", "B")]
    her = [r for r in shutter_readouts(be, init, times, chunks, kf4, mode="hermite") if r.kind in ("I", "B")]
    lkh = [r for r in shutter_readouts(be, init, times, chunks, kf4, mode="lookahead") if r.kind in ("I", "B")]

    z_ref = np.array([r.z for r in sorted(dense, key=lambda x: x.frame)])
    z_lin = np.array([r.z for r in sorted(lin, key=lambda x: x.frame)])
    z_her = np.array([r.z for r in sorted(her, key=lambda x: x.frame)])
    z_lkh = np.array([r.z for r in sorted(lkh, key=lambda x: x.frame)])

    # Exact cos(t) trajectory for logical qubit 0 despite mid-circuit SWAP!
    np.testing.assert_allclose(z_ref[:, 0], np.cos(np.asarray(times)), atol=1e-12)
    assert np.mean(np.abs(z_her[:, 0] - z_ref[:, 0])) < np.mean(np.abs(z_lin[:, 0] - z_ref[:, 0]))
    assert np.mean(np.abs(z_lkh[:, 0] - z_ref[:, 0])) < np.mean(np.abs(z_her[:, 0] - z_ref[:, 0]))
    # Keyframes agree bit-for-bit across all modes
    np.testing.assert_allclose(z_her[kf4], z_ref[kf4], atol=1e-12)


def test_mps_brickwork_shutter_backend_matches_dense_and_scales_to_12q() -> None:
    from cellgemma_plus.qmmm_shutter import (
        MpsBrickworkShutterBackend,
        ShutterSnapshot,
        shutter_readouts,
    )

    n_q = 4
    be_mps = MpsBrickworkShutterBackend(n_qubits=n_q, max_chi=16)
    init_mps = be_mps.initial_computational_snapshot(occupied_qubits=(0, 1))
    times = [0.0, 0.25, 0.5, 0.75, 1.0]
    # Include both single-qubit and adjacent two-qubit Rzz/Rxx gates across frames
    chunks = [
        (("rzz", (0, 1, 0.15)), ("rx", (1, 0.30)), ("rxx", (2, 3, -0.20))),
        (("rxx", (0, 1, 0.25)), ("rz", (2, 0.40)), ("route", (1, 2))),
        (("rzz", (1, 2, -0.18)), ("rx", (0, 0.22)), ("swap", (0, 1))),
        (("rxx", (2, 3, 0.19)), ("rx", (3, 0.15))),
    ]
    recs = [r for r in shutter_readouts(be_mps, init_mps, times, chunks, [0, 2, 4], mode="hermite") if r.kind == "I"]
    assert len(recs) == 3
    for r in recs:
        assert len(r.z) == n_q and all(-1.0 <= v <= 1.0 for v in r.z)

    # Exact verification against numpy 2^4 statevector at final frame
    psi = np.zeros(1 << n_q, dtype=complex)
    psi[(1 << (n_q - 1)) | (1 << (n_q - 2))] = 1.0  # occupied qubits 0, 1 -> bit 1
    route = [0, 1, 2, 3]
    I2 = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)

    def _apply_1q(state, pq, u):
        t = state.reshape([2] * n_q)
        return np.moveaxis(np.tensordot(t, u, axes=([pq], [1])), -1, pq).reshape(-1)

    def _apply_2q(state, pq1, pq2, u4):
        t = state.reshape([2] * n_q)
        m = np.moveaxis(t, [pq1, pq2], [-2, -1]).reshape(-1, 4)
        out = (m @ u4.T).reshape([2] * (n_q - 2) + [2, 2])
        return np.moveaxis(out, [-2, -1], [pq1, pq2]).reshape(-1)

    for ch in chunks:
        for op, arg in ch:
            if op == "rx":
                q, th = arg
                psi = _apply_1q(psi, route[q], np.cos(th / 2) * I2 - 1j * np.sin(th / 2) * X)
            elif op == "rz":
                q, th = arg
                psi = _apply_1q(psi, route[q], np.diag([np.exp(-0.5j * th), np.exp(0.5j * th)]))
            elif op == "rzz":
                q1, q2, th = arg
                em, ep = np.exp(-1j * th), np.exp(1j * th)
                psi = _apply_2q(psi, route[q1], route[q2], np.diag([em, ep, ep, em]))
            elif op == "rxx":
                q1, q2, th = arg
                u4 = np.cos(th) * np.eye(4) - 1j * np.sin(th) * np.kron(X, X)
                psi = _apply_2q(psi, route[q1], route[q2], u4)
            elif op == "route":
                q1, q2 = arg
                swap4 = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
                psi = _apply_2q(psi, route[q1], route[q2], swap4)
                route[q1], route[q2] = route[q2], route[q1]
            elif op == "swap":
                q1, q2 = arg
                swap4 = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
                psi = _apply_2q(psi, route[q1], route[q2], swap4)
    probs = (np.abs(psi) ** 2).reshape([2] * n_q)
    z_exact = []
    for lq in range(n_q):
        pq = route[lq]
        marg = probs.sum(axis=tuple(i for i in range(n_q) if i != pq))
        z_exact.append(float(marg[0] - marg[1]))
    np.testing.assert_allclose(recs[-1].z, z_exact, atol=1e-5)

    # Verify clean wide scaling on 12 qubits (zero 2^12 dense matrix allocation)
    be_12 = MpsBrickworkShutterBackend(n_qubits=12, max_chi=8)
    s12 = be_12.initial_computational_snapshot(occupied_qubits=(0, 1, 2, 3))
    c12 = [(("rzz", (k, k + 1, 0.08)), ("rxx", (k, k + 1, 0.05))) for k in range(11)]
    r12 = [r for r in shutter_readouts(be_12, s12, list(range(12)), c12, [0, 5, 11], mode="hermite") if r.kind == "I"]
    assert len(r12) == 3 and len(r12[-1].z) == 12


def test_real_pdb_qmmm_shutter_matches_fci_and_bridges_cellgemma(tmp_path) -> None:
    pytest.importorskip("rdkit")
    pytest.importorskip("pyscf")
    from cellgemma_plus.qmmm_shutter import (
        dock_ligand_in_pocket,
        evaluate_pocket_qmmm_shutter,
        load_pdb_pocket_mm,
        predict_qmmm_cell_response,
    )

    pdb_file = tmp_path / "mini_pocket.pdb"
    pdb_file.write_text(_synthetic_pdb_pocket(), encoding="utf-8")
    env = load_pdb_pocket_mm(pdb_file, protein_chain="A", cys_resseq="145", his_resseq="41")
    assert len(env.mm_coords) >= 16
    assert np.isfinite(env.mm_charges).all()

    pose = dock_ligand_in_pocket("C=CC=O", env, seed=42)
    assert pose.min_heavy_dist >= 1.5
    assert np.isfinite(pose.mm_coul_kcal)

    # Real PySCF QM/MM (MM charges included) + CAS(4e,4o) Adiabatic Quantum Shutter
    qres = evaluate_pocket_qmmm_shutter("C=CC=O", env, n_steps=96, total_time=20.0, seed=42)
    assert abs(qres.fci_gap_ha) < 1e-3  # Matches exact CASCI-FCI in MM field!
    assert qres.shutter_k4_her_mae <= qres.shutter_k4_lin_mae + 1e-9
    assert qres.n_mm_atoms == len(env.mm_coords)

    # End-to-end Drug Affinity -> CellGemma+ calibrated LFC response scaling
    ctrl = np.array([2.0, 1.5, 3.0, 0.5], dtype=np.float32)
    sat_delta = np.array([0.8, -0.6, 0.4, -0.4], dtype=np.float32)
    cal = CalibratedResidualHybrid(0.0, 1.0, 1.0, 0.0, 2.0, False)
    resp = predict_qmmm_cell_response(
        qmmm_result=qres,
        control_expression=ctrl,
        saturated_mean_shift=sat_delta,
        saturated_wiener_residual=np.zeros_like(ctrl),
        calibrator=cal,
        concentration_um=1.0,
        kd_um=1.0,
    )
    assert 0.49 < resp.fractional_occupancy < 0.51
    np.testing.assert_allclose(resp.predicted_lfc, 0.5 * sat_delta, atol=1e-4)
    assert float(resp.predicted_expression.min()) >= 0.0
