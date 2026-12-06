"""Controls for the MPS combination-effect gate harness (synthetic; no biology claim)."""
import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

_p = Path(__file__).resolve().parents[1] / "scripts" / "mps_gate" / "gate.py"
_spec = importlib.util.spec_from_file_location("mps_gate", _p)
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)


def test_statevector_marginals_match_aer_mps():
    with gate.float64_default():
        _check_aer()


def _check_aer():
    qiskit = pytest.importorskip("qiskit")
    aer = pytest.importorskip("qiskit_aer")
    import numpy as np
    from qiskit import QuantumCircuit

    L = 5
    rng = np.random.default_rng(3)
    h = torch.tensor(rng.normal(0, 0.8, L))
    J = torch.tensor(np.triu(rng.normal(0, 0.9, (L, L)), 1))
    gam, bet = torch.tensor([0.6]), torch.tensor([0.4])
    S = gate._spins(L)
    ours = gate.qaoa_marginals(h, J, gam, bet, S).numpy()

    qc = QuantumCircuit(L)
    qc.h(range(L))
    for i in range(L):
        qc.rz(2 * float(gam[0]) * float(h[i]), i)  # exp(-i g h Z)
    for i in range(L):
        for j in range(i + 1, L):
            if float(J[i, j]) != 0.0:
                qc.rzz(2 * float(gam[0]) * float(J[i, j]), i, j)
    for i in range(L):
        qc.rx(2 * float(bet[0]), i)  # exp(-i b X)
    qc.save_expectation_value  # ensure API present
    from qiskit.quantum_info import SparsePauliOp

    sim = aer.AerSimulator(method="matrix_product_state")
    qc2 = qc.copy()
    for i in range(L):
        label = ["I"] * L
        label[L - 1 - i] = "Z"
        qc2.save_expectation_value(SparsePauliOp("".join(label)), list(range(L)), label=f"z{i}")
    res = sim.run(qc2).result().data()
    theirs = np.array([res[f"z{i}"] for i in range(L)])
    np.testing.assert_allclose(ours, theirs, atol=1e-8)

    # Also verify gate.aer_mps_qaoa_marginals matches statevector under Fiedler reordering
    order = gate.fiedler_qubit_order(J.numpy())
    mps_ours = gate.aer_mps_qaoa_marginals(
        h.numpy(), J.numpy(), gam.numpy(), bet.numpy(), max_bond_dimension=32, qubit_order=order
    )
    np.testing.assert_allclose(ours, mps_ours, atol=1e-8)


def test_negative_control_additive_truth_fails_gate():
    out = gate.run_gate("additive", seed=0)
    assert out["gate_pass"] is False


def test_positive_control_non_qaoa_grn_coupled_beats_classical_and_additive():
    out = gate.run_gate("grn_coupled", seed=0)
    assert out["qaoa_beats"]["additive"]["significant"] is True
    assert out["qaoa_beats"]["bilinear"]["significant"] is True
    assert out["qaoa_beats"]["mlp"]["significant"] is True
    assert out["gate_pass"] is True


def test_classical_ising_can_veto_qaoa_gate_when_leak_removed():
    # Without privileged latent H, classical Boltzmann Ising ties/beats QAOA on seed=1, keeping gate falsifiable.
    out = gate.run_gate("grn_coupled", seed=1)
    assert out["qaoa_beats"]["additive"]["significant"] is True
    assert out["qaoa_beats"]["bilinear"]["significant"] is True
    assert out["mse"]["ising"] < out["mse"]["additive"]
    assert out["gate_pass"] is False


def test_importing_harness_does_not_change_global_dtype():
    assert torch.get_default_dtype() == torch.float32


def test_models_fit_without_privileged_latent_H_and_unseen_drug_split():
    with gate.float64_default():
        d = gate.make_data(L=5, n_single=16, n_pair=60, kind="grn_coupled", seed=1)
        tr, te, tr_drugs, te_drugs = gate.split_pairs_unseen_drug(d, n_single=16, seed=2)
        assert set(tr_drugs).isdisjoint(set(te_drugs))
        # Strip privileged true latent H completely; all models must fit from observed ys only!
        d_obs = {k: v for k, v in d.items() if k != "H"}
        bi = gate.fit_bilinear_ridge(d_obs, tr)
        mlp = gate.fit_mlp_pairwise(d_obs, tr, L=5, seed=0, steps=40)
        isg = gate.fit_ising(d_obs, tr, L=5, seed=0, steps=40)
        qaoa = gate.fit_qaoa(d_obs, tr, L=5, seed=0, steps=40)
        for fn in (bi, mlp, isg, qaoa):
            pred = fn(te)
            assert pred.shape == (len(te), 5)
            assert torch.all(torch.isfinite(pred))


def test_aer_mps_scaled_l16_and_fiedler_ordering():
    qiskit = pytest.importorskip("qiskit")
    aer = pytest.importorskip("qiskit_aer")
    import numpy as np

    L = 16
    rng = np.random.default_rng(11)
    h = np.zeros(L, dtype=np.float64)
    h[:4] = rng.normal(0.0, 0.7, 4)
    J = np.zeros((L, L), dtype=np.float64)
    for i in range(0, L - 1, 2):
        J[i, i + 1] = 0.6
    order = gate.fiedler_qubit_order(J)
    assert sorted(order.tolist()) == list(range(L))

    m_low = gate.aer_mps_qaoa_marginals(h, J, gammas=[0.5], betas=[0.4], max_bond_dimension=2, qubit_order=order)
    m_hi = gate.aer_mps_qaoa_marginals(h, J, gammas=[0.5], betas=[0.4], max_bond_dimension=16, qubit_order=order)
    assert m_low.shape == (L,) and m_hi.shape == (L,)
    assert np.all(np.isfinite(m_hi))
    assert np.all(np.abs(m_hi) <= 1.0 + 1e-7)
