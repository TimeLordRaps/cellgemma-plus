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


@pytest.mark.slow
def test_negative_control_additive_truth_fails_gate():
    out = gate.run_gate("additive", seed=0)
    assert out["gate_pass"] is False


@pytest.mark.slow
def test_positive_control_coupled_truth_passes_gate():
    out = gate.run_gate("qaoa", seed=0)
    assert out["gate_pass"] is True


def test_importing_harness_does_not_change_global_dtype():
    assert torch.get_default_dtype() == torch.float32
