"""Tests for GeneralCellSim: arbitrary panels, asymmetric Jacobian, and multi-perturbation primitives."""

from __future__ import annotations

import numpy as np
import pytest

from cellgemma_plus.general_cellsim import GeneralCellSim, PerturbationSpec


def test_arbitrary_panel_from_embeddings_passes_trace_gate() -> None:
    rng = np.random.default_rng(42)
    genes = [f"G{i}" for i in range(60)]
    embed = rng.normal(size=(60, 32))
    sim = GeneralCellSim.from_embeddings(
        genes, embed, mode="dense_massaction", context_name="hepg2"
    )
    assert sim.trace_gate_max_abs_error < 1e-5
    assert sim.context_name == "hepg2"

    d_kd = sim.simulate(PerturbationSpec(kind="knockdown", targets=("G3",)))
    d_oe = sim.simulate(PerturbationSpec(kind="overexpression", targets=("G3",), strength=1.0))
    assert d_kd.shape == (60,)
    assert d_kd[3] < 0.0
    assert d_oe[3] > 0.0
    # Linear resolvent flips sign cleanly between -1 knockdown and +1 overexpression
    assert np.allclose(d_kd, -d_oe, atol=1e-10)


def test_asymmetric_jacobian_preserves_directionality_and_combo_perturbations() -> None:
    genes = ["A", "B", "C", "D"]
    # Directed cascade A -> B -> C, zero feedback
    jac = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.3, 0.0, 0.0, 0.0],
        [0.0, 0.3, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ])
    sim = GeneralCellSim.from_jacobian(
        genes, jac, symmetrize=False, decay=0.45, gain=1.0, spectral_cap=0.95, mass_action_r=0.05
    )
    assert np.linalg.norm(sim.operator - sim.operator.T) > 1e-3

    # Knocking down A propagates downstream to B and C; knocking down C does NOT propagate upstream to A
    d_a = sim.simulate(PerturbationSpec(kind="knockdown", targets=("A",)))
    d_c = sim.simulate(PerturbationSpec(kind="knockdown", targets=("C",)))
    assert abs(d_a[1]) > 1e-2 and abs(d_a[2]) > 1e-3
    assert abs(d_c[0]) < 1e-12 and abs(d_c[1]) < 1e-12

    # Combo knockdown of A + D adds both effects
    d_combo = sim.simulate(PerturbationSpec(kind="combo_knockdown", targets=("A", "D"), strength=(0.8, 0.5)))
    assert d_combo[0] < 0.0 and d_combo[3] < 0.0

    # Custom shock vector (e.g., drug signature) and resolvent vs iterative trace consistency
    vec_pert = PerturbationSpec(kind="vector", vector=np.array([0.4, -0.2, 0.0, 0.1]))
    d_res = sim.simulate(vec_pert, use_resolvent=True)
    d_iter = sim.simulate(vec_pert, use_resolvent=False, steps=500)
    assert np.allclose(d_res, d_iter, atol=1e-10)

    # Hybrid prediction
    hyb = sim.hybrid_predict({"A": -0.5, "B": -0.1, "C": 0.0, "D": 0.2}, vec_pert, alpha=0.2)
    assert hyb.shape == (4,)
    assert np.allclose(hyb, np.array([-0.5, -0.1, 0.0, 0.2]) + 0.2 * d_res)

    with pytest.raises(KeyError, match="MISSING"):
        sim.simulate(PerturbationSpec(kind="knockdown", targets=("MISSING",)))


def test_signed_pc1_introduces_repressive_couplings() -> None:
    from cellgemma_plus.general_cellsim import build_embedding_operator

    rng = np.random.default_rng(7)
    # Two anti-correlated modules along PC1
    mod_a = np.hstack([np.full((15, 1), 3.0), rng.normal(0.0, 0.2, size=(15, 7))])
    mod_b = np.hstack([np.full((15, 1), -3.0), rng.normal(0.0, 0.2, size=(15, 7))])
    emb = np.vstack([mod_a, mod_b])
    op_unsigned = build_embedding_operator(emb, signed_pc1=False)
    op_signed = build_embedding_operator(emb, signed_pc1=True)
    assert np.all(op_unsigned >= 0.0)
    assert np.any(op_signed < 0.0)
    # Cross-block interactions should become inhibitory or remain separated cleanly while spectral norm stays bounded
    assert np.linalg.norm(op_signed, ord=2) < 1.0
