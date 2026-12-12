"""The compiled block is admissible only when its trace matches NumPy."""

from __future__ import annotations

import numpy as np
import torch

from cellgemma_plus.virtual_cell import (
    SPEC_CORRELATION,
    CompiledCell,
    factorize_bilinear,
    SPEC_RELATIVE_ERROR,
    ExactTransitionBlock,
    ReferenceCell,
    make_reference_cell,
    passes_trace_spec,
    replay_block,
    verify_bilinear_hill,
    verify_composite_trace,
    verify_hill_quotient,
    verify_mass_action,
    verify_readout,
    verify_hill_factor,
    verify_transition,
)


def test_reference_update_and_readout_are_exact() -> None:
    cell = make_reference_cell(dimension=8, outputs=3, seed=7)
    state = np.arange(8, dtype=np.float64)
    shock = np.linspace(-0.5, 0.5, 8)

    updated = cell.step(state, shock)
    expected = shock + cell.operator @ state

    np.testing.assert_allclose(updated, expected)
    np.testing.assert_allclose(cell.read(updated), cell.readout @ expected)
    assert np.linalg.norm(cell.operator, ord=2) < 1.0


def test_noncontractive_operator_is_rejected() -> None:
    operator = np.eye(4) * 1.2
    readout = np.eye(4)
    try:
        from cellgemma_plus.virtual_cell import ReferenceCell

        ReferenceCell(operator, readout)
    except ValueError as exc:
        assert "contractive" in str(exc)
    else:
        raise AssertionError("non-contractive operator was accepted")


def test_one_block_matches_five_numpy_steps_within_spec() -> None:
    cell = make_reference_cell(dimension=64, outputs=16, spectral_norm=0.45, seed=0)
    rng = np.random.default_rng(123)
    shocks = rng.normal(scale=0.25, size=(8, 64))

    reports = verify_transition(cell, shocks, steps=5)

    assert len(reports) == 8
    assert all(passes_trace_spec(report) for report in reports)
    assert max(report["relative_error"] for report in reports) < SPEC_RELATIVE_ERROR
    assert min(report["correlation"] for report in reports) >= SPEC_CORRELATION


def test_gelu_cancellation_is_not_accidental_for_large_state() -> None:
    cell = make_reference_cell(dimension=32, outputs=4, spectral_norm=0.8, seed=11)
    shock = np.linspace(-2.0, 2.0, 32)
    initial = np.linspace(1.5, -1.5, 32)
    reference = cell.trace(shock, steps=5, state=initial)

    block = ExactTransitionBlock(cell)
    compiled = replay_block(
        block,
        torch.from_numpy(shock.astype(np.float32)),
        steps=5,
        state=torch.from_numpy(initial.astype(np.float32)),
    ).squeeze(0).numpy()

    gap = np.max(np.abs(compiled - reference))
    assert gap < 1e-4


def test_hill_reference_is_bounded_and_rejected_by_linear_compiler() -> None:
    cell = make_reference_cell(dimension=4, outputs=2, seed=5, bilinear_scale=0.2)
    state = np.array([10.0, -10.0, 10.0, -10.0])
    shock = np.ones(4)

    updated = cell.step(state, shock)
    linear = shock + cell.operator @ state
    interaction = np.einsum("ijk,j,k->i", cell.bilinear, state, state)

    np.testing.assert_allclose(updated, linear + interaction / (1.0 + interaction * interaction))
    assert np.max(np.abs(updated - linear)) < 0.5
    try:
        ExactTransitionBlock(cell)
    except ValueError as exc:
        assert "Hill" in str(exc)
    else:
        raise AssertionError("linear compiler accepted a bilinear specification")


def test_rank_one_hill_factor_matches_numpy() -> None:
    rng = np.random.default_rng(19)
    dimension = 16
    left = rng.normal(size=dimension)
    right = rng.normal(size=dimension)
    states = np.stack([
        rng.normal(scale=0.1, size=dimension),
        rng.normal(scale=1.0, size=dimension),
        rng.normal(scale=3.0, size=dimension),
    ])

    errors = verify_hill_factor(left, right, states)

    assert max(errors) < 1e-4


def test_factorized_hill_tensor_matches_numpy_contraction() -> None:
    rng = np.random.default_rng(23)
    dimension = 8
    factors = 3
    left = rng.normal(scale=0.3, size=(factors, dimension))
    right = rng.normal(scale=0.3, size=(factors, dimension))
    states = np.stack([
        rng.normal(scale=0.2, size=dimension),
        rng.normal(scale=1.5, size=dimension),
    ])

    errors = verify_bilinear_hill(left, right, states)

    assert max(errors) < 1e-4


def test_residual_addition_is_canceled_in_the_weights() -> None:
    cell = make_reference_cell(dimension=16, outputs=4, spectral_norm=0.45, seed=9)
    state = np.linspace(-0.7, 0.9, 16)
    shock = np.linspace(0.4, -0.3, 16)
    block = ExactTransitionBlock(cell)
    compiled = block(
        torch.from_numpy(state.astype(np.float32)),
        torch.from_numpy(shock.astype(np.float32)),
    ).detach().cpu().numpy()
    stored = block.up_proj.weight[:, : cell.dimension].detach().cpu().numpy() * block.shift

    np.testing.assert_allclose(stored, cell.operator - np.eye(cell.dimension), atol=1e-6)
    np.testing.assert_allclose(compiled, shock + cell.operator @ state, atol=1e-4)
    assert np.max(np.abs(compiled - state)) > 1e-2


def test_sparse_operator_remains_sparse_after_compilation() -> None:
    cell = make_reference_cell(
        dimension=64,
        outputs=16,
        spectral_norm=0.45,
        seed=0,
        sparsity=0.9,
    )
    shocks = np.random.default_rng(123).normal(scale=0.25, size=(4, 64))
    block = ExactTransitionBlock(cell)
    compiled = block.up_proj.weight[:, : cell.dimension].detach().cpu().numpy() * block.shift
    off_diagonal = ~np.eye(cell.dimension, dtype=bool)

    reports = verify_transition(cell, shocks, steps=5, block=block)

    assert np.mean(cell.operator == 0.0) > 0.8
    np.testing.assert_array_equal(
        (compiled == 0.0)[off_diagonal],
        (cell.operator == 0.0)[off_diagonal],
    )
    assert all(passes_trace_spec(report) for report in reports)
    assert max(report["max_abs_error"] for report in reports) < 1e-4


def test_compiled_readout_matches_numpy() -> None:
    cell = make_reference_cell(dimension=16, outputs=5, seed=13)
    rng = np.random.default_rng(13)
    states = rng.normal(size=(3, 16)) * np.array([0.1, 1.0, 4.0])[:, None]

    errors = verify_readout(cell.readout, states)

    assert max(errors) < 1e-4


def test_compiled_mass_action_matches_numpy() -> None:
    rates = np.array([0.0, 0.05, 0.2, 0.8, 1.5])
    rng = np.random.default_rng(17)
    states = rng.normal(size=(3, 5)) * np.array([0.2, 1.0, 3.0])[:, None]

    errors = verify_mass_action(rates, states)

    assert max(errors) < 1e-4


def test_bounded_hill_quotient_matches_numpy_at_small_and_large_inputs() -> None:
    values = np.array([
        0.0, 1e-6, -1e-6, 1e-2, -1e-2, 0.1, -0.5, 1.0, -1.0,
        2.0, 5.0, 10.0, -20.0, 50.0, 100.0, 1e3, -1e3,
    ])

    errors = verify_hill_quotient(values, scale=1.0)

    assert max(errors) < 1e-4


def test_composite_linear_and_hill_trace_passes_gate() -> None:
    cell = make_reference_cell(dimension=8, outputs=2, spectral_norm=0.45, seed=4)
    rng = np.random.default_rng(29)
    left = rng.normal(scale=0.05, size=(2, 8))
    right = rng.normal(scale=0.05, size=(2, 8))
    shocks = rng.normal(scale=0.2, size=(4, 8))

    reports = verify_composite_trace(cell, shocks, left, right, steps=5)

    assert all(passes_trace_spec(report) for report in reports)
    assert max(report["max_abs_error"] for report in reports) < 1e-4
    assert max(report["readout_abs_error"] for report in reports) < 1e-4


def test_sixty_four_dimensional_bounded_hill_trace_passes_gate() -> None:
    cell = make_reference_cell(dimension=64, outputs=16, spectral_norm=0.45, seed=31, sparsity=0.85)
    rng = np.random.default_rng(37)
    left = rng.normal(scale=0.08, size=(4, 64))
    right = rng.normal(scale=0.08, size=(4, 64))
    shocks = rng.normal(scale=0.15, size=(2, 64))

    reports = verify_composite_trace(cell, shocks, left, right, steps=5)

    assert all(passes_trace_spec(report) for report in reports)
    assert max(report["max_abs_error"] for report in reports) < 1e-3
    assert max(report["readout_abs_error"] for report in reports) < 1e-4


def test_mass_action_changes_the_compiled_trace() -> None:
    cell = make_reference_cell(dimension=4, outputs=2, spectral_norm=0.45, seed=8)
    rates = np.array([0.0, 0.1, 0.3, 0.6])
    consuming = ReferenceCell(cell.operator, cell.readout, mass_action=rates)
    left = np.array([[0.2, 0.0, 0.0, 0.0]])
    right = np.array([[0.2, 0.0, 0.0, 0.0]])
    shock = np.array([0.4, -0.2, 0.3, 0.1])

    plain = verify_composite_trace(cell, shock.reshape(1, -1), left, right, steps=5)
    consumed = verify_composite_trace(consuming, shock.reshape(1, -1), left, right, steps=5)
    reference = consuming.trace(shock, steps=5)
    without = cell.trace(shock, steps=5)

    assert np.max(np.abs(reference - without)) > 1e-3
    assert passes_trace_spec(plain[0]) and passes_trace_spec(consumed[0])
    assert consumed[0]["max_abs_error"] < 1e-4
    assert consumed[0]["readout_abs_error"] < 1e-4


def test_large_hill_interaction_uses_the_compiled_bound() -> None:
    cell = make_reference_cell(dimension=4, outputs=2, spectral_norm=0.45, seed=8)
    left = np.array([[2.0, 0.0, 0.0, 0.0]])
    right = np.array([[2.0, 0.0, 0.0, 0.0]])
    shock = np.array([3.0, 0.0, 0.0, 0.0])
    bilinear = np.einsum("fi,fj,fk->ijk", left, right, right)
    quadratic = np.einsum("ijk,j,k->i", bilinear, shock, shock)
    bounded = quadratic / (1.0 + quadratic * quadratic)
    assert np.max(np.abs(quadratic - bounded)) > 1.0

    reports = verify_composite_trace(cell, shock.reshape(1, -1), left, right, steps=5)

    assert passes_trace_spec(reports[0])
    assert reports[0]["max_abs_error"] < 1e-4
    assert reports[0]["readout_abs_error"] < 1e-4


def test_trace_gate_rejects_a_perturbed_operator(monkeypatch) -> None:
    cell = make_reference_cell(dimension=16, outputs=2, seed=3)
    shock = np.ones((1, 16))
    faithful = verify_transition(cell, shock, steps=3)
    assert passes_trace_spec(faithful[0])

    wrong = ExactTransitionBlock(cell)
    with torch.no_grad():
        wrong.up_proj.weight.add_(0.05)
    drifted = verify_transition(cell, shock, steps=3, block=wrong)

    assert not passes_trace_spec(drifted[0])


def _small_cell(**kw):
    rng = np.random.default_rng(0)
    dim = 12
    A = rng.normal(size=(dim, dim))
    A *= 0.45 / np.linalg.norm(A, ord=2)
    return ReferenceCell(A, np.eye(dim), **kw), rng


def test_compiled_cell_linear_passes_gate() -> None:
    cell, rng = _small_cell()
    machine = CompiledCell(cell)
    reports = machine.verify(rng.normal(scale=0.25, size=(3, cell.dimension)))
    assert all(passes_trace_spec(r) for r in reports)


def test_compiled_cell_mass_action_passes_gate() -> None:
    cell, rng = _small_cell(mass_action=np.full(12, 0.1))
    machine = CompiledCell(cell)
    reports = machine.verify(rng.normal(scale=0.25, size=(3, cell.dimension)))
    assert all(passes_trace_spec(r) for r in reports)


def test_compiled_cell_bilinear_passes_gate() -> None:
    _, rng = _small_cell()
    dim = 12
    left = rng.normal(scale=0.3, size=(2, dim))
    right = rng.normal(scale=0.3, size=(2, dim))
    bilinear = np.einsum("fi,fj,fk->ijk", left, right, right)
    cell, _ = _small_cell(bilinear=bilinear, hill_scale=1.5)
    machine = CompiledCell(cell, hill_rank=2)
    assert machine.factorization_rel_error < 1e-6
    reports = machine.verify(rng.normal(scale=0.25, size=(3, dim)))
    assert all(passes_trace_spec(r) for r in reports)


def test_factorize_bilinear_recovers_exact_tensor() -> None:
    rng = np.random.default_rng(1)
    dim = 10
    left = rng.normal(scale=0.3, size=(3, dim))
    right = rng.normal(scale=0.3, size=(3, dim))
    bilinear = np.einsum("fi,fj,fk->ijk", left, right, right)
    L, R = factorize_bilinear(bilinear, 3)
    approx = np.einsum("fi,fj,fk->ijk", L, R, R)
    assert np.linalg.norm(approx - bilinear) / np.linalg.norm(bilinear) < 1e-4


def test_compiled_cell_rejects_unfactorizable_bilinear() -> None:
    cell, rng = _small_cell()
    dim = cell.dimension
    bilinear = rng.normal(scale=0.3, size=(dim, dim, dim))
    bad = ReferenceCell(cell.operator, cell.readout, bilinear=bilinear)
    try:
        CompiledCell(bad, hill_rank=1, factor_tol=1e-6)
    except ValueError:
        return
    raise AssertionError("expected factorization tolerance failure")
