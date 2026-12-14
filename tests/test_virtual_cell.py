"""The compiled block is admissible only when its trace matches NumPy."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cellgemma_plus.virtual_cell import (
    SPEC_CORRELATION,
    BilinearHillBlock,
    BoundedHillQuotient,
    CompiledCell,
    CompositeHillMachine,
    ExactReadout,
    LinearMassActionMachine,
    MassActionBlock,
    factorize_bilinear,
    SPEC_RELATIVE_ERROR,
    ExactTransitionBlock,
    HillTransitionBlock,
    ReferenceCell,
    make_reference_cell,
    passes_trace_spec,
    replay_block,
    trace_errors,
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


def test_reference_step_rejects_misshapen_or_nonfinite_inputs() -> None:
    cell = make_reference_cell(dimension=8, outputs=3, seed=7)
    good_state = np.zeros(8)
    good_shock = np.zeros(8)

    # Regression: non-finite state/shock used to propagate silently into
    # traces and verification reports.
    with pytest.raises(ValueError, match="state must contain only finite values"):
        cell.step(np.full(8, np.nan), good_shock)
    with pytest.raises(ValueError, match="shock must contain only finite values"):
        cell.step(good_state, np.full(8, np.inf))
    with pytest.raises(ValueError, match=r"state must have shape \(8,\)"):
        cell.step(np.zeros(3), good_shock)
    with pytest.raises(ValueError, match=r"shock must have shape \(8,\)"):
        cell.step(good_state, np.zeros((2, 8)))


def test_reference_read_rejects_misshapen_or_nonfinite_state() -> None:
    cell = make_reference_cell(dimension=8, outputs=3, seed=7)

    # Regression: read() used to silently return NaN outputs for non-finite
    # states and surface raw matmul errors for misshapen states, unlike step().
    with pytest.raises(ValueError, match="state must contain only finite values"):
        cell.read(np.full(8, np.nan))
    with pytest.raises(ValueError, match="state must contain only finite values"):
        cell.read(np.full(8, np.inf))
    with pytest.raises(ValueError, match=r"state must have shape \(8,\)"):
        cell.read(np.zeros(3))
    with pytest.raises(ValueError, match=r"state must have shape \(8,\)"):
        cell.read(np.zeros((2, 8)))


def test_trace_gate_rejects_nonfinite_or_misshapen_inputs() -> None:
    good = np.zeros((2, 3))
    # Regression: non-finite traces used to produce NaN metrics instead of
    # failing at the gate, and 1-D inputs were silently scored as traces.
    with pytest.raises(ValueError, match="reference trace must contain only finite"):
        trace_errors(np.full((2, 3), np.nan), good)
    with pytest.raises(ValueError, match="candidate trace must contain only finite"):
        trace_errors(good, np.full((2, 3), np.inf))
    with pytest.raises(ValueError, match="traces must be 2-D"):
        trace_errors(np.zeros(3), np.zeros(3))
    with pytest.raises(ValueError, match="trace metrics must be finite"):
        passes_trace_spec({"relative_error": 0.0, "correlation": float("inf")})
    with pytest.raises(ValueError, match="trace metrics must be finite"):
        passes_trace_spec({"relative_error": float("nan"), "correlation": 1.0})
    with pytest.raises(ValueError, match="missing required trace metrics"):
        passes_trace_spec({"relative_error": 0.0})
    with pytest.raises(ValueError, match="errors must be a dict"):
        passes_trace_spec(None)  # type: ignore[arg-type]


def test_trace_gate_rejects_malformed_metric_and_trace_types() -> None:
    from decimal import Decimal
    from fractions import Fraction

    # Regression: bool/str/np.complex metric values were float()-converted
    # (True -> 1.0, "0.001" -> 0.001, imaginary parts discarded), letting
    # malformed reports pass/fail the gate silently.
    for bad, match in [
        (True, "must be a real numeric value, got bool"),
        (np.bool_(True), "must be a real numeric value, got bool"),
        ("0.001", "must be a real numeric value, got str"),
        (0.001 + 1j, "must be a real numeric value, got complex"),
        (np.complex128(0.001 + 1j), "must be a real numeric value, got complex"),
        (None, "must be a real numeric value, got NoneType"),
        ([0.001], "must be a real numeric value, got list"),
    ]:
        with pytest.raises(TypeError, match=match):
            passes_trace_spec({"relative_error": bad, "correlation": 1.0})  # type: ignore[dict-item]
        with pytest.raises(TypeError, match=match):
            passes_trace_spec({"relative_error": 0.0, "correlation": bad})  # type: ignore[dict-item]

    # Genuine real numerics still evaluate correctly.
    assert passes_trace_spec({"relative_error": Decimal("0.001"), "correlation": Fraction(1, 1)}) is True
    assert passes_trace_spec({"relative_error": np.float32(0.5), "correlation": 1.0}) is False

    good = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 3.0]])
    # Regression: bool/string trace containers were silently cast to float,
    # and object/complex containers produced plausible metrics or raw errors.
    for bad_ref, match in [
        ("ab", "reference trace must be a real numeric array, got str"),
        (b"ab", "reference trace must be a real numeric array, got bytes"),
        (None, "reference trace must be a real numeric array, got NoneType"),
        ([[True, False]] * 3, "reference trace must be a real numeric array, got dtype bool"),
        ([["1", "2"]] * 3, "reference trace must be a real numeric array, got dtype <U1"),
        (np.array([[1 + 1j, 2.0]] * 3), "reference trace must be real-valued, got complex"),
        ({"a": 1.0}, "reference trace must be real-valued, got complex/object values"),
    ]:
        with pytest.raises((TypeError, ValueError), match=match):
            trace_errors(bad_ref, good)  # type: ignore[arg-type]
        with pytest.raises((TypeError, ValueError), match=match.replace("reference trace", "candidate trace")):
            trace_errors(good, bad_ref)  # type: ignore[arg-type]

    # Decimal/Fraction traces remain valid real inputs.
    dec_trace = [[Decimal("1"), Fraction(2, 1)]] * 3
    result = trace_errors(dec_trace, good)  # type: ignore[arg-type]
    assert set(result) == {"relative_error", "correlation", "max_abs_error"}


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


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_reference_cell_terms_are_rejected(bad: float) -> None:
    operator = np.eye(4) * 0.5
    readout = np.eye(4)
    bilinear = np.zeros((4, 4, 4))
    bilinear[0, 0, 0] = bad

    with pytest.raises(ValueError, match="bilinear interaction must be finite"):
        ReferenceCell(operator, readout, bilinear=bilinear)
    with pytest.raises(ValueError, match="hill_scale must be finite and positive"):
        ReferenceCell(operator, readout, hill_scale=bad)
    with pytest.raises(ValueError, match="mass-action rates must be finite"):
        ReferenceCell(operator, readout, mass_action=np.array([0.1, bad, 0.2, 0.3]))
    with pytest.raises(ValueError, match="bilinear_scale must be finite and non-negative"):
        make_reference_cell(dimension=4, outputs=2, bilinear_scale=bad)


def test_reference_cell_rejects_degenerate_dimensions() -> None:
    # Regression: a 0x0 operator used to pass the contractivity check
    # vacuously, and the factory emitted divide-by-zero warnings.
    with pytest.raises(ValueError, match="operator dimension must be positive"):
        ReferenceCell(np.zeros((0, 0)), np.zeros((0, 0)))
    with pytest.raises(ValueError, match="readout must have at least one output"):
        ReferenceCell(np.eye(2) * 0.5, np.zeros((0, 2)))
    with pytest.raises(ValueError, match="dimension must be positive"):
        make_reference_cell(dimension=0)
    with pytest.raises(ValueError, match="outputs must be positive"):
        make_reference_cell(dimension=4, outputs=0)


@pytest.mark.parametrize(
    "steps,match",
    [
        (2.5, "steps must be a positive integer"),
        (True, "steps must be a positive integer"),
        (float("nan"), "steps must be a positive integer"),
        ("2", "steps must be a positive integer"),
        (0, "steps must be positive"),
    ],
)
def test_replay_paths_reject_invalid_steps(steps, match: str) -> None:
    cell = make_reference_cell(dimension=4, outputs=2, seed=7)
    shock = np.zeros(4)
    block = ExactTransitionBlock(cell)
    compiled = CompiledCell(cell)

    # Regression: float/bool/string steps used to fail deep in range() with a
    # raw TypeError (or silently coerce True to one step) instead of failing
    # at the replay boundary with a clear message.
    with pytest.raises(ValueError, match=match):
        cell.trace(shock, steps)
    with pytest.raises(ValueError, match=match):
        replay_block(block, torch.from_numpy(shock.astype(np.float32)), steps)
    with pytest.raises(ValueError, match=match):
        compiled.replay(torch.from_numpy(shock.astype(np.float32)), steps)


def test_verify_transition_rejects_empty_shocks() -> None:
    cell = make_reference_cell(dimension=8, outputs=3, seed=7)
    # Regression: zero shock rows used to return an empty report list, which
    # passes "all reports within spec" checks vacuously.
    with pytest.raises(ValueError, match="at least one row"):
        verify_transition(cell, np.zeros((0, 8)), steps=5)


def test_verify_transition_rejects_malformed_shock_arrays() -> None:
    cell = make_reference_cell(dimension=6, seed=0)
    # Regression: shocks were cast via np.asarray(dtype=float64), silently
    # verifying bool/string/complex perturbations as if they were numeric.
    for bad, match in [
        (np.array([[True] * 6] * 2), "shocks must be a real numeric array, got dtype bool"),
        ([["1"] * 6] * 2, "shocks must be a real numeric array"),
        (np.array([[1 + 1j] * 6] * 2), "shocks must be real-valued, got complex dtype"),
        (np.array([["1"] * 6] * 2, dtype=object), "shocks must be real-valued"),
        ("abc", "shocks must be a real numeric array, got str"),
        (None, "shocks must be a real numeric array, got NoneType"),
    ]:
        with pytest.raises(TypeError, match=match):
            verify_transition(cell, bad)  # type: ignore[arg-type]
    reports = verify_transition(cell, [[0.0] * 6, [0.1] * 6], steps=2)
    assert len(reports) == 2


def test_compiled_and_composite_verifiers_reject_malformed_cell_and_shocks() -> None:
    cell = make_reference_cell(dimension=6, seed=0)
    # Regression: wrong-typed cells crashed raw on .dimension, and verifier
    # shocks were cast via np.asarray(dtype=float64), silently accepting
    # bool/string/complex perturbations.
    for bad, typename in [("x", "str"), (123, "int"), (None, "NoneType"), ([], "list")]:
        with pytest.raises(TypeError, match=f"cell must be a ReferenceCell, got {typename}"):
            CompiledCell(bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=f"cell must be a ReferenceCell, got {typename}"):
            verify_composite_trace(bad, np.zeros((1, 6)), np.zeros((1, 6)), np.zeros((1, 6)))  # type: ignore[arg-type]
    machine = CompiledCell(cell)
    left = right = np.zeros((1, 6))
    for bad, match in [
        (np.array([[True] * 6]), "shocks must be a real numeric array, got dtype bool"),
        ([["1"] * 6], "shocks must be a real numeric array"),
        (np.array([[1 + 1j] * 6]), "shocks must be real-valued, got complex dtype"),
    ]:
        with pytest.raises(TypeError, match=match):
            machine.verify(bad, steps=2)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=match):
            verify_composite_trace(cell, bad, left, right, steps=2)  # type: ignore[arg-type]
    assert len(machine.verify(np.zeros((1, 6)), steps=2)) == 1
    assert len(verify_composite_trace(cell, np.zeros((1, 6)), left, right, steps=2)) == 1


def test_replay_entry_points_reject_malformed_tensors() -> None:
    cell = make_reference_cell(dimension=6, seed=0)
    block = ExactTransitionBlock(cell)
    machine = CompiledCell(cell)
    good = torch.zeros(6)
    # Regression: replay entry points crashed deep in torch with confusing
    # dtype errors (or silently produced NaN traces) for malformed tensors.
    bad_shocks = [
        ([0.0] * 6, "shock must be a torch.Tensor, got list"),
        (np.zeros(6), "shock must be a torch.Tensor, got ndarray"),
        (None, "shock must be a torch.Tensor, got NoneType"),
        (torch.ones(6, dtype=torch.bool), "shock must be real-valued, got bool dtype"),
        (torch.zeros(6, dtype=torch.complex64), "shock must be real-valued, got complex dtype"),
        (torch.zeros(6, dtype=torch.int64), "shock must be a real floating-point tensor, got dtype torch.int64"),
        (torch.full((6,), float("nan")), "shock must contain only finite values"),
        (torch.full((6,), float("inf")), "shock must contain only finite values"),
    ]
    for bad, match in bad_shocks:
        with pytest.raises((TypeError, ValueError), match=match):
            replay_block(block, bad, steps=2)  # type: ignore[arg-type]
        with pytest.raises((TypeError, ValueError), match=match):
            machine.replay(bad, 2)  # type: ignore[arg-type]
    for bad, match in [
        ([0.0] * 6, "state must be a torch.Tensor, got list"),
        (torch.ones(6, dtype=torch.bool), "state must be real-valued, got bool dtype"),
        (torch.zeros(6, dtype=torch.complex64), "state must be real-valued, got complex dtype"),
        (torch.full((6,), float("nan")), "state must contain only finite values"),
    ]:
        with pytest.raises((TypeError, ValueError), match=match):
            replay_block(block, good, steps=2, state=bad)  # type: ignore[arg-type]
        with pytest.raises((TypeError, ValueError), match=match):
            machine.replay(good, 2, state=bad)  # type: ignore[arg-type]
    # float64 genuine tensors are cast to the compiled float32 path.
    assert replay_block(block, torch.zeros(6, dtype=torch.float64), steps=2).dtype == torch.float32
    assert machine.replay(torch.zeros(6, dtype=torch.float64), 2).dtype == torch.float32
    assert replay_block(block, good, steps=2).shape == (3, 6)
    with pytest.raises(TypeError, match="block must be an ExactTransitionBlock, got str"):
        replay_block("x", good, steps=2)  # type: ignore[arg-type]


def test_compiled_steady_state_rejects_malformed_shocks() -> None:
    machine = CompiledCell(make_reference_cell(dimension=6, seed=0))
    # Regression: steady_state cast shocks via np.asarray(dtype=float32),
    # silently accepting bool/string/complex values, NaN-poisoned results,
    # 2-D rows, and raw IndexErrors for scalars.
    for bad, match in [
        (np.array([True] * 6), "shock must be a real numeric array, got dtype bool"),
        (["1"] * 6, "shock must be a real numeric array"),
        (np.array([1 + 1j] * 6), "shock must be real-valued, got complex dtype"),
        ("abc", "shock must be a real numeric array, got str"),
        (None, "shock must be a real numeric array, got NoneType"),
    ]:
        with pytest.raises(TypeError, match=match):
            machine.steady_state(bad, steps=2)  # type: ignore[arg-type]
    for bad in [np.full(6, np.nan), np.full(6, np.inf)]:
        with pytest.raises(ValueError, match="shock must contain only finite values"):
            machine.steady_state(bad, steps=2)
    for bad in [1.0, np.zeros(3), np.zeros((1, 6))]:
        with pytest.raises(ValueError, match=r"shock must have shape \(6,\), got"):
            machine.steady_state(bad, steps=2)  # type: ignore[arg-type]
    out = machine.steady_state([0.0] * 6, steps=2)
    assert out.shape == (6,)


def test_compiled_block_constructors_reject_wrong_typed_cell() -> None:
    # Regression: compiled block constructors and verify_transition crashed
    # raw with AttributeError (.dimension/.bilinear) on wrong-typed cells.
    left = right = np.zeros((1, 6))
    for bad, typename in [("x", "str"), (123, "int"), (None, "NoneType"), ([], "list")]:
        match = f"cell must be a ReferenceCell, got {typename}"
        with pytest.raises(TypeError, match=match):
            ExactTransitionBlock(bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=match):
            CompositeHillMachine(bad, left, right)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=match):
            LinearMassActionMachine(bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=match):
            verify_transition(bad, np.zeros((1, 6)), steps=2)  # type: ignore[arg-type]
    cell = make_reference_cell(dimension=6, seed=0)
    ExactTransitionBlock(cell)
    LinearMassActionMachine(cell)
    assert len(verify_transition(cell, np.zeros((1, 6)), steps=2)) == 1


def test_verify_transition_rejects_wrong_typed_block() -> None:
    cell = make_reference_cell(dimension=6, seed=0)
    # Regression: a non-block argument crashed raw with AttributeError on
    # .eval() instead of naming the expected type at the boundary.
    for bad, typename in [("x", "str"), (123, "int"), ([], "list"), (object(), "object"), (cell, "ReferenceCell")]:
        with pytest.raises(TypeError, match=f"block must be an ExactTransitionBlock or None, got {typename}"):
            verify_transition(cell, np.zeros((1, 6)), steps=2, block=bad)  # type: ignore[arg-type]
    block = ExactTransitionBlock(cell)
    reports = verify_transition(cell, np.zeros((1, 6)), steps=2, block=block)
    assert len(reports) == 1


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"seed": -1}, "seed must be a non-negative integer"),
        ({"seed": float("nan")}, "seed must be a non-negative integer"),
        ({"seed": "abc"}, "seed must be a non-negative integer"),
        ({"seed": 1.5}, "seed must be a non-negative integer"),
        ({"seed": True}, "seed must be a non-negative integer"),
        ({"dimension": 4.5}, "dimension must be a positive integer"),
        ({"dimension": "8"}, "dimension must be a positive integer"),
        ({"dimension": True}, "dimension must be a positive integer"),
        ({"outputs": 2.5}, "outputs must be a positive integer"),
    ],
)
def test_make_reference_cell_rejects_noninteger_parameters(kwargs: dict, match: str) -> None:
    # Regression: invalid seed/dimension/outputs types used to surface as
    # late, inconsistent NumPy TypeErrors instead of clear factory errors.
    with pytest.raises(ValueError, match=match):
        make_reference_cell(**kwargs)


@pytest.mark.parametrize(
    "construct,match",
    [
        (lambda: HillTransitionBlock(np.array([np.nan, 1.0]), np.array([1.0, 1.0])), "left factor must contain only finite"),
        (lambda: HillTransitionBlock(np.array([1.0, 1.0]), np.array([np.inf, 1.0])), "right factor must contain only finite"),
        (lambda: HillTransitionBlock(np.array([1.0, 1.0]), np.array([1.0, 1.0]), shift=float("nan")), "shift must be finite and positive"),
        (lambda: HillTransitionBlock(np.array([]), np.array([])), "must be non-empty"),
        (lambda: BilinearHillBlock(np.array([[np.nan, 1.0]]), np.array([[1.0, 1.0]])), "left factors must contain only finite"),
        (lambda: BilinearHillBlock(np.zeros((0, 2)), np.zeros((0, 2))), "factors must be non-empty"),
        (lambda: ExactReadout(np.array([[np.nan, 1.0]])), "readout must contain only finite"),
        (lambda: ExactReadout(np.ones((1, 2)), shift=float("inf")), "shift must be finite and positive"),
        (lambda: MassActionBlock(np.array([np.inf])), "rates must contain only finite"),
        (lambda: MassActionBlock(np.array([])), "rates must be non-empty"),
        (lambda: BoundedHillQuotient(scale=float("nan")), "scale must be finite and positive"),
        (lambda: BoundedHillQuotient(iterations=0), "iterations must be a positive integer"),
        (lambda: BoundedHillQuotient(seeds=1.5), "seeds must be a positive integer"),
    ],
)
def test_compiled_blocks_reject_nonfinite_or_degenerate_parameters(construct, match: str) -> None:
    # Regression: these constructors silently built blocks with non-finite
    # weights (NaN/inf factors, rates, readout, or shift), so verification
    # downstream compared against a poisoned compiled block.
    with pytest.raises(ValueError, match=match):
        construct()


def test_exact_transition_block_rejects_nonfinite_shift() -> None:
    cell = make_reference_cell(dimension=4, outputs=2)
    for shift in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="shift must be finite and positive"):
            ExactTransitionBlock(cell, shift=shift)


def test_sibling_verifiers_reject_empty_inputs() -> None:
    cell = make_reference_cell(dimension=4, outputs=2, seed=7)
    empty_states = np.zeros((0, 4))
    empty_shocks = np.zeros((0, 4))

    # Regression (extends the verify_transition fix to its siblings): empty
    # verification inputs used to return [] — a vacuous gate pass — or, for
    # verify_hill_quotient, a raw NumPy reduction error.
    with pytest.raises(ValueError, match="at least one row"):
        verify_readout(cell.readout, empty_states)
    with pytest.raises(ValueError, match="at least one row"):
        verify_mass_action(np.ones(4), empty_states)
    with pytest.raises(ValueError, match="at least one row"):
        verify_hill_factor(np.ones(4), np.ones(4), empty_states)
    with pytest.raises(ValueError, match="at least one row"):
        verify_bilinear_hill(np.ones((1, 4)), np.ones((1, 4)), empty_states)
    with pytest.raises(ValueError, match="at least one element"):
        verify_hill_quotient(np.array([]))
    with pytest.raises(ValueError, match="at least one row"):
        CompiledCell(cell).verify(empty_shocks)

    bilinear_cell = make_reference_cell(dimension=4, outputs=2, seed=7, bilinear_scale=0.1)
    with pytest.raises(ValueError, match="at least one row"):
        verify_composite_trace(bilinear_cell, empty_shocks, np.ones((1, 4)), np.ones((1, 4)))


def test_sibling_verifiers_reject_misshapen_or_nonfinite_states() -> None:
    cell = make_reference_cell(dimension=4, outputs=2, seed=7)
    rates = np.ones(4)
    ones44 = np.ones((1, 4))

    # Regression: non-finite states silently returned NaN error lists, and
    # misshapen states surfaced raw NumPy/torch errors instead of clear ones.
    with pytest.raises(ValueError, match="states must be 2-D"):
        verify_readout(cell.readout, np.zeros(4))
    with pytest.raises(ValueError, match=r"states must have shape \(n, 4\)"):
        verify_readout(cell.readout, np.zeros((2, 3)))
    with pytest.raises(ValueError, match="states must contain only finite"):
        verify_readout(cell.readout, np.full((2, 4), np.nan))
    with pytest.raises(ValueError, match="states must be 2-D"):
        verify_mass_action(rates, np.zeros(4))
    with pytest.raises(ValueError, match="states must contain only finite"):
        verify_mass_action(rates, np.full((2, 4), np.inf))
    with pytest.raises(ValueError, match="states must contain only finite"):
        verify_hill_factor(np.ones(4), np.ones(4), np.full((1, 4), np.nan))
    with pytest.raises(ValueError, match="states must contain only finite"):
        verify_bilinear_hill(ones44, ones44, np.full((1, 4), np.nan))
    with pytest.raises(ValueError, match="values must contain only finite"):
        verify_hill_quotient(np.array([np.nan, 1.0]))


def test_hill_verifiers_reject_malformed_arrays_and_scale() -> None:
    from decimal import Decimal
    from fractions import Fraction

    values = np.array([0.5, -1.0, 2.0])
    states = np.zeros((2, 3))
    states[:, 0] = 1.0
    # Regression: bool/str/np.complex values, readout, rates, and hill
    # factors were silently float-cast in the sibling verifiers, so a
    # poisoned compiled block could report a near-zero verification error.
    for bad_scale, match in [
        (True, "scale must be a real numeric value, got bool"),
        (np.bool_(True), "scale must be a real numeric value, got bool"),
        ("1.0", "scale must be a real numeric value, got str"),
        (1 + 1j, "scale must be a real numeric value, got complex"),
        (np.complex128(1 + 1j), "scale must be a real numeric value, got complex"),
        (None, "scale must be a real numeric value, got NoneType"),
        ([1.0], "scale must be a real numeric value, got list"),
    ]:
        with pytest.raises(TypeError, match=match):
            BoundedHillQuotient(scale=bad_scale)
        with pytest.raises(TypeError, match=match):
            verify_hill_quotient(values, scale=bad_scale)

    for bad_values, match in [
        ("abc", "values must be a real numeric array, got str"),
        (None, "values must be a real numeric array, got NoneType"),
        ([True, False, True], "values must be a real numeric array, got dtype bool"),
        (["0.5", "-1", "2"], "values must be a real numeric array, got dtype <U3"),
        (np.array([0.5 + 1j, -1.0, 2.0]), "values must be real-valued, got complex"),
    ]:
        with pytest.raises((TypeError, ValueError), match=match):
            verify_hill_quotient(bad_values)

    assert BoundedHillQuotient(scale=Decimal("1.0")).scale == 1.0
    assert BoundedHillQuotient(scale=Fraction(1, 1)).scale == 1.0

    with pytest.raises(TypeError, match="readout must be a real numeric array, got dtype bool"):
        verify_readout(np.array([[True, False, True]]), states)
    with pytest.raises(TypeError, match="rates must be a real numeric array, got dtype <U3"):
        verify_mass_action(np.array(["0.1", "0.2", "0.3"]), states)
    with pytest.raises(TypeError, match="left factor must be a real numeric array, got dtype <U1"):
        verify_hill_factor(np.array(["1", "0", "1"]), np.array([1.0, 0.0, 1.0]), states)
    with pytest.raises(TypeError, match="right factor must be real-valued, got complex"):
        verify_hill_factor(np.array([1.0, 0.0, 1.0]), np.array([1 + 1j, 0.0, 1.0]), states)
    with pytest.raises(TypeError, match="left_factors must be a real numeric array"):
        verify_bilinear_hill(np.array([["1"]]), np.ones((1, 3)), states)


def test_compiled_blocks_reject_malformed_arrays_and_shift_types() -> None:
    from decimal import Decimal
    from fractions import Fraction

    good = np.array([1.0, 0.0, 1.0])
    states_cell = make_reference_cell(dimension=3, outputs=1, seed=1)
    # Regression: bool/str/np.complex factors, readout, and rates were silently
    # float-cast, and bool/np.complex shifts became 1.0/4.0, building blocks
    # with poisoned/compromised weights instead of failing at construction.
    for bad, match in [
        ([True, False, True], "must be a real numeric array, got dtype bool"),
        (["1", "0", "1"], "must be a real numeric array, got dtype <U1"),
        (np.array([1 + 1j, 0.0, 1.0]), "must be real-valued, got complex"),
        ("abc", "must be a real numeric array, got str"),
        ({"a": 1.0}, "must be real-valued, got complex/object values"),
    ]:
        with pytest.raises((TypeError, ValueError), match=match):
            HillTransitionBlock(bad, good)
        with pytest.raises((TypeError, ValueError), match=match.replace("factor", "rates")):
            MassActionBlock(bad)
    with pytest.raises(TypeError, match="readout must be a real numeric array, got dtype bool"):
        ExactReadout(np.array([[True, False, True]]))
    with pytest.raises(TypeError, match="left factors must be a real numeric array, got dtype <U1"):
        BilinearHillBlock(np.array([["1", "0", "1"]]), np.ones((1, 3)))
    with pytest.raises(TypeError, match="right factors must be real-valued, got complex"):
        BilinearHillBlock(np.ones((1, 3)), np.array([[1 + 1j, 0.0, 1.0]]))

    for bad_shift, match in [
        (True, "shift must be a real numeric value, got bool"),
        (np.bool_(True), "shift must be a real numeric value, got bool"),
        ("4.0", "shift must be a real numeric value, got str"),
        (4 + 1j, "shift must be a real numeric value, got complex"),
        (np.complex128(4 + 1j), "shift must be a real numeric value, got complex"),
        (None, "shift must be a real numeric value, got NoneType"),
        ([4.0], "shift must be a real numeric value, got list"),
    ]:
        with pytest.raises(TypeError, match=match):
            HillTransitionBlock(good, good, shift=bad_shift)
        with pytest.raises(TypeError, match=match):
            ExactTransitionBlock(states_cell, shift=bad_shift)
        with pytest.raises(TypeError, match=match):
            ExactReadout(np.ones((1, 3)), shift=bad_shift)
        with pytest.raises(TypeError, match=match):
            MassActionBlock(good, shift=bad_shift)

    # Genuine real numerics still construct, including Decimal/Fraction.
    assert HillTransitionBlock(good, good, shift=Decimal("4")).shift == 4.0
    assert ExactReadout(np.ones((1, 3)), shift=Fraction(4, 1)).shift == 4.0
    assert BilinearHillBlock(np.array([[Decimal("1"), 0, 1]]), np.ones((1, 3)))


def test_reference_cell_rejects_malformed_arrays_and_hill_scale() -> None:
    from decimal import Decimal
    from fractions import Fraction

    operator = np.eye(3) * 0.5
    readout = np.eye(2, 3)
    # Regression: bool/str/np.complex operator, readout, bilinear, and
    # mass-action arrays were silently float-cast in ReferenceCell, and
    # bool/np.complex hill_scale values were stored unnormalized.
    for bad, match in [
        ([[True, False, False]] * 3, "operator must be a real numeric array, got dtype bool"),
        ([["0.5", "0", "0"]] * 3, "operator must be a real numeric array, got dtype <U3"),
        (np.array([[0.5 + 1j, 0.0, 0.0]] * 3), "operator must be real-valued, got complex"),
        ("abc", "operator must be a real numeric array, got str"),
        ({"a": 1.0}, "operator must be real-valued, got complex/object values"),
    ]:
        with pytest.raises((TypeError, ValueError), match=match):
            ReferenceCell(bad, readout)
    with pytest.raises(TypeError, match="readout must be a real numeric array, got dtype bool"):
        ReferenceCell(operator, np.array([[True, False, False]] * 2))
    with pytest.raises(TypeError, match="bilinear must be real-valued, got complex"):
        ReferenceCell(operator, readout, bilinear=np.array([[[0.1 + 1j] * 3] * 3] * 3))
    with pytest.raises(TypeError, match="mass_action must be a real numeric array, got dtype <U3"):
        ReferenceCell(operator, readout, mass_action=np.array(["0.1", "0.2", "0.3"]))

    for bad_scale, match in [
        (True, "hill_scale must be a real numeric value, got bool"),
        (np.bool_(True), "hill_scale must be a real numeric value, got bool"),
        ("1.5", "hill_scale must be a real numeric value, got str"),
        (1.5 + 1j, "hill_scale must be a real numeric value, got complex"),
        (np.complex128(1.5 + 1j), "hill_scale must be a real numeric value, got complex"),
        (None, "hill_scale must be a real numeric value, got NoneType"),
        ([1.5], "hill_scale must be a real numeric value, got list"),
    ]:
        with pytest.raises(TypeError, match=match):
            ReferenceCell(operator, readout, hill_scale=bad_scale)

    cell = ReferenceCell(operator, readout, hill_scale=np.float32(1.5))
    assert type(cell.hill_scale) is float and cell.hill_scale == 1.5
    assert ReferenceCell(operator, readout, hill_scale=Decimal("1.5")).hill_scale == 1.5
    assert ReferenceCell(operator, readout, hill_scale=Fraction(3, 2)).hill_scale == 1.5

    with pytest.raises(TypeError, match="bilinear tensor must be real-valued, got complex"):
        factorize_bilinear(np.array([[[0.1 + 1j] * 3] * 3] * 3), 1)
    with pytest.raises(TypeError, match="bilinear tensor must be a real numeric array, got dtype bool"):
        factorize_bilinear(np.ones((3, 3, 3), dtype=bool), 1)


def test_reference_cell_methods_reject_malformed_states_and_factory_scalars() -> None:
    from decimal import Decimal

    cell = ReferenceCell(np.eye(3) * 0.5, np.eye(2, 3))
    good = np.array([1.0, 2.0, 3.0])
    # Regression: bool/str/np.complex state and shock arrays were silently
    # float-cast in step/trace/read, producing plausible dynamics from
    # malformed inputs instead of failing at the specification boundary.
    for bad, match in [
        (np.array([True, False, True]), "must be a real numeric array, got dtype bool"),
        (np.array(["1", "2", "3"]), "must be a real numeric array, got dtype <U1"),
        (np.array([1 + 1j, 2.0, 3.0]), "must be real-valued, got complex"),
        ("abc", "must be a real numeric array, got str"),
        ({"a": 1.0}, "must be real-valued, got complex/object values"),
    ]:
        with pytest.raises((TypeError, ValueError), match=match):
            cell.step(bad, good)
        with pytest.raises((TypeError, ValueError), match=match):
            cell.step(good, bad)
        with pytest.raises((TypeError, ValueError), match=match):
            cell.read(bad)
        with pytest.raises((TypeError, ValueError), match=match):
            cell.trace(bad, 2)
        with pytest.raises((TypeError, ValueError), match=match):
            cell.trace(good, 2, state=bad)

    # Genuine real arrays (incl. Decimal objects) still step/read correctly.
    np.testing.assert_allclose(cell.step(np.array([Decimal("1"), 2, 3], dtype=object), good), [1.5, 3.0, 4.5])
    np.testing.assert_allclose(cell.read(good), [1.0, 2.0])

    # Factory scalars: bool/str/np.complex used to coerce or crash with raw
    # TypeErrors from comparison/ufunc internals.
    for kwargs, match in [
        ({"spectral_norm": True}, "spectral_norm must be a real numeric value, got bool"),
        ({"spectral_norm": "0.5"}, "spectral_norm must be a real numeric value, got str"),
        ({"spectral_norm": np.complex128(0.5 + 1j)}, "spectral_norm must be a real numeric value, got complex"),
        ({"sparsity": True}, "sparsity must be a real numeric value, got bool"),
        ({"sparsity": "0.1"}, "sparsity must be a real numeric value, got str"),
        ({"bilinear_scale": True}, "bilinear_scale must be a real numeric value, got bool"),
        ({"bilinear_scale": "0.1"}, "bilinear_scale must be a real numeric value, got str"),
        ({"bilinear_scale": np.complex128(0.1 + 1j)}, "bilinear_scale must be a real numeric value, got complex"),
    ]:
        with pytest.raises(TypeError, match=match):
            make_reference_cell(dimension=4, outputs=2, **kwargs)

    built = make_reference_cell(
        dimension=4, outputs=2, spectral_norm=Decimal("0.5"), sparsity=Decimal("0.1")
    )
    assert built.dimension == 4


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


def test_factorize_bilinear_rejects_nonfinite_tensor_and_noninteger_rank() -> None:
    tensor = np.ones((3, 3, 3))
    # Regression: a NaN/inf tensor used to reach ALS and fail as a raw
    # LinAlgError ("SVD did not converge") instead of a clear boundary error.
    with pytest.raises(ValueError, match="must contain only finite"):
        factorize_bilinear(np.full((3, 3, 3), np.nan), 1)
    with pytest.raises(ValueError, match="must contain only finite"):
        factorize_bilinear(np.full((3, 3, 3), np.inf), 1)
    for rank in (1.5, True, "1"):
        with pytest.raises(ValueError, match="rank must be an integer"):
            factorize_bilinear(tensor, rank)  # type: ignore[arg-type]


def test_compiled_cell_rejects_malformed_hill_rank_and_factor_tol() -> None:
    # Regression: on linear (non-bilinear) cells, malformed hill_rank and
    # factor_tol were silently ignored (hill_rank forced to 0, tolerance
    # never compared); on bilinear cells they failed raw (string tol) or
    # with misleading factorization errors (negative/NaN tol).
    base, rng = _small_cell()
    dim = base.dimension
    left = rng.normal(scale=0.3, size=(3, dim))
    right = rng.normal(scale=0.3, size=(3, dim))
    bilinear = np.einsum("fi,fj,fk->ijk", left, right, right)
    cell = ReferenceCell(base.operator, base.readout, bilinear=bilinear)
    assert cell.bilinear is not None
    linear = ReferenceCell(base.operator, base.readout)
    assert linear.bilinear is None

    for target in (linear, cell):
        for bad, tn in [("2", "str"), (True, "bool"), (1.5, "float"), (2 + 1j, "complex")]:
            with pytest.raises(TypeError, match=f"hill_rank must be an integer or None, got {tn}"):
                CompiledCell(target, hill_rank=bad)  # type: ignore[arg-type]
        for bad in (0, -1):
            with pytest.raises(ValueError, match="hill_rank must be positive"):
                CompiledCell(target, hill_rank=bad)
        for bad, tn in [("1e-3", "str"), (True, "bool"), (1j, "complex"), ([0.001], "list")]:
            with pytest.raises(TypeError, match=f"factor_tol must be a real numeric value, got {tn}"):
                CompiledCell(target, factor_tol=bad)  # type: ignore[arg-type]
        for bad in (-1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="factor_tol must be finite and non-negative"):
                CompiledCell(target, factor_tol=bad)
    # Valid arguments still construct both kinds of cells.
    assert CompiledCell(linear).hill_rank == 0
    assert CompiledCell(linear, hill_rank=2, factor_tol=1e-3).hill_rank == 0
    assert CompiledCell(cell, hill_rank=3).hill_rank == 3
    assert CompiledCell(cell, hill_rank=None, factor_tol=0.5).hill_rank == cell.dimension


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
