"""The biological reference must pass the same gates before any score is reported."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cellgemma_plus.biological_cell import (
    DEFAULT_REGULON_TSV,
    RegulatoryCell,
    build_regulatory_cell,
    compiled_knockdown_recovery,
    load_signed_regulon,
    steady_state,
)
from cellgemma_plus.virtual_cell import passes_trace_spec, verify_transition


@pytest.fixture(scope="module")
def regulon() -> RegulatoryCell:
    if not DEFAULT_REGULON_TSV.exists():
        pytest.skip("DoRothEA regulon TSV not downloaded")
    return build_regulatory_cell()


def test_signed_regulon_is_parsed_and_contractive(regulon: RegulatoryCell) -> None:
    edges = load_signed_regulon(DEFAULT_REGULON_TSV)
    assert len(edges) > 1000
    assert len(regulon.genes) == 64
    assert len(regulon.regulators) == 16
    assert np.linalg.norm(regulon.cell.operator, ord=2) < 1.0


def test_spectral_cap_binds_as_specified(regulon: RegulatoryCell) -> None:
    # The cap applies to the interaction block so that (1 - decay) + cap binds.
    from cellgemma_plus.biological_cell import DEFAULT_DECAY, DEFAULT_SPECTRAL_CAP

    norm = float(np.linalg.norm(regulon.cell.operator, ord=2))
    assert norm <= (1.0 - DEFAULT_DECAY) + DEFAULT_SPECTRAL_CAP + 1e-12


def test_compiled_trace_gate_passes_for_the_biological_operator(regulon: RegulatoryCell) -> None:
    rng = np.random.default_rng(5)
    shocks = rng.normal(scale=0.25, size=(3, 64))

    reports = verify_transition(regulon.cell, shocks, steps=5)

    assert all(passes_trace_spec(report) for report in reports)
    assert max(report["max_abs_error"] for report in reports) < 1e-4


def test_knockdown_recovers_target_signs_at_the_fixed_point(regulon: RegulatoryCell) -> None:
    index = regulon.index
    basal = np.ones(64)
    control = steady_state(regulon.cell, basal)
    for gene in regulon.regulators[:8]:
        shock = basal.copy()
        shock[index[gene]] = 0.0
        delta = steady_state(regulon.cell, shock) - control
        assert delta[index[gene]] < 0.0

    from cellgemma_plus.biological_cell import knockdown_sign_recovery

    report = knockdown_sign_recovery(regulon)
    assert report["scored"] >= 8
    assert report["mean_recovery"] > 0.5


def test_compiled_recovery_matches_the_reference_and_passes_its_gates(regulon: RegulatoryCell) -> None:
    report = compiled_knockdown_recovery(regulon)

    assert report["scored"] >= 8
    assert report["mean_recovery"] > 0.5
    assert report["steady_state_max_abs_error"] < 1e-4