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


def test_load_signed_regulon_rejects_directory_and_accepts_bom(tmp_path: Path) -> None:
    # Regression: a directory path failed with a raw PermissionError, and a
    # UTF-8 BOM on the header made the first column ('sources') unrecognizable.
    with pytest.raises(ValueError, match="must be a file, got directory"):
        load_signed_regulon(tmp_path)

    header = "sources\tconsensus_stimulation\tconsensus_inhibition\tsource_genesymbol\ttarget_genesymbol\n"
    row = "DoRothEA\tTrue\tFalse\tSRC\tTGT\n"
    bom_path = tmp_path / "regulon_bom.tsv"
    bom_path.write_bytes(b"\xef\xbb\xbf" + (header + row).encode("utf-8"))
    assert load_signed_regulon(bom_path) == {("SRC", "TGT"): 1.0}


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


def test_steady_state_rejects_misshapen_or_nonfinite_shock(regulon: RegulatoryCell) -> None:
    dim = regulon.cell.dimension
    # Regression: a NaN shock used to return a non-finite fixed point silently.
    with pytest.raises(ValueError, match="shock must contain only finite values"):
        steady_state(regulon.cell, np.full(dim, np.nan))
    with pytest.raises(ValueError, match=r"shock must have shape"):
        steady_state(regulon.cell, np.zeros(dim + 1))
    with pytest.raises(ValueError, match=r"shock must have shape"):
        steady_state(regulon.cell, np.zeros((2, dim)))
    with pytest.raises(TypeError, match="cell must be a ReferenceCell, got NoneType"):
        steady_state(None, np.zeros(dim))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="cell must be a ReferenceCell, got str"):
        steady_state("x", np.zeros(dim))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="shock must be a real numeric array, got dtype bool"):
        steady_state(regulon.cell, np.ones(dim, dtype=bool))
    with pytest.raises(TypeError, match=r"shock must be a real numeric array, got dtype <U1"):
        steady_state(regulon.cell, np.full(dim, "1"))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="shock must be real-valued, got complex dtype"):
        steady_state(regulon.cell, np.full(dim, 1 + 1j))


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


def test_knockdown_recovery_rejects_malformed_reference_states(regulon: RegulatoryCell) -> None:
    from cellgemma_plus.biological_cell import knockdown_sign_recovery

    dim = regulon.cell.dimension
    basal = np.ones(dim)
    control = steady_state(regulon.cell, basal)
    good = {"_control": control}
    for gene in regulon.regulators:
        shock = basal.copy()
        shock[regulon.index[gene]] = 0.0
        good[gene] = steady_state(regulon.cell, shock)
    assert knockdown_sign_recovery(regulon, reference=dict(good))["scored"] >= 8

    # Regression: non-RegulatoryCell specs crashed raw on .index, non-mapping
    # references crashed on string indexing, and misshapen/non-finite/bool/
    # complex reference states silently produced plausible recovery scores.
    with pytest.raises(TypeError, match="spec must be a RegulatoryCell"):
        knockdown_sign_recovery(None)  # type: ignore[arg-type]
    for bad_ref, match in [
        ("nope", "reference must be a mapping"),
        ([control], "reference must be a mapping"),
    ]:
        with pytest.raises((TypeError, KeyError), match=match):
            knockdown_sign_recovery(regulon, reference=bad_ref)  # type: ignore[arg-type]
    # Regression: missing '_control'/regulator states raised bare KeyErrors.
    for bad_ref in ({}, {"_control": control}):
        with pytest.raises(ValueError, match="reference is missing required states"):
            knockdown_sign_recovery(regulon, reference=bad_ref)  # type: ignore[arg-type]

    first = regulon.regulators[0]
    bad_states = [
        (control[:-1], "must have shape"),
        (np.full(dim, np.nan), "must contain only finite values"),
        (np.array([True] * dim), "must be a real numeric array"),
        (np.array([1 + 1j] * dim), "must be real-valued, got complex"),
        ("nope", "must be a real numeric array, got str"),
        (None, "must be a real numeric array, got NoneType"),
    ]
    for bad_state, match in bad_states:
        broken = dict(good)
        broken[first] = bad_state
        with pytest.raises((TypeError, ValueError), match=match):
            knockdown_sign_recovery(regulon, reference=broken)  # type: ignore[dict-item]

    # compiled_knockdown_recovery steps: strict non-boolean integer >= 100.
    for bad_steps, match in [
        ("100", "steps must be a non-boolean integer, got str"),
        (100.0, "steps must be a non-boolean integer, got float"),
        (True, "steps must be a non-boolean integer, got bool"),
        (None, "steps must be a non-boolean integer, got NoneType"),
        (100 + 0j, "steps must be a non-boolean integer, got complex"),
        ([100], "steps must be a non-boolean integer, got list"),
    ]:
        with pytest.raises(TypeError, match=match):
            compiled_knockdown_recovery(regulon, steps=bad_steps)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least 100 compiled steps"):
        compiled_knockdown_recovery(regulon, steps=99)
    with pytest.raises(TypeError, match="spec must be a RegulatoryCell"):
        compiled_knockdown_recovery(None)  # type: ignore[arg-type]


def test_compiled_recovery_matches_the_reference_and_passes_its_gates(regulon: RegulatoryCell) -> None:
    report = compiled_knockdown_recovery(regulon)

    assert report["scored"] >= 8
    assert report["mean_recovery"] > 0.5
    assert report["steady_state_max_abs_error"] < 1e-4


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"regulators": 0}, "regulators must be >= 1"),
        ({"regulators": -1}, "regulators must be >= 1"),
        ({"regulators": 1.5}, "regulators must be an integer"),
        ({"regulators": True}, "regulators must be an integer"),
        ({"regulators": "2"}, "regulators must be an integer"),
        ({"targets": 0}, "targets must be >= 1"),
        ({"targets": -2}, "targets must be >= 1"),
        ({"targets": 2.5}, "targets must be an integer"),
        ({"targets": True}, "targets must be an integer"),
        ({"targets": "2"}, "targets must be an integer"),
        ({"decay": -0.1}, "decay must satisfy"),
        ({"decay": 1.0}, "decay must satisfy"),
        ({"decay": 1.5}, "decay must satisfy"),
        ({"gain": -0.01}, "gain must be finite and non-negative"),
        ({"gain": float("nan")}, "gain must be finite and non-negative"),
        ({"gain": float("inf")}, "gain must be finite and non-negative"),
        ({"spectral_cap": float("nan")}, "spectral_cap must be finite"),
        ({"spectral_cap": float("inf")}, "spectral_cap must be finite"),
        # spectral_cap <= 1 - decay leaves no room under the cap: the previous
        # guard silently skipped scaling and violated the requested cap.
        ({"spectral_cap": 0.5}, "spectral_cap must exceed 1 - decay"),
        ({"spectral_cap": 1.0}, "spectral_cap must be < 1"),
        ({"spectral_cap": 1.5}, "spectral_cap must be < 1"),
        ({"decay": "0.5"}, "decay must be a real numeric value, got str"),
        ({"decay": True}, "decay must be a real numeric value, got bool"),
        ({"decay": 0.5 + 1j}, "decay must be a real numeric value, got complex"),
        ({"decay": None}, "decay must be a real numeric value, got NoneType"),
        ({"decay": [0.5]}, "decay must be a real numeric value, got list"),
        ({"gain": "0.08"}, "gain must be a real numeric value, got str"),
        ({"gain": True}, "gain must be a real numeric value, got bool"),
        ({"gain": 0.08 + 1j}, "gain must be a real numeric value, got complex"),
        ({"spectral_cap": "0.8"}, "spectral_cap must be a real numeric value, got str"),
        ({"spectral_cap": False}, "spectral_cap must be a real numeric value, got bool"),
        ({"spectral_cap": 0.8 + 1j}, "spectral_cap must be a real numeric value, got complex"),
    ],
)
def test_build_regulatory_cell_rejects_invalid_parameters(kwargs: dict, match: str) -> None:
    # Validation runs before the regulon file is read, so these are hermetic.
    with pytest.raises((TypeError, ValueError), match=match):
        build_regulatory_cell(path="does-not-exist.tsv", **kwargs)


def test_load_signed_regulon_rejects_missing_columns_and_tolerates_short_rows(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing.tsv"
    missing.write_text("x\ty\n1\t2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        load_signed_regulon(missing)

    header = (
        "source_genesymbol\ttarget_genesymbol\tconsensus_stimulation\t"
        "consensus_inhibition\tsources\n"
    )
    short = tmp_path / "short.tsv"
    short.write_text(header + "A\tB\n", encoding="utf-8")
    assert load_signed_regulon(short) == {}

    valid = tmp_path / "valid.tsv"
    valid.write_text(header + "A\tB\tTrue\tFalse\tDoRothEA\n", encoding="utf-8")
    assert load_signed_regulon(valid) == {("A", "B"): 1.0}

    # Duplicate header columns used to collapse rows into DictReader's restkey
    # bucket and silently drop edges; malformed paths failed raw in open().
    dup = tmp_path / "dup.tsv"
    dup.write_text(header.rstrip() + "\tsources\nA\tB\tTrue\tFalse\tDoRothEA\tDoRothEA\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate columns"):
        load_signed_regulon(dup)
    for bad, typename in [(None, "NoneType"), (123, "int"), (b"valid.tsv", "bytes"), ([valid], "list")]:
        with pytest.raises(TypeError, match=f"path must be a string or pathlib.Path, got {typename}"):
            load_signed_regulon(bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="path must be non-empty"):
        load_signed_regulon("   ")

    # Regression: a binary/non-UTF-8 file leaked a raw UnicodeDecodeError.
    binary = tmp_path / "binary.tsv"
    binary.write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(ValueError, match="not valid UTF-8 text"):
        load_signed_regulon(binary)


def test_regulatory_cell_rejects_malformed_fields(regulon: RegulatoryCell) -> None:
    from cellgemma_plus.virtual_cell import make_reference_cell

    cell = make_reference_cell(dimension=3, outputs=2, seed=1)
    ok = RegulatoryCell(cell=cell, genes=("A", "B", "C"), regulators=("A",))
    assert ok.genes == ("A", "B", "C") and ok.index == {"A": 0, "B": 1, "C": 2}
    with pytest.raises(TypeError, match="cell must be a ReferenceCell, got str"):
        RegulatoryCell(cell="x", genes=("A", "B", "C"), regulators=("A",))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="genes must be a tuple of strings, got str"):
        RegulatoryCell(cell=cell, genes="ABC", regulators=("A",))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="genes length 2 must match cell dimension 3"):
        RegulatoryCell(cell=cell, genes=("A", "B"), regulators=("A",))
    with pytest.raises(ValueError, match="genes must not contain duplicates"):
        RegulatoryCell(cell=cell, genes=("A", "A", "C"), regulators=("A",))
    with pytest.raises(ValueError, match="regulators must be a subset of genes"):
        RegulatoryCell(cell=cell, genes=("A", "B", "C"), regulators=("Z",))
    with pytest.raises(TypeError, match=r"regulators\[0\] must be a string, got int"):
        RegulatoryCell(cell=cell, genes=("A", "B", "C"), regulators=(1,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="regulators must not contain duplicates"):
        RegulatoryCell(cell=cell, genes=("A", "B", "C"), regulators=("A", "A"))


def test_build_regulatory_cell_respects_tighter_cap(regulon: RegulatoryCell) -> None:
    if not DEFAULT_REGULON_TSV.exists():
        pytest.skip("DoRothEA regulon TSV not downloaded")
    spec = build_regulatory_cell(regulators=2, targets=3, spectral_cap=0.6)
    norm = float(np.linalg.norm(spec.cell.operator, ord=2))
    assert norm <= 0.6 + 1e-12
    assert len(spec.genes) == 5