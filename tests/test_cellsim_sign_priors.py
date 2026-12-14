"""Regression tests for the LLM sign-prior overlay sign convention.

The probe emits +1 for a target that goes UP after a knockdown. Under the
reference dynamics ``psi <- shock + A @ psi``, a knockdown zeroes the source
shock, so the target's first-order response is ``-A[target, source]``: an
up-regulated target needs a NEGATIVE edge. The default "response" convention
must therefore negate the emission sign.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "cellsim_llm_sign_priors.py"

_spec = importlib.util.spec_from_file_location("cellsim_llm_sign_priors", SCRIPT)
assert _spec is not None and _spec.loader is not None
sign_priors = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sign_priors)

from cellgemma_plus.virtual_cell import ReferenceCell  # noqa: E402


def _knockdown_delta(operator: np.ndarray, source_idx: int) -> np.ndarray:
    cell = ReferenceCell(operator, np.eye(operator.shape[0]))
    basal = np.ones(operator.shape[0])
    control = cell.trace(basal, steps=100)[-1]
    shock = basal.copy()
    shock[source_idx] = 0.0
    return cell.trace(shock, steps=100)[-1] - control


def test_response_convention_makes_up_target_rise() -> None:
    # Orthogonal embeddings => zero unsigned embedding block, so the overlay
    # alone determines the edge. Probe says B goes up (+1) when A is knocked down.
    embed = np.eye(2)
    panel = ["A", "B"]
    sign_matrix = {"A": [("B", 1.0)]}

    op = sign_priors.build_signed_operator(embed, panel, sign_matrix, alpha=1.0)
    assert op[1, 0] < 0.0  # negative edge => positive knockdown response
    delta = _knockdown_delta(op, source_idx=0)
    assert delta[1] > 0.0


def test_edge_convention_keeps_raw_sign() -> None:
    embed = np.eye(2)
    panel = ["A", "B"]
    sign_matrix = {"A": [("B", 1.0)]}

    op = sign_priors.build_signed_operator(
        embed, panel, sign_matrix, alpha=1.0, sign_convention="edge"
    )
    assert op[1, 0] > 0.0
    delta = _knockdown_delta(op, source_idx=0)
    assert delta[1] < 0.0


def test_invalid_sign_convention_rejected() -> None:
    with pytest.raises(ValueError, match="sign_convention"):
        sign_priors.build_signed_operator(
            np.eye(2), ["A", "B"], {}, alpha=1.0, sign_convention="bogus"
        )


def test_load_sign_matrix_from_cache_normalizes_and_drops_zeros(tmp_path: Path) -> None:
    cache_path = tmp_path / "probe_cache.json"
    cache_path.write_text(
        json.dumps(
            {
                "probe::A": [["B", 1.0], ["C", 0.0], ["D", -2.0]],
                "probe::B": [["A", -1.0]],
            }
        ),
        encoding="utf-8",
    )

    loaded = sign_priors.load_sign_matrix_from_cache(cache_path, ["A", "B"])

    assert loaded["A"] == [("B", 1.0), ("D", -1.0)]
    assert loaded["B"] == [("A", -1.0)]


def test_load_sign_matrix_from_cache_rejects_incomplete(tmp_path: Path) -> None:
    cache_path = tmp_path / "probe_cache.json"
    cache_path.write_text(json.dumps({"probe::A": [["B", 1.0]]}), encoding="utf-8")

    with pytest.raises(RuntimeError, match="incomplete"):
        sign_priors.load_sign_matrix_from_cache(cache_path, ["A", "B"])


def test_decoder_shared_genes_uses_panel_order_and_intersection(tmp_path: Path) -> None:
    decoder_path = tmp_path / "decoders" / "k562" / "mean_delta_global.json"
    decoder_path.parent.mkdir(parents=True)
    decoder_path.write_text(
        json.dumps({"b": 0, "d": 1, "outside": 2}),
        encoding="utf-8",
    )

    shared = sign_priors.decoder_shared_genes(
        ["A", "B", "C", "D"],
        {"A": 0, "B": 1, "C": 2},
        tmp_path,
    )

    assert shared == ["B"]


def test_decoder_shared_genes_requires_decoder_vocabulary(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="decoder vocabulary"):
        sign_priors.decoder_shared_genes(["A"], {"A": 0}, tmp_path / "missing")
