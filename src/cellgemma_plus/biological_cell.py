"""Biological reference cell: a signed human regulon compiled into the exact machine.

The specification is DoRothEA (OmniPath), a curated set of signed regulatory
edges: each edge says a regulator activates (+1) or inhibits (-1) a target.
The operator is built as ``A = (1 - decay) I + gain W`` where ``W[target, source]``
carries the edge sign, then rescaled to remain contractive.  A knockdown of a
regulator sets its basal shock to zero; biological recovery counts whether every
direct target moves opposite to its edge sign at the steady state.
"""

from __future__ import annotations

import csv
import numbers
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import numpy as np
import torch

from .virtual_cell import (
    ExactTransitionBlock,
    ReferenceCell,
    passes_trace_spec,
    replay_block,
    verify_transition,
)

DEFAULT_REGULON_TSV = Path(__file__).resolve().parents[2] / "data" / "dorothea_ab.tsv"
DEFAULT_REGULATORS = 16
DEFAULT_TARGETS = 48
DEFAULT_DECAY = 0.45
DEFAULT_GAIN = 0.08
DEFAULT_SPECTRAL_CAP = 0.8
STEADY_STATE_STEPS = 100


@dataclass(frozen=True)
class RegulatoryCell:
    """A compiled-eligible reference cell annotated with gene names."""

    cell: ReferenceCell
    genes: tuple[str, ...]
    regulators: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.cell, ReferenceCell):
            raise TypeError(f"cell must be a ReferenceCell, got {type(self.cell).__name__}")
        for name in ("genes", "regulators"):
            value = getattr(self, name)
            if isinstance(value, (str, bytes)) or not isinstance(value, (tuple, list)):
                raise TypeError(f"{name} must be a tuple of strings, got {type(value).__name__}")
            for i, item in enumerate(value):
                if not isinstance(item, str):
                    raise TypeError(f"{name}[{i}] must be a string, got {type(item).__name__}")
                if not item.strip():
                    raise ValueError(f"{name}[{i}] must be non-empty")
            object.__setattr__(self, name, tuple(value))
        if len(set(self.genes)) != len(self.genes):
            raise ValueError("genes must not contain duplicates")
        if len(self.genes) != self.cell.dimension:
            raise ValueError(
                f"genes length {len(self.genes)} must match cell dimension {self.cell.dimension}"
            )
        if len(set(self.regulators)) != len(self.regulators):
            raise ValueError("regulators must not contain duplicates")
        unknown = [gene for gene in self.regulators if gene not in set(self.genes)]
        if unknown:
            raise ValueError(f"regulators must be a subset of genes, got unknown {unknown!r}")

    @property
    def index(self) -> dict[str, int]:
        return {gene: i for i, gene in enumerate(self.genes)}


def load_signed_regulon(path: str | Path) -> dict[tuple[str, str], float]:
    """Return signed DoRothEA edges keyed ``(source, target)``.

    Conflicting signs on the same edge cancel; self-loops are dropped.
    """
    if not isinstance(path, (str, Path)):
        raise TypeError(f"path must be a string or pathlib.Path, got {type(path).__name__}")
    if isinstance(path, str) and not path.strip():
        raise ValueError("path must be non-empty")
    if Path(path).is_dir():
        raise ValueError(f"signed regulon path must be a file, got directory {str(path)!r}")
    votes: dict[tuple[str, str], list[float]] = defaultdict(list)
    required_columns = {
        "sources",
        "consensus_stimulation",
        "consensus_inhibition",
        "source_genesymbol",
        "target_genesymbol",
    }
    try:
        with open(path, encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            fieldnames = reader.fieldnames or []
            seen_columns: set[str] = set()
            duplicate_columns: list[str] = []
            for column in fieldnames:
                if column in seen_columns and column not in duplicate_columns:
                    duplicate_columns.append(column)
                seen_columns.add(column)
            if duplicate_columns:
                raise ValueError(
                    f"signed regulon file {path} has duplicate columns: {sorted(duplicate_columns)}"
                )
            missing_columns = required_columns - set(fieldnames)
            if missing_columns:
                raise ValueError(
                    f"signed regulon file {path} is missing required columns: "
                    f"{sorted(missing_columns)}"
                )
            for row in reader:
                if "DoRothEA" not in (row.get("sources") or ""):
                    continue
                stimulation = row.get("consensus_stimulation") == "True"
                inhibition = row.get("consensus_inhibition") == "True"
                if stimulation == inhibition:
                    continue
                source = (row.get("source_genesymbol") or "").strip()
                target = (row.get("target_genesymbol") or "").strip()
                if not source or not target or source == target:
                    continue
                votes[(source, target)].append(1.0 if stimulation else -1.0)
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"signed regulon file {path} is not valid UTF-8 text: {exc}"
        ) from exc
    edges = {}
    for key, signs in votes.items():
        vote = float(np.sign(np.sum(signs)))
        if vote != 0.0:
            edges[key] = vote
    return edges


def build_regulatory_cell(
    path: str | Path = DEFAULT_REGULON_TSV,
    regulators: int = DEFAULT_REGULATORS,
    targets: int = DEFAULT_TARGETS,
    decay: float = DEFAULT_DECAY,
    gain: float = DEFAULT_GAIN,
    spectral_cap: float = DEFAULT_SPECTRAL_CAP,
) -> RegulatoryCell:
    """Compile the top signed regulators and their targets into a contractive map."""
    if isinstance(regulators, bool) or not isinstance(regulators, (int, np.integer)):
        raise ValueError(f"regulators must be an integer, got {regulators!r}")
    if regulators < 1:
        raise ValueError(f"regulators must be >= 1, got {regulators}")
    if isinstance(targets, bool) or not isinstance(targets, (int, np.integer)):
        raise ValueError(f"targets must be an integer, got {targets!r}")
    if targets < 1:
        raise ValueError(f"targets must be >= 1, got {targets}")
    for _name, _value in (("decay", decay), ("gain", gain), ("spectral_cap", spectral_cap)):
        if isinstance(_value, (bool, np.bool_)):
            raise TypeError(f"{_name} must be a real numeric value, got bool")
        if isinstance(_value, (complex, np.complexfloating)):
            raise TypeError(f"{_name} must be a real numeric value, got complex")
        if not isinstance(_value, (numbers.Real, Decimal, np.floating, np.integer)):
            raise TypeError(f"{_name} must be a real numeric value, got {type(_value).__name__}")
    decay = float(decay)
    gain = float(gain)
    spectral_cap = float(spectral_cap)
    if not 0.0 <= decay < 1.0:
        raise ValueError(f"decay must satisfy 0 <= decay < 1, got {decay}")
    if not np.isfinite(gain) or gain < 0.0:
        raise ValueError(f"gain must be finite and non-negative, got {gain}")
    if not np.isfinite(spectral_cap):
        raise ValueError(f"spectral_cap must be finite, got {spectral_cap}")
    if spectral_cap <= 1.0 - decay:
        raise ValueError(
            "spectral_cap must exceed 1 - decay so the interaction block has "
            f"room under the cap, got spectral_cap={spectral_cap} with decay={decay}"
        )
    if spectral_cap >= 1.0:
        raise ValueError(f"spectral_cap must be < 1 for a contractive operator, got {spectral_cap}")

    edges = load_signed_regulon(path)
    if not edges:
        raise ValueError(f"no signed DoRothEA edges found at {path}")

    out_degree = Counter(source for source, _ in edges)
    chosen_regulators = tuple(gene for gene, _ in out_degree.most_common(regulators))
    regulator_set = set(chosen_regulators)
    in_degree = Counter()
    for source, target in edges:
        if source in regulator_set:
            in_degree[target] += 1
    chosen_targets = tuple(
        gene for gene, _ in in_degree.most_common() if gene not in regulator_set
    )[:targets]

    genes = chosen_regulators + chosen_targets
    index = {gene: i for i, gene in enumerate(genes)}
    weights = np.zeros((len(genes), len(genes)))
    for (source, target), sign in edges.items():
        if source in index and target in index:
            weights[index[target], index[source]] += sign

    identity = np.eye(len(genes))
    off = gain * weights
    off_norm = float(np.linalg.norm(off, ord=2))
    cap_off = spectral_cap - (1.0 - decay)
    if off_norm > cap_off > 0.0:
        # Scale the interaction block so the triangle bound binds exactly:
        # ||(1 - decay) I + off|| <= (1 - decay) + cap_off = spectral_cap.
        # Scaling gain alone leaves the identity norm untouched and never binds.
        off *= cap_off / off_norm
    operator = (1.0 - decay) * identity + off

    readout = identity
    return RegulatoryCell(ReferenceCell(operator, readout), genes, chosen_regulators)


def steady_state(cell: ReferenceCell, shock: np.ndarray) -> np.ndarray:
    """Solve ``psi = shock + A psi`` for the fixed point."""
    if not isinstance(cell, ReferenceCell):
        raise TypeError(f"cell must be a ReferenceCell, got {type(cell).__name__}")
    shock = _require_reference_state(shock, "shock", cell.dimension)
    return np.linalg.solve(np.eye(cell.dimension) - cell.operator, shock)


def _require_reference_state(value, label: str, dimension: int) -> np.ndarray:
    if isinstance(value, (str, bytes)) or value is None:
        raise TypeError(
            f"{label} must be a real numeric array, got {type(value).__name__}"
        )
    try:
        arr = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"{label} must be a real numeric array, got {type(value).__name__}"
        ) from exc
    if arr.dtype == object:
        flat = arr.reshape(-1)
        if flat.size and all(
            isinstance(v, (numbers.Real, Decimal))
            and not isinstance(v, (bool, np.bool_))
            for v in flat
        ):
            arr = np.array([float(v) for v in flat], dtype=np.float64).reshape(arr.shape)
        else:
            raise TypeError(f"{label} must be real-valued, got complex/object values")
    elif np.issubdtype(arr.dtype, np.complexfloating):
        raise TypeError(f"{label} must be real-valued, got complex dtype")
    if np.issubdtype(arr.dtype, np.bool_) or not np.issubdtype(arr.dtype, np.number):
        raise TypeError(
            f"{label} must be a real numeric array, got dtype {arr.dtype}"
        )
    arr = arr.astype(np.float64, copy=False)
    if arr.shape != (dimension,):
        raise ValueError(f"{label} must have shape ({dimension},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} must contain only finite values")
    return arr


def knockdown_sign_recovery(spec: RegulatoryCell, reference=None) -> dict[str, float | int]:
    """Fraction of direct targets that move opposite to each edge sign per knockdown.

    ``reference`` may be a mapping of gene name to compiled state instead of the
    NumPy steady state, which lets the same score run on compiled weights.
    """
    if not isinstance(spec, RegulatoryCell):
        raise TypeError(
            f"spec must be a RegulatoryCell, got {type(spec).__name__}"
        )
    if reference is not None and not isinstance(reference, Mapping):
        raise TypeError(
            f"reference must be a mapping of gene names to states, got {type(reference).__name__}"
        )
    dimension = len(spec.genes)
    validated_reference: dict[str, np.ndarray] | None = None
    if reference is not None:
        missing = [
            key for key in ("_control", *spec.regulators) if key not in reference
        ]
        if missing:
            raise ValueError(
                f"reference is missing required states: {missing}"
            )
        validated_reference = {}
        for gene in spec.regulators:
            validated_reference[gene] = _require_reference_state(
                reference[gene], f"reference state for gene {gene!r}", dimension
            )
        validated_reference["_control"] = _require_reference_state(
            reference["_control"], "reference state for '_control'", dimension
        )
    index = spec.index
    basal = np.ones(len(spec.genes))
    control = steady_state(spec.cell, basal) if reference is None else None
    per_regulator: list[float] = []
    for gene in spec.regulators:
        position = index[gene]
        direct = [
            target for target in spec.genes if spec.cell.operator[index[target], position] != 0.0
        ]
        if not direct:
            continue
        if reference is None:
            shock = basal.copy()
            shock[position] = 0.0
            response = steady_state(spec.cell, shock)
            delta = response - control
        else:
            assert validated_reference is not None
            delta = validated_reference[gene] - validated_reference["_control"]
        correct = sum(
            float(np.sign(spec.cell.operator[index[target], position])) * delta[index[target]] < 0.0
            for target in direct
        )
        per_regulator.append(correct / len(direct))
    if not per_regulator:
        return {"scored": 0, "mean_recovery": 0.0, "median_recovery": 0.0, "worst_recovery": 0.0}
    return {
        "scored": len(per_regulator),
        "mean_recovery": float(np.mean(per_regulator)),
        "median_recovery": float(np.median(per_regulator)),
        "worst_recovery": float(np.min(per_regulator)),
    }


def compiled_knockdown_recovery(
    spec: RegulatoryCell,
    steps: int = STEADY_STATE_STEPS,
) -> dict[str, float | int]:
    """Run every regulator knockdown through the compiled weights.

    The 5-step trace gate must pass first.  Each knockdown is then replayed for
    ``steps`` compiled updates, checked against the NumPy fixed point, and scored
    from the compiled trajectory only.  ``steps`` must be long enough for the
    contraction ``A^steps`` to damp the initial transient below float32 precision;
    with ``spectral_cap = 0.8``, 100 steps leaves ``0.8^100 ~ 2e-10``.
    """
    if not isinstance(spec, RegulatoryCell):
        raise TypeError(
            f"spec must be a RegulatoryCell, got {type(spec).__name__}"
        )
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)):
        raise TypeError(
            f"steps must be a non-boolean integer, got {type(steps).__name__}"
        )
    steps = int(steps)
    if steps < 100:
        raise ValueError("at least 100 compiled steps are needed to reach the fixed point")
    rng = np.random.default_rng(0)
    shocks = rng.normal(scale=0.25, size=(4, spec.cell.dimension))
    gate = verify_transition(spec.cell, shocks, steps=5)
    if not all(passes_trace_spec(report) for report in gate):
        raise AssertionError("compiled transition failed the trace gate; biology is blocked")

    block = ExactTransitionBlock(spec.cell)
    index = spec.index
    compiled_states: dict[str, np.ndarray] = {}
    max_gap = 0.0
    for gene in ("_control", *spec.regulators):
        shock = np.ones(spec.cell.dimension)
        if gene != "_control":
            shock[index[gene]] = 0.0
        # replay_block stacks the initial state and every update, so the fixed
        # point is the final row; squeeze(0) would leave the zero initial state.
        compiled = replay_block(
            block,
            torch.from_numpy(shock.astype(np.float32)),
            steps,
        )[-1].detach().cpu().numpy().astype(np.float64)
        reference = steady_state(spec.cell, shock)
        gap = float(np.max(np.abs(compiled - reference)))
        max_gap = max(max_gap, gap)
        if gap > 1e-4:
            raise AssertionError(f"compiled steady state diverged for {gene}: {gap}")
        compiled_states[gene] = compiled

    recovery = knockdown_sign_recovery(spec, reference=compiled_states)
    recovery["steady_state_max_abs_error"] = max_gap
    return recovery