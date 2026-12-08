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
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .virtual_cell import (
    ExactTransitionBlock,
    ReferenceCell,
    passes_trace_spec,
    replay_block,
    trace_errors,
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

    @property
    def index(self) -> dict[str, int]:
        return {gene: i for i, gene in enumerate(self.genes)}


def load_signed_regulon(path: str | Path) -> dict[tuple[str, str], float]:
    """Return signed DoRothEA edges keyed ``(source, target)``.

    Conflicting signs on the same edge cancel; self-loops are dropped.
    """
    votes: dict[tuple[str, str], list[float]] = defaultdict(list)
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if "DoRothEA" not in row.get("sources", ""):
                continue
            stimulation = row["consensus_stimulation"] == "True"
            inhibition = row["consensus_inhibition"] == "True"
            if stimulation == inhibition:
                continue
            source = row["source_genesymbol"]
            target = row["target_genesymbol"]
            if not source or not target or source == target:
                continue
            votes[(source, target)].append(1.0 if stimulation else -1.0)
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
    shock = np.asarray(shock, dtype=np.float64)
    return np.linalg.solve(np.eye(cell.dimension) - cell.operator, shock)


def knockdown_sign_recovery(spec: RegulatoryCell, reference=None) -> dict[str, float | int]:
    """Fraction of direct targets that move opposite to each edge sign per knockdown.

    ``reference`` may be a mapping of gene name to compiled state instead of the
    NumPy steady state, which lets the same score run on compiled weights.
    """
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
            delta = reference[gene] - reference["_control"]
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