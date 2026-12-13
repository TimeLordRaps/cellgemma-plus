"""Exact virtual-cell machine: NumPy is the specification, weights only replay it.

Building on weight-compiled transformer execution (Zhang et al., 2026,
arXiv:2607.02512; Lindner et al., 2023; Giannou et al., 2023), this module
implements zero-SGD, specification-first, fail-closed trace-gated exact replay
for extracted cellular dynamical operators.

The linear reference obeys ``psi <- u0 + A @ psi``.  Richer references add
first-order mass-action consumption and a bounded bilinear Hill interaction.
One purpose-built pre-norm GeGLU block implements one linear map: RMSNorm is
canceled after the gate, and a constant GeLU slope is canceled by the up
projection.  The Hill quotient is a Newton reciprocal built from exact products.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
import torch
import torch.nn.functional as F

SPEC_RELATIVE_ERROR = 1e-2
SPEC_CORRELATION = 0.99
_SHIFT = 4.0


def _validate_steps(steps: int) -> int:
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)):
        raise ValueError(f"steps must be a positive integer, got {steps!r}")
    if steps < 1:
        raise ValueError("steps must be positive")
    return int(steps)


@dataclass(frozen=True)
class ReferenceCell:
    """External specification of one regulatory machine."""

    operator: np.ndarray
    readout: np.ndarray
    bilinear: np.ndarray | None = None
    hill_scale: float = 1.0
    mass_action: np.ndarray | None = None

    def __post_init__(self) -> None:
        operator = _require_real_array(self.operator, "operator")
        readout = _require_real_array(self.readout, "readout")
        if operator.ndim != 2 or operator.shape[0] != operator.shape[1]:
            raise ValueError("operator must be square")
        if operator.shape[0] == 0:
            raise ValueError("operator dimension must be positive")
        if readout.ndim != 2 or readout.shape[1] != operator.shape[0]:
            raise ValueError("readout must map the regulatory state")
        if readout.shape[0] == 0:
            raise ValueError("readout must have at least one output")
        spectral = float(np.linalg.norm(operator, ord=2))
        if not np.isfinite(spectral) or spectral >= 1.0:
            raise ValueError(f"operator must be contractive, got spectral norm {spectral}")
        bilinear = None
        if self.bilinear is not None:
            bilinear = _require_real_array(self.bilinear, "bilinear")
            expected = (operator.shape[0], operator.shape[0], operator.shape[0])
            if bilinear.shape != expected:
                raise ValueError(f"bilinear interaction must have shape {expected}")
            if not np.all(np.isfinite(bilinear)):
                raise ValueError("bilinear interaction must be finite")
        if isinstance(self.hill_scale, (bool, np.bool_)):
            raise TypeError("hill_scale must be a real numeric value, got bool")
        if isinstance(self.hill_scale, (complex, np.complexfloating)):
            raise TypeError("hill_scale must be a real numeric value, got complex")
        if not isinstance(self.hill_scale, (numbers.Real, Decimal)):
            raise TypeError(
                "hill_scale must be a real numeric value, got "
                f"{type(self.hill_scale).__name__}"
            )
        hill_scale = float(self.hill_scale)
        if not math.isfinite(hill_scale) or hill_scale <= 0.0:
            raise ValueError("hill_scale must be finite and positive")
        mass_action = None
        if self.mass_action is not None:
            mass_action = _require_real_array(self.mass_action, "mass_action")
            if mass_action.shape != (operator.shape[0],):
                raise ValueError("mass-action rates must have one entry per coordinate")
            if not np.all(np.isfinite(mass_action)):
                raise ValueError("mass-action rates must be finite")
        object.__setattr__(self, "operator", operator)
        object.__setattr__(self, "readout", readout)
        object.__setattr__(self, "bilinear", bilinear)
        object.__setattr__(self, "hill_scale", hill_scale)
        object.__setattr__(self, "mass_action", mass_action)

    @property
    def dimension(self) -> int:
        return int(self.operator.shape[0])

    def step(self, state: np.ndarray, shock: np.ndarray) -> np.ndarray:
        state = _require_real_array(state, "state")
        shock = _require_real_array(shock, "shock")
        if state.shape != (self.dimension,):
            raise ValueError(
                f"state must have shape ({self.dimension},), got {state.shape}"
            )
        if shock.shape != (self.dimension,):
            raise ValueError(
                f"shock must have shape ({self.dimension},), got {shock.shape}"
            )
        if not np.all(np.isfinite(state)):
            raise ValueError("state must contain only finite values")
        if not np.all(np.isfinite(shock)):
            raise ValueError("shock must contain only finite values")
        updated = shock + self.operator @ state
        if self.mass_action is not None:
            # First-order consumption.  The rate is a coordinatewise multiplier.
            updated = updated - self.mass_action * state
        if self.bilinear is not None:
            # Two state coordinates interact, then a Hill bound keeps the update finite.
            interaction = np.einsum("ijk,j,k->i", self.bilinear, state, state)
            updated = updated + interaction / (self.hill_scale + interaction * interaction)
        return updated

    def trace(self, shock: np.ndarray, steps: int, state: np.ndarray | None = None) -> np.ndarray:
        steps = _validate_steps(steps)
        shock = _require_real_array(shock, "shock")
        current = (
            np.zeros(self.dimension, dtype=np.float64)
            if state is None
            else _require_real_array(state, "state")
        )
        rows = [current]
        for _ in range(steps):
            current = self.step(current, shock)
            rows.append(current)
        return np.stack(rows)

    def read(self, state: np.ndarray) -> np.ndarray:
        state = _require_real_array(state, "state")
        if state.shape != (self.dimension,):
            raise ValueError(
                f"state must have shape ({self.dimension},), got {state.shape}"
            )
        if not np.all(np.isfinite(state)):
            raise ValueError("state must contain only finite values")
        return self.readout @ state


def make_reference_cell(
    dimension: int = 64,
    outputs: int = 16,
    spectral_norm: float = 0.45,
    seed: int = 0,
    bilinear_scale: float = 0.0,
    hill_scale: float = 1.0,
    sparsity: float = 0.0,
) -> ReferenceCell:
    """Build a deterministic contractive specification.  This is not a GRN estimate."""
    if isinstance(dimension, bool) or not isinstance(dimension, (int, np.integer)):
        raise ValueError(f"dimension must be a positive integer, got {dimension!r}")
    if isinstance(outputs, bool) or not isinstance(outputs, (int, np.integer)):
        raise ValueError(f"outputs must be a positive integer, got {outputs!r}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    if dimension <= 0:
        raise ValueError(f"dimension must be positive, got {dimension}")
    if outputs <= 0:
        raise ValueError(f"outputs must be positive, got {outputs}")
    if seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed}")
    def _real(name: str, value) -> float:
        if isinstance(value, (bool, np.bool_)):
            raise TypeError(f"{name} must be a real numeric value, got bool")
        if isinstance(value, (complex, np.complexfloating)):
            raise TypeError(f"{name} must be a real numeric value, got complex")
        if not isinstance(value, (numbers.Real, Decimal)):
            raise TypeError(
                f"{name} must be a real numeric value, got {type(value).__name__}"
            )
        return float(value)

    spectral_norm = _real("spectral_norm", spectral_norm)
    sparsity = _real("sparsity", sparsity)
    bilinear_scale = _real("bilinear_scale", bilinear_scale)
    if not math.isfinite(spectral_norm) or not 0.0 < spectral_norm < 1.0:
        raise ValueError("spectral_norm must lie in (0, 1)")
    if not math.isfinite(sparsity) or not 0.0 <= sparsity < 1.0:
        raise ValueError("sparsity must lie in [0, 1)")
    if not math.isfinite(bilinear_scale) or bilinear_scale < 0.0:
        raise ValueError("bilinear_scale must be finite and non-negative")
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(dimension, dimension))
    if sparsity:
        # Zeros are part of the specification.  The diagonal stays so the map
        # remains a regulatory operator rather than an accidental nilpotent.
        mask = rng.random((dimension, dimension)) >= sparsity
        np.fill_diagonal(mask, True)
        raw = np.where(mask, raw, 0.0)
    raw *= spectral_norm / np.linalg.norm(raw, ord=2)
    readout = rng.normal(scale=0.1, size=(outputs, dimension))
    bilinear = None
    if bilinear_scale:
        bilinear = rng.normal(scale=bilinear_scale, size=(dimension, dimension, dimension))
    return ReferenceCell(raw, readout, bilinear=bilinear, hill_scale=hill_scale)


def _require_real_array(value, label: str) -> np.ndarray:
    if isinstance(value, (str, bytes)) or value is None:
        raise TypeError(f"{label} must be a real numeric array, got {type(value).__name__}")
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
        raise TypeError(f"{label} must be a real numeric array, got dtype {arr.dtype}")
    return arr.astype(np.float64, copy=False)


def _require_positive_shift(value, name: str = "shift") -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real numeric value, got bool")
    if isinstance(value, (complex, np.complexfloating)):
        raise TypeError(f"{name} must be a real numeric value, got complex")
    if not isinstance(value, (numbers.Real, Decimal)):
        raise TypeError(
            f"{name} must be a real numeric value, got {type(value).__name__}"
        )
    shift = float(value)
    if not math.isfinite(shift) or shift <= 0.0:
        raise ValueError("shift must be finite and positive")
    return shift


def trace_errors(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    """Compare traces including step zero.  Both arrays have shape ``(steps + 1, dimension)``."""
    left = _require_real_array(reference, "reference trace")
    right = _require_real_array(candidate, "candidate trace")
    if left.shape != right.shape:
        raise ValueError(f"trace shapes differ: {left.shape} vs {right.shape}")
    if left.ndim != 2:
        raise ValueError(f"traces must be 2-D, got shape {left.shape}")
    if left.shape[0] < 2:
        raise ValueError("a trace must contain the initial state and one update")
    if not np.all(np.isfinite(left)):
        raise ValueError("reference trace must contain only finite values")
    if not np.all(np.isfinite(right)):
        raise ValueError("candidate trace must contain only finite values")
    delta = right - left
    denominator = np.linalg.norm(left[1:])
    relative = float(np.linalg.norm(delta[1:]) / max(denominator, 1e-12))
    centered = left[1:] - left[1:].mean()
    other = right[1:] - right[1:].mean()
    correlation = float((centered * other).sum() / max(np.linalg.norm(centered) * np.linalg.norm(other), 1e-12))
    return {
        "relative_error": relative,
        "correlation": correlation,
        "max_abs_error": float(np.max(np.abs(delta))),
    }


def passes_trace_spec(errors: dict[str, float]) -> bool:
    if not isinstance(errors, dict):
        raise ValueError(f"errors must be a dict of trace metrics, got {type(errors).__name__}")
    missing = [key for key in ("relative_error", "correlation") if key not in errors]
    if missing:
        raise ValueError(f"errors is missing required trace metrics: {missing}")
    def _metric(name: str) -> float:
        value = errors[name]
        if isinstance(value, (bool, np.bool_)):
            raise TypeError(f"trace metric {name!r} must be a real numeric value, got bool")
        if isinstance(value, (complex, np.complexfloating)):
            raise TypeError(
                f"trace metric {name!r} must be a real numeric value, got complex"
            )
        if not isinstance(value, (numbers.Real, Decimal)):
            raise TypeError(
                f"trace metric {name!r} must be a real numeric value, got "
                f"{type(value).__name__}"
            )
        return float(value)

    relative_error = _metric("relative_error")
    correlation = _metric("correlation")
    if not math.isfinite(relative_error) or not math.isfinite(correlation):
        raise ValueError("trace metrics must be finite")
    return relative_error < SPEC_RELATIVE_ERROR and correlation >= SPEC_CORRELATION


class HillTransitionBlock(torch.nn.Module):
    """One GeGLU block for a rank-one bilinear interaction.

    The interaction is ``u * (v · state)^2``.  The gate carries ``v · state``
    and the up projection carries its paired factor, so their product is the
    required quadratic.  RMS cancellation follows the linear block.
    """

    def __init__(self, left: np.ndarray, right: np.ndarray, shift: float = _SHIFT) -> None:
        super().__init__()
        left = _require_real_array(left, "left factor")
        right = _require_real_array(right, "right factor")
        if left.shape != right.shape or left.ndim != 1:
            raise ValueError("left and right factors must be vectors of equal length")
        if left.shape[0] == 0:
            raise ValueError("left and right factors must be non-empty")
        if not np.all(np.isfinite(left)):
            raise ValueError("left factor must contain only finite values")
        if not np.all(np.isfinite(right)):
            raise ValueError("right factor must contain only finite values")
        shift = _require_positive_shift(shift)
        self.dimension = int(left.shape[0])
        self.shift = shift
        hidden = self.dimension * 2
        self.norm = torch.nn.RMSNorm(hidden, eps=1e-6)
        self.gate_proj = torch.nn.Linear(hidden, 1, bias=True)
        self.up_proj = torch.nn.Linear(hidden, 1, bias=False)
        self.down_proj = torch.nn.Linear(1, self.dimension, bias=False)
        with torch.no_grad():
            self.norm.weight.fill_(1.0)
            self.gate_proj.weight.zero_()
            self.gate_proj.weight[0, : self.dimension] = torch.from_numpy(right.astype(np.float32))
            self.gate_proj.bias.zero_()
            self.up_proj.weight.zero_()
            self.up_proj.weight[0, : self.dimension] = torch.from_numpy(right.astype(np.float32))
            self.down_proj.weight[:, 0] = torch.from_numpy(left.astype(np.float32))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        hidden = torch.cat((state, torch.zeros_like(state)), dim=-1)
        rms = torch.sqrt(hidden.pow(2).mean(dim=-1, keepdim=True) + self.norm.eps)
        normed = self.norm(hidden)
        projected = self.gate_proj(normed)
        # GeLU is the identity at zero.  A detached offset places this projection
        # there without changing its value, giving an exact product gate.
        gate = F.gelu(projected - projected.detach(), approximate="tanh") + projected.detach()
        quadratic = self.down_proj(gate * self.up_proj(normed))
        return quadratic * (rms * rms)


class ExactTransitionBlock(torch.nn.Module):
    """One pre-norm GeGLU transition whose weights are solved from the reference operator."""

    def __init__(self, cell: ReferenceCell, shift: float = _SHIFT) -> None:
        super().__init__()
        if not isinstance(cell, ReferenceCell):
            raise TypeError(f"cell must be a ReferenceCell, got {type(cell).__name__}")
        shift = _require_positive_shift(shift)
        dimension = cell.dimension
        self.dimension = dimension
        self.shift = shift
        self.hidden = dimension * 2

        self.norm = torch.nn.RMSNorm(self.hidden, eps=1e-6)
        with torch.no_grad():
            self.norm.weight.fill_(1.0)

        self.gate_proj = torch.nn.Linear(self.hidden, dimension, bias=True)
        self.up_proj = torch.nn.Linear(self.hidden, dimension, bias=True)
        self.down_proj = torch.nn.Linear(dimension, self.hidden, bias=True)
        self._install(cell)

    def _install(self, cell: ReferenceCell) -> None:
        if cell.bilinear is not None or cell.mass_action is not None:
            raise ValueError("the linear block cannot compile a Hill or mass-action term")
        operator = torch.from_numpy(np.asarray(cell.operator, dtype=np.float32))
        eye = torch.eye(self.dimension)
        zeros = torch.zeros_like(eye)
        # The block emits a residual.  Storing ``A - I`` makes ``state + residual``
        # equal ``shock + A @ state``, so the residual add is canceled algebraically.
        up_weight = torch.cat((operator - eye, eye), dim=1) / self.shift
        down_weight = torch.cat((eye, zeros), dim=0)
        with torch.no_grad():
            self.gate_proj.weight.zero_()
            self.gate_proj.bias.fill_(self.shift)
            self.up_proj.weight.copy_(up_weight)
            self.up_proj.bias.zero_()
            self.down_proj.weight.copy_(down_weight)
            self.down_proj.bias.zero_()

    def forward(self, state: torch.Tensor, shock: torch.Tensor) -> torch.Tensor:
        if state.shape != shock.shape or state.shape[-1] != self.dimension:
            raise ValueError("state and shock must have the regulatory dimension")
        hidden = torch.cat((state, shock), dim=-1)
        rms = torch.sqrt(hidden.pow(2).mean(dim=-1, keepdim=True) + self.norm.eps)
        normed = self.norm(hidden)
        gate = F.gelu(self.gate_proj(normed), approximate="tanh")
        # Up weights store ``((A - I) state + shock) / shift``.  The gate bias
        # puts GeLU on a positive constant; dividing by that constant removes
        # the activation bias, and multiplying by RMS removes the norm.
        restored = self.down_proj(gate * self.up_proj(normed))
        residual = restored[..., : self.dimension] * (self.shift * rms / gate.reshape(-1)[0])
        return state + residual


def _require_real_tensor(value, label: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{label} must be a torch.Tensor, got {type(value).__name__}")
    if value.dtype == torch.bool:
        raise TypeError(f"{label} must be real-valued, got bool dtype")
    if value.is_complex():
        raise TypeError(f"{label} must be real-valued, got complex dtype")
    if not value.is_floating_point():
        raise TypeError(f"{label} must be a real floating-point tensor, got dtype {value.dtype}")
    if not torch.isfinite(value).all():
        raise ValueError(f"{label} must contain only finite values")
    return value.to(torch.float32) if value.dtype != torch.float32 else value


@torch.no_grad()
def replay_block(
    block: ExactTransitionBlock,
    shock: torch.Tensor,
    steps: int,
    state: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply one compiled transition without binding the shock as ``self``."""
    if not isinstance(block, ExactTransitionBlock):
        raise TypeError(f"block must be an ExactTransitionBlock, got {type(block).__name__}")
    steps = _validate_steps(steps)
    shock = _require_real_tensor(shock, "shock")
    if state is not None:
        state = _require_real_tensor(state, "state")
    current = torch.zeros_like(shock) if state is None else state
    rows = [current]
    for _ in range(steps):
        current = block(current, shock)
        rows.append(current)
    return torch.stack(rows, dim=-2)


class BilinearHillBlock(torch.nn.Module):
    """Compile a sum of rank-one Hill factors with one product gate per factor."""

    def __init__(self, left_factors: np.ndarray, right_factors: np.ndarray) -> None:
        super().__init__()
        left_factors = _require_real_array(left_factors, "left factors")
        right_factors = _require_real_array(right_factors, "right factors")
        if left_factors.shape != right_factors.shape or left_factors.ndim != 2:
            raise ValueError("factors must have shape (factors, dimension)")
        if left_factors.shape[0] == 0 or left_factors.shape[1] == 0:
            raise ValueError("factors must be non-empty")
        if not np.all(np.isfinite(left_factors)):
            raise ValueError("left factors must contain only finite values")
        if not np.all(np.isfinite(right_factors)):
            raise ValueError("right factors must contain only finite values")
        self.factors = torch.nn.ModuleList(
            HillTransitionBlock(left, right)
            for left, right in zip(left_factors, right_factors, strict=True)
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        total = torch.zeros_like(state)
        for factor in self.factors:
            total = total + factor(state)
        return total


def _validate_verifier_states(states: np.ndarray, dimension: int) -> np.ndarray:
    states = _require_real_array(states, "states")
    if states.ndim != 2:
        raise ValueError(f"states must be 2-D, got shape {states.shape}")
    if states.shape[0] == 0:
        raise ValueError("states must contain at least one row to verify")
    if states.shape[1] != dimension:
        raise ValueError(
            f"states must have shape (n, {dimension}), got {states.shape}"
        )
    if not np.all(np.isfinite(states)):
        raise ValueError("states must contain only finite values")
    return states


def verify_hill_factor(
    left: np.ndarray,
    right: np.ndarray,
    states: np.ndarray,
) -> list[float]:
    """Return the maximum absolute error for each compiled rank-one Hill update."""
    left = _require_real_array(left, "left factor")
    right = _require_real_array(right, "right factor")
    block = HillTransitionBlock(left, right)
    states = _validate_verifier_states(states, block.dimension)
    errors: list[float] = []
    for state in states:
        reference = left * float(np.dot(right, state) ** 2)
        compiled = block(torch.from_numpy(state.astype(np.float32))).detach().cpu().numpy()
        errors.append(float(np.max(np.abs(compiled - reference))))
    return errors


def verify_bilinear_hill(
    left_factors: np.ndarray,
    right_factors: np.ndarray,
    states: np.ndarray,
) -> list[float]:
    """Compare a complete factorized Hill block with its NumPy tensor contraction."""
    left_factors = _require_real_array(left_factors, "left_factors")
    right_factors = _require_real_array(right_factors, "right_factors")
    block = BilinearHillBlock(left_factors, right_factors)
    states = _validate_verifier_states(states, int(left_factors.shape[1]))
    bilinear = np.einsum("fi,fj,fk->ijk", left_factors, right_factors, right_factors)
    errors: list[float] = []
    for state in states:
        reference = np.einsum("ijk,j,k->i", bilinear, state, state)
        compiled = block(torch.from_numpy(state.astype(np.float32))).detach().cpu().numpy()
        errors.append(float(np.max(np.abs(compiled - reference))))
    return errors


class CompositeHillMachine(torch.nn.Module):
    """Linear transition plus the bounded factorized Hill update, both compiled."""

    def __init__(
        self,
        cell: ReferenceCell,
        left_factors: np.ndarray,
        right_factors: np.ndarray,
    ) -> None:
        super().__init__()
        if not isinstance(cell, ReferenceCell):
            raise TypeError(f"cell must be a ReferenceCell, got {type(cell).__name__}")
        expected = np.einsum("fi,fj,fk->ijk", left_factors, right_factors, right_factors)
        if cell.bilinear is None or not np.allclose(cell.bilinear, expected):
            raise ValueError("compiled Hill factors must reproduce the specified bilinear")
        self.linear = ExactTransitionBlock(ReferenceCell(cell.operator, cell.readout))
        self.hill = BilinearHillBlock(left_factors, right_factors)
        self.quotient = BoundedHillQuotient(cell.hill_scale)
        self.mass_action = None if cell.mass_action is None else MassActionBlock(cell.mass_action)

    def forward(self, state: torch.Tensor, shock: torch.Tensor) -> torch.Tensor:
        updated = self.linear(state, shock)
        if self.mass_action is not None:
            updated = updated - self.mass_action(state)
        return updated + self.quotient(self.hill(state))


def verify_composite_trace(
    cell: ReferenceCell,
    shocks: np.ndarray,
    left_factors: np.ndarray,
    right_factors: np.ndarray,
    steps: int = 5,
) -> list[dict[str, float]]:
    """Replay the full linear-plus-Hill specification through compiled blocks."""
    if not isinstance(cell, ReferenceCell):
        raise TypeError(f"cell must be a ReferenceCell, got {type(cell).__name__}")
    shocks = _require_real_array(shocks, "shocks")
    if shocks.ndim != 2 or shocks.shape[1] != cell.dimension:
        raise ValueError("shocks must have shape (n, regulatory dimension)")
    if shocks.shape[0] == 0:
        raise ValueError("shocks must contain at least one row to verify")
    bilinear = np.einsum("fi,fj,fk->ijk", left_factors, right_factors, right_factors)
    specified = ReferenceCell(
        cell.operator,
        cell.readout,
        bilinear=bilinear,
        hill_scale=cell.hill_scale,
        mass_action=cell.mass_action,
    )
    machine = CompositeHillMachine(specified, left_factors, right_factors)
    readout = ExactReadout(cell.readout)

    reports: list[dict[str, float]] = []
    for shock_np in shocks:
        reference = specified.trace(shock_np, steps)
        shock = torch.from_numpy(shock_np.astype(np.float32))
        current = torch.zeros_like(shock)
        rows = [current]
        readout_gap = 0.0
        for _ in range(steps):
            current = machine(current, shock)
            observed = readout(current).detach().cpu().numpy()
            expected = cell.readout @ current.detach().cpu().numpy().astype(np.float64)
            readout_gap = max(readout_gap, float(np.max(np.abs(observed - expected))))
            rows.append(current)
        compiled = torch.stack(rows).detach().cpu().numpy()
        report = trace_errors(reference, compiled)
        report["readout_abs_error"] = readout_gap
        reports.append(report)
    return reports


class ExactReadout(torch.nn.Module):
    """Compile ``readout @ state`` as one pre-norm linear map with RMS canceled."""

    def __init__(self, readout: np.ndarray, shift: float = _SHIFT) -> None:
        super().__init__()
        readout = _require_real_array(readout, "readout")
        if readout.ndim != 2:
            raise ValueError("readout must be a matrix")
        if readout.shape[0] == 0 or readout.shape[1] == 0:
            raise ValueError("readout must be non-empty")
        if not np.all(np.isfinite(readout)):
            raise ValueError("readout must contain only finite values")
        shift = _require_positive_shift(shift)
        self.outputs = int(readout.shape[0])
        self.dimension = int(readout.shape[1])
        self.shift = shift
        self.norm = torch.nn.RMSNorm(self.dimension, eps=1e-6)
        self.gate_proj = torch.nn.Linear(self.dimension, self.outputs, bias=True)
        self.up_proj = torch.nn.Linear(self.dimension, self.outputs, bias=False)
        self.down_proj = torch.nn.Linear(self.outputs, self.outputs, bias=False)
        with torch.no_grad():
            self.norm.weight.fill_(1.0)
            self.gate_proj.weight.zero_()
            self.gate_proj.bias.fill_(self.shift)
            self.up_proj.weight.copy_(torch.from_numpy(readout.astype(np.float32)) / self.shift)
            self.down_proj.weight.copy_(torch.eye(self.outputs))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(state.pow(2).mean(dim=-1, keepdim=True) + self.norm.eps)
        normed = self.norm(state)
        gate = F.gelu(self.gate_proj(normed), approximate="tanh")
        restored = self.down_proj(gate * self.up_proj(normed))
        return restored * (self.shift * rms / gate.reshape(-1)[0])


class MassActionBlock(torch.nn.Module):
    """Compile the consumption term ``rate * state`` with the same constant gate."""

    def __init__(self, rates: np.ndarray, shift: float = _SHIFT) -> None:
        super().__init__()
        rates = _require_real_array(rates, "rates")
        if rates.ndim != 1:
            raise ValueError("rates must be a vector")
        if rates.shape[0] == 0:
            raise ValueError("rates must be non-empty")
        if not np.all(np.isfinite(rates)):
            raise ValueError("rates must contain only finite values")
        shift = _require_positive_shift(shift)
        self.dimension = int(rates.shape[0])
        self.shift = shift
        self.norm = torch.nn.RMSNorm(self.dimension, eps=1e-6)
        self.gate_proj = torch.nn.Linear(self.dimension, self.dimension, bias=True)
        self.up_proj = torch.nn.Linear(self.dimension, self.dimension, bias=False)
        self.down_proj = torch.nn.Linear(self.dimension, self.dimension, bias=False)
        with torch.no_grad():
            self.norm.weight.fill_(1.0)
            self.gate_proj.weight.zero_()
            self.gate_proj.bias.fill_(self.shift)
            self.up_proj.weight.copy_(torch.diag(torch.from_numpy(rates.astype(np.float32))) / self.shift)
            self.down_proj.weight.copy_(torch.eye(self.dimension))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(state.pow(2).mean(dim=-1, keepdim=True) + self.norm.eps)
        normed = self.norm(state)
        gate = F.gelu(self.gate_proj(normed), approximate="tanh")
        restored = self.down_proj(gate * self.up_proj(normed))
        return restored * (self.shift * rms / gate.reshape(-1)[0])


class ExactProduct(torch.nn.Module):
    """Elementwise product ``left * right`` through one pre-norm GeGLU gate."""

    def __init__(self) -> None:
        super().__init__()
        self.norm = torch.nn.RMSNorm(2, eps=1e-6)
        self.gate_proj = torch.nn.Linear(2, 1, bias=False)
        self.up_proj = torch.nn.Linear(2, 1, bias=False)
        self.down_proj = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.norm.weight.fill_(1.0)
            self.gate_proj.weight.copy_(torch.tensor([[1.0, 0.0]]))
            self.up_proj.weight.copy_(torch.tensor([[0.0, 1.0]]))
            self.down_proj.weight.fill_(1.0)

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        left = left.reshape(-1)
        right = right.reshape(-1)
        hidden = torch.stack((left, right), dim=-1)
        rms = torch.sqrt(hidden.pow(2).mean(dim=-1, keepdim=True) + self.norm.eps)
        normed = self.norm(hidden)
        projected = self.gate_proj(normed)
        gate = F.gelu(projected - projected.detach(), approximate="tanh") + projected.detach()
        product = self.down_proj(gate * self.up_proj(normed))
        return (product * rms * rms).reshape(left.shape)


class BoundedHillQuotient(torch.nn.Module):
    """Compile ``x / (scale + x^2)`` with Newton inversion and exact products.

    Each Newton seed is ``scale^-1 * 2^-k``.  Six iterations converge for every
    seed inside the positive basin; the seed with the smallest residual is kept.
    Selection uses the residual only and does not read the closed-form quotient.
    """

    def __init__(self, scale: float = 1.0, iterations: int = 6, seeds: int = 46) -> None:
        super().__init__()
        if isinstance(scale, (bool, np.bool_)):
            raise TypeError("scale must be a real numeric value, got bool")
        if isinstance(scale, (complex, np.complexfloating)):
            raise TypeError("scale must be a real numeric value, got complex")
        if not isinstance(scale, (numbers.Real, Decimal)):
            raise TypeError(
                f"scale must be a real numeric value, got {type(scale).__name__}"
            )
        scale = float(scale)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("scale must be finite and positive")
        if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)):
            raise ValueError(f"iterations must be a positive integer, got {iterations!r}")
        if isinstance(seeds, bool) or not isinstance(seeds, (int, np.integer)):
            raise ValueError(f"seeds must be a positive integer, got {seeds!r}")
        if iterations < 1:
            raise ValueError("iterations must be a positive integer")
        if seeds < 1:
            raise ValueError("seeds must be a positive integer")
        self.scale = float(scale)
        self.iterations = int(iterations)
        self.seed_count = int(seeds)
        self.product = ExactProduct()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        flat = value.reshape(-1)
        square = self.product(flat, flat)
        denominator = square + self.scale
        powers = torch.arange(self.seed_count, device=flat.device, dtype=flat.dtype)
        seeds = (1.0 / self.scale) * torch.pow(torch.tensor(0.5, dtype=flat.dtype), powers)
        reciprocal = seeds[:, None].repeat(1, flat.shape[0])
        cap = 2.0 / self.scale
        for _ in range(self.iterations):
            product = self.product(denominator.repeat(self.seed_count), reciprocal.reshape(-1))
            product = product.reshape(self.seed_count, -1)
            step = self.product(reciprocal.reshape(-1), (2.0 - product).reshape(-1))
            reciprocal = torch.nan_to_num(step, nan=0.0, posinf=0.0, neginf=0.0).reshape(
                self.seed_count, -1
            ).clamp(0.0, cap)
        residual = torch.nan_to_num(
            (denominator[None, :] * reciprocal - 1.0).abs(), nan=1e30, posinf=1e30
        )
        chosen = reciprocal.gather(0, residual.argmin(dim=0, keepdim=True)).squeeze(0)
        return self.product(flat, chosen).reshape(value.shape)


def verify_readout(readout: np.ndarray, states: np.ndarray) -> list[float]:
    """Compare the compiled readout with its NumPy matrix product."""
    readout = _require_real_array(readout, "readout")
    block = ExactReadout(readout)
    states = _validate_verifier_states(states, block.dimension)
    errors: list[float] = []
    for state in states:
        reference = readout @ state
        compiled = block(torch.from_numpy(state.astype(np.float32))).detach().cpu().numpy()
        errors.append(float(np.max(np.abs(compiled - reference))))
    return errors


def verify_mass_action(rates: np.ndarray, states: np.ndarray) -> list[float]:
    """Compare compiled first-order consumption with NumPy."""
    rates = _require_real_array(rates, "rates")
    block = MassActionBlock(rates)
    states = _validate_verifier_states(states, block.dimension)
    errors: list[float] = []
    for state in states:
        reference = rates * state
        compiled = block(torch.from_numpy(state.astype(np.float32))).detach().cpu().numpy()
        errors.append(float(np.max(np.abs(compiled - reference))))
    return errors


def verify_hill_quotient(values: np.ndarray, scale: float = 1.0) -> list[float]:
    """Compare the compiled bounded quotient with the NumPy specification."""
    values = _require_real_array(values, "values")
    block = BoundedHillQuotient(scale)
    if values.size == 0:
        raise ValueError("values must contain at least one element to verify")
    if not np.all(np.isfinite(values)):
        raise ValueError("values must contain only finite values")
    reference = values / (block.scale + values * values)
    compiled = block(torch.from_numpy(values.astype(np.float32)))
    compiled = compiled.detach().cpu().numpy()
    return [float(np.max(np.abs(compiled - reference)))]


def factorize_bilinear(
    bilinear: np.ndarray,
    rank: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Approximate ``B[i,j,k] ~= sum_f L[f,i] R[f,j] R[f,k]`` by ALS.

    Alternating least squares: given R, L is a linear least-squares problem;
    given L, each R[f] is updated by gradient descent on the tensor residual
    (the R-subproblem is quartic, so no closed form exists). Deterministic
    seeded init. Returns ``(left_factors, right_factors)``, shapes ``(rank, dim)``.
    Callers must check the achieved relative error (``CompiledCell`` does).
    """
    B = _require_real_array(bilinear, "bilinear tensor")
    if B.ndim != 3 or B.shape[0] != B.shape[1] or B.shape[1] != B.shape[2]:
        raise ValueError("bilinear tensor must be cubic")
    if not np.all(np.isfinite(B)):
        raise ValueError("bilinear tensor must contain only finite values")
    dim = B.shape[0]
    if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)):
        raise ValueError(f"rank must be an integer, got {rank!r}")
    if rank < 1 or rank > dim * dim:
        raise ValueError("rank must lie in [1, dim^2]")
    rank = int(rank)
    rng = np.random.default_rng(0)
    L = rng.normal(scale=0.3, size=(rank, dim))
    R = rng.normal(scale=0.3, size=(rank, dim))
    Bmat = B.reshape(dim, dim * dim)
    lr = 0.05
    prev = np.inf
    for _ in range(3000):
        # L-step (exact linear solve given R)
        P = np.einsum("fj,fk->fjk", R, R).reshape(rank, dim * dim)
        L = (Bmat @ np.linalg.pinv(P)).T
        # R-step (gradient descent given L)
        approx = np.einsum("fi,fj,fk->ijk", L, R, R)
        resid = approx - B
        err = float(np.linalg.norm(resid))
        if abs(prev - err) < 1e-12 * max(prev, 1e-12):
            break
        prev = err
        # d/dR[g,m] sum_ijk resid[i,j,k] L[g,i] R[g,j] R[g,k]
        #   = 2 * sum_i L[g,i] sum_k resid[i,m,k] R[g,k]   (symmetric in j,k)
        grad = 2.0 * np.einsum("gi,imk,gk->gm", L, resid, R)
        R = R - lr * grad
    return L, R


class LinearMassActionMachine(torch.nn.Module):
    """Linear transition plus mass-action consumption, both compiled."""

    def __init__(self, cell: ReferenceCell) -> None:
        super().__init__()
        if not isinstance(cell, ReferenceCell):
            raise TypeError(f"cell must be a ReferenceCell, got {type(cell).__name__}")
        if cell.bilinear is not None:
            raise ValueError("LinearMassActionMachine takes no bilinear term")
        self.linear = ExactTransitionBlock(ReferenceCell(cell.operator, cell.readout))
        self.mass_action = MassActionBlock(cell.mass_action) if cell.mass_action is not None else None

    def forward(self, state: torch.Tensor, shock: torch.Tensor) -> torch.Tensor:
        updated = self.linear(state, shock)
        if self.mass_action is not None:
            updated = updated - self.mass_action(state)
        return updated


class CompiledCell(torch.nn.Module):
    """Unified Program-As-Weights machine: any ``ReferenceCell`` behind one gate.

    Composes the linear block, optional mass-action consumption, and optional
    factorized bilinear Hill term. Construction is fail-closed: the bilinear
    tensor must be reproduced by its factorization to ``tol`` (relative
    Frobenius), otherwise ``ValueError``. ``verify`` replays random shocks
    through NumPy and the compiled machine and returns trace reports;
    ``replay`` is only meaningful after ``verify`` passes ``passes_trace_spec``.
    """

    def __init__(
        self,
        cell: ReferenceCell,
        *,
        hill_rank: int | None = None,
        factor_tol: float = 1e-3,
    ) -> None:
        super().__init__()
        if not isinstance(cell, ReferenceCell):
            raise TypeError(f"cell must be a ReferenceCell, got {type(cell).__name__}")
        if hill_rank is not None:
            if isinstance(hill_rank, (bool, np.bool_)) or not isinstance(
                hill_rank, (int, np.integer)
            ):
                raise TypeError(
                    f"hill_rank must be an integer or None, got {type(hill_rank).__name__}"
                )
            if int(hill_rank) < 1:
                raise ValueError(f"hill_rank must be positive, got {int(hill_rank)}")
            hill_rank = int(hill_rank)
        if isinstance(factor_tol, (bool, np.bool_)):
            raise TypeError("factor_tol must be a real numeric value, got bool")
        if isinstance(factor_tol, (complex, np.complexfloating)):
            raise TypeError("factor_tol must be a real numeric value, got complex")
        if not isinstance(factor_tol, (numbers.Real, Decimal)):
            raise TypeError(
                f"factor_tol must be a real numeric value, got {type(factor_tol).__name__}"
            )
        factor_tol = float(factor_tol)
        if not math.isfinite(factor_tol) or factor_tol < 0.0:
            raise ValueError(f"factor_tol must be finite and non-negative, got {factor_tol!r}")
        self.cell = cell
        self.dimension = cell.dimension
        if cell.bilinear is not None:
            rank = hill_rank if hill_rank is not None else cell.dimension
            left, right = factorize_bilinear(cell.bilinear, rank)
            approx = np.einsum("fi,fj,fk->ijk", left, right, right)
            rel = float(np.linalg.norm(approx - cell.bilinear) / max(np.linalg.norm(cell.bilinear), 1e-12))
            if rel > factor_tol:
                raise ValueError(
                    f"bilinear factorization relative error {rel:.2e} exceeds tol {factor_tol}; "
                    "increase hill_rank or loosen factor_tol"
                )
            self.hill_rank = rank
            self.factorization_rel_error = rel
            self.machine = CompositeHillMachine(cell, left, right)
        else:
            self.hill_rank = 0
            self.factorization_rel_error = 0.0
            self.machine = LinearMassActionMachine(cell) if cell.mass_action is not None else ExactTransitionBlock(
                ReferenceCell(cell.operator, cell.readout)
            )

    def forward(self, state: torch.Tensor, shock: torch.Tensor) -> torch.Tensor:
        return self.machine(state, shock)

    @torch.no_grad()
    def replay(self, shock: torch.Tensor, steps: int, state: torch.Tensor | None = None) -> torch.Tensor:
        steps = _validate_steps(steps)
        shock = _require_real_tensor(shock, "shock")
        if state is not None:
            state = _require_real_tensor(state, "state")
        current = torch.zeros_like(shock) if state is None else state
        rows = [current]
        for _ in range(steps):
            current = self.machine(current, shock)
            rows.append(current)
        return torch.stack(rows, dim=-2)

    def verify(self, shocks: np.ndarray, steps: int = 5) -> list[dict[str, float]]:
        """Trace-gate: NumPy specification vs compiled machine on random shocks."""
        shocks = _require_real_array(shocks, "shocks")
        if shocks.ndim != 2 or shocks.shape[1] != self.dimension:
            raise ValueError("shocks must have shape (n, regulatory dimension)")
        if shocks.shape[0] == 0:
            raise ValueError("shocks must contain at least one row to verify")
        self.eval()
        reports: list[dict[str, float]] = []
        for shock in shocks:
            reference = self.cell.trace(shock, steps)
            compiled = self.replay(torch.from_numpy(shock.astype(np.float32)), steps).cpu().numpy()
            reports.append(trace_errors(reference, compiled))
        return reports

    def steady_state(self, shock: np.ndarray, steps: int = 100) -> np.ndarray:
        """Fixed point under ``shock`` via compiled replay (gate first, caller-side)."""
        shock_arr = _require_real_array(shock, "shock")
        if shock_arr.ndim != 1 or shock_arr.shape[0] != self.dimension:
            raise ValueError(
                f"shock must have shape ({self.dimension},), got {shock_arr.shape}"
            )
        if not np.all(np.isfinite(shock_arr)):
            raise ValueError("shock must contain only finite values")
        shock_t = torch.from_numpy(shock_arr.astype(np.float32))
        with torch.no_grad():
            trace = self.replay(shock_t, steps)
        return trace[-1].cpu().numpy().astype(np.float64)


def verify_transition(
    cell: ReferenceCell,
    shocks: np.ndarray,
    steps: int = 5,
    block: ExactTransitionBlock | None = None,
) -> list[dict[str, float]]:
    """Replay every shock and return its trace error.  Callers decide whether biology may proceed."""
    if not isinstance(cell, ReferenceCell):
        raise TypeError(f"cell must be a ReferenceCell, got {type(cell).__name__}")
    shocks = _require_real_array(shocks, "shocks")
    if shocks.ndim != 2 or shocks.shape[1] != cell.dimension:
        raise ValueError("shocks must have shape (n, regulatory dimension)")
    if shocks.shape[0] == 0:
        raise ValueError("shocks must contain at least one row to verify")
    if block is not None and not isinstance(block, ExactTransitionBlock):
        raise TypeError(
            "block must be an ExactTransitionBlock or None, got "
            f"{type(block).__name__}"
        )
    machine = ExactTransitionBlock(cell) if block is None else block
    machine.eval()
    reports: list[dict[str, float]] = []
    for shock in shocks:
        reference = cell.trace(shock, steps)
        compiled = replay_block(
            machine,
            torch.from_numpy(shock.astype(np.float32)).reshape(-1),
            steps,
        ).cpu().numpy()
        reports.append(trace_errors(reference, compiled))
    return reports
