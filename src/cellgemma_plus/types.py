"""Core immutable data models and Stage-2 neural decoder for cellgemma-plus."""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence as _RuntimeSequence
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from typing import Any, Protocol
from collections.abc import Mapping, Sequence

import numpy as np
import torch
from torch import nn

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

DECODER_DATASETS: tuple[str, ...] = (
    "dong",
    "emeraldbay",
    "hepg2",
    "jurkat",
    "k562",
    "l1000",
    "norman",
    "parse",
    "rpe1",
    "sciplex",
    "tahoe",
    "tisch",
    "vcc",
)


def _preserve_str_identity(value: Any) -> Any:
    # NumPy strings normalize to plain str (existing contract); genuine
    # str subclasses keep their identity/attributes instead of being
    # silently downgraded by a no-op str() copy.
    return str(value) if type(value) is np.str_ else value


def _require_real_vector(value: Any, name: str) -> np.ndarray:
    if isinstance(value, (str, bytes)) or value is None:
        raise TypeError(f"{name} must be a real numeric array, got {type(value).__name__}")
    try:
        arr = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a real numeric array, got {type(value).__name__}") from exc
    if arr.dtype == object:
        flat = arr.reshape(-1)
        if flat.size and all(
            isinstance(v, (numbers.Real, Decimal)) and not isinstance(v, (bool, np.bool_))
            for v in flat
        ):
            arr = np.array([float(v) for v in flat], dtype=np.float64).reshape(arr.shape)
        else:
            raise TypeError(f"{name} must be real-valued, got complex/object values")
    elif np.issubdtype(arr.dtype, np.complexfloating):
        raise TypeError(f"{name} must be real-valued, got complex dtype")
    if np.issubdtype(arr.dtype, np.bool_) or not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"{name} must be a real numeric array, got dtype {arr.dtype}")
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    return arr.astype(np.float64, copy=False)


def _require_nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a non-negative integer, got bool")
    if isinstance(value, (complex, np.complexfloating)):
        raise TypeError(f"{name} must be a non-negative integer, got complex")
    if not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a non-negative integer, got {type(value).__name__}")
    ivalue = int(value)
    if ivalue < 0:
        raise ValueError(f"{name} must be non-negative, got {ivalue}")
    return ivalue


def _require_finite_real(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real numeric value, got bool")
    if isinstance(value, (complex, np.complexfloating)):
        raise TypeError(f"{name} must be a real numeric value, got complex")
    if not isinstance(value, (numbers.Real, Decimal)):
        raise TypeError(f"{name} must be a real numeric value, got {type(value).__name__}")
    fvalue = float(value)
    if not math.isfinite(fvalue):
        raise ValueError(f"{name} must be finite, got {fvalue}")
    return fvalue


def _require_str_field(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    return value


def _require_str_tuple(value: Any, name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (tuple, list)):
        raise TypeError(
            f"{name} must be a sequence of strings, got {type(value).__name__}"
        )
    for i, entry in enumerate(value):
        if not isinstance(entry, str):
            raise TypeError(
                f"{name} must contain only strings, got {type(entry).__name__} at index {i}"
            )
    return tuple(value)


def _format_concentration(value: float) -> str:
    if float(value).is_integer():
        return f"{int(value)}"
    return f"{value:g}"


class PerturbationSpec(Protocol):
    """Protocol implemented by typed CellGemma perturbation specs."""

    def format_prompt_block(self) -> str: ...

    def to_jsonable(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class SmallMoleculePerturbation:
    """Small-molecule treatment prompt specification."""

    drug_name: str
    smiles: str
    concentration: float
    unit: str = "uM"

    def __post_init__(self) -> None:
        if not isinstance(self.drug_name, str):
            raise TypeError("drug_name must be a string")
        if not isinstance(self.smiles, str):
            raise TypeError("smiles must be a string")
        if not isinstance(self.unit, str):
            raise TypeError("unit must be a string")
        if not self.drug_name or not self.drug_name.strip():
            raise ValueError("drug_name must be a non-empty string")
        if not self.smiles or not self.smiles.strip():
            raise ValueError("smiles must be a non-empty SMILES string")
        if isinstance(self.concentration, (bool, np.bool_)):
            raise TypeError("concentration must be a real numeric value, got bool")
        if isinstance(self.concentration, (complex, np.complexfloating)):
            raise TypeError("concentration must be a real numeric value, got complex")
        if not isinstance(self.concentration, (numbers.Real, Decimal)):
            raise TypeError(
                "concentration must be a real numeric value, got "
                f"{type(self.concentration).__name__}"
            )
        concentration = float(self.concentration)
        if not math.isfinite(concentration) or concentration < 0.0:
            raise ValueError("concentration must be finite and non-negative")
        if not self.unit or not self.unit.strip():
            raise ValueError("unit must be a non-empty concentration unit (e.g. 'uM')")
        object.__setattr__(self, "drug_name", _preserve_str_identity(self.drug_name))
        object.__setattr__(self, "smiles", _preserve_str_identity(self.smiles))
        object.__setattr__(self, "concentration", concentration)
        object.__setattr__(self, "unit", _preserve_str_identity(self.unit))

    def format_prompt_block(self) -> str:
        conc = _format_concentration(float(self.concentration))
        return (
            f"Drug name: {self.drug_name.strip()}\n"
            f"Drug SMILES: {self.smiles.strip()}\n"
            f"Concentration: {conc} {self.unit.strip()}"
        )

    def to_jsonable(self) -> dict[str, Any]:
        return {"kind": "small_molecule", **asdict(self)}


@dataclass(frozen=True)
class GeneticPerturbation:
    """CRISPR gene knockdown or cytokine perturbation backed by KG description."""

    gene_symbol: str
    mode: str = "knockdown"
    kg_sentence: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.gene_symbol, str):
            raise TypeError("gene_symbol must be a string")
        sym = self.gene_symbol.strip().upper()
        if not sym:
            raise ValueError("gene_symbol must be non-empty")
        object.__setattr__(self, "gene_symbol", sym)
        if not isinstance(self.mode, str):
            raise TypeError(
                f"mode must be a string, got {type(self.mode).__name__}"
            )
        normalized_mode = self.mode.strip().lower()
        if normalized_mode not in ("knockdown", "cytokine"):
            raise ValueError(
                f"mode must be 'knockdown' or 'cytokine', got {self.mode!r}"
            )
        object.__setattr__(self, "mode", normalized_mode)
        if self.kg_sentence is not None and not isinstance(self.kg_sentence, str):
            raise TypeError("kg_sentence must be a string when supplied")
        if self.kg_sentence is not None and not self.kg_sentence.strip():
            raise ValueError("kg_sentence cannot be empty whitespace when supplied")
        if self.kg_sentence is not None:
            object.__setattr__(self, "kg_sentence", _preserve_str_identity(self.kg_sentence))

    def resolve_kg_sentence(self, kg_sentences: Mapping[str, str] | None = None) -> str:
        if self.kg_sentence is not None:
            return self.kg_sentence.strip()
        if kg_sentences is None:
            raise ValueError(
                f"kg_sentences mapping is required to resolve gene {self.gene_symbol!r}"
            )
        if not isinstance(kg_sentences, Mapping):
            raise TypeError(
                f"kg_sentences must be a mapping, got {type(kg_sentences).__name__}"
            )
        sent = kg_sentences.get(self.gene_symbol)
        if sent is None:
            raise KeyError(f"Gene {self.gene_symbol!r} not found in kg_sentences.json")
        if not isinstance(sent, str):
            raise TypeError(
                f"kg_sentences sentence for gene {self.gene_symbol!r} must be a "
                f"string, got {type(sent).__name__}"
            )
        if not sent.strip():
            raise ValueError(
                f"kg_sentences sentence for gene {self.gene_symbol!r} must be non-empty"
            )
        return sent.strip()

    def format_prompt_block(self, kg_sentences: Mapping[str, str] | None = None) -> str:
        sentence = self.resolve_kg_sentence(kg_sentences)
        if self.mode == "knockdown":
            return f"Gene knockdown: {sentence}"
        if sentence.upper().startswith(self.gene_symbol):
            return sentence
        return f"{self.gene_symbol}\n{sentence}"

    def to_jsonable(self) -> dict[str, Any]:
        return {"kind": "genetic", **asdict(self)}


@dataclass(frozen=True)
class ClinicalPerturbation:
    """Plain-text clinical treatment perturbation label."""

    treatment_name: str

    def __post_init__(self) -> None:
        if not isinstance(self.treatment_name, str):
            raise TypeError("treatment_name must be a string")
        if not self.treatment_name or not self.treatment_name.strip():
            raise ValueError("treatment_name must be non-empty")
        object.__setattr__(self, "treatment_name", _preserve_str_identity(self.treatment_name))

    def format_prompt_block(self) -> str:
        return self.treatment_name.strip()

    def to_jsonable(self) -> dict[str, Any]:
        return {"kind": "clinical", **asdict(self)}


@dataclass(frozen=True)
class CombinatorialPerturbation:
    """Ordered combination of individual perturbations."""

    perturbations: tuple[SmallMoleculePerturbation | GeneticPerturbation | ClinicalPerturbation, ...]

    def __post_init__(self) -> None:
        if isinstance(self.perturbations, (str, bytes)) or not isinstance(
            self.perturbations, (tuple, list)
        ):
            raise ValueError(
                "CombinatorialPerturbation perturbations must be a tuple of "
                "perturbation objects"
            )
        if not self.perturbations:
            raise ValueError("CombinatorialPerturbation requires at least one perturbation")
        allowed = (SmallMoleculePerturbation, GeneticPerturbation, ClinicalPerturbation)
        invalid = [
            (i, type(p).__name__)
            for i, p in enumerate(self.perturbations)
            if not isinstance(p, allowed)
        ]
        if invalid:
            raise ValueError(
                "CombinatorialPerturbation items must be "
                "SmallMoleculePerturbation, GeneticPerturbation, or "
                f"ClinicalPerturbation objects; invalid items: {invalid}"
            )
        object.__setattr__(self, "perturbations", tuple(self.perturbations))

    def format_prompt_block(self, kg_sentences: Mapping[str, str] | None = None) -> str:
        blocks = []
        for item in self.perturbations:
            if isinstance(item, GeneticPerturbation):
                blocks.append(item.format_prompt_block(kg_sentences=kg_sentences))
            else:
                blocks.append(item.format_prompt_block())
        return "\n".join(blocks)

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "kind": "combinatorial",
            "perturbations": [p.to_jsonable() for p in self.perturbations],
        }


AnyPerturbation = (
    SmallMoleculePerturbation
    | GeneticPerturbation
    | ClinicalPerturbation
    | CombinatorialPerturbation
)


class ExpressionDecoder(nn.Module):
    """Dataset-specific Stage-2 MLP decoding ranked residual tokens into continuous deltas.

    Matches the Soft-ELU lower bound from ``google/cellgemma-e4b`` so
    reconstructed expression stays strictly positive relative to zero expression.
    """

    def __init__(self, input_dim: int, hidden_dims: Sequence[int], max_exp_arg: float = 88.0) -> None:
        super().__init__()
        if isinstance(input_dim, bool) or not isinstance(input_dim, (int, np.integer)):
            raise TypeError(
                f"input_dim must be a non-boolean integer, got {type(input_dim).__name__}"
            )
        input_dim = int(input_dim)
        if input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if isinstance(hidden_dims, np.ndarray):
            if hidden_dims.ndim != 1:
                raise TypeError(
                    "hidden_dims must be a sequence of integers, got "
                    f"ndarray with shape {hidden_dims.shape}"
                )
        elif isinstance(hidden_dims, (str, bytes)) or not isinstance(
            hidden_dims, _RuntimeSequence
        ):
            raise TypeError(
                "hidden_dims must be a sequence of integers, got "
                f"{type(hidden_dims).__name__}"
            )
        normalized_hidden: list[int] = []
        for i, h in enumerate(hidden_dims):
            if isinstance(h, bool) or not isinstance(h, (int, np.integer)):
                raise TypeError(
                    "hidden_dims must contain only non-boolean integers, got "
                    f"{type(h).__name__} at index {i}"
                )
            normalized_hidden.append(int(h))
        hidden_dims = tuple(normalized_hidden)
        if any(h <= 0 for h in hidden_dims):
            raise ValueError(f"hidden_dims must be positive, got {hidden_dims}")
        if isinstance(max_exp_arg, (bool, np.bool_)):
            raise TypeError("max_exp_arg must be a real numeric value, got bool")
        if isinstance(max_exp_arg, (complex, np.complexfloating)):
            raise TypeError("max_exp_arg must be a real numeric value, got complex")
        if not isinstance(max_exp_arg, (numbers.Real, Decimal)):
            raise TypeError(
                "max_exp_arg must be a real numeric value, got "
                f"{type(max_exp_arg).__name__}"
            )
        max_exp_arg = float(max_exp_arg)
        if not math.isfinite(max_exp_arg) or max_exp_arg <= 0:
            raise ValueError("max_exp_arg must be finite and positive")
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(self.input_dim + 1)
        layers: list[nn.Module] = [self.bn0]
        curr_dim = self.input_dim + 1
        for h in self.hidden_dims:
            layers.append(nn.Linear(curr_dim, h))
            layers.append(nn.ReLU())
            curr_dim = h
        layers.append(nn.Linear(curr_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2:
            raise ValueError(
                f"features must be a 2-D tensor of shape (batch, {self.input_dim}), "
                f"got shape {tuple(features.shape)}"
            )
        if features.shape[1] != self.input_dim:
            raise ValueError(
                f"features width {features.shape[1]} does not match decoder input_dim "
                f"{self.input_dim}: got shape {tuple(features.shape)}"
            )
        if control_expression.numel() != features.shape[0]:
            raise ValueError(
                f"control_expression must contain one value per feature row "
                f"({features.shape[0]}), got shape {tuple(control_expression.shape)}"
            )
        eps = 1e-6
        ctrl = control_expression.view(-1, 1)
        # This decoder is an inference component with a BatchNorm layer. Keep
        # reconstruction deterministic and prevent a caller leaving the shared
        # decoder in train mode from mutating its running statistics.
        bn_was_training = self.bn0.training
        self.bn0.eval()
        try:
            x = self.mlp(torch.cat([features, ctrl], dim=1))
        finally:
            self.bn0.train(bn_was_training)
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


@dataclass(frozen=True)
class DecoderAssets:
    """Loaded Stage-2 ExpressionDecoder, global mean shift vector, and file hashes."""

    dataset: str
    decoder: ExpressionDecoder
    mean_deltas: dict[str, float]
    config: dict[str, Any]
    config_sha256: str
    weights_sha256: str
    mean_deltas_sha256: str


@dataclass(frozen=True)
class ControlCellState:
    """Validated baseline control cell or pseudobulk expression state."""

    cell_id: str
    dataset: str
    genes: tuple[str, ...]
    expression: np.ndarray
    normalization: str = "log1p_libnorm"
    provenance: str = "caller_supplied"

    def __post_init__(self) -> None:
        if not isinstance(self.cell_id, str):
            raise TypeError(
                f"cell_id must be a string, got {type(self.cell_id).__name__}"
            )
        if not self.cell_id.strip():
            raise ValueError("cell_id must be non-empty")
        object.__setattr__(self, "cell_id", _preserve_str_identity(self.cell_id))
        if not isinstance(self.dataset, str):
            raise TypeError(
                f"dataset must be a string, got {type(self.dataset).__name__}"
            )
        ds = self.dataset.strip().lower()
        if ds not in DECODER_DATASETS:
            raise ValueError(f"Unsupported decoder dataset {self.dataset!r}")
        object.__setattr__(self, "dataset", ds)
        if isinstance(self.genes, np.ndarray):
            if self.genes.ndim != 1:
                raise TypeError(
                    "genes must be a sequence of gene strings, got "
                    f"ndarray with shape {self.genes.shape}"
                )
        elif isinstance(self.genes, (str, bytes)) or not isinstance(
            self.genes, _RuntimeSequence
        ):
            raise TypeError(
                "genes must be a sequence of gene strings, got "
                f"{type(self.genes).__name__}"
            )
        normalized_gene_list: list[str] = []
        for i, gene in enumerate(self.genes):
            if not isinstance(gene, str):
                raise TypeError(
                    "genes must contain only strings, got "
                    f"{type(gene).__name__} at index {i}"
                )
            if not gene.strip():
                raise ValueError(f"genes[{i}] must be a non-empty gene symbol")
            normalized_gene_list.append(str(gene).strip().upper())
        norm_genes = tuple(normalized_gene_list)
        if not norm_genes or len(set(norm_genes)) != len(norm_genes):
            raise ValueError("genes must be non-empty and contain unique symbols")
        object.__setattr__(self, "genes", norm_genes)
        if isinstance(self.expression, (str, bytes)) or self.expression is None:
            raise TypeError(
                "expression must be a real numeric array, got "
                f"{type(self.expression).__name__}"
            )
        try:
            raw_expression = np.asarray(self.expression)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "expression must be a real numeric array, got "
                f"{type(self.expression).__name__}"
            ) from exc
        if raw_expression.dtype == object:
            # Decimal/Fraction sequences become object arrays; accept them
            # only when every element is a genuine real numeric value.
            flat = raw_expression.reshape(-1)
            if flat.size and all(
                isinstance(v, (numbers.Real, Decimal))
                and not isinstance(v, (bool, np.bool_))
                for v in flat
            ):
                raw_expression = np.array(
                    [float(v) for v in flat], dtype=np.float64
                ).reshape(raw_expression.shape)
            else:
                raise TypeError(
                    "expression must be real-valued, got complex/object values"
                )
        elif np.issubdtype(raw_expression.dtype, np.complexfloating):
            raise TypeError("expression must be real-valued, got complex dtype")
        if np.issubdtype(raw_expression.dtype, np.bool_) or not np.issubdtype(
            raw_expression.dtype, np.number
        ):
            raise TypeError(
                "expression must be a real numeric array, got "
                f"dtype {raw_expression.dtype}"
            )
        arr = raw_expression.astype(np.float32, copy=True)
        if arr.ndim != 1 or arr.shape[0] != len(norm_genes):
            raise ValueError(f"expression shape {arr.shape} != ({len(norm_genes)},)")
        if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
            raise ValueError("expression must be finite and non-negative")
        arr.setflags(write=False)
        object.__setattr__(self, "expression", arr)
        if not isinstance(self.normalization, str):
            raise TypeError(
                "normalization must be a string, got "
                f"{type(self.normalization).__name__}"
            )
        normalization = _preserve_str_identity(self.normalization)
        if normalization != "log1p_libnorm":
            raise ValueError(f"Expected log1p_libnorm expression, got {normalization!r}")
        object.__setattr__(self, "normalization", normalization)
        if not isinstance(self.provenance, str):
            raise TypeError(
                "provenance must be a string, got "
                f"{type(self.provenance).__name__}"
            )
        object.__setattr__(self, "provenance", _preserve_str_identity(self.provenance))


@dataclass(frozen=True)
class RankingTelemetry:
    """Diagnostics tracking exact floating-point ties in top-k ranked lists."""

    k: int
    positive_count: int
    emitted_count: int
    ties_within_topk: int
    boundary_tie_count: int

    def __post_init__(self) -> None:
        for name in (
            "k",
            "positive_count",
            "emitted_count",
            "ties_within_topk",
            "boundary_tie_count",
        ):
            object.__setattr__(
                self, name, _require_nonnegative_int(getattr(self, name), name)
            )

    def to_jsonable(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PromptBundle:
    """Complete deterministic CellGemma prompt bundle and baseline shift vector."""

    prompt: str
    turn_wrapped_prompt: str
    prompt_sha256: str
    turn_prompt_sha256: str
    perturbation_block: str
    source_genes: tuple[str, ...]
    baseline_genes: tuple[str, ...]
    baseline_mean_prediction: np.ndarray
    mean_shift_vec: np.ndarray
    source_tie_telemetry: RankingTelemetry
    baseline_tie_telemetry: RankingTelemetry
    missing_mean_delta_genes: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in (
            "prompt",
            "turn_wrapped_prompt",
            "prompt_sha256",
            "turn_prompt_sha256",
            "perturbation_block",
        ):
            object.__setattr__(self, name, _require_str_field(getattr(self, name), name))
        object.__setattr__(self, "source_genes", _require_str_tuple(self.source_genes, "source_genes"))
        object.__setattr__(self, "baseline_genes", _require_str_tuple(self.baseline_genes, "baseline_genes"))
        object.__setattr__(
            self,
            "missing_mean_delta_genes",
            _require_str_tuple(self.missing_mean_delta_genes, "missing_mean_delta_genes"),
        )
        baseline = _require_real_vector(self.baseline_mean_prediction, "baseline_mean_prediction")
        mean_shift = _require_real_vector(self.mean_shift_vec, "mean_shift_vec")
        if baseline.shape != mean_shift.shape:
            raise ValueError(
                "baseline_mean_prediction and mean_shift_vec must have identical shapes, "
                f"got {baseline.shape} vs {mean_shift.shape}"
            )
        object.__setattr__(self, "baseline_mean_prediction", baseline)
        object.__setattr__(self, "mean_shift_vec", mean_shift)
        for name in ("source_tie_telemetry", "baseline_tie_telemetry"):
            if not isinstance(getattr(self, name), RankingTelemetry):
                raise TypeError(f"{name} must be a RankingTelemetry, got {type(getattr(self, name)).__name__}")


@dataclass(frozen=True)
class ResidualParseAudit:
    """Non-overwriting parse accounting of emitted ``+GENE`` / ``-GENE`` residuals."""

    raw_token_count: int
    up_genes: tuple[str, ...]
    down_genes: tuple[str, ...]
    up_ranks: dict[str, int]
    down_ranks: dict[str, int]
    duplicate_emissions: tuple[tuple[str, str, int, int], ...]
    sign_contradictions: tuple[str, ...]
    out_of_dataset_genes: tuple[str, ...]
    malformed_tokens: tuple[str, ...]

    def __post_init__(self) -> None:
        if isinstance(self.raw_token_count, bool) or not isinstance(
            self.raw_token_count, (int, np.integer)
        ):
            raise TypeError("raw_token_count must be an integer")
        if int(self.raw_token_count) < 0:
            raise ValueError("raw_token_count must be non-negative")
        object.__setattr__(self, "raw_token_count", int(self.raw_token_count))

        for field_name in (
            "up_genes",
            "down_genes",
            "sign_contradictions",
            "out_of_dataset_genes",
            "malformed_tokens",
        ):
            value = getattr(self, field_name)
            if isinstance(value, (str, bytes)):
                raise TypeError(
                    f"{field_name} must be a sequence of strings, got "
                    f"{type(value).__name__}"
                )
            if not isinstance(value, (tuple, list)):
                raise TypeError(
                    f"{field_name} must be a sequence of strings, got "
                    f"{type(value).__name__}"
                )
            for i, entry in enumerate(value):
                if not isinstance(entry, str):
                    raise TypeError(
                        f"{field_name} must contain only strings, got "
                        f"{type(entry).__name__} at index {i}"
                    )
                if not entry.strip():
                    raise ValueError(f"{field_name}[{i}] must be non-empty")
            object.__setattr__(self, field_name, tuple(value))

        for field_name in ("up_ranks", "down_ranks"):
            value = getattr(self, field_name)
            if not isinstance(value, Mapping):
                raise TypeError(
                    f"{field_name} must be a mapping, got {type(value).__name__}"
                )
            normalized_ranks: dict[str, int] = {}
            for key, rank in value.items():
                if not isinstance(key, str):
                    raise TypeError(
                        f"{field_name} keys must be strings, got "
                        f"{type(key).__name__}"
                    )
                if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)):
                    raise TypeError(
                        f"{field_name} values must be integers, got "
                        f"{type(rank).__name__} for gene {key!r}"
                    )
                if int(rank) < 0:
                    raise ValueError(
                        f"{field_name} rank for gene {key!r} must be non-negative"
                    )
                normalized_ranks[key] = int(rank)
            object.__setattr__(self, field_name, normalized_ranks)

        duplicates = self.duplicate_emissions
        if isinstance(duplicates, (str, bytes)) or not isinstance(
            duplicates, (tuple, list)
        ):
            raise TypeError(
                "duplicate_emissions must be a sequence of "
                "(sign, gene, first_rank, duplicate_rank) tuples, got "
                f"{type(duplicates).__name__}"
            )
        normalized_duplicates: list[tuple[str, str, int, int]] = []
        for i, entry in enumerate(duplicates):
            if isinstance(entry, (str, bytes)) or not isinstance(entry, (tuple, list)):
                raise TypeError(
                    f"duplicate_emissions[{i}] must be a "
                    "(sign, gene, first_rank, duplicate_rank) tuple, got "
                    f"{type(entry).__name__}"
                )
            if len(entry) != 4:
                raise ValueError(
                    f"duplicate_emissions[{i}] must have 4 items "
                    "(sign, gene, first_rank, duplicate_rank), "
                    f"got {len(entry)}"
                )
            sign, gene, first_rank, duplicate_rank = entry
            if not isinstance(sign, str) or not sign.strip():
                raise TypeError(f"duplicate_emissions[{i}] sign must be a non-empty string")
            if not isinstance(gene, str) or not gene.strip():
                raise TypeError(f"duplicate_emissions[{i}] gene must be a non-empty string")
            for label, rank in (
                ("first_rank", first_rank),
                ("duplicate_rank", duplicate_rank),
            ):
                if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)):
                    raise TypeError(
                        f"duplicate_emissions[{i}] {label} must be an integer, "
                        f"got {type(rank).__name__}"
                    )
                if int(rank) < 0:
                    raise ValueError(
                        f"duplicate_emissions[{i}] {label} must be non-negative"
                    )
            normalized_duplicates.append(
                (sign, gene, int(first_rank), int(duplicate_rank))
            )
        object.__setattr__(self, "duplicate_emissions", tuple(normalized_duplicates))

    @property
    def is_clean(self) -> bool:
        return (
            not self.duplicate_emissions
            and not self.sign_contradictions
            and not self.out_of_dataset_genes
            and not self.malformed_tokens
        )

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "raw_token_count": self.raw_token_count,
            "up_count": len(self.up_genes),
            "down_count": len(self.down_genes),
            "up_genes": list(self.up_genes),
            "down_genes": list(self.down_genes),
            "duplicate_emissions": [list(item) for item in self.duplicate_emissions],
            "sign_contradictions": list(self.sign_contradictions),
            "out_of_dataset_genes": list(self.out_of_dataset_genes),
            "malformed_tokens": list(self.malformed_tokens),
            "is_clean": self.is_clean,
        }


@dataclass(frozen=True)
class ReconstructionResult:
    """Continuous Stage-2 expression vector, LFC, residual, and structural checks."""

    predicted_expression: np.ndarray
    predicted_lfc: np.ndarray
    residual_from_mean: np.ndarray
    mean_shift_lfc: np.ndarray
    parse_audit: ResidualParseAudit
    all_finite: bool
    non_negative_expression: bool
    max_additive_residual_error: float

    def __post_init__(self) -> None:
        fields = (
            ("predicted_expression", self.predicted_expression),
            ("predicted_lfc", self.predicted_lfc),
            ("residual_from_mean", self.residual_from_mean),
            ("mean_shift_lfc", self.mean_shift_lfc),
        )
        converted = {name: _require_real_vector(value, name) for name, value in fields}
        shapes = {value.shape for value in converted.values()}
        if len(shapes) != 1:
            detail = ", ".join(f"{name} {value.shape}" for name, value in converted.items())
            raise ValueError(f"all ReconstructionResult arrays must have identical shapes, got {detail}")
        for name, value in converted.items():
            object.__setattr__(self, name, value)
        if not isinstance(self.parse_audit, ResidualParseAudit):
            raise TypeError(f"parse_audit must be a ResidualParseAudit, got {type(self.parse_audit).__name__}")
        for name in ("all_finite", "non_negative_expression"):
            value = getattr(self, name)
            if not isinstance(value, (bool, np.bool_)):
                raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
            object.__setattr__(self, name, bool(value))
        err = self.max_additive_residual_error
        if isinstance(err, (bool, np.bool_)):
            raise TypeError("max_additive_residual_error must be a real numeric value, got bool")
        if isinstance(err, (complex, np.complexfloating)):
            raise TypeError("max_additive_residual_error must be a real numeric value, got complex")
        if not isinstance(err, (numbers.Real, Decimal)):
            raise TypeError(f"max_additive_residual_error must be a real numeric value, got {type(err).__name__}")
        err_f = float(err)
        if not math.isfinite(err_f) or err_f < 0.0:
            raise ValueError(f"max_additive_residual_error must be finite and non-negative, got {err_f}")
        object.__setattr__(self, "max_additive_residual_error", err_f)

    def _repr_html_(self) -> str:
        from .viz import render_prediction_card_html

        return render_prediction_card_html(self)


@dataclass(frozen=True)
class RunConfig:
    """Stage-1 generation configuration."""

    temperature: float = 0.7
    do_sample: bool = True
    max_new_tokens: int = 512
    seed: int = 42
    constrained: bool = True
    prevent_duplicate_genes: bool = True
    dtype: str = "bfloat16"
    top_logprobs_k: int = 5
    num_return_sequences: int = 1
    collect_telemetry: bool = True

    def __post_init__(self) -> None:
        temp = self.temperature
        if isinstance(temp, (bool, np.bool_)):
            raise TypeError("temperature must be a real numeric value, got bool")
        if isinstance(temp, (complex, np.complexfloating)):
            raise TypeError("temperature must be a real numeric value, got complex")
        if not isinstance(temp, (numbers.Real, Decimal)):
            raise TypeError(f"temperature must be a real numeric value, got {type(temp).__name__}")
        temp_f = float(temp)
        if temp_f < 0.0 or not math.isfinite(temp_f):
            raise ValueError("temperature must be finite and non-negative")
        object.__setattr__(self, "temperature", temp_f)
        for name in ("do_sample", "constrained", "prevent_duplicate_genes", "collect_telemetry"):
            value = getattr(self, name)
            if not isinstance(value, (bool, np.bool_)):
                raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
            object.__setattr__(self, name, bool(value))
        for name in ("max_new_tokens", "num_return_sequences", "top_logprobs_k"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)):
                raise TypeError(f"{name} must be a positive integer, got bool")
            if isinstance(value, (complex, np.complexfloating)):
                raise TypeError(f"{name} must be a positive integer, got complex")
            if not isinstance(value, (int, np.integer)):
                raise TypeError(f"{name} must be a positive integer, got {type(value).__name__}")
            ivalue = int(value)
            if ivalue <= 0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, ivalue)
        if self.dtype not in ("bfloat16", "float16", "float32"):
            raise ValueError(f"Unsupported dtype {self.dtype!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
            raise ValueError(f"seed must be a non-negative integer, got {self.seed!r}")
        if not (0 <= int(self.seed) < 2**63):
            raise ValueError(f"seed must lie in [0, 2^63), got {self.seed}")
        object.__setattr__(self, "seed", int(self.seed))


@dataclass(frozen=True)
class PredictionBundle:
    """Single CellGemma+ sample prediction with Stage-1 text, Stage-2 array, and telemetry."""

    prediction_id: str
    control: ControlCellState
    perturbation: dict[str, Any]
    prompt_bundle: PromptBundle
    raw_text: str
    reconstruction: ReconstructionResult
    telemetry: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "prediction_id", _require_str_field(self.prediction_id, "prediction_id")
        )
        if not self.prediction_id.strip():
            raise ValueError("prediction_id must be non-empty")
        if not isinstance(self.control, ControlCellState):
            raise TypeError(
                f"control must be a ControlCellState, got {type(self.control).__name__}"
            )
        if not isinstance(self.perturbation, dict):
            raise TypeError(
                f"perturbation must be a dict, got {type(self.perturbation).__name__}"
            )
        if not isinstance(self.prompt_bundle, PromptBundle):
            raise TypeError(
                f"prompt_bundle must be a PromptBundle, got {type(self.prompt_bundle).__name__}"
            )
        object.__setattr__(self, "raw_text", _require_str_field(self.raw_text, "raw_text"))
        if not isinstance(self.reconstruction, ReconstructionResult):
            raise TypeError(
                "reconstruction must be a ReconstructionResult, got "
                f"{type(self.reconstruction).__name__}"
            )
        if not isinstance(self.telemetry, dict):
            raise TypeError(f"telemetry must be a dict, got {type(self.telemetry).__name__}")

    def _repr_html_(self) -> str:
        from .viz import render_prediction_card_html

        return render_prediction_card_html(self)


@dataclass(frozen=True)
class EnsembleSummary:
    """Rank-agreement and dispersion metrics across K stochastic samples."""

    n_samples: int
    mean_jaccard_topk: float
    top_variable_genes: tuple[dict[str, Any], ...]
    expr_mean: np.ndarray
    expr_std: np.ndarray
    lfc_mean: np.ndarray
    lfc_std: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "n_samples", _require_nonnegative_int(self.n_samples, "n_samples"))
        object.__setattr__(self, "mean_jaccard_topk", _require_finite_real(self.mean_jaccard_topk, "mean_jaccard_topk"))
        rows = self.top_variable_genes
        if isinstance(rows, (str, bytes)) or not isinstance(rows, (tuple, list)):
            raise TypeError(f"top_variable_genes must be a sequence of mappings, got {type(rows).__name__}")
        for i, row in enumerate(rows):
            if not isinstance(row, Mapping):
                raise TypeError(f"top_variable_genes[{i}] must be a mapping, got {type(row).__name__}")
        object.__setattr__(self, "top_variable_genes", tuple(rows))
        converted = {}
        for name in ("expr_mean", "expr_std", "lfc_mean", "lfc_std"):
            converted[name] = _require_real_vector(getattr(self, name), name)
        shapes = {v.shape for v in converted.values()}
        if len(shapes) != 1:
            detail = ", ".join(f"{n} {v.shape}" for n, v in converted.items())
            raise ValueError(f"all EnsembleSummary arrays must have identical shapes, got {detail}")
        for name, value in converted.items():
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class Stage1ConsensusSummary:
    """Summary of Reciprocal-Rank + Logprob consensus over K Stage-1 sequences."""

    n_samples: int
    consensus_up_count: int
    consensus_down_count: int
    filtered_contradictory_genes: int
    mean_net_score_top10: float

    def __post_init__(self) -> None:
        for name in (
            "n_samples",
            "consensus_up_count",
            "consensus_down_count",
            "filtered_contradictory_genes",
        ):
            object.__setattr__(
                self, name, _require_nonnegative_int(getattr(self, name), name)
            )
        object.__setattr__(
            self,
            "mean_net_score_top10",
            _require_finite_real(self.mean_net_score_top10, "mean_net_score_top10"),
        )


@dataclass(frozen=True)
class WienerEnsembleResult:
    """Empirical-Bayes Wiener SNR-shrunk multi-sample CellGemma reconstruction."""

    prediction: PredictionBundle
    wiener_residual: np.ndarray
    shrinkage_weights: np.ndarray
    mean_jaccard_topk: float
    nonzero_residual_genes: int
    suppressed_noisy_genes: int
    clipped_to_zero_genes: int = 0
    snr_sample_count: int = 1
    warnings: tuple[str, ...] = ()
    raw_ensemble_sha256: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.prediction, PredictionBundle):
            raise TypeError(
                f"prediction must be a PredictionBundle, got {type(self.prediction).__name__}"
            )
        residual = _require_real_vector(self.wiener_residual, "wiener_residual")
        weights = _require_real_vector(self.shrinkage_weights, "shrinkage_weights")
        if residual.shape != weights.shape:
            raise ValueError(
                "wiener_residual and shrinkage_weights must have identical shapes, "
                f"got {residual.shape} vs {weights.shape}"
            )
        object.__setattr__(self, "wiener_residual", residual)
        object.__setattr__(self, "shrinkage_weights", weights)
        object.__setattr__(
            self,
            "mean_jaccard_topk",
            _require_finite_real(self.mean_jaccard_topk, "mean_jaccard_topk"),
        )
        for name in (
            "nonzero_residual_genes",
            "suppressed_noisy_genes",
            "clipped_to_zero_genes",
            "snr_sample_count",
        ):
            object.__setattr__(
                self, name, _require_nonnegative_int(getattr(self, name), name)
            )
        object.__setattr__(
            self, "warnings", _require_str_tuple(self.warnings, "warnings")
        )
        object.__setattr__(
            self,
            "raw_ensemble_sha256",
            _require_str_field(self.raw_ensemble_sha256, "raw_ensemble_sha256"),
        )

    def _repr_html_(self) -> str:
        from .viz import render_prediction_card_html

        return render_prediction_card_html(self)
