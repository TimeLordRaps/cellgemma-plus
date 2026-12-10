"""Core immutable data models and Stage-2 neural decoder for cellgemma-plus."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Mapping, Optional, Protocol, Sequence, Tuple, Union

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

DECODER_DATASETS: Tuple[str, ...] = (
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


def _format_concentration(value: float) -> str:
    if float(value).is_integer():
        return f"{int(value)}"
    return f"{value:g}"


class PerturbationSpec(Protocol):
    """Protocol implemented by typed CellGemma perturbation specs."""

    def format_prompt_block(self) -> str: ...

    def to_jsonable(self) -> Dict[str, Any]: ...


@dataclass(frozen=True)
class SmallMoleculePerturbation:
    """Small-molecule treatment prompt specification."""

    drug_name: str
    smiles: str
    concentration: float
    unit: str = "uM"

    def __post_init__(self) -> None:
        if not self.drug_name or not self.drug_name.strip():
            raise ValueError("drug_name must be a non-empty string")
        if not self.smiles or not self.smiles.strip():
            raise ValueError("smiles must be a non-empty SMILES string")
        if isinstance(self.concentration, bool) or not isinstance(self.concentration, (int, float)):
            raise TypeError("concentration must be a real numeric value")
        if not math.isfinite(self.concentration) or self.concentration < 0.0:
            raise ValueError("concentration must be finite and non-negative")
        if not self.unit or not self.unit.strip():
            raise ValueError("unit must be a non-empty concentration unit (e.g. 'uM')")

    def format_prompt_block(self) -> str:
        conc = _format_concentration(float(self.concentration))
        return (
            f"Drug name: {self.drug_name.strip()}\n"
            f"Drug SMILES: {self.smiles.strip()}\n"
            f"Concentration: {conc} {self.unit.strip()}"
        )

    def to_jsonable(self) -> Dict[str, Any]:
        return {"kind": "small_molecule", **asdict(self)}


@dataclass(frozen=True)
class GeneticPerturbation:
    """CRISPR gene knockdown or cytokine perturbation backed by KG description."""

    gene_symbol: str
    mode: str = "knockdown"
    kg_sentence: Optional[str] = None

    def __post_init__(self) -> None:
        sym = str(self.gene_symbol).strip().upper()
        if not sym:
            raise ValueError("gene_symbol must be non-empty")
        object.__setattr__(self, "gene_symbol", sym)
        if self.mode not in ("knockdown", "cytokine"):
            raise ValueError(f"mode must be 'knockdown' or 'cytokine', got {self.mode!r}")
        if self.kg_sentence is not None and not self.kg_sentence.strip():
            raise ValueError("kg_sentence cannot be empty whitespace when supplied")

    def resolve_kg_sentence(self, kg_sentences: Optional[Mapping[str, str]] = None) -> str:
        if self.kg_sentence is not None:
            return self.kg_sentence.strip()
        if kg_sentences is None:
            raise ValueError(
                f"kg_sentences mapping is required to resolve gene {self.gene_symbol!r}"
            )
        sent = kg_sentences.get(self.gene_symbol)
        if not sent or not sent.strip():
            raise KeyError(f"Gene {self.gene_symbol!r} not found in kg_sentences.json")
        return sent.strip()

    def format_prompt_block(self, kg_sentences: Optional[Mapping[str, str]] = None) -> str:
        sentence = self.resolve_kg_sentence(kg_sentences)
        if self.mode == "knockdown":
            return f"Gene knockdown: {sentence}"
        if sentence.upper().startswith(self.gene_symbol):
            return sentence
        return f"{self.gene_symbol}\n{sentence}"

    def to_jsonable(self) -> Dict[str, Any]:
        return {"kind": "genetic", **asdict(self)}


@dataclass(frozen=True)
class ClinicalPerturbation:
    """Plain-text clinical treatment perturbation label."""

    treatment_name: str

    def __post_init__(self) -> None:
        if not self.treatment_name or not self.treatment_name.strip():
            raise ValueError("treatment_name must be non-empty")

    def format_prompt_block(self) -> str:
        return self.treatment_name.strip()

    def to_jsonable(self) -> Dict[str, Any]:
        return {"kind": "clinical", **asdict(self)}


@dataclass(frozen=True)
class CombinatorialPerturbation:
    """Ordered combination of individual perturbations."""

    perturbations: Tuple[Union[SmallMoleculePerturbation, GeneticPerturbation, ClinicalPerturbation], ...]

    def __post_init__(self) -> None:
        if not self.perturbations:
            raise ValueError("CombinatorialPerturbation requires at least one perturbation")

    def format_prompt_block(self, kg_sentences: Optional[Mapping[str, str]] = None) -> str:
        blocks = []
        for item in self.perturbations:
            if isinstance(item, GeneticPerturbation):
                blocks.append(item.format_prompt_block(kg_sentences=kg_sentences))
            else:
                blocks.append(item.format_prompt_block())
        return "\n".join(blocks)

    def to_jsonable(self) -> Dict[str, Any]:
        return {
            "kind": "combinatorial",
            "perturbations": [p.to_jsonable() for p in self.perturbations],
        }


AnyPerturbation = Union[
    SmallMoleculePerturbation,
    GeneticPerturbation,
    ClinicalPerturbation,
    CombinatorialPerturbation,
]


class ExpressionDecoder(nn.Module):
    """Dataset-specific Stage-2 MLP decoding ranked residual tokens into continuous deltas.

    Matches the Soft-ELU lower bound from ``google/cellgemma-e4b`` so
    reconstructed expression stays strictly positive relative to zero expression.
    """

    def __init__(self, input_dim: int, hidden_dims: Sequence[int], max_exp_arg: float = 88.0) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError("input_dim must be positive")
        self.input_dim = int(input_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.max_exp_arg = float(max_exp_arg)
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
        eps = 1e-6
        ctrl = control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


@dataclass(frozen=True)
class DecoderAssets:
    """Loaded Stage-2 ExpressionDecoder, global mean shift vector, and file hashes."""

    dataset: str
    decoder: ExpressionDecoder
    mean_deltas: Dict[str, float]
    config: Dict[str, Any]
    config_sha256: str
    weights_sha256: str
    mean_deltas_sha256: str


@dataclass(frozen=True)
class ControlCellState:
    """Validated baseline control cell or pseudobulk expression state."""

    cell_id: str
    dataset: str
    genes: Tuple[str, ...]
    expression: np.ndarray
    normalization: str = "log1p_libnorm"
    provenance: str = "caller_supplied"

    def __post_init__(self) -> None:
        if not self.cell_id:
            raise ValueError("cell_id must be non-empty")
        ds = str(self.dataset).strip().lower()
        if ds not in DECODER_DATASETS:
            raise ValueError(f"Unsupported decoder dataset {self.dataset!r}")
        object.__setattr__(self, "dataset", ds)
        norm_genes = tuple(str(g).strip().upper() for g in self.genes)
        if not norm_genes or len(set(norm_genes)) != len(norm_genes):
            raise ValueError("genes must be non-empty and contain unique symbols")
        object.__setattr__(self, "genes", norm_genes)
        arr = np.asarray(self.expression, dtype=np.float32)
        if arr.ndim != 1 or arr.shape[0] != len(norm_genes):
            raise ValueError(f"expression shape {arr.shape} != ({len(norm_genes)},)")
        if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
            raise ValueError("expression must be finite and non-negative")
        arr.setflags(write=False)
        object.__setattr__(self, "expression", arr)
        if self.normalization != "log1p_libnorm":
            raise ValueError(f"Expected log1p_libnorm expression, got {self.normalization!r}")


@dataclass(frozen=True)
class RankingTelemetry:
    """Diagnostics tracking exact floating-point ties in top-k ranked lists."""

    k: int
    positive_count: int
    emitted_count: int
    ties_within_topk: int
    boundary_tie_count: int

    def to_jsonable(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PromptBundle:
    """Complete deterministic CellGemma prompt bundle and baseline shift vector."""

    prompt: str
    turn_wrapped_prompt: str
    prompt_sha256: str
    turn_prompt_sha256: str
    perturbation_block: str
    source_genes: Tuple[str, ...]
    baseline_genes: Tuple[str, ...]
    baseline_mean_prediction: np.ndarray
    mean_shift_vec: np.ndarray
    source_tie_telemetry: RankingTelemetry
    baseline_tie_telemetry: RankingTelemetry
    missing_mean_delta_genes: Tuple[str, ...]


@dataclass(frozen=True)
class ResidualParseAudit:
    """Non-overwriting parse accounting of emitted ``+GENE`` / ``-GENE`` residuals."""

    raw_token_count: int
    up_genes: Tuple[str, ...]
    down_genes: Tuple[str, ...]
    up_ranks: Dict[str, int]
    down_ranks: Dict[str, int]
    duplicate_emissions: Tuple[Tuple[str, str, int, int], ...]
    sign_contradictions: Tuple[str, ...]
    out_of_dataset_genes: Tuple[str, ...]
    malformed_tokens: Tuple[str, ...]

    @property
    def is_clean(self) -> bool:
        return (
            not self.duplicate_emissions
            and not self.sign_contradictions
            and not self.out_of_dataset_genes
            and not self.malformed_tokens
        )

    def to_jsonable(self) -> Dict[str, Any]:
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
        if self.temperature < 0.0 or not math.isfinite(self.temperature):
            raise ValueError("temperature must be finite and non-negative")
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if self.dtype not in ("bfloat16", "float16", "float32"):
            raise ValueError(f"Unsupported dtype {self.dtype!r}")
        if self.num_return_sequences <= 0:
            raise ValueError("num_return_sequences must be positive")


@dataclass(frozen=True)
class PredictionBundle:
    """Single CellGemma+ sample prediction with Stage-1 text, Stage-2 array, and telemetry."""

    prediction_id: str
    control: ControlCellState
    perturbation: Dict[str, Any]
    prompt_bundle: PromptBundle
    raw_text: str
    reconstruction: ReconstructionResult
    telemetry: Dict[str, Any] = field(default_factory=dict)

    def _repr_html_(self) -> str:
        from .viz import render_prediction_card_html

        return render_prediction_card_html(self)


@dataclass(frozen=True)
class EnsembleSummary:
    """Rank-agreement and dispersion metrics across K stochastic samples."""

    n_samples: int
    mean_jaccard_topk: float
    top_variable_genes: Tuple[Dict[str, Any], ...]
    expr_mean: np.ndarray
    expr_std: np.ndarray
    lfc_mean: np.ndarray
    lfc_std: np.ndarray


@dataclass(frozen=True)
class Stage1ConsensusSummary:
    """Summary of Reciprocal-Rank + Logprob consensus over K Stage-1 sequences."""

    n_samples: int
    consensus_up_count: int
    consensus_down_count: int
    filtered_contradictory_genes: int
    mean_net_score_top10: float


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
    warnings: Tuple[str, ...] = ()
    raw_ensemble_sha256: str = ""

    def _repr_html_(self) -> str:
        from .viz import render_prediction_card_html

        return render_prediction_card_html(self)
