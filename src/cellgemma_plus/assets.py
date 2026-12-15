"""Prompt construction, pseudobulk conditioning, Stage-2 decoding, and Wiener fusion."""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import os
import uuid
from decimal import Decimal
from dataclasses import asdict
from pathlib import Path
from typing import Any
from collections.abc import Mapping, Sequence

import numpy as np
import torch

from .types import (
    AnyPerturbation,
    ClinicalPerturbation,
    CombinatorialPerturbation,
    ControlCellState,
    DECODER_DATASETS,
    DecoderAssets,
    EnsembleSummary,
    ExpressionDecoder,
    GeneticPerturbation,
    PREAMBLE,
    PredictionBundle,
    PromptBundle,
    RankingTelemetry,
    ReconstructionResult,
    ResidualParseAudit,
    SmallMoleculePerturbation,
    Stage1ConsensusSummary,
    WienerEnsembleResult,
)


def default_model_source() -> str:
    """Resolve default model directory or Hugging Face repo ID from environment."""
    env_value = os.environ.get("CELLGEMMA_MODEL_DIR", "").strip()
    return env_value or "google/cellgemma-e4b"


def _require_path_like(value: Any, name: str) -> Path:
    if not isinstance(value, (str, Path)):
        raise TypeError(f"{name} must be a string or pathlib.Path, got {type(value).__name__}")
    if isinstance(value, str) and not value.strip():
        raise ValueError(f"{name} must be non-empty")
    return Path(value)


def _looks_like_hf_repo_id(src: str) -> bool:
    """Return True only when ``src`` has the ``namespace/repo`` shape of a Hub ID."""
    if src.startswith(("/", ".", "~")) or "\\" in src or ":" in src:
        return False
    parts = src.split("/")
    return len(parts) == 2 and all(part and part not in (".", "..") for part in parts)


def resolve_model_dir(model_source: str | Path | None = None) -> Path:
    """Resolve a local CellGemma checkpoint directory, downloading from HF Hub if needed."""
    if model_source is not None:
        _require_path_like(model_source, "model_source")
    src = str(model_source if model_source is not None else default_model_source()).strip()
    if not src:
        raise ValueError("model_source must be non-empty")
    local = Path(src)
    if local.exists():
        return local
    if _looks_like_hf_repo_id(src):
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise FileNotFoundError(
                f"Local directory {src!r} does not exist and huggingface_hub is not installed"
            ) from exc
        downloaded = snapshot_download(repo_id=src)
        return Path(downloaded)
    raise FileNotFoundError(f"CellGemma model directory not found: {src}")


def sha256_file(path: str | Path) -> str:
    """Stream SHA-256 hex digest of a file on disk."""
    path = _require_path_like(path, "path")
    if path.is_dir():
        raise ValueError(f"path must be a file, got directory {str(path)!r}")
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def format_perturbation_block(
    perturbation: AnyPerturbation,
    kg_sentences: Mapping[str, str] | None = None,
) -> str:
    """Format any typed perturbation block matching CellGemma's prompt format."""
    if isinstance(perturbation, (GeneticPerturbation, CombinatorialPerturbation)):
        return perturbation.format_prompt_block(kg_sentences=kg_sentences)
    if isinstance(perturbation, (SmallMoleculePerturbation, ClinicalPerturbation)):
        return perturbation.format_prompt_block()
    raise TypeError(
        "perturbation must be a SmallMoleculePerturbation, GeneticPerturbation, "
        f"ClinicalPerturbation, or CombinatorialPerturbation, got "
        f"{type(perturbation).__name__}"
    )


def _normalize_dataset(dataset: Any) -> str:
    if not isinstance(dataset, str):
        raise TypeError(f"dataset must be a string, got {type(dataset).__name__}")
    ds = dataset.strip().lower()
    if not ds:
        raise ValueError("dataset must be non-empty")
    return ds


def load_decoder_assets(
    dataset: str,
    model_dir: str | Path | None = None,
) -> DecoderAssets:
    """Load dataset-specific Stage-2 ExpressionDecoder and mean_delta_global."""
    ds = _normalize_dataset(dataset)
    if ds not in DECODER_DATASETS:
        raise ValueError(f"Unknown decoder dataset {dataset!r}; expected one of {DECODER_DATASETS}")
    root = resolve_model_dir(model_dir)
    dec_dir = root / "decoders" / ds
    cfg_path = dec_dir / "config.json"
    weights_path = dec_dir / "model.safetensors"
    mean_path = dec_dir / "mean_delta_global.json"
    for req in (cfg_path, weights_path, mean_path):
        if not req.exists():
            raise FileNotFoundError(f"Missing CellGemma decoder asset: {req}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    if not isinstance(cfg, dict):
        raise ValueError(f"config.json must contain a JSON object, got {type(cfg).__name__}")
    for required_key in ("input_dim", "hidden_dims"):
        if required_key not in cfg:
            raise ValueError(f"config.json is missing required key {required_key!r}")
    raw_mean = json.loads(mean_path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw_mean, dict):
        raise ValueError(
            f"mean_delta_global.json must contain a JSON object mapping genes to "
            f"values, got {type(raw_mean).__name__}"
        )
    mean_deltas: dict[str, float] = {}
    for k, v in raw_mean.items():
        gene = str(k).strip().upper()
        if not gene:
            raise ValueError("mean_delta_global.json contains an empty gene key")
        if gene in mean_deltas:
            raise ValueError(
                f"mean_delta_global.json contains duplicate gene {gene!r} after normalization"
            )
        if isinstance(v, bool):
            raise ValueError(
                f"mean_delta_global.json value for gene {gene!r} must be a real numeric value, got bool"
            )
        if isinstance(v, (str, bytes, list, dict)) or v is None:
            raise ValueError(
                f"mean_delta_global.json value for gene {gene!r} must be a real numeric value, "
                f"got {type(v).__name__}"
            )
        try:
            mean_deltas[gene] = float(v)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"mean_delta_global.json value for gene {gene!r} must be a real numeric value, "
                f"got {type(v).__name__}"
            ) from exc
    nonfinite_genes = tuple(g for g, v in mean_deltas.items() if not math.isfinite(v))
    if nonfinite_genes:
        raise ValueError(
            f"mean_delta_global.json contains non-finite values for genes: {nonfinite_genes}"
        )

    import safetensors.torch

    input_dim = cfg["input_dim"]
    if isinstance(input_dim, bool) or not isinstance(input_dim, int):
        raise TypeError(
            f"config.json input_dim must be a non-boolean integer, got {type(input_dim).__name__}"
        )
    if input_dim <= 0:
        raise ValueError(f"config.json input_dim must be positive, got {input_dim}")
    decoder = ExpressionDecoder(input_dim, cfg["hidden_dims"])
    state_dict = safetensors.torch.load_file(str(weights_path))
    for suffix in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
        bn_k = f"bn0.{suffix}"
        mlp_k = f"mlp.0.{suffix}"
        if bn_k in state_dict and mlp_k not in state_dict:
            state_dict[mlp_k] = state_dict[bn_k]
        elif mlp_k in state_dict and bn_k not in state_dict:
            state_dict[bn_k] = state_dict[mlp_k]
    nonfinite = tuple(
        name
        for name, tensor in state_dict.items()
        if hasattr(tensor, "is_floating_point") and tensor.is_floating_point() and not bool(torch.isfinite(tensor).all())
    )
    if nonfinite:
        raise ValueError(
            f"Decoder weights for dataset {ds!r} contain non-finite values in tensors: {nonfinite}"
        )
    decoder.load_state_dict(state_dict)
    decoder.eval()

    return DecoderAssets(
        dataset=ds,
        decoder=decoder,
        mean_deltas=mean_deltas,
        config=cfg,
        config_sha256=sha256_file(cfg_path),
        weights_sha256=sha256_file(weights_path),
        mean_deltas_sha256=sha256_file(mean_path),
    )


def load_kg_sentences(model_dir: str | Path | None = None) -> dict[str, str]:
    """Load gene knowledge-graph prompt sentences indexed by uppercase gene symbol."""
    root = resolve_model_dir(model_dir)
    kg_path = root / "kg_sentences.json"
    if not kg_path.exists():
        raise FileNotFoundError(f"Missing kg_sentences.json at {kg_path}")
    raw = json.loads(kg_path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError(
            f"kg_sentences.json must contain a JSON object mapping genes to "
            f"sentences, got {type(raw).__name__}"
        )
    sentences: dict[str, str] = {}
    for k, v in raw.items():
        gene = str(k).strip().upper()
        if not gene:
            raise ValueError("kg_sentences.json contains an empty gene key")
        if gene in sentences:
            raise ValueError(
                f"kg_sentences.json contains duplicate gene {gene!r} after normalization"
            )
        if not isinstance(v, str):
            raise ValueError(
                f"kg_sentences.json sentence for gene {gene!r} must be a string, "
                f"got {type(v).__name__}"
            )
        if not v.strip():
            raise ValueError(
                f"kg_sentences.json sentence for gene {gene!r} must be non-empty"
            )
        sentences[gene] = v
    return sentences


def _load_controls_block(
    dataset: str,
    model_dir: str | Path | None = None,
) -> tuple[str, tuple[str, ...], list[dict[str, Any]]]:
    """Load and structurally validate one dataset block from controls_sample.json."""
    ds_normalized = _normalize_dataset(dataset)
    root = resolve_model_dir(model_dir)
    ctrl_path = root / "controls_sample.json"
    if not ctrl_path.exists():
        raise FileNotFoundError(f"Missing controls_sample.json at {ctrl_path}")
    payload = json.loads(ctrl_path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(
            "controls_sample.json must contain a JSON object mapping datasets "
            f"to control blocks, got {type(payload).__name__}"
        )
    ds = ds_normalized
    if ds not in payload:
        raise KeyError(f"Dataset {ds!r} not found in controls_sample.json")
    block = payload[ds]
    if not isinstance(block, dict):
        raise ValueError(
            f"controls_sample.json dataset {ds!r} block must be a JSON object, "
            f"got {type(block).__name__}"
        )
    if "genes" not in block or "cells" not in block:
        raise ValueError(
            f"controls_sample.json dataset {ds!r} block must contain 'genes' and 'cells'"
        )
    genes_raw = block["genes"]
    if not isinstance(genes_raw, list):
        raise ValueError(
            f"controls_sample.json dataset {ds!r} genes must be a list, "
            f"got {type(genes_raw).__name__}"
        )
    cells = block["cells"]
    if not isinstance(cells, list):
        raise ValueError(
            f"controls_sample.json dataset {ds!r} cells must be a list, "
            f"got {type(cells).__name__}"
        )
    for gi, g in enumerate(genes_raw):
        if not isinstance(g, str):
            raise ValueError(
                f"controls_sample.json dataset {ds!r} genes[{gi}] must be a string, "
                f"got {type(g).__name__}"
            )
        if not g.strip():
            raise ValueError(
                f"controls_sample.json dataset {ds!r} genes[{gi}] must be non-empty"
            )
    if not cells:
        raise ValueError(
            f"controls_sample.json dataset {ds!r} cells must be a non-empty list"
        )
    for i, cell in enumerate(cells):
        if not isinstance(cell, dict):
            raise ValueError(
                f"controls_sample.json dataset {ds!r} cells[{i}] must be a JSON "
                f"object, got {type(cell).__name__}"
            )
        if "expression" not in cell:
            raise ValueError(
                f"controls_sample.json dataset {ds!r} cells[{i}] must contain "
                "'expression'"
            )
        expr = cell["expression"]
        if isinstance(expr, (str, bytes)) or not isinstance(expr, list):
            raise ValueError(
                f"controls_sample.json dataset {ds!r} cells[{i}] expression must be a list "
                f"of real numbers, got {type(expr).__name__}"
            )
        if len(expr) != len(genes_raw):
            raise ValueError(
                f"controls_sample.json dataset {ds!r} cells[{i}] expression must have "
                f"{len(genes_raw)} values (one per gene), got {len(expr)}"
            )
        for vi, v in enumerate(expr):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(
                    f"controls_sample.json dataset {ds!r} cells[{i}] expression[{vi}] "
                    f"must be a real numeric value, got {type(v).__name__}"
                )
        if "cell_id" in cell and not isinstance(cell["cell_id"], str):
            raise ValueError(
                f"controls_sample.json dataset {ds!r} cells[{i}] cell_id must be a string, "
                f"got {type(cell['cell_id']).__name__}"
            )
    genes = tuple(g.strip().upper() for g in genes_raw)
    return ds, genes, cells


def load_control_sample(
    dataset: str,
    cell_idx: int = 0,
    model_dir: str | Path | None = None,
) -> ControlCellState:
    """Load a single shipped control cell from controls_sample.json."""
    if isinstance(cell_idx, bool) or not isinstance(cell_idx, (int, np.integer)):
        raise ValueError(f"cell_idx must be an integer, got {cell_idx!r}")
    cell_idx = int(cell_idx)
    ds, genes, cells = _load_controls_block(dataset, model_dir)
    if not (0 <= cell_idx < len(cells)):
        raise IndexError(f"cell_idx {cell_idx} out of range [0, {len(cells) - 1}]")
    cell = cells[cell_idx]
    expr = np.asarray(cell["expression"], dtype=np.float32)
    return ControlCellState(
        cell_id=str(cell.get("cell_id", f"{ds}_{cell_idx}")),
        dataset=ds,
        genes=genes,
        expression=expr,
        normalization="log1p_libnorm",
        provenance=f"controls_sample.json:{ds}[{cell_idx}]",
    )


def build_pseudobulk_control(
    dataset: str,
    model_dir: str | Path | None = None,
    *,
    cell_indices: Sequence[int] | None = None,
) -> ControlCellState:
    """Average shipped control cells into a denoised pseudobulk baseline state.

    Note: ``controls_sample.json`` stores per-cell ``log1p(CP10k)`` values, so this
    computes the arithmetic mean of per-cell ``log1p`` expression (not the ``log1p``
    of mean raw counts).
    """
    declared_indices: list[int] | None = None
    if cell_indices is not None:
        if isinstance(cell_indices, (str, bytes)) or not isinstance(
            cell_indices, (list, tuple, set, frozenset)
        ):
            raise TypeError(
                "cell_indices must be a sequence of integers, got "
                f"{type(cell_indices).__name__}"
            )
        declared_indices = []
        for i in cell_indices:
            if isinstance(i, bool) or not isinstance(i, (int, np.integer)):
                raise ValueError(f"cell_indices must contain integers, got {i!r}")
            declared_indices.append(int(i))
        if not declared_indices:
            raise ValueError("cell_indices must select at least one cell")
        if len(set(declared_indices)) != len(declared_indices):
            raise ValueError("cell_indices must not contain duplicates")
    ds, genes, cells = _load_controls_block(dataset, model_dir)
    indices = list(range(len(cells))) if declared_indices is None else declared_indices
    for idx in indices:
        if not (0 <= idx < len(cells)):
            raise IndexError(f"cell_idx {idx} out of range [0, {len(cells) - 1}]")
    mat = np.stack([np.asarray(cells[i]["expression"], dtype=np.float64) for i in indices], axis=0)
    mean_expr = np.mean(mat, axis=0).astype(np.float32)
    return ControlCellState(
        cell_id=f"{ds}_pseudobulk_n{len(indices)}",
        dataset=ds,
        genes=genes,
        expression=mean_expr,
        normalization="log1p_libnorm",
        provenance=f"controls_sample.json:{ds}:pseudobulk(n={len(indices)})",
    )


def build_pseudobulk_from_mapping(
    dataset: str,
    expression_by_gene: Mapping[str, float],
    *,
    reference_genes: Sequence[str] | None = None,
    model_dir: str | Path | None = None,
    cell_id: str | None = None,
    provenance: str = "external_pseudobulk",
    max_missing_fraction: float | None = None,
) -> ControlCellState:
    """Project an external pseudobulk gene->expression dictionary onto a decoder gene panel."""
    ds = _normalize_dataset(dataset)
    if ds not in DECODER_DATASETS:
        raise ValueError(f"Unknown decoder dataset {dataset!r}")
    if not isinstance(provenance, str):
        raise TypeError(f"provenance must be a string, got {type(provenance).__name__}")
    if not provenance.strip():
        raise ValueError("provenance must be non-empty")
    mmf: float | None = None
    if max_missing_fraction is not None:
        mmf = _require_finite_real(max_missing_fraction, "max_missing_fraction")
        if not (0.0 <= mmf <= 1.0):
            raise ValueError(f"max_missing_fraction must be in [0, 1], got {max_missing_fraction!r}")
    if not isinstance(expression_by_gene, Mapping):
        raise TypeError(
            "expression_by_gene must be a mapping, got "
            f"{type(expression_by_gene).__name__}"
        )
    norm_map: dict[str, float] = {}
    for k, v in expression_by_gene.items():
        if not isinstance(k, str):
            raise TypeError(
                "expression_by_gene keys must be strings, got "
                f"{type(k).__name__}"
            )
        gene = k.strip().upper()
        if not gene:
            raise ValueError("expression_by_gene contains an empty gene key")
        if gene in norm_map:
            raise ValueError(f"expression_by_gene contains duplicate gene {gene!r} after normalization")
        if isinstance(v, (bool, np.bool_)):
            raise TypeError(
                "expression_by_gene values must be real numeric values, got "
                f"bool for gene {gene!r}"
            )
        if isinstance(v, (complex, np.complexfloating)):
            raise TypeError(
                "expression_by_gene values must be real numeric values, got "
                f"complex for gene {gene!r}"
            )
        if not isinstance(v, (numbers.Real, Decimal)):
            raise TypeError(
                "expression_by_gene values must be real numeric values, got "
                f"{type(v).__name__} for gene {gene!r}"
            )
        norm_map[gene] = float(v)
    nonfinite_genes = tuple(g for g, v in norm_map.items() if not math.isfinite(v))
    if nonfinite_genes:
        raise ValueError(
            f"expression_by_gene contains non-finite values for genes: {nonfinite_genes} "
            "(omit genes to use the missing-gene zero fill)"
        )
    if reference_genes is None:
        assets = load_decoder_assets(ds, model_dir=model_dir)
        genes = tuple(sorted(assets.mean_deltas.keys()))
    else:
        if isinstance(reference_genes, (str, bytes, Mapping, set, frozenset)):
            raise TypeError(
                "reference_genes must be a sequence of gene strings, got "
                f"{type(reference_genes).__name__}"
            )
        try:
            gene_items = list(reference_genes)
        except TypeError as exc:
            raise TypeError(
                "reference_genes must be a sequence of gene strings, got "
                f"{type(reference_genes).__name__}"
            ) from exc
        normalized_genes: list[str] = []
        for i, gene in enumerate(gene_items):
            if not isinstance(gene, str):
                raise TypeError(
                    "reference_genes must contain only strings, got "
                    f"{type(gene).__name__} at index {i}"
                )
            normalized = gene.strip().upper()
            if not normalized:
                raise ValueError(
                    f"reference_genes[{i}] must be a non-empty gene symbol"
                )
            normalized_genes.append(normalized)
        genes = tuple(normalized_genes)
    if not genes:
        raise ValueError("reference_genes resolved to an empty gene panel")

    present_count = sum(1 for g in genes if g in norm_map)
    total_count = len(genes)
    missing_frac = (total_count - present_count) / total_count
    if mmf is not None and missing_frac > mmf:
        raise ValueError(
            f"{total_count - present_count}/{total_count} panel genes missing "
            f"({missing_frac:.1%} > max_missing_fraction={mmf:.1%})"
        )

    vec = np.array([max(0.0, float(norm_map.get(g, 0.0))) for g in genes], dtype=np.float32)
    cov_provenance = f"{provenance};coverage={present_count}/{total_count}"
    return ControlCellState(
        cell_id=cell_id or f"{ds}_external_pseudobulk",
        dataset=ds,
        genes=genes,
        expression=vec,
        normalization="log1p_libnorm",
        provenance=cov_provenance,
    )


def compute_biophysical_kd_delta(
    control_expression: np.ndarray | float,
    *,
    remaining_fraction: float = 0.20,
) -> np.ndarray | float:
    """Compute mass-action CP10k CRISPRi log1p depletion delta bounded in [-x0, 0]."""
    alpha = _require_finite_real(remaining_fraction, "remaining_fraction")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"remaining_fraction must be in [0, 1], got {remaining_fraction!r}")
    if isinstance(control_expression, (str, bytes)):
        raise TypeError(
            "control_expression must be a real numeric value or array, got "
            f"{type(control_expression).__name__}"
        )
    try:
        x0_raw = np.asarray(control_expression)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "control_expression must be a real numeric value or array, got "
            f"{type(control_expression).__name__}"
        ) from exc
    if x0_raw.dtype == object or np.issubdtype(x0_raw.dtype, np.complexfloating):
        raise TypeError("control_expression must be real-valued, got complex/object values")
    if np.issubdtype(x0_raw.dtype, np.bool_):
        raise TypeError("control_expression must be a real numeric value or array, got bool")
    if not np.issubdtype(x0_raw.dtype, np.number):
        raise TypeError(
            "control_expression must be a real numeric value or array, got "
            f"{x0_raw.dtype} values"
        )
    x0 = x0_raw.astype(np.float64)
    if not np.all(np.isfinite(x0)):
        raise ValueError("control_expression must contain only finite values")
    delta = np.log1p(alpha * np.expm1(np.maximum(0.0, x0))) - x0
    bounded = np.clip(delta, -np.maximum(0.0, x0), 0.0)
    if np.ndim(control_expression) == 0:
        return float(bounded)
    return bounded.astype(np.float32)


def rank_top_genes(
    values: np.ndarray,
    genes: Sequence[str],
    *,
    k: int = 1000,
) -> tuple[tuple[str, ...], RankingTelemetry]:
    """Return top-k strictly positive genes sorted descending, breaking ties lexically."""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise TypeError(f"k must be an integer, got {type(k).__name__}")
    k = int(k)
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    if isinstance(genes, (str, bytes)) or not isinstance(genes, Sequence):
        raise TypeError(
            "genes must be a sequence of gene strings, got "
            f"{type(genes).__name__}"
        )
    normalized_genes: list[str] = []
    for i, gene in enumerate(genes):
        if not isinstance(gene, str):
            raise TypeError(
                "genes must contain only strings, got "
                f"{type(gene).__name__} at index {i}"
            )
        normalized_genes.append(gene)
    if isinstance(values, (str, bytes)) or values is None:
        raise TypeError(
            "values must be a real numeric array, got "
            f"{type(values).__name__}"
        )
    try:
        values_arr = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "values must be a real numeric array, got "
            f"{type(values).__name__}"
        ) from exc
    if values_arr.dtype == object or np.issubdtype(
        values_arr.dtype, np.complexfloating
    ):
        raise TypeError("values must be real-valued, got complex/object values")
    if np.issubdtype(values_arr.dtype, np.bool_) or not np.issubdtype(
        values_arr.dtype, np.number
    ):
        raise TypeError(
            "values must be a real numeric array, got "
            f"dtype {values_arr.dtype}"
        )
    if values_arr.ndim != 1:
        raise TypeError(
            f"values must be one-dimensional, got shape {values_arr.shape}"
        )
    values_arr = values_arr.astype(np.float64, copy=False)
    if len(values_arr) != len(normalized_genes):
        raise ValueError("values and genes length mismatch")
    if not np.all(np.isfinite(values_arr)):
        raise ValueError("values must contain only finite values to rank")
    pos_indices = np.flatnonzero(values_arr > 0.0)
    if pos_indices.size == 0 or k == 0:
        return (), RankingTelemetry(
            k=k,
            positive_count=int(pos_indices.size),
            emitted_count=0,
            ties_within_topk=0,
            boundary_tie_count=0,
        )

    sorted_idx = sorted(
        pos_indices.tolist(),
        key=lambda i: (-float(values_arr[i]), normalized_genes[i]),
    )
    selected = sorted_idx[:k]
    ranked = tuple(normalized_genes[i] for i in selected)

    selected_vals = [float(values_arr[i]) for i in selected]
    ties_within = sum(
        1
        for i in range(1, len(selected_vals))
        if math.isclose(selected_vals[i], selected_vals[i - 1], rel_tol=0.0, abs_tol=1e-12)
    )
    boundary_ties = 0
    if len(sorted_idx) > k:
        boundary_val = float(values_arr[selected[-1]])
        boundary_ties = sum(
            1
            for i in sorted_idx[k:]
            if math.isclose(
                float(values_arr[i]), boundary_val, rel_tol=0.0, abs_tol=1e-12
            )
        )

    return ranked, RankingTelemetry(
        k=k,
        positive_count=int(pos_indices.size),
        emitted_count=len(ranked),
        ties_within_topk=ties_within,
        boundary_tie_count=boundary_ties,
    )


def build_prompt(
    control: ControlCellState,
    perturbation: AnyPerturbation,
    mean_deltas: Mapping[str, float],
    *,
    kg_sentences: Mapping[str, str] | None = None,
    top_k: int = 1000,
    allow_missing_mean_delta_zero: bool = False,
) -> PromptBundle:
    """Build exact four-block CellGemma prompt + Gemma-4 turn wrapper."""
    if not isinstance(control, ControlCellState):
        raise TypeError(
            f"control must be a ControlCellState, got {type(control).__name__}"
        )
    if not isinstance(
        perturbation,
        (
            SmallMoleculePerturbation,
            GeneticPerturbation,
            ClinicalPerturbation,
            CombinatorialPerturbation,
        ),
    ):
        raise TypeError(
            "perturbation must be a SmallMoleculePerturbation, GeneticPerturbation, "
            f"ClinicalPerturbation, or CombinatorialPerturbation, got {type(perturbation).__name__}"
        )
    if not isinstance(mean_deltas, Mapping):
        raise TypeError(
            f"mean_deltas must be a mapping, got {type(mean_deltas).__name__}"
        )
    if not isinstance(allow_missing_mean_delta_zero, (bool, np.bool_)):
        raise TypeError(
            "allow_missing_mean_delta_zero must be a boolean, got "
            f"{type(allow_missing_mean_delta_zero).__name__}"
        )
    allow_missing_mean_delta_zero = bool(allow_missing_mean_delta_zero)
    missing = tuple(g for g in control.genes if g not in mean_deltas)
    if missing and not allow_missing_mean_delta_zero:
        raise KeyError(f"{len(missing)} control genes missing from mean_delta_global")
    mean_values: list[float] = []
    for gene in control.genes:
        value = mean_deltas.get(gene, 0.0)
        if isinstance(value, (bool, np.bool_)):
            raise TypeError(
                "mean_deltas values must be real numeric values, got "
                f"bool for gene {gene!r}"
            )
        if isinstance(value, (complex, np.complexfloating)):
            raise TypeError(
                "mean_deltas values must be real numeric values, got "
                f"complex for gene {gene!r}"
            )
        if not isinstance(value, (numbers.Real, Decimal)):
            raise TypeError(
                "mean_deltas values must be real numeric values, got "
                f"{type(value).__name__} for gene {gene!r}"
            )
        mean_values.append(float(value))
    mean_vec = np.array(mean_values, dtype=np.float32)
    baseline = np.maximum(0.0, control.expression + mean_vec).astype(np.float32)

    pert_block = format_perturbation_block(perturbation, kg_sentences=kg_sentences)
    source_genes, src_ties = rank_top_genes(control.expression, control.genes, k=top_k)
    base_genes, base_ties = rank_top_genes(baseline, control.genes, k=top_k)

    prompt = (
        f"{PREAMBLE}\n\n"
        f"{pert_block}\n\n"
        f"Source: {' '.join(source_genes)}\n\n"
        f"Mean Global prediction: {' '.join(base_genes)}\n"
        "Target: "
    )
    turn_prompt = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"

    baseline_ro = baseline.copy()
    baseline_ro.setflags(write=False)
    mean_ro = mean_vec.copy()
    mean_ro.setflags(write=False)

    return PromptBundle(
        prompt=prompt,
        turn_wrapped_prompt=turn_prompt,
        prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        turn_prompt_sha256=hashlib.sha256(turn_prompt.encode("utf-8")).hexdigest(),
        perturbation_block=pert_block,
        source_genes=source_genes,
        baseline_genes=base_genes,
        baseline_mean_prediction=baseline_ro,
        mean_shift_vec=mean_ro,
        source_tie_telemetry=src_ties,
        baseline_tie_telemetry=base_ties,
        missing_mean_delta_genes=missing,
    )


def parse_residual_tokens_audited(
    raw_text: str,
    gene_to_idx: Mapping[str, int],
) -> ResidualParseAudit:
    """Parse Stage-1 ``+GENE`` / ``-GENE`` output without silently overwriting ranks."""
    if not isinstance(raw_text, str):
        raise TypeError(
            f"raw_text must be a string, got {type(raw_text).__name__}"
        )
    if not isinstance(gene_to_idx, Mapping):
        raise TypeError(
            "gene_to_idx must be a mapping, got "
            f"{type(gene_to_idx).__name__}"
        )
    tokens = [tok for tok in raw_text.strip().split() if tok]
    up_genes: list[str] = []
    down_genes: list[str] = []
    up_ranks: dict[str, int] = {}
    down_ranks: dict[str, int] = {}
    duplicates: list[tuple[str, str, int, int]] = []
    out_of_dataset: list[str] = []
    malformed: list[str] = []

    for tok in tokens:
        if len(tok) < 2 or tok[0] not in ("+", "-"):
            malformed.append(tok)
            continue
        sign = tok[0]
        gene = tok[1:].upper()
        if gene not in gene_to_idx:
            out_of_dataset.append(tok)
            continue
        if sign == "+":
            if gene in up_ranks:
                duplicates.append((sign, gene, up_ranks[gene], len(up_genes)))
            else:
                up_ranks[gene] = len(up_genes)
                up_genes.append(gene)
        else:
            if gene in down_ranks:
                duplicates.append((sign, gene, down_ranks[gene], len(down_genes)))
            else:
                down_ranks[gene] = len(down_genes)
                down_genes.append(gene)

    contradictions = tuple(sorted(set(up_ranks).intersection(down_ranks)))
    return ResidualParseAudit(
        raw_token_count=len(tokens),
        up_genes=tuple(up_genes),
        down_genes=tuple(down_genes),
        up_ranks=up_ranks,
        down_ranks=down_ranks,
        duplicate_emissions=tuple(duplicates),
        sign_contradictions=contradictions,
        out_of_dataset_genes=tuple(out_of_dataset),
        malformed_tokens=tuple(malformed),
    )


def reconstruct_expression(
    raw_text: str,
    control: ControlCellState,
    prompt_bundle: PromptBundle,
    decoder_assets: DecoderAssets,
    *,
    strict_reject_contradictions: bool = False,
    effective_len_floor: int | None = None,
) -> ReconstructionResult:
    """Decode non-overlapping Stage-1 tokens through Stage-2 ExpressionDecoder."""
    if not isinstance(control, ControlCellState):
        raise TypeError(
            "control must be a ControlCellState, got "
            f"{type(control).__name__}"
        )
    if not isinstance(prompt_bundle, PromptBundle):
        raise TypeError(
            "prompt_bundle must be a PromptBundle, got "
            f"{type(prompt_bundle).__name__}"
        )
    if not isinstance(raw_text, str):
        raise TypeError(
            f"raw_text must be a string, got {type(raw_text).__name__}"
        )
    if not isinstance(strict_reject_contradictions, (bool, np.bool_)):
        raise TypeError(
            "strict_reject_contradictions must be a boolean, got "
            f"{type(strict_reject_contradictions).__name__}"
        )
    strict_reject_contradictions = bool(strict_reject_contradictions)
    if effective_len_floor is not None:
        effective_len_floor = _require_nonnegative_int(
            effective_len_floor, "effective_len_floor"
        )
    if not isinstance(decoder_assets, DecoderAssets):
        raise TypeError(
            "decoder_assets must be DecoderAssets, got "
            f"{type(decoder_assets).__name__}"
        )
    if decoder_assets.dataset != control.dataset:
        raise ValueError(
            f"Decoder dataset {decoder_assets.dataset!r} != control dataset {control.dataset!r}"
        )

    gene_to_idx = {g: i for i, g in enumerate(control.genes)}
    audit = parse_residual_tokens_audited(raw_text, gene_to_idx)
    if strict_reject_contradictions and audit.sign_contradictions:
        raise ValueError(f"Contradictory +GENE/-GENE emissions: {audit.sign_contradictions}")

    baseline_raw = prompt_bundle.baseline_mean_prediction
    if isinstance(baseline_raw, (str, bytes)) or baseline_raw is None:
        raise TypeError(
            "baseline_mean_prediction must be a real numeric array, got "
            f"{type(baseline_raw).__name__}"
        )
    try:
        baseline_arr = np.asarray(baseline_raw)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "baseline_mean_prediction must be a real numeric array, got "
            f"{type(baseline_raw).__name__}"
        ) from exc
    if baseline_arr.dtype == object or np.issubdtype(
        baseline_arr.dtype, np.complexfloating
    ):
        raise TypeError(
            "baseline_mean_prediction must be real-valued, got complex/object values"
        )
    if np.issubdtype(baseline_arr.dtype, np.bool_) or not np.issubdtype(
        baseline_arr.dtype, np.number
    ):
        raise TypeError(
            "baseline_mean_prediction must be a real numeric array, got "
            f"dtype {baseline_arr.dtype}"
        )
    baseline = baseline_arr.astype(np.float32, copy=False)
    if baseline.shape != control.expression.shape:
        raise ValueError(
            "baseline_mean_prediction shape must match control expression "
            f"{control.expression.shape}, got {baseline.shape}"
        )
    if not np.all(np.isfinite(baseline)):
        raise ValueError("baseline_mean_prediction must contain only finite values")
    if np.any(baseline < 0.0):
        raise ValueError("baseline_mean_prediction must be non-negative")
    residual_vec = np.zeros_like(baseline, dtype=np.float32)

    contradict_set = set(audit.sign_contradictions)
    feats: list[list[float]] = []
    ctrl_vals: list[float] = []
    idxs: list[int] = []

    task_oh = [0.0] * 7 + [1.0]
    raw_up = len(audit.up_genes)
    raw_down = len(audit.down_genes)
    if effective_len_floor is not None:
        effective_len_floor = _require_nonnegative_int(
            effective_len_floor, "effective_len_floor"
        )
    if effective_len_floor is not None and effective_len_floor > 0:
        n_up = float(max(raw_up, int(effective_len_floor)))
        n_down = float(max(raw_down, int(effective_len_floor)))
    else:
        n_up = float(raw_up)
        n_down = float(raw_down)

    for is_up, gene_seq in ((1.0, audit.up_genes), (0.0, audit.down_genes)):
        for rank, gene in enumerate(gene_seq):
            if gene in contradict_set:
                continue
            idx = gene_to_idx[gene]
            feats.append([is_up, float(rank), n_up, n_down] + task_oh)
            ctrl_vals.append(float(baseline[idx]))
            idxs.append(idx)

    if feats:
        with torch.no_grad():
            feat_t = torch.tensor(feats, dtype=torch.float32)
            ctrl_t = torch.tensor(ctrl_vals, dtype=torch.float32)
            deltas = decoder_assets.decoder(feat_t, ctrl_t).detach().cpu().numpy().reshape(-1)
        residual_vec[idxs] = deltas.astype(np.float32)

    predicted_expr = (baseline + residual_vec).astype(np.float32)
    predicted_lfc = (predicted_expr - control.expression).astype(np.float32)
    mean_shift_lfc = (baseline - control.expression).astype(np.float32)
    all_finite = bool(
        np.all(np.isfinite(predicted_expr))
        and np.all(np.isfinite(predicted_lfc))
        and np.all(np.isfinite(residual_vec))
    )
    non_neg = bool(all_finite and (float(np.min(predicted_expr)) >= -1e-7 if predicted_expr.size else True))
    add_err = (
        float(np.max(np.abs(predicted_lfc - (mean_shift_lfc + residual_vec))))
        if predicted_lfc.size
        else 0.0
    )

    for arr in (predicted_expr, predicted_lfc, residual_vec, mean_shift_lfc):
        arr.setflags(write=False)

    return ReconstructionResult(
        predicted_expression=predicted_expr,
        predicted_lfc=predicted_lfc,
        residual_from_mean=residual_vec,
        mean_shift_lfc=mean_shift_lfc,
        parse_audit=audit,
        all_finite=all_finite,
        non_negative_expression=non_neg,
        max_additive_residual_error=add_err,
    )


def _require_nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    value = int(value)
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _require_finite_real(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real numeric value, got bool")
    if isinstance(value, (complex, np.complexfloating)):
        raise TypeError(f"{name} must be a real numeric value, got complex")
    if not isinstance(value, (numbers.Real, Decimal)):
        raise TypeError(
            f"{name} must be a real numeric value, got {type(value).__name__}"
        )
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0.0):
        suffix = "finite and positive" if positive else "finite"
        raise ValueError(f"{name} must be {suffix}, got {value!r}")
    return result


def _require_predictions(
    predictions: object, *, alignment_message: str
) -> list[PredictionBundle]:
    if isinstance(predictions, (str, bytes)) or not isinstance(
        predictions, Sequence
    ):
        raise TypeError(
            "predictions must be a sequence of PredictionBundle objects, got "
            f"{type(predictions).__name__}"
        )
    normalized = list(predictions)
    if not normalized:
        raise ValueError("predictions must be non-empty")
    for i, pred in enumerate(normalized):
        if not isinstance(pred, PredictionBundle):
            raise TypeError(
                "predictions must contain only PredictionBundle objects, got "
                f"{type(pred).__name__} at index {i}"
            )
    genes = normalized[0].control.genes
    dataset = normalized[0].control.dataset
    for pred in normalized[1:]:
        if pred.control.dataset != dataset or pred.control.genes != genes:
            raise ValueError(alignment_message)
    return normalized


def aggregate_ensemble(
    predictions: Sequence[PredictionBundle],
    *,
    top_k: int = 20,
) -> EnsembleSummary:
    """Aggregate K sample predictions into dispersion and rank-Jaccard diagnostics."""
    top_k = _require_nonnegative_int(top_k, "top_k")
    predictions = _require_predictions(
        predictions,
        alignment_message=(
            "All ensemble predictions must share dataset and gene order"
        ),
    )
    genes = predictions[0].control.genes

    expr_stack = np.stack([p.reconstruction.predicted_expression for p in predictions], axis=0)
    lfc_stack = np.stack([p.reconstruction.predicted_lfc for p in predictions], axis=0)
    expr_mean = np.mean(expr_stack, axis=0).astype(np.float32)
    expr_std = np.std(expr_stack, axis=0).astype(np.float32)
    lfc_mean = np.mean(lfc_stack, axis=0).astype(np.float32)
    lfc_std = np.std(lfc_stack, axis=0).astype(np.float32)

    top_sets: list[set[str]] = []
    stats: dict[str, dict[str, Any]] = {}
    for p in predictions:
        audit = p.reconstruction.parse_audit
        emitted_order = [(1, g, r) for g, r in audit.up_ranks.items()] + [
            (-1, g, r) for g, r in audit.down_ranks.items()
        ]
        emitted_order.sort(key=lambda item: item[2])
        top_sets.append({g for _, g, _ in emitted_order[:top_k]})
        for sign, g, rank in emitted_order:
            rec = stats.setdefault(g, {"up": 0, "down": 0, "ranks": []})
            if sign > 0:
                rec["up"] += 1
            else:
                rec["down"] += 1
            rec["ranks"].append(rank)

    jaccards: list[float] = []
    for i in range(len(top_sets)):
        for j in range(i + 1, len(top_sets)):
            union = top_sets[i] | top_sets[j]
            jaccards.append(1.0 if not union else len(top_sets[i] & top_sets[j]) / len(union))
    mean_jaccard = float(sum(jaccards) / len(jaccards)) if jaccards else 1.0

    n_samples = len(predictions)
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    rows: list[dict[str, Any]] = []
    for g, rec in stats.items():
        tot = rec["up"] + rec["down"]
        idx = gene_to_idx[g]
        rows.append(
            {
                "gene": g,
                "inclusion_frequency": tot / n_samples,
                "sign_consistency": max(rec["up"], rec["down"]) / max(1, tot),
                "rank_mean": float(np.mean(rec["ranks"])),
                "rank_std": float(np.std(rec["ranks"])),
                "lfc_mean": float(lfc_mean[idx]),
                "lfc_std": float(lfc_std[idx]),
            }
        )
    rows.sort(key=lambda r: (-r["inclusion_frequency"], r["rank_mean"]))

    for arr in (expr_mean, expr_std, lfc_mean, lfc_std):
        arr.setflags(write=False)

    return EnsembleSummary(
        n_samples=n_samples,
        mean_jaccard_topk=mean_jaccard,
        top_variable_genes=tuple(rows[:top_k]),
        expr_mean=expr_mean,
        expr_std=expr_std,
        lfc_mean=lfc_mean,
        lfc_std=lfc_std,
    )


def build_stage1_consensus_prediction(
    predictions: Sequence[PredictionBundle],
    decoder_assets: DecoderAssets,
    *,
    rrf_k: float = 10.0,
    logprob_beta: float = 0.25,
    min_vote_margin: int = 1,
    max_up_genes: int | None = None,
    max_down_genes: int | None = None,
    effective_len_floor: int | None = None,
) -> tuple[PredictionBundle, Stage1ConsensusSummary]:
    """Fuse K Stage-1 sequences via reciprocal rank and token logprob before Stage-2."""
    rrf_k = _require_finite_real(rrf_k, "rrf_k", positive=True)
    logprob_beta = _require_finite_real(logprob_beta, "logprob_beta")
    min_vote_margin = _require_nonnegative_int(min_vote_margin, "min_vote_margin")
    if max_up_genes is not None:
        max_up_genes = _require_nonnegative_int(max_up_genes, "max_up_genes")
    if max_down_genes is not None:
        max_down_genes = _require_nonnegative_int(max_down_genes, "max_down_genes")
    predictions = _require_predictions(
        predictions,
        alignment_message=(
            "All predictions in consensus must share dataset and gene order"
        ),
    )
    anchor = predictions[0]

    n_samples = len(predictions)
    up_scores: dict[str, float] = {}
    down_scores: dict[str, float] = {}
    up_votes: dict[str, int] = {}
    down_votes: dict[str, int] = {}

    for _pi, pred in enumerate(predictions):
        audit = pred.reconstruction.parse_audit
        gene_lps = pred.telemetry.get("gene_token_logprobs", {})
        if not isinstance(gene_lps, Mapping):
            raise TypeError(
                f"predictions[{_pi}].telemetry['gene_token_logprobs'] must be a mapping, "
                f"got {type(gene_lps).__name__}"
            )
        for sign_char, ranks_map, score_acc, vote_acc in (
            ("+", audit.up_ranks, up_scores, up_votes),
            ("-", audit.down_ranks, down_scores, down_votes),
        ):
            for gene, rank in ranks_map.items():
                _lp_key = f"{sign_char}{gene}"
                lp_val = _require_finite_real(
                    gene_lps.get(_lp_key, 0.0),
                    f"gene_token_logprobs[{_lp_key!r}]",
                )
                lp_clamped = max(-6.0, min(0.0, lp_val))
                weight = math.exp(logprob_beta * lp_clamped) if logprob_beta > 0.0 else 1.0
                score_acc[gene] = score_acc.get(gene, 0.0) + (1.0 / (float(rank) + float(rrf_k))) * weight
                vote_acc[gene] = vote_acc.get(gene, 0) + 1

    up_list: list[tuple[float, str]] = []
    down_list: list[tuple[float, str]] = []
    contradicted_filtered = 0
    for gene in set(up_scores) | set(down_scores):
        s_up = up_scores.get(gene, 0.0) / n_samples
        s_dn = down_scores.get(gene, 0.0) / n_samples
        v_net = up_votes.get(gene, 0) - down_votes.get(gene, 0)
        if up_votes.get(gene, 0) > 0 and down_votes.get(gene, 0) > 0:
            contradicted_filtered += 1
        if v_net >= min_vote_margin and s_up > s_dn:
            up_list.append((s_up - s_dn, gene))
        elif -v_net >= min_vote_margin and s_dn > s_up:
            down_list.append((s_dn - s_up, gene))

    up_list.sort(key=lambda item: (-item[0], item[1]))
    down_list.sort(key=lambda item: (-item[0], item[1]))
    if max_up_genes is not None:
        up_list = up_list[:max_up_genes]
    if max_down_genes is not None:
        down_list = down_list[:max_down_genes]

    interleaved: list[str] = []
    for i in range(max(len(up_list), len(down_list))):
        if i < len(up_list):
            interleaved.append(f"+{up_list[i][1]}")
        if i < len(down_list):
            interleaved.append(f"-{down_list[i][1]}")
    consensus_raw_text = " ".join(interleaved)

    recon = reconstruct_expression(
        consensus_raw_text,
        anchor.control,
        anchor.prompt_bundle,
        decoder_assets,
        strict_reject_contradictions=True,
        effective_len_floor=effective_len_floor,
    )
    top10_scores = sorted([s for s, _ in up_list[:10]] + [s for s, _ in down_list[:10]], reverse=True)[:10]
    summary = Stage1ConsensusSummary(
        n_samples=n_samples,
        consensus_up_count=len(up_list),
        consensus_down_count=len(down_list),
        filtered_contradictory_genes=contradicted_filtered,
        mean_net_score_top10=float(np.mean(top10_scores)) if top10_scores else 0.0,
    )
    pred_out = PredictionBundle(
        prediction_id=f"cons_{uuid.uuid4().hex[:8]}",
        control=anchor.control,
        perturbation=dict(anchor.perturbation),
        prompt_bundle=anchor.prompt_bundle,
        raw_text=consensus_raw_text,
        reconstruction=recon,
        telemetry={"consensus": True, "summary": asdict(summary)},
    )
    return pred_out, summary


def reconstruct_wiener_ensemble(
    predictions: Sequence[PredictionBundle],
    *,
    residual_weight: float = 0.5,
    mean_shift_weight: float = 1.0,
    wiener_tau: float = 1.0,
    snr_eps: float = 1e-8,
    knockdown_target_gene: str | None = None,
    knockdown_remaining_fraction: float | None = None,
) -> WienerEnsembleResult:
    """Fuse multi-sample reconstructions via per-gene Empirical-Bayes Wiener SNR shrinkage.

    Scales each gene's ensemble mean residual ``mu_i`` by
    ``mu_i^2 / (mu_i^2 + wiener_tau * var_i + snr_eps)`` so high-agreement genes stay
    intact while single-draw sampling noise shrinks toward the mean-shift prior.
    """
    residual_weight = _require_finite_real(residual_weight, "residual_weight")
    mean_shift_weight = _require_finite_real(mean_shift_weight, "mean_shift_weight")
    wiener_tau = _require_finite_real(wiener_tau, "wiener_tau")
    snr_eps = _require_finite_real(snr_eps, "snr_eps", positive=True)
    if knockdown_target_gene is not None and not isinstance(
        knockdown_target_gene, str
    ):
        raise TypeError(
            "knockdown_target_gene must be a string, got "
            f"{type(knockdown_target_gene).__name__}"
        )
    if knockdown_target_gene is not None and not knockdown_target_gene.strip():
        raise ValueError("knockdown_target_gene must be a non-empty gene symbol")
    if (knockdown_target_gene is not None) != (
        knockdown_remaining_fraction is not None
    ):
        raise ValueError(
            "knockdown_target_gene and knockdown_remaining_fraction must be supplied together"
        )
    if knockdown_remaining_fraction is not None:
        knockdown_remaining_fraction = _require_finite_real(
            knockdown_remaining_fraction, "knockdown_remaining_fraction"
        )
        if not (0.0 <= knockdown_remaining_fraction <= 1.0):
            raise ValueError(
                "knockdown_remaining_fraction must be in [0, 1], got "
                f"{knockdown_remaining_fraction!r}"
            )
    predictions = _require_predictions(
        predictions,
        alignment_message=(
            "All predictions in Wiener ensemble must share dataset and gene order"
        ),
    )
    anchor = predictions[0]
    genes = anchor.control.genes

    ens_summary = aggregate_ensemble(predictions, top_k=20)
    res_stack = np.stack([p.reconstruction.residual_from_mean for p in predictions], axis=0).astype(np.float64)
    mu_res = np.mean(res_stack, axis=0)
    var_res = np.var(res_stack, axis=0)

    snr_gate = (mu_res ** 2) / (mu_res ** 2 + float(wiener_tau) * var_res + float(snr_eps))
    wiener_res = (mu_res * snr_gate).astype(np.float32)

    mean_shift = anchor.prompt_bundle.baseline_mean_prediction - anchor.control.expression
    eff_mean_shift = (float(mean_shift_weight) * mean_shift).astype(np.float32)
    eff_res = (float(residual_weight) * wiener_res).astype(np.float32)

    raw_expr = anchor.control.expression.astype(np.float32) + eff_mean_shift + eff_res
    clipped_to_zero = int(np.sum(raw_expr < 0.0))
    pred_expr = np.maximum(0.0, raw_expr).astype(np.float32)

    kd_applied_gene: str | None = None
    if knockdown_target_gene and knockdown_remaining_fraction is not None:
        sym = str(knockdown_target_gene).strip().upper()
        gene_to_idx = {g: i for i, g in enumerate(genes)}
        if sym in gene_to_idx:
            t_idx = gene_to_idx[sym]
            x0 = float(anchor.control.expression[t_idx])
            kd_delta = float(compute_biophysical_kd_delta(x0, remaining_fraction=knockdown_remaining_fraction))
            pred_expr[t_idx] = max(0.0, x0 + kd_delta)
            kd_applied_gene = sym

    raw_ensemble_sha256 = hashlib.sha256(
        json.dumps([p.raw_text for p in predictions], ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    wiener_warnings: list[str] = []
    if len(predictions) < 2:
        wiener_warnings.append("n_samples < 2: ensemble variance is zero; Wiener SNR gating is inactive.")
    if float(wiener_tau) < 0.0:
        wiener_warnings.append(f"Negative wiener_tau={wiener_tau}; SNR gate may amplify variance.")
    if clipped_to_zero > 0:
        wiener_warnings.append(f"Clipped {clipped_to_zero} genes with negative predicted expression to 0.0.")
    if knockdown_target_gene and knockdown_remaining_fraction is not None and kd_applied_gene is None:
        wiener_warnings.append(
            f"knockdown_target_gene {knockdown_target_gene!r} not found in panel; biophysical prior skipped."
        )

    pred_lfc = (pred_expr - anchor.control.expression).astype(np.float32)
    realized_res = (pred_lfc - eff_mean_shift).astype(np.float32)

    add_err = float(np.max(np.abs(pred_lfc - (eff_mean_shift + realized_res)))) if pred_lfc.size else 0.0
    all_finite = bool(np.all(np.isfinite(pred_expr)) and np.all(np.isfinite(pred_lfc)))
    non_neg = bool(all_finite and (float(np.min(pred_expr)) >= -1e-7 if pred_expr.size else True))

    suppressed_count = int(np.sum((np.abs(mu_res) > 1e-6) & (snr_gate < 0.5)))
    nonzero_count = int(np.sum(np.abs(wiener_res) > 1e-6))

    for arr in (pred_expr, pred_lfc, realized_res, eff_mean_shift, wiener_res):
        arr.setflags(write=False)
    gate_f32 = snr_gate.astype(np.float32)
    gate_f32.setflags(write=False)

    recon = ReconstructionResult(
        predicted_expression=pred_expr,
        predicted_lfc=pred_lfc,
        residual_from_mean=realized_res,
        mean_shift_lfc=eff_mean_shift,
        parse_audit=anchor.reconstruction.parse_audit,
        all_finite=all_finite,
        non_negative_expression=non_neg,
        max_additive_residual_error=add_err,
    )
    vetoed_steps = 0
    for _i, _p in enumerate(predictions):
        _v = _p.telemetry.get("vetoed_top1_steps", 0)
        if isinstance(_v, (bool, np.bool_)) or not isinstance(_v, (int, np.integer)):
            raise TypeError(
                f"predictions[{_i}].telemetry['vetoed_top1_steps'] must be a non-negative integer, "
                f"got {type(_v).__name__}"
            )
        if int(_v) < 0:
            raise ValueError(
                f"predictions[{_i}].telemetry['vetoed_top1_steps'] must be non-negative, got {_v}"
            )
        vetoed_steps += int(_v)
    outcomes = []
    for _i, _p in enumerate(predictions):
        _o = _p.telemetry.get("constraint_outcome")
        if _o is None or _o == "":
            continue
        if not isinstance(_o, str):
            raise TypeError(
                f"predictions[{_i}].telemetry['constraint_outcome'] must be a string, "
                f"got {type(_o).__name__}"
            )
        outcomes.append(_o)
    if not outcomes:
        agg_outcome = "UNKNOWN"
    elif any(o == "FAILED_CLOSED" for o in outcomes):
        agg_outcome = "FAILED_CLOSED"
    elif any(o == "INCOMPLETE" for o in outcomes):
        agg_outcome = "INCOMPLETE"
    elif all(o == "POST_VALIDATED" for o in outcomes):
        agg_outcome = "POST_VALIDATED"
    else:
        agg_outcome = outcomes[0]

    pred_out = PredictionBundle(
        prediction_id=f"wiener_{uuid.uuid4().hex[:8]}",
        control=anchor.control,
        perturbation=dict(anchor.perturbation),
        prompt_bundle=anchor.prompt_bundle,
        raw_text=anchor.raw_text,
        reconstruction=recon,
        telemetry={
            "ensemble_method": "wiener_snr_shrinkage",
            "n_samples": len(predictions),
            "snr_sample_count": len(predictions),
            "residual_weight": float(residual_weight),
            "mean_shift_weight": float(mean_shift_weight),
            "wiener_tau": float(wiener_tau),
            "mean_jaccard_topk": ens_summary.mean_jaccard_topk,
            "nonzero_residual_genes": nonzero_count,
            "suppressed_noisy_genes": suppressed_count,
            "clipped_to_zero_genes": clipped_to_zero,
            "raw_ensemble_sha256": raw_ensemble_sha256,
            "warnings": tuple(wiener_warnings),
            "vetoed_top1_steps": vetoed_steps,
            "constraint_outcome": agg_outcome,
            "knockdown_prior_gene": kd_applied_gene,
            "knockdown_remaining_fraction": knockdown_remaining_fraction,
        },
    )
    return WienerEnsembleResult(
        prediction=pred_out,
        wiener_residual=wiener_res,
        shrinkage_weights=gate_f32,
        mean_jaccard_topk=ens_summary.mean_jaccard_topk,
        nonzero_residual_genes=nonzero_count,
        suppressed_noisy_genes=suppressed_count,
        clipped_to_zero_genes=clipped_to_zero,
        snr_sample_count=len(predictions),
        warnings=tuple(wiener_warnings),
        raw_ensemble_sha256=raw_ensemble_sha256,
    )
