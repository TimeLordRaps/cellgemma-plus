"""Prompt construction, pseudobulk conditioning, Stage-2 decoding, and Wiener fusion."""

from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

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
    Stage1ConsensusSummary,
    WienerEnsembleResult,
)


def default_model_source() -> str:
    """Resolve default model directory or Hugging Face repo ID from environment."""
    return os.environ.get("CELLGEMMA_MODEL_DIR", "google/cellgemma-e4b")


def resolve_model_dir(model_source: Optional[str | Path] = None) -> Path:
    """Resolve a local CellGemma checkpoint directory, downloading from HF Hub if needed."""
    src = str(model_source if model_source is not None else default_model_source()).strip()
    local = Path(src)
    if local.exists():
        return local
    if "/" in src:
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
    hasher = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def format_perturbation_block(
    perturbation: AnyPerturbation,
    kg_sentences: Optional[Mapping[str, str]] = None,
) -> str:
    """Format any typed perturbation block matching CellGemma's prompt format."""
    if isinstance(perturbation, (GeneticPerturbation, CombinatorialPerturbation)):
        return perturbation.format_prompt_block(kg_sentences=kg_sentences)
    return perturbation.format_prompt_block()


def load_decoder_assets(
    dataset: str,
    model_dir: str | Path | None = None,
) -> DecoderAssets:
    """Load dataset-specific Stage-2 ExpressionDecoder and mean_delta_global."""
    ds = str(dataset).strip().lower()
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

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw_mean = json.loads(mean_path.read_text(encoding="utf-8"))
    mean_deltas = {str(k).strip().upper(): float(v) for k, v in raw_mean.items()}

    import safetensors.torch

    decoder = ExpressionDecoder(int(cfg["input_dim"]), cfg["hidden_dims"])
    state_dict = safetensors.torch.load_file(str(weights_path))
    for suffix in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
        bn_k = f"bn0.{suffix}"
        mlp_k = f"mlp.0.{suffix}"
        if bn_k in state_dict and mlp_k not in state_dict:
            state_dict[mlp_k] = state_dict[bn_k]
        elif mlp_k in state_dict and bn_k not in state_dict:
            state_dict[bn_k] = state_dict[mlp_k]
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


def load_kg_sentences(model_dir: str | Path | None = None) -> Dict[str, str]:
    """Load gene knowledge-graph prompt sentences indexed by uppercase gene symbol."""
    root = resolve_model_dir(model_dir)
    kg_path = root / "kg_sentences.json"
    if not kg_path.exists():
        raise FileNotFoundError(f"Missing kg_sentences.json at {kg_path}")
    raw = json.loads(kg_path.read_text(encoding="utf-8"))
    return {str(k).strip().upper(): str(v) for k, v in raw.items()}


def load_control_sample(
    dataset: str,
    cell_idx: int = 0,
    model_dir: str | Path | None = None,
) -> ControlCellState:
    """Load a single shipped control cell from controls_sample.json."""
    root = resolve_model_dir(model_dir)
    ctrl_path = root / "controls_sample.json"
    if not ctrl_path.exists():
        raise FileNotFoundError(f"Missing controls_sample.json at {ctrl_path}")
    payload = json.loads(ctrl_path.read_text(encoding="utf-8"))
    ds = str(dataset).strip().lower()
    if ds not in payload:
        raise KeyError(f"Dataset {ds!r} not found in controls_sample.json")
    block = payload[ds]
    cells = block["cells"]
    if not (0 <= cell_idx < len(cells)):
        raise IndexError(f"cell_idx {cell_idx} out of range [0, {len(cells) - 1}]")
    cell = cells[cell_idx]
    genes = tuple(str(g).strip().upper() for g in block["genes"])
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
    cell_indices: Optional[Sequence[int]] = None,
) -> ControlCellState:
    """Average shipped control cells into a denoised pseudobulk baseline state.

    Note: ``controls_sample.json`` stores per-cell ``log1p(CP10k)`` values, so this
    computes the arithmetic mean of per-cell ``log1p`` expression (not the ``log1p``
    of mean raw counts).
    """
    root = resolve_model_dir(model_dir)
    ctrl_path = root / "controls_sample.json"
    if not ctrl_path.exists():
        raise FileNotFoundError(f"Missing controls_sample.json at {ctrl_path}")
    payload = json.loads(ctrl_path.read_text(encoding="utf-8"))
    ds = str(dataset).strip().lower()
    if ds not in payload:
        raise KeyError(f"Dataset {ds!r} not found in controls_sample.json")
    block = payload[ds]
    cells = block["cells"]
    indices = list(range(len(cells))) if cell_indices is None else [int(i) for i in cell_indices]
    if not indices:
        raise ValueError("cell_indices must select at least one cell")
    for idx in indices:
        if not (0 <= idx < len(cells)):
            raise IndexError(f"cell_idx {idx} out of range [0, {len(cells) - 1}]")
    mat = np.stack([np.asarray(cells[i]["expression"], dtype=np.float64) for i in indices], axis=0)
    mean_expr = np.mean(mat, axis=0).astype(np.float32)
    genes = tuple(str(g).strip().upper() for g in block["genes"])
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
    reference_genes: Optional[Sequence[str]] = None,
    model_dir: str | Path | None = None,
    cell_id: Optional[str] = None,
    provenance: str = "external_pseudobulk",
    max_missing_fraction: Optional[float] = None,
) -> ControlCellState:
    """Project an external pseudobulk gene->expression dictionary onto a decoder gene panel."""
    ds = str(dataset).strip().lower()
    if ds not in DECODER_DATASETS:
        raise ValueError(f"Unknown decoder dataset {dataset!r}")
    if max_missing_fraction is not None:
        mmf = float(max_missing_fraction)
        if not math.isfinite(mmf) or not (0.0 <= mmf <= 1.0):
            raise ValueError(f"max_missing_fraction must be in [0, 1], got {max_missing_fraction!r}")
    norm_map = {str(k).strip().upper(): float(v) for k, v in expression_by_gene.items()}
    if reference_genes is None:
        assets = load_decoder_assets(ds, model_dir=model_dir)
        genes = tuple(sorted(assets.mean_deltas.keys()))
    else:
        genes = tuple(str(g).strip().upper() for g in reference_genes)
    if not genes:
        raise ValueError("reference_genes resolved to an empty gene panel")

    present_count = sum(1 for g in genes if g in norm_map)
    total_count = len(genes)
    missing_frac = (total_count - present_count) / total_count
    if max_missing_fraction is not None and missing_frac > float(max_missing_fraction):
        raise ValueError(
            f"{total_count - present_count}/{total_count} panel genes missing "
            f"({missing_frac:.1%} > max_missing_fraction={float(max_missing_fraction):.1%})"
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
    alpha = float(remaining_fraction)
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"remaining_fraction must be in [0, 1], got {remaining_fraction}")
    x0 = np.asarray(control_expression, dtype=np.float64)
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
) -> Tuple[Tuple[str, ...], RankingTelemetry]:
    """Return top-k strictly positive genes sorted descending, breaking ties lexically."""
    if len(values) != len(genes):
        raise ValueError("values and genes length mismatch")
    pos_indices = np.flatnonzero(values > 0.0)
    if pos_indices.size == 0:
        return (), RankingTelemetry(k=k, positive_count=0, emitted_count=0, ties_within_topk=0, boundary_tie_count=0)

    sorted_idx = sorted(pos_indices.tolist(), key=lambda i: (-float(values[i]), str(genes[i])))
    selected = sorted_idx[:k]
    ranked = tuple(str(genes[i]) for i in selected)

    selected_vals = [float(values[i]) for i in selected]
    ties_within = sum(
        1
        for i in range(1, len(selected_vals))
        if math.isclose(selected_vals[i], selected_vals[i - 1], rel_tol=0.0, abs_tol=1e-12)
    )
    boundary_ties = 0
    if len(sorted_idx) > k:
        boundary_val = float(values[selected[-1]])
        boundary_ties = sum(
            1
            for i in sorted_idx[k:]
            if math.isclose(float(values[i]), boundary_val, rel_tol=0.0, abs_tol=1e-12)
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
    kg_sentences: Optional[Mapping[str, str]] = None,
    top_k: int = 1000,
    allow_missing_mean_delta_zero: bool = False,
) -> PromptBundle:
    """Build exact four-block CellGemma prompt + Gemma-4 turn wrapper."""
    missing = tuple(g for g in control.genes if g not in mean_deltas)
    if missing and not allow_missing_mean_delta_zero:
        raise KeyError(f"{len(missing)} control genes missing from mean_delta_global")
    mean_vec = np.array([float(mean_deltas.get(g, 0.0)) for g in control.genes], dtype=np.float32)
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
    tokens = [tok for tok in raw_text.strip().split() if tok]
    up_genes: List[str] = []
    down_genes: List[str] = []
    up_ranks: Dict[str, int] = {}
    down_ranks: Dict[str, int] = {}
    duplicates: List[Tuple[str, str, int, int]] = []
    out_of_dataset: List[str] = []
    malformed: List[str] = []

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
    effective_len_floor: Optional[int] = None,
    clamp_residual_sign: bool = False,
    scale_ranks_to_decoder_mean: bool = False,
) -> ReconstructionResult:
    """Decode non-overlapping Stage-1 tokens through Stage-2 ExpressionDecoder.

    When ``clamp_residual_sign=True``, Stage-2 residuals that invert their emitted
    ``+`` / ``-`` polarity past the BatchNorm extrapolation boundary are clamped to zero.
    When ``scale_ranks_to_decoder_mean=True``, emitted ranks are quantile-mapped into the
    decoder ``bn0`` training length distribution when populated (``running_mean > 1``).
    """
    if decoder_assets.dataset != control.dataset:
        raise ValueError(
            f"Decoder dataset {decoder_assets.dataset!r} != control dataset {control.dataset!r}"
        )

    gene_to_idx = {g: i for i, g in enumerate(control.genes)}
    audit = parse_residual_tokens_audited(raw_text, gene_to_idx)
    if strict_reject_contradictions and audit.sign_contradictions:
        raise ValueError(f"Contradictory +GENE/-GENE emissions: {audit.sign_contradictions}")

    baseline = prompt_bundle.baseline_mean_prediction
    residual_vec = np.zeros_like(baseline, dtype=np.float32)

    contradict_set = set(audit.sign_contradictions)
    feats: List[List[float]] = []
    ctrl_vals: List[float] = []
    idxs: List[int] = []

    task_oh = [0.0] * 7 + [1.0]
    raw_up = len(audit.up_genes)
    raw_down = len(audit.down_genes)
    bn0_mean = getattr(getattr(decoder_assets.decoder, "bn0", None), "running_mean", None)
    mean_up = float(bn0_mean[2].item()) if bn0_mean is not None and bn0_mean.numel() >= 4 else 0.0
    mean_dn = float(bn0_mean[3].item()) if bn0_mean is not None and bn0_mean.numel() >= 4 else 0.0
    use_scaled_ranks = bool(scale_ranks_to_decoder_mean and mean_up > 1.0 and mean_dn > 1.0)

    if use_scaled_ranks:
        n_up = mean_up
        n_down = mean_dn
    elif effective_len_floor is not None and effective_len_floor > 0:
        n_up = float(max(raw_up, int(effective_len_floor)))
        n_down = float(max(raw_down, int(effective_len_floor)))
    else:
        n_up = float(raw_up)
        n_down = float(raw_down)

    for is_up, gene_seq, raw_len, target_n in (
        (1.0, audit.up_genes, raw_up, mean_up),
        (0.0, audit.down_genes, raw_down, mean_dn),
    ):
        for rank, gene in enumerate(gene_seq):
            if gene in contradict_set:
                continue
            if use_scaled_ranks:
                eff_rank = (
                    0.0
                    if raw_len <= 1
                    else float(rank) * max(1.0, target_n - 1.0) / float(raw_len - 1)
                )
            else:
                eff_rank = float(rank)
            idx = gene_to_idx[gene]
            feats.append([is_up, eff_rank, n_up, n_down] + task_oh)
            ctrl_vals.append(float(baseline[idx]))
            idxs.append(idx)

    if feats:
        with torch.no_grad():
            feat_t = torch.tensor(feats, dtype=torch.float32)
            ctrl_t = torch.tensor(ctrl_vals, dtype=torch.float32)
            deltas = decoder_assets.decoder(feat_t, ctrl_t).detach().cpu().numpy().reshape(-1)
        if clamp_residual_sign:
            sign_dirs = np.array([1.0 if row[0] > 0.5 else -1.0 for row in feats], dtype=np.float32)
            deltas = np.where(sign_dirs > 0.0, np.maximum(0.0, deltas), np.minimum(0.0, deltas))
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


def aggregate_ensemble(
    predictions: Sequence[PredictionBundle],
    *,
    top_k: int = 20,
) -> EnsembleSummary:
    """Aggregate K sample predictions into dispersion and rank-Jaccard diagnostics."""
    if not predictions:
        raise ValueError("predictions must be non-empty")
    genes = predictions[0].control.genes
    dataset = predictions[0].control.dataset
    for pred in predictions[1:]:
        if pred.control.dataset != dataset or pred.control.genes != genes:
            raise ValueError("All ensemble predictions must share dataset and gene order")

    expr_stack = np.stack([p.reconstruction.predicted_expression for p in predictions], axis=0)
    lfc_stack = np.stack([p.reconstruction.predicted_lfc for p in predictions], axis=0)
    expr_mean = np.mean(expr_stack, axis=0).astype(np.float32)
    expr_std = np.std(expr_stack, axis=0).astype(np.float32)
    lfc_mean = np.mean(lfc_stack, axis=0).astype(np.float32)
    lfc_std = np.std(lfc_stack, axis=0).astype(np.float32)

    top_sets: List[set[str]] = []
    stats: Dict[str, Dict[str, Any]] = {}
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

    jaccards: List[float] = []
    for i in range(len(top_sets)):
        for j in range(i + 1, len(top_sets)):
            union = top_sets[i] | top_sets[j]
            jaccards.append(1.0 if not union else len(top_sets[i] & top_sets[j]) / len(union))
    mean_jaccard = float(sum(jaccards) / len(jaccards)) if jaccards else 1.0

    n_samples = len(predictions)
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    rows: List[Dict[str, Any]] = []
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
    max_up_genes: Optional[int] = None,
    max_down_genes: Optional[int] = None,
    effective_len_floor: Optional[int] = None,
    clamp_residual_sign: bool = False,
    scale_ranks_to_decoder_mean: bool = False,
) -> Tuple[PredictionBundle, Stage1ConsensusSummary]:
    """Fuse K Stage-1 sequences via reciprocal rank and token logprob before Stage-2."""
    if not predictions:
        raise ValueError("predictions must be non-empty")
    anchor = predictions[0]
    genes = anchor.control.genes
    dataset = anchor.control.dataset
    for pred in predictions[1:]:
        if pred.control.dataset != dataset or pred.control.genes != genes:
            raise ValueError("All predictions in consensus must share dataset and gene order")

    n_samples = len(predictions)
    up_scores: Dict[str, float] = {}
    down_scores: Dict[str, float] = {}
    up_votes: Dict[str, int] = {}
    down_votes: Dict[str, int] = {}

    for pred in predictions:
        audit = pred.reconstruction.parse_audit
        gene_lps = pred.telemetry.get("gene_token_logprobs", {})
        for sign_char, ranks_map, score_acc, vote_acc in (
            ("+", audit.up_ranks, up_scores, up_votes),
            ("-", audit.down_ranks, down_scores, down_votes),
        ):
            for gene, rank in ranks_map.items():
                lp_val = float(gene_lps.get(f"{sign_char}{gene}", 0.0)) if isinstance(gene_lps, Mapping) else 0.0
                lp_clamped = max(-6.0, min(0.0, lp_val))
                weight = math.exp(logprob_beta * lp_clamped) if logprob_beta > 0.0 else 1.0
                score_acc[gene] = score_acc.get(gene, 0.0) + (1.0 / (float(rank) + float(rrf_k))) * weight
                vote_acc[gene] = vote_acc.get(gene, 0) + 1

    up_list: List[Tuple[float, str]] = []
    down_list: List[Tuple[float, str]] = []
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

    interleaved: List[str] = []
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
        clamp_residual_sign=clamp_residual_sign,
        scale_ranks_to_decoder_mean=scale_ranks_to_decoder_mean,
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
    knockdown_target_gene: Optional[str] = None,
    knockdown_remaining_fraction: Optional[float] = None,
) -> WienerEnsembleResult:
    """Fuse multi-sample reconstructions via per-gene Empirical-Bayes Wiener SNR shrinkage.

    Scales each gene's ensemble mean residual ``mu_i`` by
    ``mu_i^2 / (mu_i^2 + wiener_tau * var_i + snr_eps)`` so high-agreement genes stay
    intact while single-draw sampling noise shrinks toward the mean-shift prior.
    """
    if not predictions:
        raise ValueError("predictions must be non-empty")
    anchor = predictions[0]
    genes = anchor.control.genes
    dataset = anchor.control.dataset
    for pred in predictions[1:]:
        if pred.control.dataset != dataset or pred.control.genes != genes:
            raise ValueError("All predictions in Wiener ensemble must share dataset and gene order")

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

    kd_applied_gene: Optional[str] = None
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

    wiener_warnings: List[str] = []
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
    vetoed_steps = sum(int(p.telemetry.get("vetoed_top1_steps", 0) or 0) for p in predictions)
    outcomes = [str(p.telemetry.get("constraint_outcome", "")) for p in predictions if p.telemetry.get("constraint_outcome")]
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


def reconstruct_from_contrastive_logits(
    control: ControlCellState,
    prompt_bundle: PromptBundle,
    token_logit_diffs: Union[Mapping[str, float], np.ndarray],
    *,
    residual_scale: float = 0.015,
    residual_weight: float = 1.0,
    mean_shift_weight: float = 1.0,
    mean_shift_override: Optional[np.ndarray] = None,
    prefix_reconstruction: Optional[ReconstructionResult] = None,
    prefix_blend_mode: str = "fill_tail",
    knockdown_target_gene: Optional[str] = None,
    knockdown_remaining_fraction: Optional[float] = None,
) -> ReconstructionResult:
    """Reconstruct dense continuous transcriptome deltas from single-pass contrastive logits.

    Converts ``z(' +') - z(' -')`` per-gene logits into a zero-centered unit-variance field,
    scales by ``residual_weight * residual_scale``, optionally preserves emitted Stage-2
    deltas from ``prefix_reconstruction`` in hybrid prefix+tail decoding, and enforces
    biophysical knockdown and non-negativity constraints.
    """
    n_genes = len(control.genes)
    gene_to_idx = {g: i for i, g in enumerate(control.genes)}

    if isinstance(token_logit_diffs, Mapping):
        raw_diff = np.full(n_genes, np.nan, dtype=np.float64)
        for sym, val in token_logit_diffs.items():
            idx = gene_to_idx.get(str(sym).strip().upper())
            if idx is not None and math.isfinite(float(val)):
                raw_diff[idx] = float(val)
    else:
        raw_diff = np.asarray(token_logit_diffs, dtype=np.float64)
        if raw_diff.shape != (n_genes,):
            raise ValueError(f"token_logit_diffs shape {raw_diff.shape} != ({n_genes},)")

    valid_mask = np.isfinite(raw_diff)
    z_norm = np.zeros(n_genes, dtype=np.float32)
    if np.any(valid_mask):
        vals = raw_diff[valid_mask]
        centered = vals - float(np.mean(vals))
        std = float(np.std(centered))
        if std > 1e-12:
            z_norm[valid_mask] = (centered / max(std, 1e-6)).astype(np.float32)

    dense_res = (float(residual_weight) * float(residual_scale) * z_norm).astype(np.float32)

    if prefix_reconstruction is not None:
        if prefix_reconstruction.residual_from_mean.shape != (n_genes,):
            raise ValueError(
                f"prefix_reconstruction shape {prefix_reconstruction.residual_from_mean.shape} != ({n_genes},)"
            )
        prefix_res = np.asarray(prefix_reconstruction.residual_from_mean, dtype=np.float32)
        if prefix_blend_mode == "fill_tail":
            res_vec = dense_res.copy()
            contradict = set(prefix_reconstruction.parse_audit.sign_contradictions)
            for gene_seq in (
                prefix_reconstruction.parse_audit.up_genes,
                prefix_reconstruction.parse_audit.down_genes,
            ):
                for gene in gene_seq:
                    if gene not in contradict and gene in gene_to_idx:
                        g_idx = gene_to_idx[gene]
                        res_vec[g_idx] = prefix_res[g_idx]
        elif prefix_blend_mode == "additive":
            res_vec = (prefix_res + dense_res).astype(np.float32)
        else:
            raise ValueError(f"Unsupported prefix_blend_mode {prefix_blend_mode!r}")
        parse_audit = prefix_reconstruction.parse_audit
    else:
        res_vec = dense_res
        parse_audit = ResidualParseAudit(
            raw_token_count=0,
            up_genes=(),
            down_genes=(),
            up_ranks={},
            down_ranks={},
            duplicate_emissions=(),
            sign_contradictions=(),
            out_of_dataset_genes=(),
            malformed_tokens=(),
        )

    if mean_shift_override is not None:
        ms_arr = np.asarray(mean_shift_override, dtype=np.float32)
        if ms_arr.shape != (n_genes,) or not np.all(np.isfinite(ms_arr)):
            raise ValueError(f"mean_shift_override must be finite with shape ({n_genes},)")
        mean_shift = ms_arr
    else:
        mean_shift = (prompt_bundle.baseline_mean_prediction - control.expression).astype(np.float32)

    eff_ms = (float(mean_shift_weight) * mean_shift).astype(np.float32)
    raw_expr = (control.expression.astype(np.float32) + eff_ms + res_vec).astype(np.float32)

    if knockdown_target_gene and knockdown_remaining_fraction is not None:
        sym = str(knockdown_target_gene).strip().upper()
        t_idx = gene_to_idx.get(sym)
        if t_idx is not None:
            x0 = float(control.expression[t_idx])
            kd_delta = float(compute_biophysical_kd_delta(x0, remaining_fraction=knockdown_remaining_fraction))
            raw_expr[t_idx] = min(float(raw_expr[t_idx]), max(0.0, x0 + kd_delta))

    pred_expr = np.maximum(0.0, raw_expr).astype(np.float32)
    pred_lfc = (pred_expr - control.expression).astype(np.float32)
    realized_res = (pred_lfc - eff_ms).astype(np.float32)
    all_finite = bool(
        np.all(np.isfinite(pred_expr))
        and np.all(np.isfinite(pred_lfc))
        and np.all(np.isfinite(realized_res))
    )
    non_neg = bool(all_finite and (float(np.min(pred_expr)) >= -1e-7 if pred_expr.size else True))
    add_err = (
        float(np.max(np.abs(pred_lfc - (eff_ms + realized_res))))
        if pred_lfc.size
        else 0.0
    )

    for arr in (pred_expr, pred_lfc, realized_res, eff_ms):
        arr.setflags(write=False)

    return ReconstructionResult(
        predicted_expression=pred_expr,
        predicted_lfc=pred_lfc,
        residual_from_mean=realized_res,
        mean_shift_lfc=eff_ms,
        parse_audit=parse_audit,
        all_finite=all_finite,
        non_negative_expression=non_neg,
        max_additive_residual_error=add_err,
    )
