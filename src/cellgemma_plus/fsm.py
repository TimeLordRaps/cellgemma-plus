"""Finite-state grammar bitmasking, O(1)-VRAM telemetry, and batched HF inference."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .assets import (
    _require_finite_real,
    _require_nonnegative_int,
    build_prompt,
    default_model_source,
    load_decoder_assets,
    load_kg_sentences,
    reconstruct_expression,
    reconstruct_wiener_ensemble,
    resolve_model_dir,
)
from .types import (
    AnyPerturbation,
    ClinicalPerturbation,
    CombinatorialPerturbation,
    ControlCellState,
    DecoderAssets,
    GeneticPerturbation,
    PredictionBundle,
    RunConfig,
    SmallMoleculePerturbation,
    WienerEnsembleResult,
)

try:
    from verifier.constraints.kernel import (
        ConstraintKind,
        ConstraintRunTrace,
        ConstraintSpec,
        ConstraintTransitionError,
        KernelOutcome,
        MaskObservation,
        PostValidationResult,
        TokenObservation,
        canonical_digest as _vstd_canonical_digest,
    )
    from verifier.constraints.torch_mask import (
        apply_packed_token_mask_inplace as _vstd_apply_packed_token_mask_inplace,
    )

    HAS_VERIFIER_STANDARD = True
except ImportError:
    HAS_VERIFIER_STANDARD = False
    _vstd_apply_packed_token_mask_inplace = None

    class ConstraintTransitionError(RuntimeError):
        """Raised on an invalid FSM token transition during residual decoding."""


_SAFETENSORS_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "F32": 4,
    "I64": 8,
    "F64": 8,
}


def checkpoint_weight_bytes_from_metadata(model_dir: str | Path) -> int:
    """Sum unique safetensors payload bytes using headers only.

    ``safe_open(...).get_slice(k)`` exposes shape/dtype from the shard header,
    so this avoids materializing every tensor (potentially tens of GB) merely
    to decide whether the checkpoint plus a 2.5 GiB working set fits in VRAM.
    """
    from safetensors import safe_open

    if not isinstance(model_dir, (str, Path)):
        raise TypeError(f"model_dir must be a str or Path, got {type(model_dir).__name__}")
    if isinstance(model_dir, str) and not model_dir.strip():
        raise ValueError("model_dir must be a non-empty path")
    root = Path(model_dir)
    if root.exists() and root.is_file():
        raise ValueError(f"model_dir must be a directory path, got file {str(root)!r}")
    total = 0
    seen: set[str] = set()
    for shard in sorted(root.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt") as handle:
            for key in handle.keys():
                if key in seen:
                    continue
                seen.add(key)
                tensor_slice = handle.get_slice(key)
                numel = 1
                for dim in tensor_slice.get_shape():
                    numel *= int(dim)
                dtype_name = str(tensor_slice.get_dtype()).upper()
                try:
                    itemsize = _SAFETENSORS_DTYPE_BYTES[dtype_name]
                except KeyError as exc:
                    raise ValueError(
                        f"Unsupported safetensors dtype {dtype_name!r} for tensor {key!r}"
                    ) from exc
                total += numel * itemsize
    return total


def _checkpoint_index_total_size(index_path: str | Path, default: int) -> int:
    """Return a validated ``metadata.total_size`` from a safetensors index.

    Malformed values fail clearly instead of being silently truncated by
    ``int()`` (e.g. ``12.9``) or crashing with a raw conversion error.
    """
    try:
        payload = json.loads(Path(index_path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"checkpoint index {str(index_path)!r} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(
            f"checkpoint index {str(index_path)!r} must contain a JSON object, got {type(payload).__name__}"
        )
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError(
            f"checkpoint index metadata must be a JSON object, got {type(metadata).__name__}"
        )
    total_size = metadata.get("total_size", default)
    if isinstance(total_size, bool) or not isinstance(total_size, int):
        raise TypeError(
            f"checkpoint index metadata.total_size must be a non-boolean integer, got {type(total_size).__name__}"
        )
    if total_size <= 0:
        raise ValueError(f"checkpoint index metadata.total_size must be positive, got {total_size}")
    return total_size


class MaskCompilationError(RuntimeError):
    """Raised when a tokenizer cannot cleanly represent the required residual alphabet."""


FSM_VERSION = "0.1.0"
_RESIDUAL_TOKEN_RE = re.compile(r"^[+-][A-Za-z0-9._-]+$")

_STATE_INITIAL = "INITIAL"
_STATE_EXPECT_GENE = "EXPECT_GENE"
_STATE_EXPECT_BARE_SIGN = "EXPECT_BARE_SIGN"
_STATE_EXPECT_SEP_OR_STOP = "EXPECT_SEP_OR_STOP"
_STATE_STOPPED = "STOPPED"


def _normalize_digest_payload(value: Any, seen: set[int]) -> Any:
    if isinstance(value, (str, bool)) or value is None:
        return value
    if isinstance(value, (int, np.integer)):
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError("canonical_digest payload floats must be finite")
        return fval
    if isinstance(value, (complex, np.complexfloating)):
        raise TypeError("canonical_digest payload must not contain complex values")
    obj_id = id(value)
    if isinstance(value, Mapping):
        if obj_id in seen:
            raise ValueError("canonical_digest payload must not contain circular references")
        seen.add(obj_id)
        try:
            normalized: dict[str, Any] = {}
            for key, item in value.items():
                if isinstance(key, (bool, np.bool_)):
                    sval = "true" if bool(key) else "false"
                elif key is None:
                    sval = "null"
                elif isinstance(key, (int, np.integer)):
                    sval = str(int(key))
                elif isinstance(key, (float, np.floating)):
                    fkey = float(key)
                    if not math.isfinite(fkey):
                        raise ValueError("canonical_digest payload keys must be finite")
                    sval = repr(fkey)
                elif isinstance(key, str):
                    sval = key
                else:
                    raise TypeError(
                        "canonical_digest payload keys must be scalar, got "
                        f"{type(key).__name__}"
                    )
                if sval in normalized:
                    raise ValueError(
                        f"canonical_digest payload has colliding key {sval!r} after string conversion"
                    )
                normalized[sval] = _normalize_digest_payload(item, seen)
            return normalized
        finally:
            seen.discard(obj_id)
    if isinstance(value, (list, tuple)):
        if obj_id in seen:
            raise ValueError("canonical_digest payload must not contain circular references")
        seen.add(obj_id)
        try:
            return [_normalize_digest_payload(item, seen) for item in value]
        finally:
            seen.discard(obj_id)
    raise TypeError(
        "canonical_digest payload must be a JSON value, got "
        f"{type(value).__name__}"
    )


def canonical_digest(payload: Any) -> str:
    """Return deterministic SHA-256 hex digest of a canonical JSON value."""
    normalized = _normalize_digest_payload(payload, set())
    if HAS_VERIFIER_STANDARD:
        return str(_vstd_canonical_digest(normalized))
    encoded = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _fallback_apply_packed_token_mask_inplace(
    logits: torch.Tensor,
    packed_masks: bytes | Sequence[bytes],
) -> tuple[int, ...]:
    """Set disallowed logits to ``-inf`` using pure eager PyTorch operations."""
    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a torch.Tensor")
    if not logits.is_floating_point():
        raise TypeError("logits must use a floating-point dtype")
    if logits.ndim not in (1, 2):
        raise ValueError("logits must have shape [vocabulary] or [batch, vocabulary]")

    rows = logits.unsqueeze(0) if logits.ndim == 1 else logits
    if isinstance(packed_masks, (bytes, bytearray, memoryview)):
        masks: list[Any] = [packed_masks]
    elif isinstance(packed_masks, (str, bytes)):
        raise TypeError("packed_masks must be bytes or a sequence of bytes-like masks")
    else:
        try:
            masks = list(packed_masks)
        except TypeError as exc:
            raise TypeError(
                "packed_masks must be bytes or a sequence of bytes-like masks, got "
                f"{type(packed_masks).__name__}"
            ) from exc
    if len(masks) != rows.shape[0]:
        raise ValueError(f"received {len(masks)} masks for batch size {rows.shape[0]}")

    vocab_size = int(rows.shape[1])
    expected_bytes = (vocab_size + 7) // 8
    normalized_masks: list[bytes] = []
    for row_index, packed_mask in enumerate(masks):
        if isinstance(packed_mask, (bytes, bytearray, memoryview)):
            mask_bytes = bytes(packed_mask)
        else:
            # Accept integer sequences (e.g. list-of-ints rows) only when every
            # entry is a genuine byte value; reject bool/str/complex entries.
            try:
                entries = list(packed_mask)  # type: ignore[arg-type]
            except TypeError as exc:
                raise TypeError(
                    f"packed_masks[{row_index}] must be bytes-like, got {type(packed_mask).__name__}"
                ) from exc
            for entry in entries:
                if isinstance(entry, (bool, np.bool_)) or not isinstance(entry, (int, np.integer)):
                    raise TypeError(
                        f"packed_masks[{row_index}] entries must be integers, got {type(entry).__name__}"
                    )
                if not 0 <= int(entry) <= 255:
                    raise ValueError(
                        f"packed_masks[{row_index}] entries must lie in [0, 255], got {int(entry)}"
                    )
            mask_bytes = bytes(int(entry) for entry in entries)
        if len(mask_bytes) != expected_bytes:
            raise ValueError(
                f"packed_masks[{row_index}] must have exactly {expected_bytes} bytes "
                f"for vocab_size={vocab_size}, got {len(mask_bytes)}"
            )
        normalized_masks.append(mask_bytes)

    token_ids = torch.arange(vocab_size, dtype=torch.long, device=rows.device)
    byte_idx = token_ids // 8
    bit_shift = token_ids % 8

    buf = bytearray(len(normalized_masks) * expected_bytes)
    for row_index, mask_bytes in enumerate(normalized_masks):
        start = row_index * expected_bytes
        buf[start : start + expected_bytes] = mask_bytes

    packed_batch = torch.frombuffer(buf, dtype=torch.uint8).view(len(masks), expected_bytes).to(rows.device)
    allowed_mask = ((packed_batch[:, byte_idx] >> bit_shift) & 1).bool()
    rows.masked_fill_(~allowed_mask, float("-inf"))
    return tuple(int(c) for c in allowed_mask.sum(dim=1).tolist())


def apply_packed_token_mask_inplace(
    logits: torch.Tensor,
    packed_masks: bytes | Sequence[bytes],
) -> tuple[int, ...]:
    """Apply packed token bitmask in-place, delegating to verifier-standard when installed."""
    if _vstd_apply_packed_token_mask_inplace is not None:
        return tuple(_vstd_apply_packed_token_mask_inplace(logits, packed_masks))
    return _fallback_apply_packed_token_mask_inplace(logits, packed_masks)


def _pack_allowed_ids(allowed_ids: Iterable[int], vocab_size: int) -> tuple[bytes, int]:
    """Pack allowed token IDs into a little-endian bitmask of length ``ceil(vocab_size / 8)``."""
    n_bytes = (vocab_size + 7) // 8
    buf = bytearray(n_bytes)
    unique_ids: set[int] = set()
    for tid in allowed_ids:
        idx = int(tid)
        if 0 <= idx < vocab_size and idx not in unique_ids:
            buf[idx // 8] |= 1 << (idx % 8)
            unique_ids.add(idx)
    return bytes(buf), len(unique_ids)


def _clear_ids_from_mask(base_mask: bytes, forbidden_ids: Iterable[int], vocab_size: int) -> bytes:
    """Return a copy of ``base_mask`` with ``forbidden_ids`` bits cleared."""
    if not forbidden_ids:
        return base_mask
    buf = bytearray(base_mask)
    for tid in forbidden_ids:
        idx = int(tid)
        if 0 <= idx < vocab_size:
            buf[idx // 8] &= ~(1 << (idx % 8))
    return bytes(buf)


def _is_bit_set(packed_mask: bytes, token_id: int, vocab_size: int) -> bool:
    if token_id < 0 or token_id >= vocab_size:
        return False
    return bool(packed_mask[token_id // 8] & (1 << (token_id % 8)))


def _single_token_id(tokenizer: Any, text: str) -> int | None:
    ids = list(tokenizer.encode(text, add_special_tokens=False))
    if len(ids) != 1:
        return None
    tid = int(ids[0])
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if unk_id is not None and tid == int(unk_id):
        return None
    return tid


def compute_tokenizer_digest(tokenizer: Any) -> tuple[int, str]:
    """Compute a deterministic digest of the tokenizer vocabulary mapping."""
    if tokenizer is None:
        raise TypeError("tokenizer must not be None")
    vocab_fn = getattr(tokenizer, "get_vocab", None)
    if callable(vocab_fn):
        vocab = vocab_fn()
        if not isinstance(vocab, Mapping):
            raise TypeError(
                f"tokenizer.get_vocab() must return a mapping, got {type(vocab).__name__}"
            )
        items: list[tuple[str, int]] = []
        for k, v in vocab.items():
            if not isinstance(k, str):
                raise TypeError(
                    f"tokenizer vocab keys must be strings, got {type(k).__name__} for key {k!r}"
                )
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
                raise TypeError(
                    f"tokenizer vocab id for {k!r} must be an integer, got {type(v).__name__}"
                )
            iv = int(v)
            if iv < 0:
                raise ValueError(f"tokenizer vocab id for {k!r} must be non-negative, got {iv}")
            items.append((k, iv))
        raw_vs = getattr(tokenizer, "vocab_size", len(vocab))
        if isinstance(raw_vs, bool) or not isinstance(raw_vs, (int, np.integer)):
            raise TypeError(
                f"tokenizer vocab_size must be an integer, got {type(raw_vs).__name__}"
            )
        tok_vocab_size = int(max(len(vocab), int(raw_vs)))
        if tok_vocab_size < 0:
            tok_vocab_size = len(vocab)
        payload = {
            "vocab_size": tok_vocab_size,
            "eos_token_id": getattr(tokenizer, "eos_token_id", None),
            "bos_token_id": getattr(tokenizer, "bos_token_id", None),
            "pad_token_id": getattr(tokenizer, "pad_token_id", None),
            "items": sorted(items),
        }
        return tok_vocab_size, canonical_digest(payload)

    raw_vs = getattr(tokenizer, "vocab_size", 0)
    if isinstance(raw_vs, bool) or not isinstance(raw_vs, (int, np.integer)):
        raise TypeError(
            f"tokenizer vocab_size must be an integer, got {type(raw_vs).__name__}"
        )
    tok_vocab_size = int(raw_vs)
    if tok_vocab_size < 0:
        raise ValueError(f"tokenizer vocab_size must be non-negative, got {tok_vocab_size}")
    return tok_vocab_size, canonical_digest({"vocab_size": tok_vocab_size})


@dataclass(frozen=True)
class CompiledResidualMaskSet:
    """Pre-packed state bitmasks and symbol tables for non-repeating ``+GENE`` / ``-GENE``."""

    grammar_source: str
    compiled_constraint_digest: str
    tokenizer_identity: str
    tokenizer_digest: str
    tokenizer_vocab_size: int
    logits_vocab_size: int
    prevent_duplicate_genes: bool
    allowed_genes_count: int
    unmapped_genes: tuple[str, ...]
    stop_ids: frozenset[int]
    bare_sign_ids: frozenset[int]
    spaced_sign_ids: frozenset[int]
    space_ids: frozenset[int]
    gene_tid_to_symbol: dict[int, str]
    gene_ids: frozenset[int]
    initial_mask: bytes
    initial_allowed_count: int
    sign_only_mask: bytes
    sign_only_allowed_count: int
    sep_or_stop_mask: bytes
    sep_or_stop_allowed_count: int
    gene_base_mask: bytes
    gene_base_allowed_count: int
    stop_only_mask: bytes
    stop_only_allowed_count: int
    constraint_spec: Any = None


def compile_residual_mask_set(
    tokenizer: Any,
    allowed_genes: Sequence[str],
    *,
    logits_vocab_size: int | None = None,
    prevent_duplicate_genes: bool = True,
    tokenizer_identity: str = "google/cellgemma-e4b",
) -> CompiledResidualMaskSet:
    """Compile pre-packed bitmasks directly from a Hugging Face or duck-typed tokenizer."""
    if isinstance(allowed_genes, (str, bytes)) or not isinstance(
        allowed_genes, (list, tuple, set, frozenset)
    ):
        raise TypeError(
            "allowed_genes must be a sequence of strings, got "
            f"{type(allowed_genes).__name__}"
        )
    for i, gene in enumerate(allowed_genes):
        if not isinstance(gene, str):
            raise TypeError(
                f"allowed_genes[{i}] must be a string, got {type(gene).__name__}"
            )
        if not gene.strip():
            raise ValueError(f"allowed_genes[{i}] must be non-empty")
    if not isinstance(prevent_duplicate_genes, (bool, np.bool_)):
        raise TypeError(
            f"prevent_duplicate_genes must be a bool, got {type(prevent_duplicate_genes).__name__}"
        )
    prevent_duplicate_genes = bool(prevent_duplicate_genes)
    if not isinstance(tokenizer_identity, str):
        raise TypeError(
            f"tokenizer_identity must be a string, got {type(tokenizer_identity).__name__}"
        )
    if logits_vocab_size is not None:
        if isinstance(logits_vocab_size, (bool, np.bool_)):
            raise TypeError("logits_vocab_size must be a positive integer, got bool")
        if isinstance(logits_vocab_size, (complex, np.complexfloating)):
            raise TypeError("logits_vocab_size must be a positive integer, got complex")
        if not isinstance(logits_vocab_size, (int, np.integer)):
            raise TypeError(
                f"logits_vocab_size must be a positive integer, got {type(logits_vocab_size).__name__}"
            )
        if int(logits_vocab_size) <= 0:
            raise ValueError(f"logits_vocab_size must be positive, got {int(logits_vocab_size)}")
    tok_vocab_size, tok_digest = compute_tokenizer_digest(tokenizer)
    vocab_size = int(logits_vocab_size if logits_vocab_size is not None else tok_vocab_size)
    if vocab_size < tok_vocab_size:
        raise MaskCompilationError(f"logits_vocab_size={vocab_size} < tokenizer vocab_size={tok_vocab_size}")

    unk_id = getattr(tokenizer, "unk_token_id", None)
    stop_candidates: set[int] = set()
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int) and eos_id >= 0:
        stop_candidates.add(int(eos_id))
    conv_fn = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(conv_fn):
        turn_id = conv_fn("<turn|>")
        if isinstance(turn_id, int) and turn_id >= 0 and turn_id != unk_id:
            stop_candidates.add(int(turn_id))
    if not stop_candidates:
        raise MaskCompilationError("Tokenizer yielded no valid stop/EOS/turn-end token IDs")

    plus_id = _single_token_id(tokenizer, "+")
    minus_id = _single_token_id(tokenizer, "-")
    if plus_id is None or minus_id is None:
        raise MaskCompilationError(f"Expected single-token IDs for '+' and '-'; got plus={plus_id}, minus={minus_id}")
    bare_sign_ids = frozenset({plus_id, minus_id})

    spaced_sign_candidates: set[int] = set()
    for sym in (" +", " -"):
        tid = _single_token_id(tokenizer, sym)
        if tid is not None:
            spaced_sign_candidates.add(tid)
    spaced_sign_ids = frozenset(spaced_sign_candidates)

    space_candidates: set[int] = set()
    space_tid = _single_token_id(tokenizer, " ")
    if space_tid is not None:
        space_candidates.add(space_tid)
    space_ids = frozenset(space_candidates)
    if not spaced_sign_ids and not space_ids:
        raise MaskCompilationError("Tokenizer provides neither ' +'/' -' nor ' ' delimiter tokens")

    gene_tid_to_symbol: dict[int, str] = {}
    unmapped_genes: list[str] = []
    sorted_genes = sorted({str(g).strip().upper() for g in allowed_genes if str(g).strip()})
    for gene in sorted_genes:
        tid = _single_token_id(tokenizer, gene)
        if tid is None or tid >= vocab_size:
            unmapped_genes.append(gene)
        elif tid in gene_tid_to_symbol:
            raise MaskCompilationError(
                f"Genes {gene_tid_to_symbol[tid]!r} and {gene!r} collide on tokenizer token ID {tid}; "
                "atomic residual decoding cannot distinguish them"
            )
        else:
            gene_tid_to_symbol[tid] = gene
    if not gene_tid_to_symbol:
        raise MaskCompilationError("No allowed genes mapped to atomic single token IDs")

    gene_ids = frozenset(gene_tid_to_symbol.keys())
    stop_ids = frozenset(stop_candidates)

    initial_mask, initial_cnt = _pack_allowed_ids(bare_sign_ids | spaced_sign_ids | stop_ids, vocab_size)
    sign_only_mask, sign_only_cnt = _pack_allowed_ids(bare_sign_ids, vocab_size)
    sep_or_stop_mask, sep_cnt = _pack_allowed_ids(spaced_sign_ids | space_ids | stop_ids, vocab_size)
    gene_base_mask, gene_cnt = _pack_allowed_ids(gene_ids, vocab_size)
    stop_only_mask, stop_cnt = _pack_allowed_ids(stop_ids, vocab_size)

    genes_digest = canonical_digest(sorted_genes)
    grammar_source = (
        f"// allowed_genes_sha256={genes_digest} count={len(sorted_genes)} "
        f"prevent_duplicate_genes={bool(prevent_duplicate_genes)}\n"
        "start: (signed_gene (SEP signed_gene)*)? STOP\n"
        "signed_gene: SIGN GENE\n"
        'SIGN: "+" | "-"\n'
        'SEP: " "\n'
    )
    spec = (
        ConstraintSpec(constraint_id="cellgemma_residual_v1", kind=ConstraintKind.LARK, source=grammar_source)
        if HAS_VERIFIER_STANDARD
        else None
    )
    compiled_digest = canonical_digest(
        {
            "spec_digest": spec.digest() if spec is not None else canonical_digest(grammar_source),
            "tokenizer_digest": tok_digest,
            "logits_vocab_size": vocab_size,
            "prevent_duplicate_genes": bool(prevent_duplicate_genes),
            "stop_ids": sorted(stop_ids),
            "bare_sign_ids": sorted(bare_sign_ids),
            "spaced_sign_ids": sorted(spaced_sign_ids),
            "space_ids": sorted(space_ids),
            "gene_tids_sha256": hashlib.sha256(
                json.dumps(sorted(gene_tid_to_symbol.items())).encode("utf-8")
            ).hexdigest(),
        }
    )

    return CompiledResidualMaskSet(
        grammar_source=grammar_source,
        compiled_constraint_digest=compiled_digest,
        tokenizer_identity=tokenizer_identity,
        tokenizer_digest=tok_digest,
        tokenizer_vocab_size=tok_vocab_size,
        logits_vocab_size=vocab_size,
        prevent_duplicate_genes=bool(prevent_duplicate_genes),
        allowed_genes_count=len(sorted_genes),
        unmapped_genes=tuple(unmapped_genes),
        stop_ids=stop_ids,
        bare_sign_ids=bare_sign_ids,
        spaced_sign_ids=spaced_sign_ids,
        space_ids=space_ids,
        gene_tid_to_symbol=gene_tid_to_symbol,
        gene_ids=gene_ids,
        initial_mask=initial_mask,
        initial_allowed_count=initial_cnt,
        sign_only_mask=sign_only_mask,
        sign_only_allowed_count=sign_only_cnt,
        sep_or_stop_mask=sep_or_stop_mask,
        sep_or_stop_allowed_count=sep_cnt,
        gene_base_mask=gene_base_mask,
        gene_base_allowed_count=gene_cnt,
        stop_only_mask=stop_only_mask,
        stop_only_allowed_count=stop_cnt,
        constraint_spec=spec,
    )


def postvalidate_residual_output(
    raw_text: str,
    compiled: CompiledResidualMaskSet,
    allowed_genes_set: frozenset[str],
) -> dict[str, Any]:
    """Verify decoded Stage-1 text format, panel membership, and symbol uniqueness."""
    if not isinstance(raw_text, str):
        raise TypeError(f"raw_text must be a string, got {type(raw_text).__name__}")
    if not isinstance(compiled, CompiledResidualMaskSet):
        raise TypeError(
            f"compiled must be a CompiledResidualMaskSet, got {type(compiled).__name__}"
        )
    if (
        isinstance(allowed_genes_set, (str, bytes))
        or not isinstance(allowed_genes_set, (frozenset, set, tuple, list))
    ):
        raise TypeError(
            "allowed_genes_set must be a collection of strings, got "
            f"{type(allowed_genes_set).__name__}"
        )
    for i, gene in enumerate(allowed_genes_set):
        if not isinstance(gene, str):
            raise TypeError(
                f"allowed_genes_set must contain only strings, got {type(gene).__name__} at index {i}"
            )
        if not gene.strip():
            raise ValueError(f"allowed_genes_set[{i}] must be non-empty")
    allowed_genes = frozenset(allowed_genes_set)
    output_digest = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    tokens = [tok for tok in raw_text.strip().split() if tok]
    seen_genes: set[str] = set()
    failures: list[str] = []
    for idx, tok in enumerate(tokens):
        if not _RESIDUAL_TOKEN_RE.match(tok):
            failures.append(f"malformed@{idx}:{tok}")
            continue
        gene = tok[1:].upper()
        if gene not in allowed_genes:
            failures.append(f"out_of_dataset@{idx}:{tok}")
            continue
        if compiled.prevent_duplicate_genes and gene in seen_genes:
            failures.append(f"duplicate_or_contradiction@{idx}:{tok}")
            continue
        seen_genes.add(gene)

    passed = len(failures) == 0
    details = (
        f"Validated {len(tokens)} clean residual tokens over {len(seen_genes)} distinct dataset genes."
        if passed
        else f"Rejected {len(failures)} tokens (first 5: {failures[:5]})."
    )
    if HAS_VERIFIER_STANDARD and compiled.constraint_spec is not None:
        source_digest = canonical_digest(compiled.constraint_spec.to_dict()["source"])
        res = PostValidationResult(
            validator_name="cellgemma_residual_postvalidate",
            validator_version=FSM_VERSION,
            passed=passed,
            output_digest=output_digest,
            constraint_source_digest=source_digest,
            details=details,
        )
        return res.to_dict() if hasattr(res, "to_dict") else res.__dict__
    return {
        "validator_name": "cellgemma_residual_postvalidate",
        "validator_version": FSM_VERSION,
        "passed": passed,
        "output_digest": output_digest,
        "details": details,
    }


def _unpack_mask_to_bool(
    packed_mask: bytes,
    vocab_size: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Unpack a packed little-endian bitmask into a 1D boolean tensor on ``device``."""
    expected_bytes = (vocab_size + 7) // 8
    if len(packed_mask) < expected_bytes:
        raise ValueError(
            f"packed mask has {len(packed_mask)} bytes; vocab_size={vocab_size} requires {expected_bytes}"
        )
    # Use uint8 buffer copy once per compilation rather than Python int-list conversion.
    raw = torch.frombuffer(bytearray(packed_mask[:expected_bytes]), dtype=torch.uint8).to(device)
    token_ids = torch.arange(vocab_size, dtype=torch.long, device=device)
    return ((raw[token_ids >> 3] >> (token_ids & 7)) & 1).bool()


def _advance_fsm_tokens(
    state: str,
    seen_gene_ids: set[int],
    new_tokens: Sequence[int],
    compiled: CompiledResidualMaskSet,
    *,
    pad_token_id: int | None = None,
    on_new_gene: Any | None = None,
) -> str:
    """Advance ``(state, seen_gene_ids)`` incrementally over ``new_tokens`` in O(len(new_tokens))."""
    for raw_tid in new_tokens:
        tid = int(raw_tid)
        if state == _STATE_STOPPED:
            if tid in compiled.stop_ids or (pad_token_id is not None and tid == int(pad_token_id)):
                continue
            raise ConstraintTransitionError(f"Token {tid} emitted after stop state")
        if tid in compiled.stop_ids:
            if state in (_STATE_INITIAL, _STATE_EXPECT_SEP_OR_STOP):
                state = _STATE_STOPPED
                continue
            raise ConstraintTransitionError(f"Premature stop token {tid} in state {state}")
        if state == _STATE_INITIAL:
            if tid in compiled.bare_sign_ids or tid in compiled.spaced_sign_ids:
                state = _STATE_EXPECT_GENE
                continue
            raise ConstraintTransitionError(f"Expected initial sign token, got {tid}")
        if state == _STATE_EXPECT_BARE_SIGN:
            if tid in compiled.bare_sign_ids:
                state = _STATE_EXPECT_GENE
                continue
            raise ConstraintTransitionError(f"Expected '+'/'-' after space, got {tid}")
        if state == _STATE_EXPECT_GENE:
            if tid not in compiled.gene_ids:
                raise ConstraintTransitionError(f"Expected allowed gene token, got {tid}")
            if compiled.prevent_duplicate_genes and tid in seen_gene_ids:
                raise ConstraintTransitionError(
                    f"Duplicate or contradicting gene token {tid} ({compiled.gene_tid_to_symbol[tid]})"
                )
            seen_gene_ids.add(tid)
            if on_new_gene is not None:
                on_new_gene(tid)
            state = _STATE_EXPECT_SEP_OR_STOP
            continue
        if state == _STATE_EXPECT_SEP_OR_STOP:
            if tid in compiled.spaced_sign_ids:
                state = _STATE_EXPECT_GENE
                continue
            if tid in compiled.space_ids:
                state = _STATE_EXPECT_BARE_SIGN
                continue
            raise ConstraintTransitionError(f"Expected delimiter or stop token, got {tid}")
    return state


def _fsm_step_state(
    generated_ids: Sequence[int],
    compiled: CompiledResidualMaskSet,
    *,
    pad_token_id: int | None = None,
) -> tuple[str, set[int]]:
    """Derive current FSM state and seen gene token IDs deterministically from prefix."""
    seen_gene_ids: set[int] = set()
    state = _advance_fsm_tokens(
        _STATE_INITIAL,
        seen_gene_ids,
        generated_ids,
        compiled,
        pad_token_id=pad_token_id,
    )
    return state, seen_gene_ids


class ConstrainedStepProcessor:
    """HF-compatible LogitsProcessor enforcing the 5-state gene grammar in O(1)/step on GPU."""

    def __init__(
        self,
        *,
        prompt_len: int,
        tokenizer: Any,
        apply_constraint: bool = True,
        compiled: CompiledResidualMaskSet | None = None,
        top_logprobs_k: int = 5,
        record_mask_hashes: bool = False,
        gpu_static_cache: dict[tuple[str, str], dict[str, torch.Tensor]] | None = None,
        collect_telemetry: bool = True,
    ) -> None:
        if isinstance(prompt_len, (bool, np.bool_)):
            raise TypeError("prompt_len must be a non-negative integer, got bool")
        if isinstance(prompt_len, (complex, np.complexfloating)):
            raise TypeError("prompt_len must be a non-negative integer, got complex")
        if not isinstance(prompt_len, (int, np.integer)):
            raise TypeError(f"prompt_len must be a non-negative integer, got {type(prompt_len).__name__}")
        prompt_len_int = int(prompt_len)
        if prompt_len_int < 0:
            raise ValueError(f"prompt_len must be non-negative, got {prompt_len_int}")
        for flag_name, flag_value in (
            ("apply_constraint", apply_constraint),
            ("record_mask_hashes", record_mask_hashes),
            ("collect_telemetry", collect_telemetry),
        ):
            if not isinstance(flag_value, (bool, np.bool_)):
                raise TypeError(f"{flag_name} must be a bool, got {type(flag_value).__name__}")
        if compiled is not None and not isinstance(compiled, CompiledResidualMaskSet):
            raise TypeError(f"compiled must be a CompiledResidualMaskSet, got {type(compiled).__name__}")
        if isinstance(top_logprobs_k, (bool, np.bool_)):
            raise TypeError("top_logprobs_k must be a positive integer, got bool")
        if isinstance(top_logprobs_k, (complex, np.complexfloating)):
            raise TypeError("top_logprobs_k must be a positive integer, got complex")
        if not isinstance(top_logprobs_k, (int, np.integer)):
            raise TypeError(f"top_logprobs_k must be a positive integer, got {type(top_logprobs_k).__name__}")
        top_logprobs_int = int(top_logprobs_k)
        if top_logprobs_int <= 0:
            raise ValueError(f"top_logprobs_k must be positive, got {top_logprobs_int}")
        if apply_constraint and compiled is None:
            raise ValueError("compiled mask set is required when apply_constraint=True")
        self.prompt_len = prompt_len_int
        self.tokenizer = tokenizer
        self.apply_constraint = bool(apply_constraint)
        self.compiled = compiled
        self.top_logprobs_k = top_logprobs_int
        self.record_mask_hashes = bool(record_mask_hashes)
        self.collect_telemetry = bool(collect_telemetry)
        self._gpu_static_cache = gpu_static_cache if gpu_static_cache is not None else {}
        self.pad_token_id: int | None = getattr(tokenizer, "pad_token_id", None)

        self._batch_size: int = 0
        self.mask_observations_by_row: list[list[dict[str, Any]]] = []
        self._observed_prefixes_by_row: list[set[int]] = []
        self.vetoed_top1_steps_by_row: list[int] = []
        self.vetoed_top1_examples_by_row: list[list[dict[str, Any]]] = []

        self._prev_log_probs_rows: torch.Tensor | None = None
        self._pending_step_meta_by_row: list[dict[str, Any] | None] = []
        self.step_records_by_row: list[list[dict[str, Any]]] = []

        self._row_states: list[str] = []
        self._row_seen_sets: list[set[int]] = []
        self._row_processed_lens: list[int] = []
        self._row_gene_masks: torch.Tensor | None = None
        self._batch_allowed_buf: torch.Tensor | None = None
        self._gpu_masks_device: torch.device | None = None
        self._gpu_masks: dict[str, torch.Tensor] | None = None

    def _ensure_batch_state(self, batch_size: int) -> None:
        if self._batch_size == 0:
            self._batch_size = int(batch_size)
            self.mask_observations_by_row = [[] for _ in range(batch_size)]
            self._observed_prefixes_by_row = [set() for _ in range(batch_size)]
            self.vetoed_top1_steps_by_row = [0 for _ in range(batch_size)]
            self.vetoed_top1_examples_by_row = [[] for _ in range(batch_size)]
            self._pending_step_meta_by_row = [None for _ in range(batch_size)]
            self.step_records_by_row = [[] for _ in range(batch_size)]
            self._row_states = [_STATE_INITIAL for _ in range(batch_size)]
            self._row_seen_sets = [set() for _ in range(batch_size)]
            self._row_processed_lens = [0 for _ in range(batch_size)]
        elif batch_size != self._batch_size:
            raise ValueError(f"Batch size changed mid-generation: {self._batch_size} -> {batch_size}")

    def _ensure_gpu_masks(self, batch_size: int, vocab_size: int, device: torch.device) -> dict[str, torch.Tensor]:
        assert self.compiled is not None
        comp = self.compiled
        if self._gpu_masks is None or self._gpu_masks_device != device:
            cache_key = (str(device), comp.compiled_constraint_digest)
            cached = self._gpu_static_cache.get(cache_key)
            if cached is None:
                cached = {
                    _STATE_INITIAL: _unpack_mask_to_bool(comp.initial_mask, vocab_size, device=device),
                    _STATE_EXPECT_BARE_SIGN: _unpack_mask_to_bool(comp.sign_only_mask, vocab_size, device=device),
                    _STATE_EXPECT_SEP_OR_STOP: _unpack_mask_to_bool(comp.sep_or_stop_mask, vocab_size, device=device),
                    "GENE_BASE": _unpack_mask_to_bool(comp.gene_base_mask, vocab_size, device=device),
                    _STATE_STOPPED: _unpack_mask_to_bool(comp.stop_only_mask, vocab_size, device=device),
                }
                self._gpu_static_cache[cache_key] = cached
            self._gpu_masks = cached
            self._gpu_masks_device = device

        gene_base = self._gpu_masks["GENE_BASE"]
        if (
            self._row_gene_masks is None
            or self._row_gene_masks.device != device
            or self._row_gene_masks.shape != (batch_size, vocab_size)
        ):
            self._row_gene_masks = gene_base.unsqueeze(0).expand(batch_size, vocab_size).clone()
            for b, seen_ids in enumerate(self._row_seen_sets):
                if comp.prevent_duplicate_genes and seen_ids:
                    self._row_gene_masks[b, list(seen_ids)] = False
            self._batch_allowed_buf = torch.empty((batch_size, vocab_size), dtype=torch.bool, device=device)
        return self._gpu_masks

    def _advance_row_incremental(
        self,
        row_idx: int,
        row_tokens_tensor: torch.Tensor,
        gene_base_mask: torch.Tensor | None,
    ) -> int:
        assert self.compiled is not None
        comp = self.compiled
        cur_gen_len = max(0, int(row_tokens_tensor.shape[0]))
        prev_len = self._row_processed_lens[row_idx]
        if cur_gen_len < prev_len:
            self._row_states[row_idx] = _STATE_INITIAL
            self._row_seen_sets[row_idx].clear()
            if self._row_gene_masks is not None and gene_base_mask is not None:
                self._row_gene_masks[row_idx].copy_(gene_base_mask)
            prev_len = 0

        if cur_gen_len > prev_len:
            delta_ids = row_tokens_tensor[prev_len:].tolist()
            if delta_ids and self._pending_step_meta_by_row[row_idx] is not None:
                self._resolve_previous_step_row(row_idx, int(delta_ids[-1]))

            def _clear_gene(tid: int) -> None:
                if comp.prevent_duplicate_genes and self._row_gene_masks is not None:
                    self._row_gene_masks[row_idx, tid] = False

            self._row_states[row_idx] = _advance_fsm_tokens(
                self._row_states[row_idx],
                self._row_seen_sets[row_idx],
                delta_ids,
                comp,
                pad_token_id=self.pad_token_id,
                on_new_gene=_clear_gene,
            )
            self._row_processed_lens[row_idx] = cur_gen_len
        return cur_gen_len

    def _mask_for_state_bytes(self, state: str, seen_gene_ids: set[int]) -> tuple[bytes, int, bool, bool]:
        assert self.compiled is not None
        comp = self.compiled
        if state == _STATE_INITIAL:
            return comp.initial_mask, comp.initial_allowed_count, True, False
        if state == _STATE_EXPECT_BARE_SIGN:
            return comp.sign_only_mask, comp.sign_only_allowed_count, False, False
        if state == _STATE_EXPECT_GENE:
            if comp.prevent_duplicate_genes and seen_gene_ids:
                if len(seen_gene_ids) >= comp.gene_base_allowed_count:
                    return comp.stop_only_mask, comp.stop_only_allowed_count, True, False
                mask_bytes = _clear_ids_from_mask(comp.gene_base_mask, seen_gene_ids, comp.logits_vocab_size)
                return mask_bytes, comp.gene_base_allowed_count - len(seen_gene_ids), False, False
            return comp.gene_base_mask, comp.gene_base_allowed_count, False, False
        if state == _STATE_EXPECT_SEP_OR_STOP:
            if comp.prevent_duplicate_genes and len(seen_gene_ids) >= comp.gene_base_allowed_count:
                return comp.stop_only_mask, comp.stop_only_allowed_count, True, False
            return comp.sep_or_stop_mask, comp.sep_or_stop_allowed_count, True, False
        if state == _STATE_STOPPED:
            return comp.stop_only_mask, comp.stop_only_allowed_count, True, True
        raise ConstraintTransitionError(f"Unknown FSM state {state!r}")

    def _resolve_previous_step_row(self, row_idx: int, last_token_id: int) -> None:
        meta = self._pending_step_meta_by_row[row_idx]
        if meta is None or self._prev_log_probs_rows is None:
            return
        tid = int(last_token_id)
        chosen_lp = float(self._prev_log_probs_rows[row_idx, tid].item())
        meta["chosen_token_id"] = tid
        meta["chosen_logprob"] = round(chosen_lp, 6)
        self.step_records_by_row[row_idx].append(meta)
        self._pending_step_meta_by_row[row_idx] = None

    def _safe_decode_id(self, token_id: int) -> str:
        try:
            return str(self.tokenizer.decode([int(token_id)]))
        except Exception:
            return f"<id:{token_id}>"

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if scores.ndim != 2 or scores.shape[0] < 1:
            raise ValueError(f"Expected [batch, vocab] scores, got {tuple(scores.shape)}")

        batch_size = int(scores.shape[0])
        self._ensure_batch_state(batch_size)
        gen_tensor = input_ids[:, self.prompt_len :]
        raw_top1_ids = [int(x) for x in torch.argmax(scores, dim=-1).tolist()]

        if self.apply_constraint:
            assert self.compiled is not None
            comp = self.compiled
            vocab_size = int(scores.shape[1])
            if vocab_size != comp.logits_vocab_size:
                raise ValueError(f"Logits vocab size {vocab_size} != mask vocab {comp.logits_vocab_size}")
            gpu_masks = self._ensure_gpu_masks(batch_size, vocab_size, scores.device)
            assert self._row_gene_masks is not None and self._batch_allowed_buf is not None
            gene_base_bool = gpu_masks["GENE_BASE"]
            stop_only_bool = gpu_masks[_STATE_STOPPED]

            cur_lens: list[int] = []
            for b in range(batch_size):
                cur_len = self._advance_row_incremental(b, gen_tensor[b], gene_base_bool)
                cur_lens.append(cur_len)
                self._observed_prefixes_by_row[b].add(cur_len)
                state = self._row_states[b]
                seen_ids = self._row_seen_sets[b]
                exhausted = comp.prevent_duplicate_genes and len(seen_ids) >= comp.gene_base_allowed_count
                if state == _STATE_EXPECT_GENE:
                    if exhausted:
                        self._batch_allowed_buf[b].copy_(stop_only_bool)
                        accepting, stopped, allowed_cnt = True, False, comp.stop_only_allowed_count
                    else:
                        self._batch_allowed_buf[b].copy_(self._row_gene_masks[b])
                        accepting = False
                        stopped = False
                        allowed_cnt = comp.gene_base_allowed_count - (len(seen_ids) if comp.prevent_duplicate_genes else 0)
                elif state == _STATE_EXPECT_SEP_OR_STOP and exhausted:
                    self._batch_allowed_buf[b].copy_(stop_only_bool)
                    accepting, stopped, allowed_cnt = True, False, comp.stop_only_allowed_count
                else:
                    self._batch_allowed_buf[b].copy_(gpu_masks[state])
                    stopped = state == _STATE_STOPPED
                    accepting = state in (_STATE_INITIAL, _STATE_EXPECT_SEP_OR_STOP, _STATE_STOPPED)
                    allowed_cnt = (
                        comp.initial_allowed_count
                        if state == _STATE_INITIAL
                        else comp.sign_only_allowed_count
                        if state == _STATE_EXPECT_BARE_SIGN
                        else comp.sep_or_stop_allowed_count
                        if state == _STATE_EXPECT_SEP_OR_STOP
                        else comp.stop_only_allowed_count
                    )

                raw_top1 = raw_top1_ids[b]
                if not stopped and not bool(self._batch_allowed_buf[b, raw_top1].item()):
                    self.vetoed_top1_steps_by_row[b] += 1
                    if len(self.vetoed_top1_examples_by_row[b]) < 10:
                        self.vetoed_top1_examples_by_row[b].append(
                            {
                                "step": len(self._observed_prefixes_by_row[b]) - 1,
                                "state": state,
                                "raw_top1_id": raw_top1,
                                "raw_top1_piece": self._safe_decode_id(raw_top1),
                            }
                        )

                if self.record_mask_hashes:
                    packed_mask, _, _, _ = self._mask_for_state_bytes(state, seen_ids)
                    self.mask_observations_by_row[b].append(
                        {
                            "step": len(self.mask_observations_by_row[b]),
                            "prefix_token_count": cur_len,
                            "packed_mask_sha256": hashlib.sha256(packed_mask).hexdigest(),
                            "allowed_token_count": allowed_cnt,
                            "vocabulary_size": vocab_size,
                            "accepting_before_sample": accepting,
                            "stopped_before_sample": stopped,
                        }
                    )

            scores.masked_fill_(~self._batch_allowed_buf, float("-inf"))
        else:
            cur_lens = [int(gen_tensor.shape[1])] * batch_size
            for b in range(batch_size):
                cur_row = gen_tensor[b]
                if cur_row.shape[0] > 0 and self._pending_step_meta_by_row[b] is not None:
                    self._resolve_previous_step_row(b, int(cur_row[-1].item()))

        if not self.collect_telemetry:
            return scores

        self._prev_log_probs_rows = None
        with torch.no_grad():
            log_probs = F.log_softmax(scores.float(), dim=-1)
            k_eff = min(2, int(log_probs.shape[1]))
            top_vals_batch = torch.topk(log_probs, k_eff, dim=-1).values
            self._prev_log_probs_rows = log_probs.detach()
            finite_mask = torch.isfinite(log_probs)
            lp_safe = torch.where(finite_mask, log_probs, torch.zeros_like(log_probs))
            probs = torch.where(finite_mask, log_probs.exp(), torch.zeros_like(log_probs))
            entropies = (-(probs * lp_safe).sum(dim=-1)).clamp(min=0.0).tolist()
            tv_list = top_vals_batch.tolist()
            for b in range(batch_size):
                top1_lp = float(tv_list[b][0])
                top2_lp = float(tv_list[b][1]) if k_eff > 1 and math.isfinite(float(tv_list[b][1])) else top1_lp
                margin = float(top1_lp - top2_lp) if math.isfinite(top1_lp) and math.isfinite(top2_lp) else 0.0
                self._pending_step_meta_by_row[b] = {
                    "step": cur_lens[b],
                    "raw_top1_id": raw_top1_ids[b],
                    "entropy": round(float(entropies[b]), 6),
                    "top1_top2_margin": round(max(0.0, margin), 6),
                }
        return scores

    def _finalize_row(
        self,
        row_idx: int,
        generated_ids: Sequence[int],
        *,
        raw_text: str,
        allowed_genes_set: frozenset[str],
    ) -> dict[str, Any]:
        gen_list = [int(x) for x in generated_ids]
        records = list(self.step_records_by_row[row_idx])
        if (
            gen_list
            and len(records) < len(gen_list)
            and self._pending_step_meta_by_row[row_idx] is not None
            and self._prev_log_probs_rows is not None
        ):
            tid = int(gen_list[-1])
            chosen_lp = float(self._prev_log_probs_rows[row_idx, tid].item())
            meta = dict(self._pending_step_meta_by_row[row_idx])
            meta["chosen_token_id"] = tid
            meta["chosen_logprob"] = round(chosen_lp, 6)
            records.append(meta)
        records = records[: len(gen_list)]

        mean_lp = float(sum(r["chosen_logprob"] for r in records) / len(records)) if records else 0.0
        mean_entropy = float(sum(r["entropy"] for r in records) / len(records)) if records else 0.0
        min_margin = float(min(r["top1_top2_margin"] for r in records)) if records else 0.0

        gene_logprobs: dict[str, float] = {}
        if self.compiled is not None:
            sign_prefix = ""
            for rec in records:
                tid = int(rec.get("chosen_token_id", -1))
                if tid in self.compiled.bare_sign_ids:
                    sign_prefix = "+" if self._safe_decode_id(tid).strip() == "+" else "-"
                elif tid in self.compiled.spaced_sign_ids:
                    piece = self._safe_decode_id(tid)
                    sign_prefix = "+" if "+" in piece else "-"
                elif tid in self.compiled.gene_tid_to_symbol and sign_prefix:
                    sym = f"{sign_prefix}{self.compiled.gene_tid_to_symbol[tid]}"
                    if sym not in gene_logprobs:
                        gene_logprobs[sym] = float(rec["chosen_logprob"])
                    sign_prefix = ""
                elif tid not in self.compiled.space_ids:
                    sign_prefix = ""

        telemetry: dict[str, Any] = {
            "mean_token_logprob": round(mean_lp, 6),
            "mean_token_entropy": round(mean_entropy, 6),
            "min_token_margin": round(min_margin, 6),
            "vetoed_top1_steps": self.vetoed_top1_steps_by_row[row_idx],
            "vetoed_top1_examples": self.vetoed_top1_examples_by_row[row_idx],
            "gene_token_logprob_count": len(gene_logprobs),
            "gene_token_logprobs": gene_logprobs,
        }
        if not self.apply_constraint:
            return telemetry

        assert self.compiled is not None
        comp = self.compiled
        row_masks = list(self.mask_observations_by_row[row_idx])[: len(gen_list)]
        observed_prefixes = self._observed_prefixes_by_row[row_idx]
        mask_coverage_complete = all(prefix in observed_prefixes for prefix in range(len(gen_list)))
        post_val = postvalidate_residual_output(raw_text, comp, allowed_genes_set)

        try:
            final_state, _ = _fsm_step_state(gen_list, comp, pad_token_id=self.pad_token_id)
            transition_ok = True
        except ConstraintTransitionError:
            final_state = "INVALID"
            transition_ok = False

        final_accepting = final_state in (_STATE_INITIAL, _STATE_EXPECT_SEP_OR_STOP, _STATE_STOPPED)
        if not transition_ok or not post_val["passed"]:
            outcome = "FAILED_CLOSED"
        elif final_accepting and mask_coverage_complete:
            outcome = "POST_VALIDATED"
        else:
            outcome = "INCOMPLETE"

        telemetry["constraint_outcome"] = outcome
        telemetry["mask_coverage_complete"] = mask_coverage_complete
        telemetry["post_validation"] = post_val
        if self.record_mask_hashes and HAS_VERIFIER_STANDARD and comp.constraint_spec is not None and transition_ok:
            token_obs = tuple(
                TokenObservation(
                    step=idx,
                    token_id=int(tid),
                    accepted=True,
                    accepting_after_token=True,
                    stopped_after_token=bool(int(tid) in comp.stop_ids),
                    error="",
                )
                for idx, tid in enumerate(gen_list)
            )
            mask_obs = tuple(MaskObservation(**m) for m in row_masks)
            pv_obj = PostValidationResult(
                validator_name=post_val["validator_name"],
                validator_version=post_val["validator_version"],
                passed=bool(post_val["passed"]),
                output_digest=str(post_val["output_digest"]),
                constraint_source_digest=str(post_val.get("constraint_source_digest", "")),
                details=str(post_val["details"]),
            )
            trace = ConstraintRunTrace(
                constraint=comp.constraint_spec,
                backend_name="cellgemma_plus_packed_fsm",
                backend_version=FSM_VERSION,
                compiled_constraint_digest=comp.compiled_constraint_digest,
                tokenizer_identity=comp.tokenizer_identity,
                tokenizer_digest=comp.tokenizer_digest,
                vocabulary_size=comp.logits_vocab_size,
                accepted_output_digest=hashlib.sha256(raw_text.encode("utf-8")).hexdigest(),
                mask_coverage_complete=mask_coverage_complete,
                mask_observations=mask_obs,
                token_observations=token_obs,
                outcome=KernelOutcome.POST_VALIDATED if outcome == "POST_VALIDATED" else KernelOutcome.INCOMPLETE,
                post_validation=pv_obj,
            )
            telemetry["constraint_trace_digest"] = trace.canonical_digest()
        return telemetry

    def finalize_batch(
        self,
        generated_rows: Sequence[Sequence[int]],
        *,
        raw_texts: Sequence[str],
        allowed_genes_set: frozenset[str],
    ) -> list[dict[str, Any]]:
        """Finalize every row in a generated batch symmetrically."""
        if isinstance(generated_rows, (str, bytes)) or not isinstance(
            generated_rows, Sequence
        ):
            raise TypeError(
                f"generated_rows must be a sequence of rows, got {type(generated_rows).__name__}"
            )
        if isinstance(raw_texts, (str, bytes)) or not isinstance(raw_texts, Sequence):
            raise TypeError(
                f"raw_texts must be a sequence of strings, got {type(raw_texts).__name__}"
            )
        if len(generated_rows) != len(raw_texts):
            raise ValueError(
                f"generated_rows and raw_texts length mismatch: {len(generated_rows)} != {len(raw_texts)}"
            )
        for _bi, (_row, _text) in enumerate(zip(generated_rows, raw_texts, strict=True)):
            if isinstance(_row, (str, bytes)) or not isinstance(_row, Sequence):
                raise TypeError(
                    f"generated_rows[{_bi}] must be a sequence of token ids, got {type(_row).__name__}"
                )
            if not isinstance(_text, str):
                raise TypeError(
                    f"raw_texts[{_bi}] must be a string, got {type(_text).__name__}"
                )
            for _ti, _tok in enumerate(_row):
                if isinstance(_tok, (bool, np.bool_)) or not isinstance(
                    _tok, (int, np.integer)
                ):
                    raise TypeError(
                        f"generated_rows[{_bi}][{_ti}] must be an integer token id, "
                        f"got {type(_tok).__name__}"
                    )
                if int(_tok) < 0:
                    raise ValueError(
                        f"generated_rows[{_bi}][{_ti}] must be non-negative, got {int(_tok)}"
                    )
        if not isinstance(allowed_genes_set, frozenset):
            raise TypeError(
                f"allowed_genes_set must be a frozenset, got {type(allowed_genes_set).__name__}"
            )
        for _gene in sorted(allowed_genes_set, key=repr):
            if not isinstance(_gene, str):
                raise TypeError(
                    f"allowed_genes_set must contain only strings, got {type(_gene).__name__}"
                )
        self._ensure_batch_state(len(generated_rows))
        return [
            self._finalize_row(
                b,
                generated_rows[b],
                raw_text=raw_texts[b],
                allowed_genes_set=allowed_genes_set,
            )
            for b in range(len(generated_rows))
        ]


def _trim_at_stop_tokens(generated_ids: Sequence[int], stop_ids: frozenset[int]) -> list[int]:
    out: list[int] = []
    for tid in generated_ids:
        val = int(tid)
        out.append(val)
        if val in stop_ids:
            break
    return out


class CellGemmaPlusEngine:
    """Standalone GPU/CPU inference engine combining FSM decoding, Stage-2, and Wiener fusion."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        dtype: str = "bfloat16",
        allow_cpu: bool = False,
    ) -> None:
        if not isinstance(dtype, str):
            raise TypeError(f"dtype must be a string, got {type(dtype).__name__}")
        if dtype not in ("bfloat16", "float16", "float32"):
            raise ValueError(f"dtype must be one of 'bfloat16', 'float16', 'float32', got {dtype!r}")
        if not isinstance(allow_cpu, bool):
            raise TypeError(f"allow_cpu must be a bool, got {type(allow_cpu).__name__}")
        if model_dir is not None:
            if not isinstance(model_dir, (str, Path)):
                raise TypeError(f"model_dir must be a string or pathlib.Path, got {type(model_dir).__name__}")
            if isinstance(model_dir, str) and not model_dir.strip():
                raise ValueError("model_dir must be non-empty")
        self.model_source = model_dir if model_dir is not None else default_model_source()
        self._model_dir: Path | None = None
        self.dtype_name = dtype
        self.allow_cpu = allow_cpu
        self.tokenizer: Any = None
        self.model: Any = None
        self.device_strategy: str = "unloaded"
        self._compiled_cache: dict[tuple[str, bool, str], CompiledResidualMaskSet] = {}
        self._gpu_static_cache: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
        self._decoder_cache: dict[str, DecoderAssets] = {}
        self._kg_sentences: dict[str, str] | None = None

    @property
    def model_dir(self) -> Path:
        if self._model_dir is None:
            self._model_dir = resolve_model_dir(self.model_source)
        return self._model_dir

    @model_dir.setter
    def model_dir(self, value: str | Path) -> None:
        self._model_dir = Path(value)

    def ensure_loaded(self, requested_dtype: str | None = None) -> None:
        if requested_dtype is not None:
            if not isinstance(requested_dtype, str):
                raise TypeError(
                    f"requested_dtype must be a string or None, got {type(requested_dtype).__name__}"
                )
            if requested_dtype not in ("bfloat16", "float16", "float32"):
                raise ValueError(
                    f"requested_dtype must be one of 'bfloat16', 'float16', 'float32', got {requested_dtype!r}"
                )
        dtype_name = requested_dtype if requested_dtype is not None else self.dtype_name
        if self.model is not None:
            if dtype_name != self.dtype_name:
                raise RuntimeError(f"Already loaded in {self.dtype_name!r}, requested {dtype_name!r}")
            return

        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        ver_match = re.match(r"^(\d+)\.(\d+)", str(getattr(transformers, "__version__", "0.0")))
        if ver_match and (int(ver_match.group(1)), int(ver_match.group(2))) < (4, 56):
            raise RuntimeError(
                f"cellgemma-plus requires transformers>=4.56 for dtype= support in from_pretrained(); "
                f"found transformers=={transformers.__version__}"
            )

        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        if dtype_name not in dtype_map:
            raise ValueError(f"Unsupported dtype {dtype_name!r}")
        torch_dtype = dtype_map[dtype_name]

        cuda_ok = torch.cuda.is_available()
        if not cuda_ok and not self.allow_cpu:
            raise RuntimeError("CUDA GPU unavailable and allow_cpu is False")

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        index_path = self.model_dir / "model.safetensors.index.json"
        if cuda_ok:
            free_bytes, total_bytes = torch.cuda.mem_get_info(0)
            weight_bytes = 15_500_000_000
            if index_path.exists():
                weight_bytes = _checkpoint_index_total_size(index_path, weight_bytes)
            # The index total can overstate unique payload when tied tensors
            # are represented more than once. Measure unique tensor headers,
            # without loading tensor data, so a nearly-free GPU is not
            # needlessly offloaded.
            actual_weight_bytes = weight_bytes
            with contextlib.suppress(Exception):
                actual_weight_bytes = checkpoint_weight_bytes_from_metadata(self.model_dir)
            require_full_gpu = os.environ.get("CELLGEMMA_REQUIRE_FULL_GPU", "").strip().lower() in ("1", "true", "yes")
            if require_full_gpu and free_bytes < actual_weight_bytes + int(2.5 * 1024**3):
                raise RuntimeError(
                    f"CELLGEMMA_REQUIRE_FULL_GPU set but only {free_bytes // 1024**2}MiB VRAM free; "
                    f"need >= {(actual_weight_bytes + int(2.5 * 1024**3)) // 1024**2}MiB for full residency. "
                    "Free the GPU or unset the variable (partial CPU offload silently degrades decode ~5x)."
                )
            if free_bytes >= actual_weight_bytes + int(2.5 * 1024**3) and dtype_name in ("bfloat16", "float16"):
                self.model = AutoModelForCausalLM.from_pretrained(
                    str(self.model_dir),
                    dtype=torch_dtype,
                    low_cpu_mem_usage=True,
                    local_files_only=True,
                )
                if self.model.device.type != "cuda":
                    self.model = self.model.to("cuda:0")
                self.device_strategy = f"cuda:0 (free_vram_mb={free_bytes // 1024**2})"
            else:
                gpu_budget_gib = max(1, int(free_bytes // 1024**3) - 2)
                self.model = AutoModelForCausalLM.from_pretrained(
                    str(self.model_dir),
                    dtype=torch_dtype,
                    device_map="auto",
                    max_memory={0: f"{gpu_budget_gib}GiB", "cpu": "48GiB"},
                    low_cpu_mem_usage=True,
                    local_files_only=True,
                )
                self.device_strategy = f"device_map=auto (gpu_budget={gpu_budget_gib}GiB of {total_bytes // 1024**2}MiB)"
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                str(self.model_dir),
                dtype=torch_dtype,
                low_cpu_mem_usage=True,
                local_files_only=True,
            )
            self.device_strategy = "cpu"
        self.model.eval()
        self.dtype_name = dtype_name
        device_map = getattr(self.model, "hf_device_map", None)
        if device_map:
            devices = sorted({str(v) for v in device_map.values()})
            self.device_strategy += f" [devices: {', '.join(devices)}]"

    def get_decoder_assets(self, dataset: str) -> DecoderAssets:
        if not isinstance(dataset, str):
            raise TypeError(f"dataset must be a string, got {type(dataset).__name__}")
        ds = dataset.strip().lower()
        if not ds:
            raise ValueError("dataset must be a non-empty string")
        if ds not in self._decoder_cache:
            self._decoder_cache[ds] = load_decoder_assets(ds, self.model_dir)
        return self._decoder_cache[ds]

    def get_kg_sentences(self) -> dict[str, str]:
        if self._kg_sentences is None:
            self._kg_sentences = load_kg_sentences(self.model_dir)
        return self._kg_sentences

    def _get_compiled_constraint(
        self,
        *,
        dataset: str,
        allowed_genes: Sequence[str],
        prevent_duplicate_genes: bool,
        logits_vocab_size: int,
    ) -> CompiledResidualMaskSet:
        if not isinstance(dataset, str):
            raise TypeError(f"dataset must be a string, got {type(dataset).__name__}")
        ds = dataset.strip().lower()
        if not ds:
            raise ValueError("dataset must be a non-empty string")
        if isinstance(allowed_genes, (str, bytes)) or not isinstance(
            allowed_genes, (list, tuple, set, frozenset)
        ):
            raise TypeError(
                "allowed_genes must be a sequence of strings, got "
                f"{type(allowed_genes).__name__}"
            )
        for i, gene in enumerate(allowed_genes):
            if not isinstance(gene, str):
                raise TypeError(
                    f"allowed_genes[{i}] must be a string, got {type(gene).__name__}"
                )
            if not gene.strip():
                raise ValueError(f"allowed_genes[{i}] must be non-empty")
        key = (ds, bool(prevent_duplicate_genes), canonical_digest(sorted(allowed_genes)))
        cached = self._compiled_cache.get(key)
        if cached is None or cached.logits_vocab_size != logits_vocab_size:
            cached = compile_residual_mask_set(
                self.tokenizer,
                allowed_genes,
                logits_vocab_size=logits_vocab_size,
                prevent_duplicate_genes=prevent_duplicate_genes,
                tokenizer_identity=f"huggingface:{self.model_dir.name}",
            )
            self._compiled_cache[key] = cached
        return cached

    def generate_raw_batch(
        self,
        turn_wrapped_prompt: str,
        *,
        allowed_genes: Sequence[str],
        dataset: str,
        config: RunConfig | None = None,
    ) -> list[dict[str, Any]]:
        """Run single or multi-sample batched Stage-1 generation with optional FSM mask."""
        if not isinstance(turn_wrapped_prompt, str):
            raise TypeError(
                f"turn_wrapped_prompt must be a string, got {type(turn_wrapped_prompt).__name__}"
            )
        if config is not None and not isinstance(config, RunConfig):
            raise TypeError(f"config must be a RunConfig or None, got {type(config).__name__}")
        if not isinstance(dataset, str):
            raise TypeError(f"dataset must be a string, got {type(dataset).__name__}")
        if not dataset.strip():
            raise ValueError("dataset must be a non-empty string")
        if isinstance(allowed_genes, (str, bytes)) or not isinstance(
            allowed_genes, (list, tuple, set, frozenset)
        ):
            raise TypeError(
                "allowed_genes must be a sequence of strings, got "
                f"{type(allowed_genes).__name__}"
            )
        for i, gene in enumerate(allowed_genes):
            if not isinstance(gene, str):
                raise TypeError(
                    f"allowed_genes[{i}] must be a string, got {type(gene).__name__}"
                )
            if not gene.strip():
                raise ValueError(f"allowed_genes[{i}] must be non-empty")
        cfg = config or RunConfig()
        self.ensure_loaded(cfg.dtype)
        from transformers import LogitsProcessorList

        if not (cfg.do_sample and cfg.temperature > 0.0) and cfg.num_return_sequences > 1:
            raise ValueError("num_return_sequences > 1 requires do_sample=True and temperature > 0")

        enc = self.tokenizer(turn_wrapped_prompt, return_tensors="pt", add_special_tokens=False)
        first_param = next(self.model.parameters())
        input_ids = enc["input_ids"].to(first_param.device)
        attention_mask = enc["attention_mask"].to(first_param.device)
        prompt_len = int(input_ids.shape[1])

        cfg_vocab = getattr(self.model.config, "vocab_size", None) or getattr(self.tokenizer, "vocab_size", None)
        logits_vocab_size = int(cfg_vocab if cfg_vocab is not None else len(self.tokenizer))
        compiled = self._get_compiled_constraint(
            dataset=dataset,
            allowed_genes=allowed_genes,
            prevent_duplicate_genes=cfg.prevent_duplicate_genes,
            logits_vocab_size=logits_vocab_size,
        )
        processor = ConstrainedStepProcessor(
            prompt_len=prompt_len,
            tokenizer=self.tokenizer,
            apply_constraint=cfg.constrained,
            compiled=compiled,
            top_logprobs_k=cfg.top_logprobs_k,
            record_mask_hashes=False,
            gpu_static_cache=self._gpu_static_cache,
            collect_telemetry=cfg.collect_telemetry,
        )
        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": cfg.max_new_tokens,
            "num_return_sequences": cfg.num_return_sequences,
            "eos_token_id": sorted(compiled.stop_ids),
            "pad_token_id": self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0,
            "logits_processor": LogitsProcessorList([processor]),
            "use_cache": True,
        }
        if cfg.do_sample and cfg.temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = cfg.temperature
            torch.manual_seed(int(cfg.seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(cfg.seed))
        else:
            gen_kwargs["do_sample"] = False
            gen_kwargs["temperature"] = None
            gen_kwargs["top_p"] = None
            gen_kwargs["top_k"] = None

        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = self.model.generate(**gen_kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0

        raw_gen_rows: list[list[int]] = []
        raw_texts: list[str] = []
        stopped_flags: list[bool] = []
        for b in range(int(out_ids.shape[0])):
            row_ids = _trim_at_stop_tokens(out_ids[b, prompt_len:].tolist(), compiled.stop_ids)
            stopped_flags.append(bool(row_ids and row_ids[-1] in compiled.stop_ids))
            decode_ids = [tid for tid in row_ids if tid not in compiled.stop_ids]
            raw_gen_rows.append(row_ids)
            raw_texts.append(str(self.tokenizer.decode(decode_ids, skip_special_tokens=False)).strip())

        tels = processor.finalize_batch(
            raw_gen_rows,
            raw_texts=raw_texts,
            allowed_genes_set=frozenset(allowed_genes),
        )
        return [
            {
                "raw_text": raw_texts[b],
                "telemetry": {
                    **tels[b],
                    "candidate_index": b,
                    "generated_tokens": len(raw_gen_rows[b]),
                    "stopped_by_eos": stopped_flags[b],
                    "wall_time_s": round(wall_s, 4),
                },
            }
            for b in range(len(raw_gen_rows))
        ]

    def predict_batch(
        self,
        control: ControlCellState,
        perturbation: AnyPerturbation,
        *,
        config: RunConfig | None = None,
        effective_len_floor: int | None = None,
    ) -> list[PredictionBundle]:
        """Run batched FSM-constrained Stage-1 generation + Stage-2 reconstruction."""
        # Validate effective_len_floor upfront (as predict_wiener does) so
        # malformed values fail before asset loading/generation rather than
        # only inside reconstruct_expression after candidates are generated.
        if effective_len_floor is not None:
            effective_len_floor = _require_nonnegative_int(
                effective_len_floor, "effective_len_floor"
            )
        if not isinstance(control, ControlCellState):
            raise TypeError(
                f"control must be a ControlCellState, got {type(control).__name__}"
            )
        if not isinstance(
            perturbation,
            (
                GeneticPerturbation,
                CombinatorialPerturbation,
                SmallMoleculePerturbation,
                ClinicalPerturbation,
            ),
        ):
            raise TypeError(
                "perturbation must be a SmallMoleculePerturbation, GeneticPerturbation, "
                "ClinicalPerturbation, or CombinatorialPerturbation, got "
                f"{type(perturbation).__name__}"
            )
        if config is not None and not isinstance(config, RunConfig):
            raise TypeError(f"config must be a RunConfig or None, got {type(config).__name__}")
        cfg = config or RunConfig()
        assets = self.get_decoder_assets(control.dataset)
        kg = self.get_kg_sentences()
        bundle = build_prompt(control, perturbation, assets.mean_deltas, kg_sentences=kg)
        raw_cands = self.generate_raw_batch(
            bundle.turn_wrapped_prompt,
            allowed_genes=control.genes,
            dataset=control.dataset,
            config=cfg,
        )
        out: list[PredictionBundle] = []
        for cand in raw_cands:
            recon = reconstruct_expression(
                cand["raw_text"],
                control,
                bundle,
                assets,
                effective_len_floor=effective_len_floor,
            )
            out.append(
                PredictionBundle(
                    prediction_id=f"cgp_{uuid.uuid4().hex[:8]}",
                    control=control,
                    perturbation=perturbation.to_jsonable(),
                    prompt_bundle=bundle,
                    raw_text=cand["raw_text"],
                    reconstruction=recon,
                    telemetry=cand["telemetry"],
                )
            )
        return out

    def predict_wiener(
        self,
        control: ControlCellState,
        perturbation: AnyPerturbation,
        *,
        k: int = 4,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        seed: int = 42,
        dtype: str = "bfloat16",
        effective_len_floor: int = 550,
        residual_weight: float = 0.5,
        wiener_tau: float = 1.0,
        knockdown_remaining_fraction: float | None = None,
    ) -> WienerEnsembleResult:
        """One-call zero-fit CellGemma+ pipeline: batched K-sample FSM + floor550 + Wiener."""
        # Validate the downstream Wiener/length scalars upfront so malformed
        # values fail before asset loading and batched generation; the
        # generation scalars are enforced by RunConfig below.
        if effective_len_floor is not None:
            effective_len_floor = _require_nonnegative_int(
                effective_len_floor, "effective_len_floor"
            )
        residual_weight = _require_finite_real(residual_weight, "residual_weight")
        wiener_tau = _require_finite_real(wiener_tau, "wiener_tau")
        if knockdown_remaining_fraction is not None:
            knockdown_remaining_fraction = _require_finite_real(
                knockdown_remaining_fraction, "knockdown_remaining_fraction"
            )
            if not (0.0 <= knockdown_remaining_fraction <= 1.0):
                raise ValueError(
                    "knockdown_remaining_fraction must be in [0, 1], got "
                    f"{knockdown_remaining_fraction!r}"
                )
        preds = self.predict_batch(
            control,
            perturbation,
            config=RunConfig(
                temperature=temperature,
                do_sample=True,
                max_new_tokens=max_new_tokens,
                seed=seed,
                constrained=True,
                prevent_duplicate_genes=True,
                dtype=dtype,
                num_return_sequences=k,
            ),
            effective_len_floor=effective_len_floor,
        )
        kd_gene = None
        if getattr(perturbation, "mode", None) == "knockdown" and knockdown_remaining_fraction is not None:
            kd_gene = getattr(perturbation, "gene_symbol", None)
        return reconstruct_wiener_ensemble(
            preds,
            residual_weight=residual_weight,
            mean_shift_weight=1.0,
            wiener_tau=wiener_tau,
            knockdown_target_gene=kd_gene,
            knockdown_remaining_fraction=knockdown_remaining_fraction,
        )
