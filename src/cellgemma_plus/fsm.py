"""Finite-state grammar bitmasking, O(1)-VRAM telemetry, and batched HF inference."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .assets import (
    build_prompt,
    default_model_source,
    load_decoder_assets,
    load_kg_sentences,
    reconstruct_expression,
    reconstruct_from_contrastive_logits,
    reconstruct_wiener_ensemble,
    resolve_model_dir,
    sha256_file,
)
from .types import (
    AnyPerturbation,
    ControlCellState,
    DecoderAssets,
    PredictionBundle,
    RunConfig,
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


class MaskCompilationError(RuntimeError):
    """Raised when a tokenizer cannot cleanly represent the required residual alphabet."""


FSM_VERSION = "0.1.0"
_RESIDUAL_TOKEN_RE = re.compile(r"^[+-][A-Za-z0-9._-]+$")

_STATE_INITIAL = "INITIAL"
_STATE_EXPECT_GENE = "EXPECT_GENE"
_STATE_EXPECT_BARE_SIGN = "EXPECT_BARE_SIGN"
_STATE_EXPECT_SEP_OR_STOP = "EXPECT_SEP_OR_STOP"
_STATE_STOPPED = "STOPPED"


def canonical_digest(payload: Any) -> str:
    """Return deterministic SHA-256 hex digest of a canonical JSON value."""
    if HAS_VERIFIER_STANDARD:
        return str(_vstd_canonical_digest(payload))
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _fallback_apply_packed_token_mask_inplace(
    logits: torch.Tensor,
    packed_masks: bytes | Sequence[bytes],
) -> Tuple[int, ...]:
    """Set disallowed logits to ``-inf`` using pure eager PyTorch operations."""
    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a torch.Tensor")
    if not logits.is_floating_point():
        raise TypeError("logits must use a floating-point dtype")
    if logits.ndim not in (1, 2):
        raise ValueError("logits must have shape [vocabulary] or [batch, vocabulary]")

    rows = logits.unsqueeze(0) if logits.ndim == 1 else logits
    masks = [packed_masks] if isinstance(packed_masks, bytes) else list(packed_masks)
    if len(masks) != rows.shape[0]:
        raise ValueError(f"received {len(masks)} masks for batch size {rows.shape[0]}")

    vocab_size = int(rows.shape[1])
    expected_bytes = (vocab_size + 7) // 8
    token_ids = torch.arange(vocab_size, dtype=torch.long, device=rows.device)
    byte_idx = token_ids // 8
    bit_shift = token_ids % 8

    buf = bytearray(len(masks) * expected_bytes)
    for row_index, packed_mask in enumerate(masks):
        if len(packed_mask) < expected_bytes:
            raise ValueError(
                f"packed mask has {len(packed_mask)} bytes; vocab_size={vocab_size} needs {expected_bytes}"
            )
        start = row_index * expected_bytes
        buf[start : start + expected_bytes] = packed_mask[:expected_bytes]

    packed_batch = torch.frombuffer(buf, dtype=torch.uint8).view(len(masks), expected_bytes).to(rows.device)
    allowed_mask = ((packed_batch[:, byte_idx] >> bit_shift) & 1).bool()
    rows.masked_fill_(~allowed_mask, float("-inf"))
    return tuple(int(c) for c in allowed_mask.sum(dim=1).tolist())


def apply_packed_token_mask_inplace(
    logits: torch.Tensor,
    packed_masks: bytes | Sequence[bytes],
) -> Tuple[int, ...]:
    """Apply packed token bitmask in-place, delegating to verifier-standard when installed."""
    if _vstd_apply_packed_token_mask_inplace is not None:
        return tuple(_vstd_apply_packed_token_mask_inplace(logits, packed_masks))
    return _fallback_apply_packed_token_mask_inplace(logits, packed_masks)


def _pack_allowed_ids(allowed_ids: Iterable[int], vocab_size: int) -> Tuple[bytes, int]:
    """Pack allowed token IDs into a little-endian bitmask of length ``ceil(vocab_size / 8)``."""
    n_bytes = (vocab_size + 7) // 8
    buf = bytearray(n_bytes)
    unique_ids: Set[int] = set()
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


def _single_token_id(tokenizer: Any, text: str) -> Optional[int]:
    ids = list(tokenizer.encode(text, add_special_tokens=False))
    if len(ids) != 1:
        return None
    tid = int(ids[0])
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if unk_id is not None and tid == int(unk_id):
        return None
    return tid


def compute_tokenizer_digest(tokenizer: Any) -> Tuple[int, str]:
    """Compute a deterministic digest of the tokenizer vocabulary mapping."""
    vocab_fn = getattr(tokenizer, "get_vocab", None)
    if callable(vocab_fn):
        vocab = vocab_fn()
        tok_vocab_size = int(max(len(vocab), getattr(tokenizer, "vocab_size", len(vocab))))
        payload = {
            "vocab_size": tok_vocab_size,
            "eos_token_id": getattr(tokenizer, "eos_token_id", None),
            "bos_token_id": getattr(tokenizer, "bos_token_id", None),
            "pad_token_id": getattr(tokenizer, "pad_token_id", None),
            "items": sorted((str(k), int(v)) for k, v in vocab.items()),
        }
        return tok_vocab_size, canonical_digest(payload)

    tok_vocab_size = int(getattr(tokenizer, "vocab_size", 0))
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
    unmapped_genes: Tuple[str, ...]
    stop_ids: frozenset[int]
    bare_sign_ids: frozenset[int]
    spaced_sign_ids: frozenset[int]
    space_ids: frozenset[int]
    gene_tid_to_symbol: Dict[int, str]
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
    logits_vocab_size: Optional[int] = None,
    prevent_duplicate_genes: bool = True,
    tokenizer_identity: str = "google/cellgemma-e4b",
) -> CompiledResidualMaskSet:
    """Compile pre-packed bitmasks directly from a Hugging Face or duck-typed tokenizer."""
    tok_vocab_size, tok_digest = compute_tokenizer_digest(tokenizer)
    vocab_size = int(logits_vocab_size if logits_vocab_size is not None else tok_vocab_size)
    if vocab_size < tok_vocab_size:
        raise MaskCompilationError(f"logits_vocab_size={vocab_size} < tokenizer vocab_size={tok_vocab_size}")

    unk_id = getattr(tokenizer, "unk_token_id", None)
    stop_candidates: Set[int] = set()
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

    spaced_sign_candidates: Set[int] = set()
    for sym in (" +", " -"):
        tid = _single_token_id(tokenizer, sym)
        if tid is not None:
            spaced_sign_candidates.add(tid)
    spaced_sign_ids = frozenset(spaced_sign_candidates)

    space_candidates: Set[int] = set()
    space_tid = _single_token_id(tokenizer, " ")
    if space_tid is not None:
        space_candidates.add(space_tid)
    space_ids = frozenset(space_candidates)
    if not spaced_sign_ids and not space_ids:
        raise MaskCompilationError("Tokenizer provides neither ' +'/' -' nor ' ' delimiter tokens")

    gene_tid_to_symbol: Dict[int, str] = {}
    unmapped_genes: List[str] = []
    sorted_genes = sorted({str(g).strip().upper() for g in allowed_genes if str(g).strip()})
    for gene in sorted_genes:
        tid = _single_token_id(tokenizer, gene)
        if tid is None or tid >= vocab_size:
            unmapped_genes.append(gene)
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
) -> Dict[str, Any]:
    """Verify decoded Stage-1 text format, panel membership, and symbol uniqueness."""
    output_digest = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    tokens = [tok for tok in raw_text.strip().split() if tok]
    seen_genes: Set[str] = set()
    failures: List[str] = []
    for idx, tok in enumerate(tokens):
        if not _RESIDUAL_TOKEN_RE.match(tok):
            failures.append(f"malformed@{idx}:{tok}")
            continue
        gene = tok[1:].upper()
        if gene not in allowed_genes_set:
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
    seen_gene_ids: Set[int],
    new_tokens: Sequence[int],
    compiled: CompiledResidualMaskSet,
    *,
    pad_token_id: Optional[int] = None,
    on_new_gene: Optional[Any] = None,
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
    pad_token_id: Optional[int] = None,
) -> Tuple[str, Set[int]]:
    """Derive current FSM state and seen gene token IDs deterministically from prefix."""
    seen_gene_ids: Set[int] = set()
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
        compiled: Optional[CompiledResidualMaskSet] = None,
        top_logprobs_k: int = 5,
        record_mask_hashes: bool = False,
        gpu_static_cache: Optional[Dict[Tuple[str, str], Dict[str, torch.Tensor]]] = None,
    ) -> None:
        if apply_constraint and compiled is None:
            raise ValueError("compiled mask set is required when apply_constraint=True")
        self.prompt_len = int(prompt_len)
        self.tokenizer = tokenizer
        self.apply_constraint = bool(apply_constraint)
        self.compiled = compiled
        self.top_logprobs_k = max(1, int(top_logprobs_k))
        self.record_mask_hashes = bool(record_mask_hashes)
        self._gpu_static_cache = gpu_static_cache if gpu_static_cache is not None else {}
        self.pad_token_id: Optional[int] = getattr(tokenizer, "pad_token_id", None)

        self._batch_size: int = 0
        self.mask_observations_by_row: List[List[Dict[str, Any]]] = []
        self._observed_prefixes_by_row: List[Set[int]] = []
        self.vetoed_top1_steps_by_row: List[int] = []
        self.vetoed_top1_examples_by_row: List[List[Dict[str, Any]]] = []

        self._prev_log_probs_rows: Optional[torch.Tensor] = None
        self._pending_step_meta_by_row: List[Optional[Dict[str, Any]]] = []
        self.step_records_by_row: List[List[Dict[str, Any]]] = []

        self._row_states: List[str] = []
        self._row_seen_sets: List[Set[int]] = []
        self._row_processed_lens: List[int] = []
        self._row_gene_masks: Optional[torch.Tensor] = None
        self._batch_allowed_buf: Optional[torch.Tensor] = None
        self._gpu_masks_device: Optional[torch.device] = None
        self._gpu_masks: Optional[Dict[str, torch.Tensor]] = None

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

    def _ensure_gpu_masks(self, batch_size: int, vocab_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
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
        gene_base_mask: Optional[torch.Tensor],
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

    def _mask_for_state_bytes(self, state: str, seen_gene_ids: Set[int]) -> Tuple[bytes, int, bool, bool]:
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

            cur_lens: List[int] = []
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
    ) -> Dict[str, Any]:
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

        gene_logprobs: Dict[str, float] = {}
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

        telemetry: Dict[str, Any] = {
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
    ) -> List[Dict[str, Any]]:
        """Finalize every row in a generated batch symmetrically."""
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


def _trim_at_stop_tokens(generated_ids: Sequence[int], stop_ids: frozenset[int]) -> List[int]:
    out: List[int] = []
    for tid in generated_ids:
        val = int(tid)
        out.append(val)
        if val in stop_ids:
            break
    return out


class CellGemmaPlusEngine:
    """Standalone GPU/CPU inference engine combining FSM, Stage-2, Wiener, and 0gen logit readout."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        dtype: str = "bfloat16",
        allow_cpu: bool = False,
        quantize_4bit: bool = False,
        lora_dir: str | Path | None = None,
    ) -> None:
        self.model_source = model_dir if model_dir is not None else default_model_source()
        self.model_dir = resolve_model_dir(self.model_source)
        self.dtype_name = dtype
        self.allow_cpu = allow_cpu
        self.quantize_4bit = bool(quantize_4bit)
        self.lora_dir: Optional[Path] = Path(lora_dir).expanduser() if lora_dir is not None else None
        self.learned_residual_scale: Optional[float] = None
        self.tokenizer: Any = None
        self.model: Any = None
        self.device_strategy: str = "unloaded"
        self._compiled_cache: Dict[Tuple[str, bool, str], CompiledResidualMaskSet] = {}
        self._gpu_static_cache: Dict[Tuple[str, str], Dict[str, torch.Tensor]] = {}
        self._decoder_cache: Dict[str, DecoderAssets] = {}
        self._kg_sentences: Optional[Dict[str, str]] = None
        self._gene_token_map_cache: Dict[Tuple[int, str], Tuple[List[int], List[int]]] = {}

    def ensure_loaded(self, requested_dtype: Optional[str] = None) -> None:
        dtype_name = requested_dtype or self.dtype_name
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
        if self.quantize_4bit and not cuda_ok:
            raise RuntimeError("quantize_4bit=True requires a CUDA GPU")

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        index_path = self.model_dir / "model.safetensors.index.json"
        if self.quantize_4bit:
            from transformers import BitsAndBytesConfig

            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_use_double_quant=True,
                llm_int8_skip_modules=[
                    "lm_head",
                    "embed_tokens",
                    "per_layer_model_projection",
                    "embed_tokens_per_layer",
                ],
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                str(self.model_dir),
                quantization_config=qcfg,
                device_map="auto",
                local_files_only=True,
            )
            self.device_strategy = "cuda:0 (4bit-nf4)"
        elif cuda_ok:
            free_bytes, total_bytes = torch.cuda.mem_get_info(0)
            weight_bytes = 15_500_000_000
            if index_path.exists():
                weight_bytes = int(json.loads(index_path.read_text(encoding="utf-8")).get("metadata", {}).get("total_size", weight_bytes))
            if free_bytes >= weight_bytes + int(2.5 * 1024**3) and dtype_name in ("bfloat16", "float16"):
                self.model = AutoModelForCausalLM.from_pretrained(
                    str(self.model_dir),
                    dtype=torch_dtype,
                    low_cpu_mem_usage=True,
                    local_files_only=True,
                ).to("cuda:0")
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

        if self.lora_dir is not None:
            resolved_lora = self.lora_dir
            if not (resolved_lora / "adapter_config.json").exists() and (resolved_lora / "best_lora" / "adapter_config.json").exists():
                resolved_lora = resolved_lora / "best_lora"
            if not (resolved_lora / "adapter_config.json").exists():
                raise FileNotFoundError(f"PEFT adapter_config.json not found in {self.lora_dir}")
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, str(resolved_lora))
            meta_candidates = [resolved_lora / "best_meta.pt", resolved_lora.parent / "best_meta.pt"]
            for meta_path in meta_candidates:
                if meta_path.exists():
                    meta = torch.load(str(meta_path), map_location="cpu", weights_only=True)
                    if isinstance(meta, dict) and "log_scale" in meta:
                        ls = meta["log_scale"]
                        val = float(ls.item() if hasattr(ls, "item") else ls)
                        self.learned_residual_scale = float(math.exp(val))
                    break

        self.model.eval()
        self.dtype_name = dtype_name

    def get_decoder_assets(self, dataset: str) -> DecoderAssets:
        ds = str(dataset).strip().lower()
        if ds not in self._decoder_cache:
            self._decoder_cache[ds] = load_decoder_assets(ds, self.model_dir)
        return self._decoder_cache[ds]

    def get_kg_sentences(self) -> Dict[str, str]:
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
        key = (dataset, bool(prevent_duplicate_genes), canonical_digest(sorted(allowed_genes)))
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
        config: Optional[RunConfig] = None,
    ) -> List[Dict[str, Any]]:
        """Run single or multi-sample batched Stage-1 generation with optional FSM mask."""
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
        )
        gen_kwargs: Dict[str, Any] = {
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

        raw_gen_rows: List[List[int]] = []
        raw_texts: List[str] = []
        stopped_flags: List[bool] = []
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

    def _get_trunk_and_lm_head_weight(self) -> Tuple[Any, torch.Tensor]:
        """Resolve inner transformer trunk and tied/untied LM-head weight across HF and PEFT models."""
        assert self.model is not None
        causal = self.model.base_model.model if hasattr(self.model, "base_model") and hasattr(self.model.base_model, "model") else self.model
        trunk = getattr(causal, "model", causal)
        lm_head = causal.get_output_embeddings() if hasattr(causal, "get_output_embeddings") and causal.get_output_embeddings() is not None else getattr(causal, "lm_head", None)
        if lm_head is None or not hasattr(lm_head, "weight"):
            raise RuntimeError("Loaded causal model does not expose lm_head.weight or output embeddings")
        return trunk, lm_head.weight

    def _resolve_single_token_gene_map(self, genes: Sequence[str]) -> Tuple[List[int], List[int]]:
        """Cache single-token vocabulary IDs for every gene symbol in ``genes``."""
        assert self.tokenizer is not None
        vocab_sz = int(getattr(self.tokenizer, "vocab_size", 0) or len(self.tokenizer.get_vocab()))
        key = (vocab_sz, canonical_digest(list(genes)))
        cached = self._gene_token_map_cache.get(key)
        if cached is not None:
            return cached
        gene_positions: List[int] = []
        gene_token_ids: List[int] = []
        for idx, sym in enumerate(genes):
            ids = self.tokenizer.encode(sym, add_special_tokens=False)
            if len(ids) == 1:
                gene_positions.append(idx)
                gene_token_ids.append(int(ids[0]))
        self._gene_token_map_cache[key] = (gene_positions, gene_token_ids)
        return gene_positions, gene_token_ids

    def _resolve_sign_token_ids(self, *, use_spaced_sign: bool = True) -> Tuple[int, int]:
        assert self.tokenizer is not None
        plus_piece = " +" if use_spaced_sign else "+"
        minus_piece = " -" if use_spaced_sign else "-"
        p_ids = self.tokenizer.encode(plus_piece, add_special_tokens=False)
        m_ids = self.tokenizer.encode(minus_piece, add_special_tokens=False)
        if not p_ids or not m_ids:
            raise RuntimeError(f"Could not encode sign pieces {plus_piece!r}/{minus_piece!r}")
        return int(p_ids[-1]), int(m_ids[-1])

    def _build_prompt_for_perturbation(
        self,
        control: ControlCellState,
        perturbation: AnyPerturbation,
        *,
        top_k: int = 300,
        mean_shift_override: Optional[np.ndarray] = None,
    ) -> Tuple[DecoderAssets, Any]:
        assets = self.get_decoder_assets(control.dataset)
        kg = self.get_kg_sentences()
        if mean_shift_override is not None:
            ms_arr = np.asarray(mean_shift_override, dtype=np.float32)
            if ms_arr.shape != (len(control.genes),) or not np.all(np.isfinite(ms_arr)):
                raise ValueError(f"mean_shift_override must be finite with shape ({len(control.genes)},)")
            mean_deltas_map: Mapping[str, float] = {
                g: float(ms_arr[i]) for i, g in enumerate(control.genes)
            }
        else:
            mean_deltas_map = assets.mean_deltas
        bundle = build_prompt(control, perturbation, mean_deltas_map, kg_sentences=kg, top_k=top_k)
        return assets, bundle

    def _score_contrastive_gene_logits(
        self,
        prompt_ids: Sequence[int],
        plus_id: int,
        minus_id: int,
        gene_token_ids: Sequence[int],
        *,
        batch_pairs: bool = True,
    ) -> np.ndarray:
        """Run one contrastive forward pass over ``base+' +'`` and ``base+' -'`` without full-vocab OOM."""
        trunk, lm_head_w = self._get_trunk_and_lm_head_weight()
        first_param = next(self.model.parameters())
        dev = first_param.device
        tids_t = torch.tensor(list(gene_token_ids), dtype=torch.long, device=lm_head_w.device)
        w_sub = lm_head_w[tids_t]
        base_t = torch.tensor(list(prompt_ids), dtype=torch.long, device=dev)
        softcap = float(getattr(getattr(self.model, "config", None), "final_logit_softcapping", 30.0) or 0.0)

        def _forward_last_hidden(ids_batch: torch.Tensor) -> torch.Tensor:
            attn = torch.ones_like(ids_batch, device=dev)
            out = trunk(input_ids=ids_batch, attention_mask=attn, use_cache=False)
            hs = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            return hs[:, -1, :]

        with torch.inference_mode():
            if batch_pairs:
                pair = torch.stack(
                    [
                        torch.cat([base_t, torch.tensor([plus_id], dtype=torch.long, device=dev)]),
                        torch.cat([base_t, torch.tensor([minus_id], dtype=torch.long, device=dev)]),
                    ],
                    dim=0,
                )
                h2 = _forward_last_hidden(pair).to(w_sub.device)
            else:
                hp = _forward_last_hidden(
                    torch.cat([base_t, torch.tensor([plus_id], dtype=torch.long, device=dev)]).unsqueeze(0)
                )
                hm = _forward_last_hidden(
                    torch.cat([base_t, torch.tensor([minus_id], dtype=torch.long, device=dev)]).unsqueeze(0)
                )
                h2 = torch.cat([hp, hm], dim=0).to(w_sub.device)
            raw = F.linear(h2, w_sub).float()
            logits_sc = softcap * torch.tanh(raw / softcap) if softcap > 0.0 else raw
            diff = (logits_sc[0] - logits_sc[1]).detach().cpu().numpy().astype(np.float32)
        return diff

    def extract_prompt_hidden_states(
        self,
        control: ControlCellState,
        perturbation: AnyPerturbation,
        *,
        top_k: int = 300,
        mean_shift_override: Optional[np.ndarray] = None,
        dtype: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Extract final-layer prompt, perturbation-block, and target-gene hidden embeddings."""
        self.ensure_loaded(dtype)
        assert self.tokenizer is not None and self.model is not None
        _, bundle = self._build_prompt_for_perturbation(
            control,
            perturbation,
            top_k=top_k,
            mean_shift_override=mean_shift_override,
        )
        trunk, _ = self._get_trunk_and_lm_head_weight()
        first_param = next(self.model.parameters())
        dev = first_param.device
        text = bundle.turn_wrapped_prompt

        input_ids: List[int]
        pert_positions: List[int] = []
        try:
            enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            input_ids = [int(x) for x in enc["input_ids"]]
            offsets = enc.get("offset_mapping", [])
            pert_start = text.find(bundle.perturbation_block)
            pert_end = pert_start + len(bundle.perturbation_block) if pert_start >= 0 else -1
            if pert_start >= 0 and offsets:
                for i, (s, e) in enumerate(offsets):
                    if e > pert_start and s < pert_end:
                        pert_positions.append(i)
        except Exception:
            input_ids = [int(x) for x in self.tokenizer.encode(text, add_special_tokens=False)]

        if not input_ids:
            raise RuntimeError("Tokenized prompt is empty")

        ids_t = torch.tensor(input_ids, dtype=torch.long, device=dev).unsqueeze(0)
        attn_t = torch.ones_like(ids_t)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = trunk(input_ids=ids_t, attention_mask=attn_t, use_cache=False)
            hs = (out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0])[0].float()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0

        h_last = hs[-1].detach().cpu().numpy().astype(np.float32)
        if pert_positions:
            h_pert = hs[pert_positions].mean(dim=0).detach().cpu().numpy().astype(np.float32)
            pert_span_source = "offset_mapping"
        else:
            tail_n = min(8, len(input_ids))
            h_pert = hs[-tail_n:].mean(dim=0).detach().cpu().numpy().astype(np.float32)
            pert_span_source = "tail_fallback"

        h_target: Optional[np.ndarray] = None
        target_sym = getattr(perturbation, "gene_symbol", None)
        if target_sym:
            t_ids = self.tokenizer.encode(str(target_sym).strip().upper(), add_special_tokens=False)
            if len(t_ids) == 1:
                matches = [idx for idx, tid in enumerate(input_ids) if tid == int(t_ids[0])]
                if matches:
                    h_target = hs[matches].mean(dim=0).detach().cpu().numpy().astype(np.float32)

        return {
            "h_last": h_last,
            "h_pert": h_pert,
            "h_target": h_target if h_target is not None else np.zeros_like(h_last),
            "target_found_in_prompt": h_target is not None,
            "pert_span_source": pert_span_source,
            "prompt_tokens": len(input_ids),
            "wall_time_s": round(wall_s, 4),
            "prompt_bundle": bundle,
        }

    def predict_zero_gen_logits(
        self,
        control: ControlCellState,
        perturbation: AnyPerturbation,
        *,
        top_k: int = 300,
        use_spaced_sign: bool = True,
        residual_scale: Optional[float] = None,
        residual_weight: float = 1.0,
        mean_shift_weight: float = 1.0,
        mean_shift_override: Optional[np.ndarray] = None,
        knockdown_remaining_fraction: Optional[float] = 0.20,
        batch_pairs: bool = True,
        dtype: Optional[str] = None,
    ) -> PredictionBundle:
        """Zero-generation single-pass contrastive logit readout (``z(' +') - z(' -')``)."""
        self.ensure_loaded(dtype)
        assert self.tokenizer is not None and self.model is not None

        _, bundle = self._build_prompt_for_perturbation(
            control,
            perturbation,
            top_k=top_k,
            mean_shift_override=mean_shift_override,
        )
        prompt_ids = list(self.tokenizer.encode(bundle.turn_wrapped_prompt, add_special_tokens=False))
        gene_positions, gene_token_ids = self._resolve_single_token_gene_map(control.genes)
        if not gene_token_ids:
            raise RuntimeError("No single-token genes found in tokenizer vocabulary for contrastive readout")
        plus_id, minus_id = self._resolve_sign_token_ids(use_spaced_sign=use_spaced_sign)

        eff_scale = (
            float(residual_scale)
            if residual_scale is not None
            else float(self.learned_residual_scale if self.learned_residual_scale is not None else 0.015)
        )
        t0 = time.perf_counter()
        diff_sub = self._score_contrastive_gene_logits(
            prompt_ids,
            plus_id,
            minus_id,
            gene_token_ids,
            batch_pairs=batch_pairs,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0

        full_diffs = np.full(len(control.genes), np.nan, dtype=np.float64)
        full_diffs[gene_positions] = diff_sub.astype(np.float64)
        kd_gene = (
            getattr(perturbation, "gene_symbol", None)
            if getattr(perturbation, "mode", None) == "knockdown" and knockdown_remaining_fraction is not None
            else None
        )
        recon = reconstruct_from_contrastive_logits(
            control,
            bundle,
            full_diffs,
            residual_scale=eff_scale,
            residual_weight=residual_weight,
            mean_shift_weight=mean_shift_weight,
            mean_shift_override=mean_shift_override,
            knockdown_target_gene=kd_gene,
            knockdown_remaining_fraction=knockdown_remaining_fraction,
        )
        return PredictionBundle(
            prediction_id=f"cg0g_{uuid.uuid4().hex[:8]}",
            control=control,
            perturbation=perturbation.to_jsonable(),
            prompt_bundle=bundle,
            raw_text="",
            reconstruction=recon,
            telemetry={
                "inference_mode": "zero_gen_contrastive_logits",
                "use_spaced_sign": bool(use_spaced_sign),
                "residual_scale": eff_scale,
                "residual_weight": float(residual_weight),
                "scored_genes": len(gene_positions),
                "total_genes": len(control.genes),
                "prompt_tokens": len(prompt_ids),
                "lora_loaded": self.lora_dir is not None,
                "wall_time_s": round(wall_s, 4),
            },
        )

    def predict_prefix_hybrid(
        self,
        control: ControlCellState,
        perturbation: AnyPerturbation,
        *,
        prefix_tokens: int = 64,
        top_k: int = 300,
        temperature: float = 0.0,
        seed: int = 42,
        use_spaced_sign: bool = True,
        residual_scale: Optional[float] = None,
        tail_weight: float = 1.0,
        effective_len_floor: Optional[int] = 550,
        clamp_residual_sign: bool = True,
        scale_ranks_to_decoder_mean: bool = False,
        prefix_blend_mode: str = "fill_tail",
        mean_shift_override: Optional[np.ndarray] = None,
        knockdown_remaining_fraction: Optional[float] = 0.20,
        batch_pairs: bool = True,
        dtype: Optional[str] = None,
    ) -> PredictionBundle:
        """Fast hybrid decoder: short FSM Stage-1 prefix fused with dense 0gen contrastive logit tail."""
        self.ensure_loaded(dtype)
        assert self.tokenizer is not None and self.model is not None

        assets, bundle = self._build_prompt_for_perturbation(
            control,
            perturbation,
            top_k=top_k,
            mean_shift_override=mean_shift_override,
        )
        cfg = RunConfig(
            temperature=float(temperature),
            do_sample=float(temperature) > 0.0,
            max_new_tokens=max(1, int(prefix_tokens)),
            seed=seed,
            constrained=True,
            prevent_duplicate_genes=True,
            dtype=dtype or self.dtype_name,
            num_return_sequences=1,
        )
        t0 = time.perf_counter()
        raw_cands = self.generate_raw_batch(
            bundle.turn_wrapped_prompt,
            allowed_genes=control.genes,
            dataset=control.dataset,
            config=cfg,
        )
        prefix_cand = raw_cands[0]
        prefix_recon = reconstruct_expression(
            prefix_cand["raw_text"],
            control,
            bundle,
            assets,
            effective_len_floor=effective_len_floor,
            clamp_residual_sign=clamp_residual_sign,
            scale_ranks_to_decoder_mean=scale_ranks_to_decoder_mean,
        )
        prompt_ids = list(self.tokenizer.encode(bundle.turn_wrapped_prompt, add_special_tokens=False))
        gene_positions, gene_token_ids = self._resolve_single_token_gene_map(control.genes)
        if not gene_token_ids:
            raise RuntimeError("No single-token genes found in tokenizer vocabulary for contrastive tail")
        plus_id, minus_id = self._resolve_sign_token_ids(use_spaced_sign=use_spaced_sign)
        eff_scale = (
            float(residual_scale)
            if residual_scale is not None
            else float(self.learned_residual_scale if self.learned_residual_scale is not None else 0.015)
        )
        diff_sub = self._score_contrastive_gene_logits(
            prompt_ids,
            plus_id,
            minus_id,
            gene_token_ids,
            batch_pairs=batch_pairs,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0

        full_diffs = np.full(len(control.genes), np.nan, dtype=np.float64)
        full_diffs[gene_positions] = diff_sub.astype(np.float64)
        kd_gene = (
            getattr(perturbation, "gene_symbol", None)
            if getattr(perturbation, "mode", None) == "knockdown" and knockdown_remaining_fraction is not None
            else None
        )
        recon = reconstruct_from_contrastive_logits(
            control,
            bundle,
            full_diffs,
            residual_scale=eff_scale,
            residual_weight=tail_weight,
            mean_shift_weight=1.0,
            mean_shift_override=mean_shift_override,
            prefix_reconstruction=prefix_recon,
            prefix_blend_mode=prefix_blend_mode,
            knockdown_target_gene=kd_gene,
            knockdown_remaining_fraction=knockdown_remaining_fraction,
        )
        return PredictionBundle(
            prediction_id=f"cghy_{uuid.uuid4().hex[:8]}",
            control=control,
            perturbation=perturbation.to_jsonable(),
            prompt_bundle=bundle,
            raw_text=prefix_cand["raw_text"],
            reconstruction=recon,
            telemetry={
                **prefix_cand["telemetry"],
                "inference_mode": "prefix_hybrid_0gen_tail",
                "prefix_tokens": int(prefix_tokens),
                "prefix_blend_mode": prefix_blend_mode,
                "tail_weight": float(tail_weight),
                "residual_scale": eff_scale,
                "scored_tail_genes": len(gene_positions),
                "hybrid_wall_time_s": round(wall_s, 4),
            },
        )

    def predict_batch(
        self,
        control: ControlCellState,
        perturbation: AnyPerturbation,
        *,
        config: Optional[RunConfig] = None,
        effective_len_floor: Optional[int] = None,
        clamp_residual_sign: bool = False,
        scale_ranks_to_decoder_mean: bool = False,
    ) -> List[PredictionBundle]:
        """Run batched FSM-constrained Stage-1 generation + Stage-2 reconstruction."""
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
        out: List[PredictionBundle] = []
        for cand in raw_cands:
            recon = reconstruct_expression(
                cand["raw_text"],
                control,
                bundle,
                assets,
                effective_len_floor=effective_len_floor,
                clamp_residual_sign=clamp_residual_sign,
                scale_ranks_to_decoder_mean=scale_ranks_to_decoder_mean,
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
        clamp_residual_sign: bool = True,
        scale_ranks_to_decoder_mean: bool = False,
        residual_weight: float = 0.5,
        wiener_tau: float = 1.0,
        knockdown_remaining_fraction: Optional[float] = None,
    ) -> WienerEnsembleResult:
        """One-call zero-fit CellGemma+ pipeline: batched K-sample FSM + floor550 + Stage-2 guard + Wiener."""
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
            clamp_residual_sign=clamp_residual_sign,
            scale_ranks_to_decoder_mean=scale_ranks_to_decoder_mean,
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
