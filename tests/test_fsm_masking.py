from __future__ import annotations

from typing import Dict, List

import torch

from cellgemma_plus import (
    ConstrainedStepProcessor,
    HAS_VERIFIER_STANDARD,
    apply_packed_token_mask_inplace,
    compile_residual_mask_set,
)
from cellgemma_plus.fsm import _fallback_apply_packed_token_mask_inplace


class _ToyTokenizer:
    def __init__(self, genes: List[str]) -> None:
        self.vocab: Dict[str, int] = {
            "<pad>": 0,
            "<eos>": 1,
            "<turn|>": 2,
            "+": 3,
            "-": 4,
            " +": 5,
            " -": 6,
            " ": 7,
            "OOD": 8,
            "<unk>": 9,
        }
        next_id = 10
        for g in genes:
            self.vocab[g] = next_id
            next_id += 1
        self.inv = {v: k for k, v in self.vocab.items()}
        self.eos_token_id = 1
        self.bos_token_id = None
        self.pad_token_id = 0
        self.unk_token_id = 9
        self.vocab_size = len(self.vocab)

    def get_vocab(self) -> Dict[str, int]:
        return dict(self.vocab)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.vocab.get(tok, self.unk_token_id)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if text in self.vocab:
            return [self.vocab[text]]
        return [self.unk_token_id]

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return "".join(self.inv.get(int(i), "") for i in ids)


def test_fsm_vetoes_duplicates_contradictions_and_ood() -> None:
    tok = _ToyTokenizer(["G1", "G2"])
    compiled = compile_residual_mask_set(tok, ["G1", "G2"], prevent_duplicate_genes=True)
    proc = ConstrainedStepProcessor(prompt_len=1, tokenizer=tok, apply_constraint=True, compiled=compiled)

    # Start state: model proposes OOD token 8 -> must be masked out and veto recorded.
    scores = torch.zeros((1, compiled.logits_vocab_size), dtype=torch.float32)
    scores[0, 8] = 50.0
    scores[0, 5] = 5.0  # " +"
    out = proc(torch.tensor([[99]]), scores)
    assert out[0, 8] == float("-inf")
    assert torch.isfinite(out[0, 5])
    assert proc.vetoed_top1_steps_by_row[0] == 1

    # After "+G1 ", model tries to emit G1 again -> masked out in EXPECT_GENE state!
    scores2 = torch.zeros((1, compiled.logits_vocab_size), dtype=torch.float32)
    scores2[0, 10] = 50.0  # G1 already used
    scores2[0, 11] = 2.0   # G2 allowed
    out2 = proc(torch.tensor([[99, 5, 10, 6]]), scores2)
    assert out2[0, 10] == float("-inf")
    assert torch.isfinite(out2[0, 11])
    assert proc.vetoed_top1_steps_by_row[0] == 2


def test_batched_asymmetric_early_stop_with_padding() -> None:
    tok = _ToyTokenizer(["G1", "G2"])
    compiled = compile_residual_mask_set(tok, ["G1", "G2"], prevent_duplicate_genes=True)
    proc = ConstrainedStepProcessor(prompt_len=1, tokenizer=tok, apply_constraint=True, compiled=compiled)

    # Step 0
    s0 = torch.zeros((2, compiled.logits_vocab_size), dtype=torch.float32)
    s0[:, 5] = 4.0  # " +"
    proc(torch.tensor([[99], [99]]), s0)
    # Step 1
    s1 = torch.zeros((2, compiled.logits_vocab_size), dtype=torch.float32)
    s1[:, 10] = 4.0  # "G1"
    proc(torch.tensor([[99, 5], [99, 5]]), s1)
    # Step 2: row 0 stops with EOS=1; row 1 asks for " -"
    s2 = torch.zeros((2, compiled.logits_vocab_size), dtype=torch.float32)
    s2[0, 1] = 4.0
    s2[1, 6] = 4.0
    proc(torch.tensor([[99, 5, 10], [99, 5, 10]]), s2)
    # Step 3: row 0 receives PAD=0 while row 1 tries duplicate G1=10 (vetoed!) vs G2=11
    s3 = torch.zeros((2, compiled.logits_vocab_size), dtype=torch.float32)
    s3[0, 1] = 4.0
    s3[1, 10] = 10.0
    s3[1, 11] = 5.0
    proc(torch.tensor([[99, 5, 10, 1], [99, 5, 10, 6]]), s3)
    # Step 4: row 0 PAD=0, row 1 EOS=1
    s4 = torch.zeros((2, compiled.logits_vocab_size), dtype=torch.float32)
    s4[0, 1] = 4.0
    s4[1, 1] = 4.0
    proc(torch.tensor([[99, 5, 10, 1, 0], [99, 5, 10, 6, 11]]), s4)

    batch_tel = proc.finalize_batch(
        [[5, 10, 1], [5, 10, 6, 11, 1]],
        raw_texts=["+G1", "+G1 -G2"],
        allowed_genes_set=frozenset({"G1", "G2"}),
    )
    assert batch_tel[0]["constraint_outcome"] == "POST_VALIDATED"
    assert batch_tel[0]["vetoed_top1_steps"] == 0
    assert batch_tel[1]["constraint_outcome"] == "POST_VALIDATED"
    assert batch_tel[1]["vetoed_top1_steps"] == 1


def test_bitmask_fallback_matches_verifier_standard_if_installed() -> None:
    tok = _ToyTokenizer(["G1", "G2"])
    compiled = compile_residual_mask_set(tok, ["G1", "G2"], prevent_duplicate_genes=True)
    logits_fb = torch.ones((2, compiled.logits_vocab_size), dtype=torch.float32)
    counts_fb = _fallback_apply_packed_token_mask_inplace(logits_fb, [compiled.initial_mask, compiled.gene_base_mask])
    assert counts_fb[0] == compiled.initial_allowed_count
    assert counts_fb[1] == compiled.gene_base_allowed_count

    if HAS_VERIFIER_STANDARD:
        logits_vs = torch.ones((2, compiled.logits_vocab_size), dtype=torch.float32)
        counts_vs = apply_packed_token_mask_inplace(logits_vs, [compiled.initial_mask, compiled.gene_base_mask])
        assert counts_fb == counts_vs
        assert torch.equal(logits_fb, logits_vs)


def test_incremental_gpu_processor_matches_stateless_fsm_oracle() -> None:
    from cellgemma_plus.fsm import _fsm_step_state

    tok = _ToyTokenizer(["G1", "G2", "G3"])
    compiled = compile_residual_mask_set(tok, ["G1", "G2", "G3"], prevent_duplicate_genes=True)
    proc = ConstrainedStepProcessor(prompt_len=1, tokenizer=tok, apply_constraint=True, compiled=compiled)

    seq_prefixes = [
        [],
        [5],
        [5, 10],
        [5, 10, 6],
        [5, 10, 6, 11],
        [5, 10, 6, 11, 7],
        [5, 10, 6, 11, 7, 3],
        [5, 10, 6, 11, 7, 3, 12],
        [5, 10, 6, 11, 7, 3, 12, 1],
    ]
    for pref in seq_prefixes:
        inp = torch.tensor([[99] + pref], dtype=torch.long)
        scores_inc = torch.ones((1, compiled.logits_vocab_size), dtype=torch.float32)
        out_inc = proc(inp, scores_inc)

        state, seen = _fsm_step_state(pref, compiled)
        mask_bytes, _, _, _ = proc._mask_for_state_bytes(state, seen)
        scores_ref = torch.ones((1, compiled.logits_vocab_size), dtype=torch.float32)
        _fallback_apply_packed_token_mask_inplace(scores_ref, mask_bytes)
        assert torch.equal(out_inc, scores_ref)


def test_exhausted_panel_forces_stop_only_in_sep_or_stop() -> None:
    from cellgemma_plus.fsm import _STATE_EXPECT_SEP_OR_STOP, _fsm_step_state

    tok = _ToyTokenizer(["G1", "G2"])
    compiled = compile_residual_mask_set(tok, ["G1", "G2"], prevent_duplicate_genes=True)
    proc = ConstrainedStepProcessor(prompt_len=1, tokenizer=tok, apply_constraint=True, compiled=compiled)

    # Walk step-by-step through "+G1 -G2" so every prefix is observed cleanly.
    seq = [5, 10, 6, 11]
    for step_idx in range(len(seq)):
        s_step = torch.zeros((1, compiled.logits_vocab_size), dtype=torch.float32)
        s_step[0, seq[step_idx]] = 4.0
        proc(torch.tensor([[99] + seq[:step_idx]]), s_step)

    state, seen = _fsm_step_state(seq, compiled)
    assert state == _STATE_EXPECT_SEP_OR_STOP
    assert len(seen) == compiled.gene_base_allowed_count

    mask_bytes, allowed_cnt, accepting, stopped = proc._mask_for_state_bytes(state, seen)
    assert mask_bytes == compiled.stop_only_mask
    assert allowed_cnt == compiled.stop_only_allowed_count
    assert accepting is True and stopped is False

    scores = torch.zeros((1, compiled.logits_vocab_size), dtype=torch.float32)
    scores[0, 5] = 50.0  # " +" delimiter must now be vetoed
    scores[0, 6] = 45.0  # " -" delimiter must now be vetoed
    scores[0, 7] = 40.0  # " " delimiter must now be vetoed
    scores[0, 1] = 1.0   # <eos>
    scores[0, 2] = 1.5   # <turn|>
    out = proc(torch.tensor([[99] + seq]), scores)
    assert out[0, 5] == float("-inf")
    assert out[0, 6] == float("-inf")
    assert out[0, 7] == float("-inf")
    assert torch.isfinite(out[0, 1]) and torch.isfinite(out[0, 2])
    assert proc.vetoed_top1_steps_by_row[0] == 1

    # Emit EOS=1 next and finalize cleanly as POST_VALIDATED
    s_end = torch.zeros((1, compiled.logits_vocab_size), dtype=torch.float32)
    s_end[0, 1] = 5.0
    proc(torch.tensor([[99] + seq + [1]]), s_end)
    tel = proc.finalize_batch(
        [seq + [1]],
        raw_texts=["+G1 -G2"],
        allowed_genes_set=frozenset({"G1", "G2"}),
    )
    assert tel[0]["constraint_outcome"] == "POST_VALIDATED"


def test_fallback_mask_uses_torch_frombuffer_vectorized(monkeypatch) -> None:
    tok = _ToyTokenizer(["G1", "G2"])
    compiled = compile_residual_mask_set(tok, ["G1", "G2"], prevent_duplicate_genes=True)
    orig_frombuffer = torch.frombuffer
    calls = 0

    def spy_frombuffer(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_frombuffer(*args, **kwargs)

    monkeypatch.setattr(torch, "frombuffer", spy_frombuffer)
    logits = torch.ones((2, compiled.logits_vocab_size), dtype=torch.float32)
    counts = _fallback_apply_packed_token_mask_inplace(logits, [compiled.initial_mask, compiled.gene_base_mask])
    assert calls >= 1
    assert counts == (compiled.initial_allowed_count, compiled.gene_base_allowed_count)
    assert torch.isfinite(logits[0, 1]) and logits[0, 10] == float("-inf")
    assert torch.isfinite(logits[1, 10]) and logits[1, 5] == float("-inf")


def test_pyproject_pins_transformers_456_for_dtype_kwarg() -> None:
    import tomllib
    from pathlib import Path

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    meta = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    hf_deps = meta["project"]["optional-dependencies"]["hf"]
    t_spec = [d for d in hf_deps if d.startswith("transformers")]
    assert len(t_spec) == 1
    assert ">=4.56" in t_spec[0]
