from __future__ import annotations

from pathlib import Path

import pytest
import torch

from cellgemma_plus import (
    ConstrainedStepProcessor,
    HAS_VERIFIER_STANDARD,
    MaskCompilationError,
    RunConfig,
    apply_packed_token_mask_inplace,
    compile_residual_mask_set,
)
from cellgemma_plus.fsm import (
    CellGemmaPlusEngine,
    _fallback_apply_packed_token_mask_inplace,
    checkpoint_weight_bytes_from_metadata,
)


class _ToyTokenizer:
    def __init__(self, genes: list[str]) -> None:
        self.vocab: dict[str, int] = {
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

    def get_vocab(self) -> dict[str, int]:
        return dict(self.vocab)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.vocab.get(tok, self.unk_token_id)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self.vocab:
            return [self.vocab[text]]
        return [self.unk_token_id]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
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


def test_bitmask_fallback_rejects_malformed_masks() -> None:
    # Regression: malformed masks crashed with raw TypeErrors or were silently
    # truncated/sliced, instead of failing with clear messages before mutation.
    logits = torch.ones((2, 16), dtype=torch.float32)
    good = bytes([0xFF, 0x03])
    for bad, exc_type, match in [
        (None, TypeError, "packed_masks must be bytes"),
        (5, TypeError, "packed_masks must be bytes"),
        ("ab", TypeError, "packed_masks must be bytes"),
        ([True, good], TypeError, r"packed_masks\[0\] must be bytes-like"),
        (["ab", good], TypeError, "entries must be integers"),
        ([[255, 3], [255, 999]], ValueError, r"entries must lie in \[0, 255\]"),
        (bytes([255]), ValueError, "received 1 masks for batch size 2"),
        ([bytes([255]), good], ValueError, r"packed_masks\[0\] must have exactly 2 bytes"),
        ([bytes([255, 3, 9]), good], ValueError, r"packed_masks\[0\] must have exactly 2 bytes"),
    ]:
        before = logits.clone()
        with pytest.raises(exc_type, match=match):
            _fallback_apply_packed_token_mask_inplace(logits, bad)
        assert torch.equal(logits, before)

    # Genuine bytes-like and integer-sequence rows still apply.
    counts = _fallback_apply_packed_token_mask_inplace(logits, [bytearray(good), [255, 3]])
    assert counts == (10, 10)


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


@pytest.mark.parametrize(
    "seed", [-1, 2**63, 2**64, float("nan"), "abc", True, 1.5]
)
def test_runconfig_rejects_invalid_seed(seed) -> None:
    # Regression: seed was unvalidated, so torch.manual_seed failed late with
    # inconsistent errors (overflow for huge ints, ValueError for NaN/str).
    with pytest.raises(ValueError, match="seed"):
        RunConfig(seed=seed)


def test_canonical_digest_normalizes_and_rejects_malformed_payloads() -> None:
    import numpy as np

    from cellgemma_plus.fsm import canonical_digest

    # Valid payloads (including NumPy scalars) hash deterministically.
    assert canonical_digest({"b": 1, "a": [1, 2.5, None, True]}) == canonical_digest({"a": [1, 2.5, None, True], "b": 1})
    assert canonical_digest({"x": np.int64(3)}) == canonical_digest({"x": 3})
    assert canonical_digest({"x": np.float64(1.5)}) == canonical_digest({"x": 1.5})
    assert canonical_digest({"x": (1, 2)}) == canonical_digest({"x": [1, 2]})
    assert canonical_digest({1: "a"}) == canonical_digest({"1": "a"})

    # Colliding keys after string conversion must not silently drop entries.
    with pytest.raises(ValueError, match="colliding key '1'"):
        canonical_digest({1: "a", "1": "b"})
    with pytest.raises(ValueError, match="colliding key 'true'"):
        canonical_digest({True: "a", "true": "b"})
    # Non-finite floats and complex values are rejected, not hashed as NaN/Infinity.
    for bad in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError, match="must be finite"):
            canonical_digest({"x": bad})
    with pytest.raises(TypeError, match="must not contain complex"):
        canonical_digest({"x": 1 + 1j})
    with pytest.raises(TypeError, match="must be a JSON value, got set"):
        canonical_digest({1, 2})
    with pytest.raises(TypeError, match="must be a JSON value, got bytes"):
        canonical_digest(b"ab")
    circular: list = []
    circular.append(circular)
    with pytest.raises(ValueError, match="circular"):
        canonical_digest(circular)


def test_postvalidate_rejects_malformed_inputs() -> None:
    from cellgemma_plus.fsm import postvalidate_residual_output

    tok = _ToyTokenizer(["G1", "G2"])
    compiled = compile_residual_mask_set(tok, ["G1", "G2"], prevent_duplicate_genes=True)
    allowed = frozenset({"G1", "G2"})
    ok = postvalidate_residual_output("+G1 -G2", compiled, allowed)
    assert ok["passed"] is True
    for bad, typename in [(None, "NoneType"), (123, "int"), (b"+G1", "bytes"), (["+G1"], "list"), (True, "bool")]:
        with pytest.raises(TypeError, match=f"raw_text must be a string, got {typename}"):
            postvalidate_residual_output(bad, compiled, allowed)  # type: ignore[arg-type]
    for bad, typename in [(None, "NoneType"), ("mask", "str"), (object(), "object")]:
        with pytest.raises(TypeError, match=f"compiled must be a CompiledResidualMaskSet, got {typename}"):
            postvalidate_residual_output("+G1", bad, allowed)  # type: ignore[arg-type]
    for bad, typename in [(None, "NoneType"), ("G1", "str"), (b"G1", "bytes"), (123, "int")]:
        with pytest.raises(TypeError, match=f"allowed_genes_set must be a collection of strings, got {typename}"):
            postvalidate_residual_output("+G1", compiled, bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="allowed_genes_set must contain only strings, got int"):
        postvalidate_residual_output("+G1", compiled, frozenset({1}))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"allowed_genes_set\[0\] must be non-empty"):
        postvalidate_residual_output("+G1", compiled, frozenset({"  "}))
    # Valid alternative containers still work (membership is by gene, not substring).
    assert postvalidate_residual_output("+G1", compiled, ["G1"])["passed"] is True
    assert postvalidate_residual_output("+G1", compiled, ("G1",))["passed"] is True


def test_constrained_step_processor_rejects_malformed_scalars() -> None:
    import numpy as np

    tok = _ToyTokenizer(["G1", "G2"])
    compiled = compile_residual_mask_set(tok, ["G1", "G2"], prevent_duplicate_genes=True)
    ok = ConstrainedStepProcessor(prompt_len=np.int64(1), tokenizer=tok, compiled=compiled, top_logprobs_k=np.int32(3))
    assert ok.prompt_len == 1 and type(ok.prompt_len) is int
    assert ok.top_logprobs_k == 3 and type(ok.top_logprobs_k) is int
    for bad, typename in [(True, "bool"), (1.9, "float"), ("1", "str"), (None, "NoneType"), ([1], "list")]:
        with pytest.raises(TypeError, match=f"prompt_len must be a non-negative integer, got {typename}"):
            ConstrainedStepProcessor(prompt_len=bad, tokenizer=tok, compiled=compiled)
    with pytest.raises(ValueError, match="prompt_len must be non-negative"):
        ConstrainedStepProcessor(prompt_len=-1, tokenizer=tok, compiled=compiled)
    for field in ("apply_constraint", "record_mask_hashes", "collect_telemetry"):
        with pytest.raises(TypeError, match=f"{field} must be a bool, got str"):
            ConstrainedStepProcessor(prompt_len=1, tokenizer=tok, compiled=compiled, **{field: "yes"})
    with pytest.raises(TypeError, match="compiled must be a CompiledResidualMaskSet, got str"):
        ConstrainedStepProcessor(prompt_len=1, tokenizer=tok, compiled="mask")  # type: ignore[arg-type]
    for bad, typename in [(True, "bool"), (5.0, "float"), ("5", "str"), (None, "NoneType")]:
        with pytest.raises(TypeError, match=f"top_logprobs_k must be a positive integer, got {typename}"):
            ConstrainedStepProcessor(prompt_len=1, tokenizer=tok, compiled=compiled, top_logprobs_k=bad)
    with pytest.raises(ValueError, match="top_logprobs_k must be positive"):
        ConstrainedStepProcessor(prompt_len=1, tokenizer=tok, compiled=compiled, top_logprobs_k=0)


def test_compile_residual_mask_set_rejects_malformed_arguments() -> None:
    import numpy as np

    tok = _ToyTokenizer(["G1", "G2"])
    ok = compile_residual_mask_set(tok, ["G1"], logits_vocab_size=np.int64(99))
    assert ok.logits_vocab_size == 99 and type(ok.logits_vocab_size) is int
    for bad, typename in [(True, "bool"), (99.9, "float"), ("99", "str"), (99 + 1j, "complex"), ([99], "list")]:
        with pytest.raises(TypeError, match=f"logits_vocab_size must be a positive integer, got {typename}"):
            compile_residual_mask_set(tok, ["G1"], logits_vocab_size=bad)
    with pytest.raises(ValueError, match="logits_vocab_size must be positive"):
        compile_residual_mask_set(tok, ["G1"], logits_vocab_size=0)
    for bad, typename in [(None, "NoneType"), ("G1", "str"), (b"G1", "bytes"), (123, "int")]:
        with pytest.raises(TypeError, match=f"allowed_genes must be a sequence of strings, got {typename}"):
            compile_residual_mask_set(tok, bad)
    with pytest.raises(TypeError, match=r"allowed_genes\[1\] must be a string, got int"):
        compile_residual_mask_set(tok, ["G1", 123])
    with pytest.raises(TypeError, match=r"allowed_genes\[0\] must be a string, got NoneType"):
        compile_residual_mask_set(tok, [None, "G1"])
    # Regression: blank genes compiled to an empty mask and failed later
    # with a misleading EOS error instead of naming the blank entry.
    with pytest.raises(ValueError, match=r"allowed_genes\[1\] must be non-empty"):
        compile_residual_mask_set(tok, ["G1", ""])
    with pytest.raises(ValueError, match=r"allowed_genes\[0\] must be non-empty"):
        compile_residual_mask_set(tok, ["   ", "G1"])
    for bad, typename in [("yes", "str"), (1, "int"), (1.0, "float"), (None, "NoneType")]:
        with pytest.raises(TypeError, match=f"prevent_duplicate_genes must be a bool, got {typename}"):
            compile_residual_mask_set(tok, ["G1"], prevent_duplicate_genes=bad)
    with pytest.raises(TypeError, match="tokenizer_identity must be a string, got int"):
        compile_residual_mask_set(tok, ["G1"], tokenizer_identity=123)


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


def test_engine_constructor_rejects_malformed_dtype_and_allow_cpu() -> None:
    # Regression: bad dtype/allow_cpu were stored verbatim and only failed
    # (or silently misbehaved) at load time, after model resolution. They
    # must now fail before resolve_model_dir uses the (bogus) path below.
    bogus = "definitely-not-a-real-model-dir-xyz"
    for bad, typename in [(123, "int"), (None, "NoneType"), (b"bfloat16", "bytes")]:
        with pytest.raises(TypeError, match=f"dtype must be a string, got {typename}"):
            CellGemmaPlusEngine(bogus, dtype=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dtype must be one of"):
        CellGemmaPlusEngine(bogus, dtype="float64")
    for bad, typename in [("yes", "str"), (123, "int"), (None, "NoneType")]:
        with pytest.raises(TypeError, match=f"allow_cpu must be a bool, got {typename}"):
            CellGemmaPlusEngine(bogus, allow_cpu=bad)  # type: ignore[arg-type]


def test_engine_constructor_defers_model_resolution() -> None:
    # Regression: construction eagerly resolved (and could download) the
    # model directory; blank sources fell through to the default. Construction
    # must now be side-effect-free and fail clearly on blank/bad sources.
    for bad, typename in [(123, "int"), (b"x", "bytes")]:
        with pytest.raises(TypeError, match=f"model_dir must be a string or pathlib.Path, got {typename}"):
            CellGemmaPlusEngine(bad)  # type: ignore[arg-type]
    for bad in ("", "   "):
        with pytest.raises(ValueError, match="model_dir must be non-empty"):
            CellGemmaPlusEngine(bad)
    # None / a nonexistent local path construct without touching the Hub;
    # resolution happens lazily on first model_dir access.
    eng = CellGemmaPlusEngine(None)
    assert eng._model_dir is None
    eng2 = CellGemmaPlusEngine("definitely-not-a-real-model-dir-xyz")
    assert eng2._model_dir is None
    with pytest.raises(FileNotFoundError, match="model directory not found"):
        _ = eng2.model_dir



def test_engine_predict_entry_points_reject_malformed_arguments_upfront() -> None:
    # Regression: bad control/perturbation/config/prompt types failed with
    # raw AttributeErrors deep in asset loading, before any clear boundary
    # error. Guards must fire before get_decoder_assets/ensure_loaded work.
    eng = object.__new__(CellGemmaPlusEngine)
    for bad, tn in [(None, "NoneType"), (5, "int"), (object(), "object"), ("k562", "str")]:
        with pytest.raises(TypeError, match=f"control must be a ControlCellState, got {tn}"):
            eng.predict_batch(bad, object())  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=f"control must be a ControlCellState, got {tn}"):
            eng.predict_wiener(bad, object())  # type: ignore[arg-type]

    # A minimal valid ControlCellState to reach the perturbation check.
    import numpy as np
    from cellgemma_plus.types import ControlCellState

    ctrl = ControlCellState(
        cell_id="c0", dataset="k562", genes=("G1",), expression=np.array([1.0], dtype=np.float32)
    )
    for bad, tn in [(None, "NoneType"), (object(), "object"), ("x", "str")]:
        with pytest.raises(TypeError, match=f"perturbation must be a .* got {tn}"):
            eng.predict_batch(ctrl, bad)  # type: ignore[arg-type]
    from cellgemma_plus.types import GeneticPerturbation

    pert = GeneticPerturbation(gene_symbol="G1", mode="knockdown")
    with pytest.raises(TypeError, match="config must be a RunConfig or None, got str"):
        eng.predict_batch(ctrl, pert, config="x")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="config must be a RunConfig or None, got str"):
        eng.generate_raw_batch("prompt", allowed_genes=("G1",), dataset="k562", config="x")  # type: ignore[arg-type]
    for bad, tn in [(None, "NoneType"), (5, "int")]:
        with pytest.raises(TypeError, match=f"turn_wrapped_prompt must be a string, got {tn}"):
            eng.generate_raw_batch(bad, allowed_genes=("G1",), dataset="k562")  # type: ignore[arg-type]
    # Regression: bad dataset/allowed_genes were only validated deep in
    # _get_compiled_constraint, after ensure_loaded/tokenization waste.
    for bad, tn in [(123, "int"), (None, "NoneType"), ([], "list")]:
        with pytest.raises(TypeError, match=f"dataset must be a string, got {tn}"):
            eng.generate_raw_batch("p", allowed_genes=("G1",), dataset=bad)  # type: ignore[arg-type]
    for bad in ("", "  "):
        with pytest.raises(ValueError, match="dataset must be a non-empty string"):
            eng.generate_raw_batch("p", allowed_genes=("G1",), dataset=bad)
    for bad, tn in [(None, "NoneType"), (123, "int"), ("G1", "str")]:
        with pytest.raises(TypeError, match=f"allowed_genes must be a sequence of strings, got {tn}"):
            eng.generate_raw_batch("p", allowed_genes=bad, dataset="k562")  # type: ignore[arg-type]
    for bad, tn in [(123, "int"), (None, "NoneType")]:
        with pytest.raises(TypeError, match=f"allowed_genes\\[0\\] must be a string, got {tn}"):
            eng.generate_raw_batch("p", allowed_genes=(bad,), dataset="k562")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="allowed_genes\\[0\\] must be non-empty"):
        eng.generate_raw_batch("p", allowed_genes=("",), dataset="k562")


def test_compute_tokenizer_digest_rejects_malformed_vocabularies() -> None:
    # Regression: a None/absent tokenizer silently produced an empty-vocab
    # digest, non-mapping get_vocab() crashed raw on .items(), and
    # float/string/bool token IDs were int()-coerced into colliding digests.
    from cellgemma_plus.fsm import compute_tokenizer_digest

    class _Tok:
        def __init__(self, vocab, vocab_size=None):
            self._vocab = vocab
            if vocab_size is not None:
                self.vocab_size = vocab_size

        def get_vocab(self):
            return self._vocab

    with pytest.raises(TypeError, match="tokenizer must not be None"):
        compute_tokenizer_digest(None)
    for bad, tn in [([("a", 1)], "list"), ("ab", "str")]:
        with pytest.raises(TypeError, match=f"get_vocab.*must return a mapping, got {tn}"):
            compute_tokenizer_digest(_Tok(bad))
    for bad_vocab, tn in [({1: 1}, "int"), ({"a": 1.9}, "float"), ({"a": "1"}, "str"), ({"a": True}, "bool")]:
        with pytest.raises(TypeError, match=f"tokenizer vocab.*got {tn}"):
            compute_tokenizer_digest(_Tok(bad_vocab))
    with pytest.raises(ValueError, match="must be non-negative"):
        compute_tokenizer_digest(_Tok({"a": -1}))
    with pytest.raises(TypeError, match="vocab_size must be an integer, got str"):
        compute_tokenizer_digest(_Tok({"a": 0}, vocab_size="2"))
    # Genuine vocabulary still digests deterministically.
    size1, digest1 = compute_tokenizer_digest(_Tok({"a": 0, "b": 1}, vocab_size=2))
    size2, digest2 = compute_tokenizer_digest(_Tok({"b": 1, "a": 0}, vocab_size=2))
    assert size1 == size2 == 2 and digest1 == digest2


def test_engine_ensure_loaded_rejects_malformed_requested_dtype() -> None:
    # Regression: falsy requested_dtype ('', 0, []) silently fell back to
    # the engine dtype, and non-strings failed only after the transformers
    # import / load attempt. Validation must happen before any load work;
    # None still means "use the engine's configured dtype".
    def _bare(loaded=False):
        eng = object.__new__(CellGemmaPlusEngine)
        eng.dtype_name = "bfloat16"  # type: ignore[attr-defined]
        eng.allow_cpu = False  # type: ignore[attr-defined]
        eng.model = object() if loaded else None  # type: ignore[attr-defined]
        return eng

    for bad, typename in [(123, "int"), (True, "bool"), (b"bfloat16", "bytes"), ([], "list")]:
        with pytest.raises(TypeError, match=f"requested_dtype must be a string or None, got {typename}"):
            _bare().ensure_loaded(bad)  # type: ignore[arg-type]
    for bad in ["", "float64", " float32 "]:
        with pytest.raises(ValueError, match="requested_dtype must be one of"):
            _bare().ensure_loaded(bad)
        with pytest.raises(ValueError, match="requested_dtype must be one of"):
            _bare(loaded=True).ensure_loaded(bad)
    # None and a matching valid dtype still take the already-loaded path.
    _bare(loaded=True).ensure_loaded(None)
    _bare(loaded=True).ensure_loaded("bfloat16")


def test_engine_predict_wiener_rejects_malformed_downstream_scalars_upfront() -> None:
    # Regression: effective_len_floor/residual_weight/wiener_tau and the
    # knockdown fraction were only validated inside the downstream Wiener
    # reconstruction — after asset loading and batched generation. They
    # must fail before predict_batch touches control/perturbation.
    eng = object.__new__(CellGemmaPlusEngine)
    for kwargs, exc, match in [
        ({"effective_len_floor": "550"}, TypeError, "effective_len_floor must be an integer, got str"),
        ({"effective_len_floor": True}, TypeError, "effective_len_floor must be an integer, got bool"),
        ({"effective_len_floor": -1}, ValueError, "effective_len_floor must be non-negative"),
        ({"residual_weight": "0.5"}, TypeError, "residual_weight must be a real numeric value, got str"),
        ({"residual_weight": True}, TypeError, "residual_weight must be a real numeric value, got bool"),
        ({"residual_weight": float("nan")}, ValueError, "residual_weight must be finite"),
        ({"wiener_tau": 1 + 1j}, TypeError, "wiener_tau must be a real numeric value, got complex"),
        ({"wiener_tau": None}, TypeError, "wiener_tau must be a real numeric value, got NoneType"),
        ({"knockdown_remaining_fraction": "0.2"}, TypeError, "knockdown_remaining_fraction must be a real numeric value, got str"),
        ({"knockdown_remaining_fraction": 1.5}, ValueError, "knockdown_remaining_fraction must be in \\[0, 1\\]"),
    ]:
        with pytest.raises(exc, match=match):
            eng.predict_wiener(object(), object(), **kwargs)  # type: ignore[arg-type]
    # None knockdown fraction and None length floor remain valid sentinels:
    # they pass upfront validation and fail later on the bogus control
    # (now with a clear TypeError from predict_batch's control guard).
    with pytest.raises(TypeError, match="control must be a ControlCellState"):
        eng.predict_wiener(object(), object(), knockdown_remaining_fraction=None, effective_len_floor=None)  # type: ignore[arg-type]
    # predict_batch shares the same upfront contract for its length floor.
    for kwargs, exc, match in [
        ({"effective_len_floor": "550"}, TypeError, "effective_len_floor must be an integer, got str"),
        ({"effective_len_floor": True}, TypeError, "effective_len_floor must be an integer, got bool"),
        ({"effective_len_floor": -1}, ValueError, "effective_len_floor must be non-negative"),
    ]:
        with pytest.raises(exc, match=match):
            eng.predict_batch(object(), object(), **kwargs)  # type: ignore[arg-type]


def test_engine_get_decoder_assets_rejects_malformed_dataset(tmp_path: Path) -> None:
    # Regression: non-string datasets were stringified (123 -> '123') and
    # blank datasets became '' cache keys, failing only deep in the loader
    # instead of at this boundary. Uses a bare instance so no model loads.
    eng = object.__new__(CellGemmaPlusEngine)
    eng._decoder_cache = {"k562": "sentinel-assets"}  # type: ignore[attr-defined]
    eng.model_dir = tmp_path  # type: ignore[attr-defined]
    for bad, typename in [(123, "int"), (None, "NoneType"), (b"k562", "bytes"), (["k562"], "list")]:
        with pytest.raises(TypeError, match=f"dataset must be a string, got {typename}"):
            eng.get_decoder_assets(bad)  # type: ignore[arg-type]
    for bad in ("", "   "):
        with pytest.raises(ValueError, match="dataset must be a non-empty string"):
            eng.get_decoder_assets(bad)
    assert eng.get_decoder_assets(" K562 ") == "sentinel-assets"


def test_checkpoint_weight_bytes_from_metadata_matches_payload(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    tensors = {
        "bf16": torch.zeros((2, 3), dtype=torch.bfloat16),
        "f32": torch.zeros((4,), dtype=torch.float32),
        "empty": torch.zeros((0, 5), dtype=torch.int64),
    }
    save_file(tensors, str(tmp_path / "model-00001.safetensors"))
    save_file({"bf16": tensors["bf16"], "extra": torch.ones((2,), dtype=torch.uint8)}, str(tmp_path / "model-00002.safetensors"))

    expected = (2 * 3 * 2) + (4 * 4) + (0 * 8) + (2 * 1)
    assert checkpoint_weight_bytes_from_metadata(tmp_path) == expected


def test_checkpoint_weight_bytes_from_metadata_missing_dir_is_zero(tmp_path: Path) -> None:
    assert checkpoint_weight_bytes_from_metadata(tmp_path / "missing") == 0


def test_checkpoint_weight_bytes_from_metadata_rejects_malformed_paths(tmp_path: Path) -> None:
    # Regression: non-path arguments crashed raw in Path(), while '' and a
    # regular file silently returned 0 (a false "fits in VRAM" signal).
    for bad, typename in [(None, "NoneType"), (123, "int"), ([], "list"), (b"x", "bytes")]:
        with pytest.raises(TypeError, match=f"model_dir must be a str or Path, got {typename}"):
            checkpoint_weight_bytes_from_metadata(bad)  # type: ignore[arg-type]
    for bad in ("", "   "):
        with pytest.raises(ValueError, match="model_dir must be a non-empty path"):
            checkpoint_weight_bytes_from_metadata(bad)
    a_file = tmp_path / "not_a_dir"; a_file.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="model_dir must be a directory path, got file"):
        checkpoint_weight_bytes_from_metadata(a_file)
    assert checkpoint_weight_bytes_from_metadata(tmp_path) == 0
    assert checkpoint_weight_bytes_from_metadata(str(tmp_path / "missing")) == 0


def test_compile_residual_mask_set_rejects_token_id_collision() -> None:
    class AliasTokenizer(_ToyTokenizer):
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            if text in {"G1", "G2"}:
                return [self.vocab["G1"]]
            return super().encode(text, add_special_tokens=add_special_tokens)

    tok = AliasTokenizer(["G1", "G2"])
    with pytest.raises(MaskCompilationError, match="collide on tokenizer token ID"):
        compile_residual_mask_set(tok, ["G1", "G2"], prevent_duplicate_genes=True)


@pytest.mark.parametrize("top_logprobs_k", [0, -1, -5])
def test_run_config_rejects_nonpositive_top_logprobs_k(top_logprobs_k: int) -> None:
    with pytest.raises(ValueError, match="top_logprobs_k must be positive"):
        RunConfig(top_logprobs_k=top_logprobs_k)


def test_run_config_rejects_malformed_field_types() -> None:
    from decimal import Decimal
    from fractions import Fraction

    import numpy as np

    # Regression: only seed was type-checked, so bool/float/str/complex
    # values silently stored in the other numeric fields (True -> 1,
    # 512.9 accepted, NaN comparisons skipped range checks) and truthy
    # non-bools stored in the flag fields.
    for bad, typename in [
        (True, "bool"),
        (np.bool_(True), "bool"),
        ("0.7", "str"),
        (None, "NoneType"),
        ([0.7], "list"),
        (0.7 + 1j, "complex"),
        (np.complex128(0.7 + 1j), "complex"),
    ]:
        with pytest.raises(TypeError, match=f"temperature must be a real numeric value, got {typename}"):
            RunConfig(temperature=bad)
    for field in ("do_sample", "constrained", "prevent_duplicate_genes", "collect_telemetry"):
        for bad, typename in [("yes", "str"), (1, "int"), (1.0, "float"), (None, "NoneType")]:
            with pytest.raises(TypeError, match=f"{field} must be a bool, got {typename}"):
                RunConfig(**{field: bad})
    for field in ("max_new_tokens", "num_return_sequences", "top_logprobs_k"):
        for bad, typename in [
            (True, "bool"),
            ("5", "str"),
            (5.0, "float"),
            (5.9, "float"),
            (None, "NoneType"),
            (5 + 1j, "complex"),
            (float("nan"), "float"),
        ]:
            with pytest.raises(TypeError, match=f"{field} must be a positive integer, got {typename}"):
                RunConfig(**{field: bad})
    cfg = RunConfig(
        temperature=Decimal("0.7"),
        max_new_tokens=np.int64(512),
        do_sample=np.bool_(True),
        seed=np.int32(7),
    )
    assert type(cfg.temperature) is float and cfg.temperature == 0.7
    assert type(cfg.max_new_tokens) is int and cfg.max_new_tokens == 512
    assert cfg.do_sample is True and cfg.seed == 7 and type(cfg.seed) is int
    assert RunConfig(temperature=Fraction(7, 10)).temperature == 0.7


def test_finalize_batch_rejects_malformed_rows_and_texts() -> None:
    # Regression: mismatched row/text lengths and non-sequence inputs
    # failed raw (TypeError on .split/len) or with misleading batch-size
    # errors deep inside finalize_batch.
    tok = _ToyTokenizer(["G1", "G2"])
    compiled = compile_residual_mask_set(tok, ["G1", "G2"])
    proc = ConstrainedStepProcessor(prompt_len=1, tokenizer=tok, apply_constraint=True, compiled=compiled)
    seq = [3, 10, 7, 1]
    allowed = frozenset({"G1", "G2"})
    # Valid aligned batch still works.
    out = proc.finalize_batch([seq], raw_texts=["+G1"], allowed_genes_set=allowed)
    assert len(out) == 1

    cases = [
        (None, ["+G1"], allowed, TypeError, "generated_rows must be a sequence"),
        ("abc", ["+G1"], allowed, TypeError, "generated_rows must be a sequence"),
        ([seq], None, allowed, TypeError, "raw_texts must be a sequence"),
        ([seq], "+G1", allowed, TypeError, "raw_texts must be a sequence"),
        ([seq, seq], ["+G1"], allowed, ValueError, "length mismatch: 2 != 1"),
        ([seq], ["+G1", "-G2"], allowed, ValueError, "length mismatch: 1 != 2"),
        ([5], ["+G1"], allowed, TypeError, "generated_rows.0. must be a sequence"),
        (["abc"], ["+G1"], allowed, TypeError, "generated_rows.0. must be a sequence"),
        ([seq], [123], allowed, TypeError, "raw_texts.0. must be a string"),
        ([seq], ["+G1"], {"G1"}, TypeError, "allowed_genes_set must be a frozenset"),
        # Regression: string/bool/float/negative token ids leaked raw
        # int() errors or silently truncated in _trim_at_stop_tokens.
        ([["a"]], ["+G1"], allowed, TypeError, r"must be an integer token id, got str"),
        ([[True]], ["+G1"], allowed, TypeError, r"must be an integer token id, got bool"),
        ([[1.5]], ["+G1"], allowed, TypeError, r"must be an integer token id, got float"),
        ([[-1]], ["+G1"], allowed, ValueError, r"must be non-negative, got -1"),
        ([seq], ["+G1"], frozenset({123}), TypeError, "allowed_genes_set must contain only strings"),
    ]
    for rows, texts, aset, exc, match in cases:
        with pytest.raises(exc, match=match):
            proc.finalize_batch(rows, raw_texts=texts, allowed_genes_set=aset)  # type: ignore[arg-type]


def test_get_compiled_constraint_rejects_malformed_dataset_and_genes() -> None:
    # Regression: dataset/allowed_genes were hashed into the cache key
    # before validation, so unhashable datasets, mixed-type genes, and
    # blank entries failed raw instead of naming the malformed field.
    eng = object.__new__(CellGemmaPlusEngine)
    eng._compiled_cache = {}
    base = {"dataset": "k562", "allowed_genes": ["G1"], "prevent_duplicate_genes": True, "logits_vocab_size": 12}
    cases = [
        ({"dataset": ["k562"]}, TypeError, "dataset must be a string, got list"),
        ({"dataset": None}, TypeError, "dataset must be a string, got NoneType"),
        ({"dataset": 5}, TypeError, "dataset must be a string, got int"),
        ({"dataset": ""}, ValueError, "dataset must be a non-empty string"),
        ({"dataset": "   "}, ValueError, "dataset must be a non-empty string"),
        ({"allowed_genes": None}, TypeError, "allowed_genes must be a sequence of strings, got NoneType"),
        ({"allowed_genes": "G1"}, TypeError, "allowed_genes must be a sequence of strings, got str"),
        ({"allowed_genes": [1, 2]}, TypeError, r"allowed_genes\[0\] must be a string, got int"),
        ({"allowed_genes": ["G1", 2]}, TypeError, r"allowed_genes\[1\] must be a string, got int"),
        ({"allowed_genes": [""]}, ValueError, r"allowed_genes\[0\] must be non-empty"),
        ({"allowed_genes": ["G1", "  "]}, ValueError, r"allowed_genes\[1\] must be non-empty"),
    ]
    for override, exc, match in cases:
        kwargs = {**base, **override}
        with pytest.raises(exc, match=match):
            eng._get_compiled_constraint(**kwargs)  # type: ignore[arg-type]


def test_checkpoint_index_total_size_rejects_malformed_values(tmp_path: Path) -> None:
    # Regression: the checkpoint index total_size was parsed with raw int(),
    # silently truncating floats and crashing raw on malformed indexes.
    import json

    from cellgemma_plus.fsm import _checkpoint_index_total_size

    def _write(payload) -> Path:
        p = tmp_path / "model.safetensors.index.json"
        p.write_text(payload if isinstance(payload, str) else json.dumps(payload), encoding="utf-8")
        return p

    assert _checkpoint_index_total_size(_write({"metadata": {"total_size": 123}}), 99) == 123
    assert _checkpoint_index_total_size(_write({}), 99) == 99
    assert _checkpoint_index_total_size(_write({"metadata": {}}), 99) == 99

    for payload, exc, match in [
        ("{nope", ValueError, "not valid JSON"),
        ("[1, 2]", ValueError, "must contain a JSON object, got list"),
        ({"metadata": [1]}, ValueError, "metadata must be a JSON object, got list"),
        ({"metadata": {"total_size": 12.9}}, TypeError, "must be a non-boolean integer, got float"),
        ({"metadata": {"total_size": "123"}}, TypeError, "must be a non-boolean integer, got str"),
        ({"metadata": {"total_size": True}}, TypeError, "must be a non-boolean integer, got bool"),
        ({"metadata": {"total_size": None}}, TypeError, "must be a non-boolean integer, got NoneType"),
        ({"metadata": {"total_size": 0}}, ValueError, "must be positive, got 0"),
        ({"metadata": {"total_size": -5}}, ValueError, "must be positive, got -5"),
    ]:
        with pytest.raises(exc, match=match):
            _checkpoint_index_total_size(_write(payload), 99)

    # Regression: a BOM-prefixed checkpoint index was rejected as invalid JSON.
    bom_path = tmp_path / "model.safetensors.index.json"
    bom_path.write_bytes(b"\xef\xbb\xbf" + json.dumps({"metadata": {"total_size": 123}}).encode("utf-8"))
    assert _checkpoint_index_total_size(bom_path, 99) == 123
