from __future__ import annotations

from types import SimpleNamespace
from typing import Dict, List

import numpy as np
import pytest
import torch
from torch import nn

from cellgemma_plus import (
    CellGemmaPlusEngine,
    ControlCellState,
    DecoderAssets,
    ExpressionDecoder,
    GeneticPerturbation,
    build_prompt,
    compute_biophysical_kd_delta,
    reconstruct_expression,
    reconstruct_from_contrastive_logits,
)


class _ToyContrastiveTokenizer:
    def __init__(self, genes: List[str], *, multi_token_genes: List[str] | None = None) -> None:
        self.vocab: Dict[str, int] = {
            "<pad>": 0,
            "<eos>": 1,
            "<turn|>": 2,
            "+": 3,
            "-": 4,
            " +": 5,
            " -": 6,
            " ": 7,
            "<unk>": 8,
        }
        next_id = 10
        self._multi = set(multi_token_genes or [])
        for g in genes:
            if g not in self._multi:
                self.vocab[g] = next_id
                next_id += 1
        self.inv = {v: k for k, v in self.vocab.items()}
        self.eos_token_id = 1
        self.pad_token_id = 0
        self.unk_token_id = 8
        self.vocab_size = 64

    def get_vocab(self) -> Dict[str, int]:
        return dict(self.vocab)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if text in self.vocab:
            return [self.vocab[text]]
        if text in self._multi:
            return [self.unk_token_id, self.unk_token_id]
        tokens: List[int] = []
        for word in text.replace("\n", " ").split():
            if word in self.vocab:
                tokens.append(self.vocab[word])
            else:
                tokens.append(10 + (sum(ord(ch) for ch in word) % 4))
        return tokens or [self.unk_token_id]

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return "".join(self.inv.get(int(i), f"T{i}") for i in ids)

    def __call__(self, text: str, return_tensors: str = "pt", add_special_tokens: bool = False, **kwargs):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        out: Dict[str, object] = {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
        }
        if kwargs.get("return_offsets_mapping"):
            out["offset_mapping"] = [(0, len(text))] * len(ids)
        return out


class _ToyTrunk(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, plus_id: int, minus_id: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.plus_id = plus_id
        self.minus_id = minus_id
        self.anchor = nn.Parameter(torch.zeros(1))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False, **kwargs):
        bsz, seqlen = input_ids.shape
        hs = torch.zeros((bsz, seqlen, self.hidden_size), dtype=torch.float32, device=input_ids.device)
        for b in range(bsz):
            for t in range(seqlen):
                tid = int(input_ids[b, t].item())
                if tid == self.plus_id:
                    hs[b, t, 0] = 2.0
                    hs[b, t, 1] = -0.5
                elif tid == self.minus_id:
                    hs[b, t, 0] = -1.5
                    hs[b, t, 1] = 1.0
                else:
                    hs[b, t, 2] = 0.25 + 0.01 * (tid % 5)
        return SimpleNamespace(last_hidden_state=hs)


class _ToyCausalLM(nn.Module):
    def __init__(self, tok: _ToyContrastiveTokenizer, hidden_size: int = 8) -> None:
        super().__init__()
        self.config = SimpleNamespace(vocab_size=tok.vocab_size, final_logit_softcapping=30.0)
        self.model = _ToyTrunk(tok.vocab_size, hidden_size, tok.vocab[" +"], tok.vocab[" -"])
        self.lm_head = nn.Linear(hidden_size, tok.vocab_size, bias=False)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            # Make genes cleanly separable in hidden dim 0 & 1 and deterministic for FSM prefix steps.
            self.lm_head.weight[tok.vocab[" +"], 2] = 5.0
            self.lm_head.weight[tok.vocab["G1"], 0] = 3.0
            self.lm_head.weight[tok.vocab["G2"], 0] = -2.0
            self.lm_head.weight[tok.vocab["G3"], 1] = 4.0
            self.lm_head.weight[tok.eos_token_id, 2] = 1.0

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False, **kwargs):
        hs = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache).last_hidden_state
        logits = self.lm_head(hs)
        logits = 30.0 * torch.tanh(logits / 30.0)
        return SimpleNamespace(logits=logits, past_key_values=None)

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 4, logits_processor=None, **kwargs):
        # Simple deterministic step loop that emits " +", "G1", "<eos>".
        cur = input_ids.clone()
        step_tokens = [5, 10, 1]
        for tid in step_tokens[:max_new_tokens]:
            dummy_scores = torch.zeros((cur.shape[0], self.config.vocab_size), dtype=torch.float32)
            dummy_scores[:, tid] = 5.0
            if logits_processor is not None:
                dummy_scores = logits_processor(cur, dummy_scores)
            nxt = torch.argmax(dummy_scores, dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
        return cur


def _make_sign_flip_decoder_assets(dataset: str = "k562") -> DecoderAssets:
    dec = ExpressionDecoder(12, [4])
    with torch.no_grad():
        for p in dec.parameters():
            p.zero_()
        dec.bn0.weight.fill_(1.0)
        dec.bn0.running_mean.zero_()
        dec.bn0.running_mean[2] = 1022.0
        dec.bn0.running_mean[3] = 625.0
        dec.bn0.running_var.fill_(1.0)
        # Directly make x negative whenever rank is elevated (and positive on -G tail when sign flips).
        lin1 = dec.mlp[1]
        lin2 = dec.mlp[3]
        assert isinstance(lin1, nn.Linear) and isinstance(lin2, nn.Linear)
        lin1.weight[0, 1] = 1.0   # rank channel (positive as rank grows)
        lin1.bias[0] = 5.0
        lin2.weight[0, 0] = -1.0  # drives tail negative past rank=2
        lin2.bias[0] = 6.5
        # Second neuron makes is_up == 0.0 ("-") with high rank go positive unless sign-clamped.
        lin1.weight[1, 0] = -10.0
        lin1.weight[1, 1] = 1.0
        lin1.bias[1] = 8.0
        lin2.weight[0, 1] = 1.0
    dec.eval()
    return DecoderAssets(
        dataset=dataset,
        decoder=dec,
        mean_deltas={f"G{i}": (0.01 * i if i % 2 else -0.005 * i) for i in range(1, 13)},
        config={"input_dim": 12, "hidden_dims": [4]},
        config_sha256="cfg",
        weights_sha256="w",
        mean_deltas_sha256="m",
    )


def test_stage2_sign_clamp_and_quantile_rank_scaling() -> None:
    genes = tuple(f"G{i}" for i in range(1, 13))
    ctrl = ControlCellState(
        cell_id="c0",
        dataset="k562",
        genes=genes,
        expression=np.full(len(genes), 2.0, dtype=np.float32),
    )
    assets = _make_sign_flip_decoder_assets("k562")
    pert = GeneticPerturbation("G1", mode="knockdown", kg_sentence="G1 kd")
    bundle = build_prompt(ctrl, pert, assets.mean_deltas)
    raw = " ".join(f"+G{i}" for i in range(1, 7)) + " " + " ".join(f"-G{i}" for i in range(7, 13))

    unclamped = reconstruct_expression(raw, ctrl, bundle, assets, effective_len_floor=None, clamp_residual_sign=False)
    assert float(unclamped.residual_from_mean[5]) < 0.0   # +G6 flipped negative at tail
    assert float(unclamped.residual_from_mean[-1]) > 0.0  # -G12 flipped positive at tail

    clamped = reconstruct_expression(raw, ctrl, bundle, assets, effective_len_floor=None, clamp_residual_sign=True)
    assert float(np.min(clamped.residual_from_mean[:6])) >= 0.0
    assert float(np.max(clamped.residual_from_mean[6:])) <= 0.0
    assert clamped.non_negative_expression
    assert clamped.max_additive_residual_error < 1e-6

    scaled = reconstruct_expression(
        raw,
        ctrl,
        bundle,
        assets,
        clamp_residual_sign=True,
        scale_ranks_to_decoder_mean=True,
    )
    assert float(np.min(scaled.residual_from_mean[:6])) >= 0.0
    assert float(np.max(scaled.residual_from_mean[6:])) <= 0.0
    assert not np.allclose(scaled.residual_from_mean[:6], clamped.residual_from_mean[:6])
    assert scaled.non_negative_expression


def test_reconstruct_from_contrastive_logits_and_prefix_fill_tail() -> None:
    ctrl = ControlCellState(
        cell_id="pb",
        dataset="k562",
        genes=("G1", "G2", "G3", "G4"),
        expression=np.array([2.0, 1.5, 1.0, 0.4], dtype=np.float32),
    )
    assets = _make_sign_flip_decoder_assets("k562")
    pert = GeneticPerturbation("G4", mode="knockdown", kg_sentence="G4 kd")
    bundle = build_prompt(ctrl, pert, assets.mean_deltas)

    # Multi-token G3 omitted via NaN; G1=+2.0, G2=-2.0, G4=0.0
    diffs = np.array([2.0, -2.0, np.nan, 0.0], dtype=np.float64)
    other_ms = np.array([0.05, -0.05, 0.01, -0.02], dtype=np.float32)

    recon = reconstruct_from_contrastive_logits(
        ctrl,
        bundle,
        diffs,
        residual_scale=0.02,
        mean_shift_override=other_ms,
        knockdown_target_gene="G4",
        knockdown_remaining_fraction=0.20,
    )
    assert recon.all_finite and recon.non_negative_expression
    assert recon.max_additive_residual_error < 1e-5
    np.testing.assert_allclose(recon.mean_shift_lfc, other_ms, atol=1e-6)
    assert float(recon.residual_from_mean[2]) == pytest.approx(0.0, abs=1e-6)  # NaN uncovered gene gets zero residual
    assert float(recon.predicted_lfc[3]) <= compute_biophysical_kd_delta(0.4, remaining_fraction=0.20) + 1e-6

    # Verify Mapping input parity (excluding knockdown override)
    recon_map = reconstruct_from_contrastive_logits(
        ctrl,
        bundle,
        {"G1": 2.0, "G2": -2.0, "G4": 0.0},
        residual_scale=0.02,
        mean_shift_override=other_ms,
    )
    assert float(recon_map.residual_from_mean[0]) == pytest.approx(-float(recon_map.residual_from_mean[1]), abs=1e-6)

    # Prefix-hybrid fill_tail keeps prefix +G1 Stage-2 amplitude while filling tail genes from logits.
    prefix_recon = reconstruct_expression("+G1", ctrl, bundle, assets, effective_len_floor=550, clamp_residual_sign=True)
    hybrid = reconstruct_from_contrastive_logits(
        ctrl,
        bundle,
        {"G1": 0.5, "G2": -2.0, "G3": 1.0, "G4": 0.0},
        residual_scale=0.02,
        prefix_reconstruction=prefix_recon,
        prefix_blend_mode="fill_tail",
    )
    assert float(hybrid.residual_from_mean[0]) == pytest.approx(float(prefix_recon.residual_from_mean[0]), abs=1e-6)
    assert hybrid.residual_from_mean[1] != 0.0
    assert hybrid.parse_audit.up_genes == ("G1",)


def test_engine_zero_gen_prefix_hybrid_and_hidden_extract(tmp_path) -> None:
    tok = _ToyContrastiveTokenizer(["G1", "G2", "G3", "G4"], multi_token_genes=["G4"])
    lm = _ToyCausalLM(tok, hidden_size=8)
    ctrl = ControlCellState(
        cell_id="pb",
        dataset="k562",
        genes=("G1", "G2", "G3", "G4"),
        expression=np.array([2.0, 1.5, 1.0, 0.5], dtype=np.float32),
    )
    assets = _make_sign_flip_decoder_assets("k562")
    pert = GeneticPerturbation("G2", mode="knockdown", kg_sentence="G2 knockdown sentence")

    engine = CellGemmaPlusEngine(model_dir=tmp_path, dtype="float32", allow_cpu=True)
    engine.tokenizer = tok
    engine.model = lm
    engine.device_strategy = "cpu-mock"
    engine._decoder_cache["k562"] = assets
    engine._kg_sentences = {"G2": "G2 knockdown sentence"}

    p_batch = engine.predict_zero_gen_logits(ctrl, pert, top_k=4, batch_pairs=True)
    p_seq = engine.predict_zero_gen_logits(ctrl, pert, top_k=4, batch_pairs=False)
    assert p_batch.telemetry["inference_mode"] == "zero_gen_contrastive_logits"
    assert p_batch.telemetry["scored_genes"] == 3  # G4 intentionally multi-token -> skipped
    np.testing.assert_allclose(p_batch.reconstruction.predicted_lfc, p_seq.reconstruction.predicted_lfc, atol=1e-6)
    # + vs - separates G1 (>0) and G2 (<0) cleanly through softcapping
    assert float(p_batch.reconstruction.residual_from_mean[0]) > float(p_batch.reconstruction.residual_from_mean[1])

    p_hyb = engine.predict_prefix_hybrid(ctrl, pert, prefix_tokens=4, top_k=4)
    assert p_hyb.telemetry["inference_mode"] == "prefix_hybrid_0gen_tail"
    assert p_hyb.reconstruction.all_finite and p_hyb.reconstruction.non_negative_expression
    assert p_hyb.raw_text == "+G1"

    emb = engine.extract_prompt_hidden_states(ctrl, pert, top_k=4)
    assert emb["h_last"].shape == (8,)
    assert emb["h_pert"].shape == (8,)
    assert emb["h_target"].shape == (8,)
    assert emb["target_found_in_prompt"] is True
