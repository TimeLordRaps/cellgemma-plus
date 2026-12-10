"""Profile single decode steps of CellGemma on a free GPU.

Runs prefill, then profiles 20 decode steps with torch.profiler and
reports top CUDA kernels by self time. Also times a bare lm_head matmul
and a single decoder layer to localize the cost.

Usage (miniforge CUDA python):
    $env:CELLGEMMA_REQUIRE_FULL_GPU="1"
    python scripts/profile_step.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from torch.profiler import profile, ProfilerActivity

from cellgemma_plus.assets import build_pseudobulk_control, build_prompt
from cellgemma_plus.fsm import CellGemmaPlusEngine
from cellgemma_plus.types import GeneticPerturbation

MODEL_DIR = Path(os.environ.get("CELLGEMMA_MODEL_DIR", r"E:\models\cellgemma-e4b"))


def main() -> None:
    engine = CellGemmaPlusEngine(MODEL_DIR, allow_cpu=False)
    engine.ensure_loaded()
    model = engine.model
    print(f"strategy: {engine.device_strategy}")

    pb_ctrl = build_pseudobulk_control("k562", model_dir=MODEL_DIR)
    assets = engine.get_decoder_assets("k562")
    kg = engine.get_kg_sentences()
    prompt = build_prompt(pb_ctrl, GeneticPerturbation("RPS2", mode="knockdown"), assets.mean_deltas, kg_sentences=kg)
    enc = engine.tokenizer(prompt.turn_wrapped_prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"].to("cuda:0")
    attn = enc["attention_mask"].to("cuda:0")

    with torch.inference_mode():
        out = model(input_ids=input_ids, attention_mask=attn, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

        # warmup
        for _ in range(3):
            out = model(input_ids=nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
            for _ in range(20):
                out = model(input_ids=nxt, past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        print(f"\n20 decode steps: {dt:.2f}s -> {dt / 20 * 1000:.1f} ms/step ({20 / dt:.1f} tok/s)")

        print("\nTop CUDA kernels by self time:")
        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=15))

        # lm_head alone: [1,2560] x [2560,282240]
        h = torch.randn(1, 2560, device="cuda:0", dtype=torch.bfloat16)
        W = model.lm_head.weight
        print(f"\nlm_head weight: {tuple(W.shape)} {W.dtype} on {W.device}")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            _ = h @ W.T
        torch.cuda.synchronize()
        print(f"lm_head matmul: {(time.perf_counter() - t0) / 100 * 1000:.2f} ms/step")

        # one decoder layer alone (layer 0, sliding)
        layer = model.model.layers[0]
        hs = torch.randn(1, 1, 2560, device="cuda:0", dtype=torch.bfloat16)
        pli = torch.randn(1, 1, 256, device="cuda:0", dtype=torch.bfloat16)
        pos_emb = model.model.rotary_emb(hs, torch.tensor([[4914]], device="cuda:0"), "sliding_attention")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            _ = layer(hs, pli, position_embeddings=pos_emb, past_key_values=None)
        torch.cuda.synchronize()
        print(f"single decoder layer (no cache): {(time.perf_counter() - t0) / 100 * 1000:.2f} ms/step -> x42 = {(time.perf_counter() - t0) / 100 * 42 * 1000:.0f} ms")


if __name__ == "__main__":
    main()
