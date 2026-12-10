"""Separate prefill from decode cost for CellGemma on a free GPU.

Times: (1) prefill-only forward over the real 4,914-token prompt,
(2) decode of 256 tokens with use_cache, (3) decode with the engine's
logits processor attached (telemetry off), (4) raw model.generate with
no processor. Identifies whether slowness is prefill, decode, or the
HF generate loop overhead.

Usage (miniforge CUDA python):
    $env:CELLGEMMA_REQUIRE_FULL_GPU="1"
    python scripts/profile_decode.py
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
from transformers import LogitsProcessorList

from cellgemma_plus.assets import build_pseudobulk_control, build_prompt
from cellgemma_plus.fsm import CellGemmaPlusEngine, ConstrainedStepProcessor
from cellgemma_plus.types import GeneticPerturbation, RunConfig

MODEL_DIR = Path(os.environ.get("CELLGEMMA_MODEL_DIR", r"E:\models\cellgemma-e4b"))
N_DECODE = 256


def bench(label: str, fn) -> float:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"{label}: {dt:.2f}s")
    return dt


def main() -> None:
    engine = CellGemmaPlusEngine(MODEL_DIR, allow_cpu=False)
    engine.ensure_loaded()
    print(f"strategy: {engine.device_strategy}")
    model = engine.model
    print(f"attn implementation: {getattr(model.config, '_attn_implementation', 'unknown')}")

    pb_ctrl = build_pseudobulk_control("k562", model_dir=MODEL_DIR)
    assets = engine.get_decoder_assets("k562")
    kg = engine.get_kg_sentences()
    prompt = build_prompt(pb_ctrl, GeneticPerturbation("RPS2", mode="knockdown"), assets.mean_deltas, kg_sentences=kg)
    enc = engine.tokenizer(prompt.turn_wrapped_prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"].to("cuda:0")
    attn = enc["attention_mask"].to("cuda:0")
    plen = int(input_ids.shape[1])
    print(f"prompt tokens: {plen}")

    with torch.inference_mode():
        # 1. prefill only
        bench("prefill (forward, use_cache=True)", lambda: model(input_ids=input_ids, attention_mask=attn, use_cache=True))

        # 2. manual decode loop, no processor
        def manual_decode():
            out = model(input_ids=input_ids, attention_mask=attn, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            for _ in range(N_DECODE - 1):
                out = model(input_ids=nxt, past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            return nxt

        dt = bench(f"manual decode x{N_DECODE} (greedy, no processor)", manual_decode)
        print(f"  -> {N_DECODE / dt:.1f} tok/s decode-only")

        # 3. raw generate, no processor, sampling like stock path
        def raw_gen():
            return model.generate(
                input_ids=input_ids,
                attention_mask=attn,
                max_new_tokens=N_DECODE,
                do_sample=True,
                temperature=0.7,
                use_cache=True,
                eos_token_id=None,
                pad_token_id=0,
            )

        dt = bench(f"raw generate x{N_DECODE} (no processor)", raw_gen)
        print(f"  -> {N_DECODE / dt:.1f} tok/s incl prefill")

        # 4. engine path, unconstrained, telemetry off
        def engine_gen():
            return engine.generate_raw_batch(
                prompt.turn_wrapped_prompt,
                allowed_genes=pb_ctrl.genes,
                dataset="k562",
                config=RunConfig(constrained=False, collect_telemetry=False, max_new_tokens=N_DECODE, seed=1),
            )

        t0 = time.perf_counter()
        out = engine_gen()
        dt = time.perf_counter() - t0
        gen = out[0]["telemetry"]["generated_tokens"]
        print(f"engine unconstrained x{N_DECODE}: {dt:.2f}s, {gen} tokens -> {gen / dt:.1f} tok/s incl prefill")


if __name__ == "__main__":
    main()
