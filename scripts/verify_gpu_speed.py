"""Verify generation speed on a free GPU after the residency/fast-path fixes.

Loads CellGemma fully on cuda:0 (CELLGEMMA_REQUIRE_FULL_GPU=1), then times
128-token decode in four configurations: unconstrained/constrained x
telemetry on/off. Prints device map and tok/s for each.

Usage (miniforge CUDA python):
    $env:CELLGEMMA_REQUIRE_FULL_GPU="1"
    python scripts/verify_gpu_speed.py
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

from cellgemma_plus.assets import build_pseudobulk_control, build_prompt
from cellgemma_plus.fsm import CellGemmaPlusEngine
from cellgemma_plus.types import GeneticPerturbation, RunConfig

MODEL_DIR = Path(os.environ.get("CELLGEMMA_MODEL_DIR", r"E:\models\cellgemma-e4b"))
N_TOKENS = 128


def main() -> None:
    print(f"cuda available: {torch.cuda.is_available()}, device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
    free, total = torch.cuda.mem_get_info(0)
    print(f"VRAM free: {free // 1024**2} MiB of {total // 1024**2} MiB")

    engine = CellGemmaPlusEngine(MODEL_DIR, allow_cpu=False)
    t0 = time.perf_counter()
    engine.ensure_loaded()
    print(f"loaded in {time.perf_counter() - t0:.1f}s; strategy: {engine.device_strategy}")
    dm = getattr(engine.model, "hf_device_map", None)
    print(f"hf_device_map devices: {sorted({str(v) for v in dm.values()}) if dm else 'n/a (single device)'}")

    pb_ctrl = build_pseudobulk_control("k562", model_dir=MODEL_DIR)
    assets = engine.get_decoder_assets("k562")
    kg = engine.get_kg_sentences()
    prompt = build_prompt(pb_ctrl, GeneticPerturbation("RPS2", mode="knockdown"), assets.mean_deltas, kg_sentences=kg)
    n_prompt = len(engine.tokenizer(prompt.turn_wrapped_prompt, add_special_tokens=False)["input_ids"])
    print(f"prompt tokens: {n_prompt}")

    configs = [
        ("unconstrained, telemetry ON (old stock path)", RunConfig(constrained=False, collect_telemetry=True, max_new_tokens=N_TOKENS, seed=1)),
        ("unconstrained, telemetry OFF (fast path)", RunConfig(constrained=False, collect_telemetry=False, max_new_tokens=N_TOKENS, seed=1)),
        ("constrained, telemetry ON", RunConfig(constrained=True, collect_telemetry=True, max_new_tokens=N_TOKENS, seed=1)),
        ("constrained, telemetry OFF (fast path)", RunConfig(constrained=True, collect_telemetry=False, max_new_tokens=N_TOKENS, seed=1)),
    ]
    for name, cfg in configs:
        out = engine.generate_raw_batch(
            prompt.turn_wrapped_prompt,
            allowed_genes=pb_ctrl.genes,
            dataset="k562",
            config=cfg,
        )
        tel = out[0]["telemetry"]
        wall = tel["wall_time_s"]
        gen = tel["generated_tokens"]
        print(f"{name}: {gen} tokens in {wall:.2f}s = {gen / wall:.1f} tok/s (incl. prefill of {n_prompt} prompt tokens)")


if __name__ == "__main__":
    main()
