"""Extract CellGemma bf16 hidden states (train/val/test) + 0-gen 2-pass logits (K562 test N=430) on official PIE unseen_ctx_pert/k562 split."""

from __future__ import annotations

import copy
import json
import pathlib
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
from cellgemma_plus.assets import (
    build_prompt,
    build_pseudobulk_from_mapping,
    load_decoder_assets,
    load_kg_sentences,
)
from cellgemma_plus.fsm import CellGemmaPlusEngine
from cellgemma_plus.types import GeneticPerturbation

import os
MD = os.environ.get("CELLGEMMA_MODEL_ID", "google/cellgemma-e4b")
PIE = pathlib.Path(os.environ.get("CELLGEMMA_PIE_DIR", r"E:\models\benchmarks\pie_replogle") + "/preprocessed")
SPLIT_DIR = pathlib.Path(os.environ.get("CELLGEMMA_SPLIT_DIR", r"E:\models\benchmarks\pie_splits\replogle_wdataset\unseen_ctx_pert\k562"))
OUT_NPZ = pathlib.Path(os.environ.get("CELLGEMMA_EVAL_DIR", str(REPO_ROOT / "artifacts")) + "/cellgemma_k562fold_cache.npz")


def main() -> None:
    meta = json.loads((PIE / "meta.json").read_text(encoding="utf-8"))
    pie_genes = [g.upper() for g in meta["genes"]]
    ctrl_means = np.load(PIE / "ctrl_means.npy")
    ctx_ids = np.load(PIE / "ctx_ids.npy")
    pert_ids = np.load(PIE / "pert_ids.npy")
    dp = np.load(PIE / "delta_p.npy", mmap_mode="r")
    id2p = {v: k.upper() for k, v in meta["pert_to_id"].items()}
    id2ctx = {v: k.lower() for k, v in meta["context_to_id"].items()}
    kc = int(meta["context_to_id"]["k562"])

    assets_k = load_decoder_assets("k562", model_dir=MD)
    ref_genes = tuple(sorted(assets_k.mean_deltas.keys()))
    g2i = {g: i for i, g in enumerate(ref_genes)}
    common = [(pi, g2i[g], g) for pi, g in enumerate(pie_genes) if g in g2i]
    p_idx = np.array([c[0] for c in common], dtype=np.int64)
    c_idx = np.array([c[1] for c in common], dtype=np.int64)
    cg2i = {c[2]: i for i, c in enumerate(common)}
    common_genes = [c[2] for c in common]

    # Strictly zero-K562-leakage mean delta computed ONLY from HepG2+Jurkat+RPE1 in PIE
    other_ms = np.asarray(dp[ctx_ids != kc][:, p_idx], dtype=np.float32).mean(axis=0)
    other_ms_map = {g: float(other_ms[cg2i[g]]) if g in cg2i else 0.0 for g in ref_genes}
    kg = load_kg_sentences(MD)

    # Map (ctx, pert_upper) -> PIE row index
    pair_to_row: Dict[Tuple[str, str], int] = {}
    for r in range(len(ctx_ids)):
        pair_to_row[(id2ctx[int(ctx_ids[r])], id2p[int(pert_ids[r])])] = int(r)

    # Load official train / val / test splits
    records: List[Dict[str, Any]] = []
    for split_name, fname in (("train", "train.json"), ("val", "val.json"), ("test", "test.json")):
        sp = json.loads((SPLIT_DIR / fname).read_text(encoding="utf-8"))
        for k_ctx, perts in sorted(sp.items()):
            ctx_short = k_ctx.split(".", 1)[-1].lower()
            for g in perts:
                gu = str(g).strip().upper()
                r_idx = pair_to_row.get((ctx_short, gu))
                if r_idx is None:
                    raise KeyError(f"Missing PIE row for {(ctx_short, gu)}")
                records.append({"idx": len(records), "pie_row": r_idx, "ctx": ctx_short, "pert": gu, "split": split_name})

    print(f"Total official unseen_ctx_pert/k562 rows: {len(records)} "
          f"(train={sum(r['split']=='train' for r in records)}, "
          f"val={sum(r['split']=='val' for r in records)}, "
          f"test={sum(r['split']=='test' for r in records)})", flush=True)

    pb_by_ctx = {}
    for ctx_name, cid in meta["context_to_id"].items():
        cl = ctx_name.lower()
        ctrl_map = {pie_genes[i]: float(ctrl_means[int(cid), i]) for i in range(len(pie_genes))}
        pb_by_ctx[cl] = build_pseudobulk_from_mapping(
            cl, ctrl_map, reference_genes=ref_genes, provenance=f"pie_replogle:ctrl_means[{cl}]"
        )

    eng = CellGemmaPlusEngine(model_dir=MD, dtype="bfloat16")
    t_l0 = time.perf_counter()
    eng.ensure_loaded("bfloat16")
    print(f"Model loaded ({eng.device_strategy}) in {time.perf_counter()-t_l0:.1f}s", flush=True)
    tok = eng.tokenizer
    model = eng.model
    dev = next(model.parameters()).device
    tok.padding_side = "left"

    # Build tokenized prompts & exact h_pert slice index per record
    prompts_full: List[str] = []
    pre_lens: List[int] = []
    pre_last_toks: List[int] = []
    full_lens: List[int] = []
    in_kg_flags: List[bool] = []
    for rec in records:
        g = rec["pert"]
        kg_sent = kg.get(g)
        in_kg_flags.append(kg_sent is not None)
        pert_obj = GeneticPerturbation(g, mode="knockdown", kg_sentence=kg_sent or f"Human gene {g} functional perturbation knockdown.")
        bp = build_prompt(pb_by_ctx[rec["ctx"]], pert_obj, other_ms_map, kg_sentences=kg, top_k=300)
        prompts_full.append(bp.turn_wrapped_prompt)
        pre_txt = bp.turn_wrapped_prompt.split("\n\nSource:")[0]
        pre_ids = tok.encode(pre_txt, add_special_tokens=False)
        full_ids = tok.encode(bp.turn_wrapped_prompt, add_special_tokens=False)
        pre_lens.append(len(pre_ids))
        pre_last_toks.append(int(pre_ids[-1]))
        full_lens.append(len(full_ids))

    # Sequential B=1 extraction keeps peak+reserved VRAM at ~14.8 GiB (9+ GiB headroom on Windows WDDM, zero spill!)
    # and resumes cleanly from checkpoints every 600 samples.
    ckpt_npz = OUT_NPZ.with_suffix(".ckpt.npz")
    N = len(records)
    H_pert = np.zeros((N, 2560), dtype=np.float16)
    H_target = np.zeros((N, 2560), dtype=np.float16)
    done_mask = np.zeros(N, dtype=bool)
    if ckpt_npz.exists():
        prev = np.load(ckpt_npz, allow_pickle=False)
        if prev["h_pert"].shape == H_pert.shape:
            H_pert[:] = prev["h_pert"]
            H_target[:] = prev["h_target"]
            done_mask[:] = prev["done_mask"]
            print(f"Resumed {int(done_mask.sum())}/{N} rows from {ckpt_npz}", flush=True)

    todo = [i for i in sorted(range(N), key=lambda i: full_lens[i]) if not done_mask[i]]
    t_h0 = time.perf_counter()
    newly_done = 0
    with torch.inference_mode():
        for rec_i in todo:
            enc = tok(prompts_full[rec_i], return_tensors="pt", add_special_tokens=False).to(dev)
            out = model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
            hs = out.last_hidden_state  # [1, L, 2560]
            pos_pert = pre_lens[rec_i] - 1
            assert int(enc["input_ids"][0, pos_pert].item()) == pre_last_toks[rec_i], (
                f"Alignment mismatch on rec={rec_i}"
            )
            H_pert[rec_i] = hs[0, pos_pert, :].half().cpu().numpy()
            H_target[rec_i] = hs[0, -1, :].half().cpu().numpy()
            done_mask[rec_i] = True
            newly_done += 1
            del enc, out, hs
            if newly_done % 100 == 0:
                torch.cuda.empty_cache()
            done_cnt = int(done_mask.sum())
            if newly_done % 250 == 0 or done_cnt == N:
                el = time.perf_counter() - t_h0
                eta = (len(todo) - newly_done) * (el / max(1, newly_done))
                print(
                    f"  [h_extract {done_cnt:4d}/{N}] elapsed={el:6.1f}s ({el/max(1,newly_done):.3f}s/p) "
                    f"ETA={eta/60:.1f}m | vram_resv={torch.cuda.memory_reserved()/1024**3:.1f}G",
                    flush=True,
                )
            if newly_done % 750 == 0:
                np.savez(ckpt_npz, h_pert=H_pert, h_target=H_target, done_mask=done_mask)
                print(f"  [ckpt saved {done_cnt}/{N}]", flush=True)

    np.savez(ckpt_npz, h_pert=H_pert, h_target=H_target, done_mask=done_mask)
    torch.cuda.empty_cache()

    # Extract 0gen 2-pass exact sign logits (zp - zm) on all 430 K562 test rows via KV-cache reuse!
    common_tids, common_pos = [], []
    for idx_c, sym in enumerate(common_genes):
        ids = tok.encode(sym, add_special_tokens=False)
        if len(ids) == 1:
            common_tids.append(int(ids[0]))
            common_pos.append(idx_c)
    common_tids_t = torch.tensor(common_tids, dtype=torch.long, device=dev)
    common_pos_arr = np.array(common_pos, dtype=np.int64)
    plus_sp = int(tok.encode(" +", add_special_tokens=False)[0])
    minus_sp = int(tok.encode(" -", add_special_tokens=False)[0])

    test_indices = [r["idx"] for r in records if r["split"] == "test"]
    D_test_sp = np.zeros((len(test_indices), len(common_genes)), dtype=np.float16)
    print(f"\nExtracting 0gen KV-cached sign logits for {len(test_indices)} K562 test rows...", flush=True)
    t_z0 = time.perf_counter()
    with torch.inference_mode():
        for ti, rec_i in enumerate(test_indices):
            enc = tok(prompts_full[rec_i], return_tensors="pt", add_special_tokens=False).to(dev)
            L = int(enc["input_ids"].shape[1])
            out_p = model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=True)
            kv1 = copy.deepcopy(out_p.past_key_values)
            kv2 = copy.deepcopy(out_p.past_key_values)
            zp = model(
                input_ids=torch.tensor([[plus_sp]], device=dev),
                attention_mask=torch.ones((1, L + 1), dtype=enc["attention_mask"].dtype, device=dev),
                past_key_values=kv1,
                use_cache=False,
                logits_to_keep=1,
            ).logits[0, 0, common_tids_t].float()
            zm = model(
                input_ids=torch.tensor([[minus_sp]], device=dev),
                attention_mask=torch.ones((1, L + 1), dtype=enc["attention_mask"].dtype, device=dev),
                past_key_values=kv2,
                use_cache=False,
                logits_to_keep=1,
            ).logits[0, 0, common_tids_t].float()
            dvec = np.zeros(len(common_genes), dtype=np.float16)
            dvec[common_pos_arr] = (zp - zm).half().cpu().numpy()
            D_test_sp[ti] = dvec
            del enc, out_p, kv1, kv2, zp, zm
            if (ti + 1) % 50 == 0:
                torch.cuda.empty_cache()
            if (ti + 1) % 50 == 0 or (ti + 1) == len(test_indices):
                el = time.perf_counter() - t_z0
                print(f"  [0gen_test {ti+1:3d}/{len(test_indices)}] {el:.1f}s ({el/(ti+1):.2f}s/p)", flush=True)

    np.savez_compressed(
        OUT_NPZ,
        pie_rows=np.array([r["pie_row"] for r in records], dtype=np.int32),
        ctxs=np.array([r["ctx"] for r in records]),
        perts=np.array([r["pert"] for r in records]),
        splits=np.array([r["split"] for r in records]),
        in_kg=np.array(in_kg_flags, dtype=bool),
        p_idx=p_idx,
        c_idx=c_idx,
        common_genes=np.array(common_genes),
        other_ms=other_ms,
        h_pert=H_pert,
        h_target=H_target,
        d_test_sp=D_test_sp,
        test_indices=np.array(test_indices, dtype=np.int32),
    )
    print(f"Saved complete cache to {OUT_NPZ} ({OUT_NPZ.stat().st_size / 1024**2:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
