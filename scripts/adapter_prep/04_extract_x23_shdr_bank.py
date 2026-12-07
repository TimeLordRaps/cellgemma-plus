"""Step 3A: Fast Layer-23 boundary extraction, pointer solve, orthogonal subspaces, and sublayer RMS calibration."""

from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import Dict, List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import os
MD = os.environ.get("CELLGEMMA_MODEL_ID", "google/cellgemma-e4b")
PIE = pathlib.Path(os.environ.get("CELLGEMMA_PIE_DIR", r"E:\models\benchmarks\pie_replogle") + "/preprocessed")
CACHE_NPZ = pathlib.Path(os.environ.get("CELLGEMMA_EVAL_DIR", str(REPO_ROOT / "artifacts")) + "/cellgemma_k562fold_cache.npz")
BANK_NPZ = pathlib.Path(os.environ.get("CELLGEMMA_EVAL_DIR", str(REPO_ROOT / "artifacts")) + "/cgp_bank_n900.npz")
OUT_SHDR = pathlib.Path(os.environ.get("CELLGEMMA_EVAL_DIR", str(REPO_ROOT / "artifacts")) + "/cgp_shdr_n900.npz")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
from cellgemma_plus.assets import (
    build_prompt,
    build_pseudobulk_from_mapping,
    load_decoder_assets,
    load_kg_sentences,
)
from cellgemma_plus.types import GeneticPerturbation


class _StopAt23(Exception):
    pass


def main() -> None:
    t0 = time.perf_counter()
    cache = np.load(CACHE_NPZ, allow_pickle=False)
    bank = np.load(BANK_NPZ, allow_pickle=False)
    bank_idx = bank["bank_idx"]
    ctxs = [str(x) for x in cache["ctxs"]]
    perts = [str(x) for x in cache["perts"]]
    common_genes = [str(x) for x in cache["common_genes"]]
    other_ms = cache["other_ms"].astype(np.float32)
    cg2i = {g: i for i, g in enumerate(common_genes)}

    meta = json.loads((PIE / "meta.json").read_text(encoding="utf-8"))
    pie_genes = [g.upper() for g in meta["genes"]]
    ctrl_means = np.load(PIE / "ctrl_means.npy")
    assets_k = load_decoder_assets("k562", model_dir=MD)
    ref_genes = tuple(sorted(assets_k.mean_deltas.keys()))
    oms_map = {g: float(other_ms[cg2i[g]]) if g in cg2i else 0.0 for g in ref_genes}
    kg = load_kg_sentences(MD)
    pb_map = {
        cn.lower(): build_pseudobulk_from_mapping(
            cn.lower(),
            {pie_genes[k]: float(ctrl_means[int(cid), k]) for k in range(len(pie_genes))},
            reference_genes=ref_genes,
        )
        for cn, cid in meta["context_to_id"].items()
    }

    tok = AutoTokenizer.from_pretrained(MD, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            MD, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
        )
        .to("cuda:0")
        .eval()
    )
    dev = torch.device("cuda:0")
    plus_sp = int(tok.encode(" +", add_special_tokens=False)[0])

    # Pre-tokenize all N=900 prompts + locate shdr token ('\nSource:' first token right after pert_block)
    N = len(bank_idx)
    prompt_ids: List[List[int]] = []
    shdr_pos: List[int] = []
    for rec_i in bank_idx.tolist():
        g = perts[rec_i]
        bp = build_prompt(
            pb_map[ctxs[rec_i]],
            GeneticPerturbation(g, mode="knockdown", kg_sentence=kg.get(g) or f"Human gene {g} knockdown."),
            oms_map,
            kg_sentences=kg,
            top_k=300,
        )
        p = bp.turn_wrapped_prompt
        enc = tok(p, add_special_tokens=False, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        ci_s = p.rfind("\nSource:")
        sh_ts = [k for k, (a, b) in enumerate(offs) if b > ci_s and a < ci_s + 9]
        prompt_ids.append(enc["input_ids"] + [plus_sp])
        shdr_pos.append(int(sh_ts[0]))

    # 1. Run 24 stratified train prompts through ALL 42 layers to measure exact sublayer RMS & pointer/bus spaces
    train_pos = [j for j in range(N) if not bool(bank["is_val"][j])]
    # 8 per lineage across bank train rows
    picks_24: List[int] = []
    for c in ("hepg2", "jurkat", "rpe1"):
        c_js = [j for j in train_pos if ctxs[int(bank_idx[j])] == c][:16]
        picks_24.extend(c_js)
    # 48 total: first 24 for full-42-layer RMS + ptr fit, remaining 24 for Layer-23 ptr validation & extra fit!
    cap: Dict[str, torch.Tensor] = {}
    hooks = []
    for l_idx in [23, 35, 36, 37, 38, 39, 40, 41]:
        lyr = model.model.layers[l_idx]
        def _mk_ff(li):
            def h(m, inp, out):
                cap[f"hff_{li}"] = inp[0][0, -1].detach()
            return h
        hooks.append(lyr.pre_feedforward_layernorm.register_forward_hook(_mk_ff(l_idx)))
    for l_idx in [23, 35]:
        lyr = model.model.layers[l_idx]
        def _mk_ai(li):
            def h(m, inp, out):
                cap[f"hai_{li}"] = inp[0][0, -1].detach()
                cap[f"hai_seq_{li}"] = inp[0][0].detach()
            return h
        hooks.append(lyr.input_layernorm.register_forward_hook(_mk_ai(l_idx)))

    hooks.append(
        model.model.layers[35].post_attention_layernorm.register_forward_hook(
            lambda m, inp, out: cap.update({"pa35": inp[0][0, -1].detach()}) and None
        )
    )
    hooks.append(
        model.model.layers[22].post_per_layer_input_norm.register_forward_hook(
            lambda m, inp, out: cap.update({"ple22": inp[0][0].detach()}) and None
        )
    )
    hooks.append(
        model.model.layers[22].per_layer_input_gate.register_forward_hook(
            lambda m, inp, out: cap.update({"ple22_in": inp[0][0].detach()}) and None
        )
    )
    hooks.append(
        model.model.layers[23].self_attn.q_proj.register_forward_hook(
            lambda m, inp, out: cap.update({"x23": inp[0][0].detach()}) and None
        )
    )
    hooks.append(
        model.model.layers[23].self_attn.k_proj.register_forward_hook(
            lambda m, inp, out: cap.update({"k23_raw": out[0].detach()}) and None
        )
    )
    hooks.append(
        model.model.layers[23].self_attn.v_proj.register_forward_hook(
            lambda m, inp, out: cap.update({"v23_raw": out[0].detach()}) and None
        )
    )

    rms_acc: Dict[str, List[float]] = {
        **{f"rms_h_in_{l}": [] for l in [23, 35, 36, 37, 38, 39, 40, 41]},
        "rms_hai_23": [],
        "rms_hai_35": [],
        "rms_attn_out_35": [],
        "rms_ple_22": [],
        "rms_kraw_23_0": [],
        "rms_vraw_23_0": [],
        "rms_vraw_23_1": [],
    }
    h23_list = []
    ple22_carrier_list = []
    ptr_seqs = []

    print("=== 1. Measuring Exact Sublayer RMS & Layer-22/23 States on 24 Full-Layer Prompts ===", flush=True)
    with torch.inference_mode():
        for k, j in enumerate(picks_24[:24]):
            inp_t = torch.tensor([prompt_ids[j]], dtype=torch.long, device=dev)
            model.model(input_ids=inp_t, use_cache=False)
            for l_idx in [23, 35, 36, 37, 38, 39, 40, 41]:
                rms_acc[f"rms_h_in_{l_idx}"].append(float(cap[f"hff_{l_idx}"].float().pow(2).mean().sqrt()))
            rms_acc["rms_hai_23"].append(float(cap["hai_23"].float().pow(2).mean().sqrt()))
            rms_acc["rms_hai_35"].append(float(cap["hai_35"].float().pow(2).mean().sqrt()))
            rms_acc["rms_attn_out_35"].append(float(cap["pa35"].float().pow(2).mean().sqrt()))
            rms_acc["rms_ple_22"].append(float(cap["ple22"].float().pow(2).mean().sqrt()))

            T = cap["k23_raw"].shape[0]
            kr = cap["k23_raw"].float().view(T, 2, 512)
            vr = cap["v23_raw"].float().view(T, 2, 512)
            rms_acc["rms_kraw_23_0"].append(float(kr[:, 0, :].pow(2).mean(dim=-1).sqrt().mean()))
            rms_acc["rms_vraw_23_0"].append(float(vr[:, 0, :].pow(2).mean(dim=-1).sqrt().mean()))
            rms_acc["rms_vraw_23_1"].append(float(vr[:, 1, :].pow(2).mean(dim=-1).sqrt().mean()))

            # Collect L22/23 tokens for U_rom22 & carrier_22 & pointer fit
            h23_list.append(cap["hai_seq_23"][::16].float().cpu().numpy())
            ple22_carrier_list.append(cap["ple22_in"][shdr_pos[j] + 1 : shdr_pos[j] + 200 : 10].float().cpu().numpy())
            ptr_seqs.append((cap["x23"].float().cpu().numpy(), shdr_pos[j]))

    rms_stats = {k: float(np.mean(v)) for k, v in rms_acc.items()}
    for k, v in sorted(rms_stats.items()):
        print(f"  {k:20s} = {v:.4f}", flush=True)

    for h in hooks:
        h.remove()

    # Build L22 carrier & U_rom22 (minimal energy in H_23 residual stream)
    P22 = np.vstack(ple22_carrier_list)
    w_carrier_22 = P22.mean(0)
    w_carrier_22 = (w_carrier_22 / np.linalg.norm(w_carrier_22)).astype(np.float32)
    c22 = P22 @ w_carrier_22
    print(f"  L22 PLE carrier <w_c22, ple22_in>: mean={c22.mean():.2f} std={c22.std():.2f} CV={c22.std()/max(abs(c22.mean()),1e-8):.4f}", flush=True)

    H23 = np.vstack(h23_list)
    C23 = (H23.T @ H23) / max(1, len(H23))
    _, ev23 = np.linalg.eigh(C23)
    U_rom22 = ev23[:, :32].astype(np.float32)
    print(f"  U_rom22 [2560, 32] energy fraction in H_23 = {float(np.sum((H23 @ U_rom22)**2)/np.sum(H23**2)):.6f}", flush=True)

    # Compute U_v0 [512, 64] & U_v1 [512, 32] minimal-energy under non-target full_attention o_proj heads
    M0 = np.zeros((512, 512), dtype=np.float64)
    M1 = np.zeros((512, 512), dtype=np.float64)
    for l_idx in (23, 29, 35, 41):
        ow = model.model.layers[l_idx].self_attn.o_proj.weight.detach().float().cpu().numpy().reshape(2560, 8, 512)
        for hd in range(4):
            if l_idx == 35 and hd == 0:
                continue
            M0 += ow[:, hd, :].T @ ow[:, hd, :]
        for hd in range(4, 8):
            if l_idx == 35 and hd == 6:
                continue
            M1 += ow[:, hd, :].T @ ow[:, hd, :]
    e0, v0 = np.linalg.eigh(M0)
    e1, v1 = np.linalg.eigh(M1)
    U_v0 = v0[:, :64].astype(np.float32)
    U_v1 = v1[:, :32].astype(np.float32)
    print(f"  U_v0 eig ratio min/max={e0[0]:.3f}/{e0[-1]:.1f} (top-64 mean={e0[:64].mean():.3f})", flush=True)
    print(f"  U_v1 eig ratio min/max={e1[0]:.3f}/{e1[-1]:.1f} (top-32 mean={e1[:32].mean():.3f})", flush=True)

    # Collect next 24 prompts via fast early-stop Layer 23 for pointer training/validation, then extract ALL 900 x23_shdr!
    cap23: Dict[str, torch.Tensor] = {}
    def _stop_hook(m, inp, out):
        cap23["x23"] = inp[0][0].detach()
        raise _StopAt23()

    h_stop = model.model.layers[23].self_attn.q_proj.register_forward_hook(_stop_hook)
    print("\n=== 2. Fitting Sharp Boundary Pointer w_shdr_ptr & Extracting N=900 x23_shdr ===", flush=True)
    x23_shdr = np.zeros((N, 2560), dtype=np.float16)

    with torch.inference_mode():
        # Collect 24 extra sequences for pointer validation/fit
        for j in picks_24[24:]:
            try:
                model.model(input_ids=torch.tensor([prompt_ids[j]], dtype=torch.long, device=dev), use_cache=False)
            except _StopAt23:
                pass
            ptr_seqs.append((cap23["x23"].float().cpu().numpy(), shdr_pos[j]))

        # Fit w_shdr_ptr on first 36 seqs, evaluate on held-out 12 seqs!
        X_pos, X_neg = [], []
        for x, sh in ptr_seqs[:36]:
            X_pos.append(x[sh])
            # Include ALL preamble tokens (< 60), tokens right before sh, and every 3rd token in remainder as negatives
            neg_idxs = sorted(set(list(range(0, min(70, len(x)))) + list(range(max(0, sh - 15), sh)) + list(range(sh + 1, min(len(x), sh + 15))) + list(range(70, len(x), 3))) - {sh})
            X_neg.append(x[neg_idxs])
        Xp = np.array(X_pos, dtype=np.float64)
        Xn = np.vstack(X_neg).astype(np.float64)
        # Heavy negative balance so false positives everywhere stay < -0.3
        wt_pos = len(Xn) / max(1, len(Xp))
        Xtr_all = np.vstack([Xp, Xn])
        rhs = Xp.sum(0) * wt_pos - Xn.sum(0)
        # Weighted covariance: wt_pos * Xp^T Xp + Xn^T Xn
        C_ptr = wt_pos * (Xp.T @ Xp) + (Xn.T @ Xn) + 25.0 * np.eye(2560, dtype=np.float64)
        w_ptr = np.linalg.solve(C_ptr, rhs)
        # Scale so heldout mean at shdr = 1.0
        pos_sc = [float(ptr_seqs[k][0][ptr_seqs[k][1]] @ w_ptr) for k in range(36, 48)]
        neg_mx = [float(np.max(np.delete(ptr_seqs[k][0] @ w_ptr, ptr_seqs[k][1]))) for k in range(36, 48)]
        scale_p = float(np.mean(pos_sc))
        w_shdr_ptr = (w_ptr / max(abs(scale_p), 1e-8)).astype(np.float32)
        pos_norm = [v / scale_p for v in pos_sc]
        neg_norm = [v / scale_p for v in neg_mx]
        print(
            f"  Pointer heldout (12 prompts): shdr=[{min(pos_norm):+.3f},{max(pos_norm):+.3f}] | "
            f"max_other_2114=[{min(neg_norm):+.3f},{max(neg_norm):+.3f}] | min_margin={min(p-n for p,n in zip(pos_norm, neg_norm)):+.3f}",
            flush=True,
        )

        # Now extract ALL N=900 x23_shdr in ~0.10s/prompt using early stop!
        t_ex = time.perf_counter()
        for j in range(N):
            try:
                model.model(input_ids=torch.tensor([prompt_ids[j]], dtype=torch.long, device=dev), use_cache=False)
            except _StopAt23:
                pass
            x23_shdr[j] = cap23["x23"][shdr_pos[j]].half().cpu().numpy()
            if (j + 1) % 150 == 0 or (j + 1) == N:
                torch.cuda.empty_cache()
                el = time.perf_counter() - t_ex
                print(f"  [x23_shdr {j+1:3d}/{N}] {el:5.1f}s ({el/(j+1):.3f}s/p)", flush=True)

    h_stop.remove()

    save_dict = {
        "bank_idx": bank_idx,
        "x23_shdr": x23_shdr,
        "w_shdr_ptr": w_shdr_ptr,
        "w_carrier_22": w_carrier_22,
        "U_rom22": U_rom22,
        "U_v0": U_v0,
        "U_v1": U_v1,
        **{k: np.array([v], dtype=np.float32) for k, v in rms_stats.items()},
    }
    np.savez_compressed(OUT_SHDR, **save_dict)
    print(f"\nSaved {OUT_SHDR} ({OUT_SHDR.stat().st_size / 1024**2:.2f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
