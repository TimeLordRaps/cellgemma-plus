"""Step 2: Extract N=900 stratified non-K562 CellGemma+ training/LOLO bank (zero K562 leakage)."""

from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import Dict, List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

import os
MD = os.environ.get("CELLGEMMA_MODEL_ID", "google/cellgemma-e4b")
PIE = pathlib.Path(os.environ.get("CELLGEMMA_PIE_DIR", r"E:\models\benchmarks\pie_replogle") + "/preprocessed")
CACHE_NPZ = pathlib.Path(os.environ.get("CELLGEMMA_EVAL_DIR", str(REPO_ROOT / "artifacts")) + "/cellgemma_k562fold_cache.npz")
CALIB_NPZ = pathlib.Path(os.environ.get("CELLGEMMA_EVAL_DIR", str(REPO_ROOT / "artifacts")) + "/cgp_hw_calib.npz")
OUT_BANK = pathlib.Path(os.environ.get("CELLGEMMA_EVAL_DIR", str(REPO_ROOT / "artifacts")) + "/cgp_bank_n900.npz")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
from cellgemma_plus.assets import (
    build_prompt,
    build_pseudobulk_from_mapping,
    load_decoder_assets,
    load_kg_sentences,
)
from cellgemma_plus.types import GeneticPerturbation


def _ridge(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    n, d = X.shape
    if n >= d:
        return np.linalg.solve(X.T @ X + lam * np.eye(d, dtype=X.dtype), X.T @ y)
    return X.T @ np.linalg.solve(X @ X.T + lam * np.eye(n, dtype=X.dtype), y)


def main() -> None:
    t0 = time.perf_counter()
    calib = np.load(CALIB_NPZ, allow_pickle=False)
    unrot_idx = calib["unrot_idx"]
    q_pert_unrot = calib["q_pert_unrot"].astype(np.float64)
    q_src_unrot = calib["q_src_unrot"].astype(np.float64)
    h_pert_hd = int(calib["h_pert_head"][0])
    h_src_hd = int(calib["h_src_head"][0])

    cache = np.load(CACHE_NPZ, allow_pickle=False)
    ctxs = [str(x) for x in cache["ctxs"]]
    perts = [str(x) for x in cache["perts"]]
    splits = cache["splits"]
    common_genes = [str(x) for x in cache["common_genes"]]
    other_ms = cache["other_ms"].astype(np.float32)
    h_pert_cache = cache["h_pert"].astype(np.float32)
    h_target_cache = cache["h_target"].astype(np.float32)
    cg2i = {g: i for i, g in enumerate(common_genes)}

    # Strictly zero K562: all 290 val + 610 stratified train rows across HepG2/Jurkat/RPE1
    val_idx = [i for i, s in enumerate(splits) if s == "val"]
    rng = np.random.default_rng(42)
    tr_sel: List[int] = []
    for c, take in (("hepg2", 204), ("jurkat", 203), ("rpe1", 203)):
        pool = [i for i, (s, ct) in enumerate(zip(splits, ctxs)) if s == "train" and ct == c]
        rng.shuffle(pool)
        tr_sel.extend(pool[:take])
    bank_idx = np.array(val_idx + tr_sel, dtype=np.int32)
    is_val = np.array([True] * len(val_idx) + [False] * len(tr_sel), dtype=bool)
    for idx_i in bank_idx:
        assert ctxs[int(idx_i)] != "k562", f"Leaked K562 row {idx_i}"
    N = len(bank_idx)
    print(f"Bank rows N={N} (val={len(val_idx)}, train={len(tr_sel)}; lineages={sorted(set(ctxs[i] for i in bank_idx))})", flush=True)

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
    minus_sp = int(tok.encode(" -", add_special_tokens=False)[0])
    common_tids = torch.tensor(
        [int(tok.encode(g, add_special_tokens=False)[0]) for g in common_genes],
        dtype=torch.long,
        device=dev,
    )
    w_gene = model.lm_head.weight[common_tids].detach().float()

    # Exact effective queries (accounting for q_norm weight)
    unrot_t = torch.tensor(unrot_idx, dtype=torch.long, device=dev)

    def _build_q_eff(q_u_np: np.ndarray, l_idx: int) -> torch.Tensor:
        qn = model.model.layers[l_idx].self_attn.q_norm.weight.detach().float()[unrot_t].cpu().numpy()
        q_c = q_u_np / np.where(np.abs(qn) > 1e-3, qn, 1.0)
        q_e = (q_c / np.sqrt(np.mean(q_c ** 2) * (384.0 / 512.0))) * qn
        return torch.tensor(q_e, dtype=torch.float32, device=dev)

    q_pert_eff = _build_q_eff(q_pert_unrot, 29)  # [384]
    q_src_eff = _build_q_eff(q_src_unrot, 35)    # [384]

    # Hooks (read-only, always return None)
    cap: Dict[str, torch.Tensor] = {}
    hooks = [
        model.model.layers[23].self_attn.q_proj.register_forward_hook(
            lambda m, inp, out: cap.update({"x23": inp[0][0].detach()}) and None
        ),
        model.model.layers[29].self_attn.q_proj.register_forward_hook(
            lambda m, inp, out: cap.update({"x29_a": inp[0][:, -1, :].detach()}) and None
        ),
        model.model.layers[35].self_attn.q_proj.register_forward_hook(
            lambda m, inp, out: cap.update({"x35_a": inp[0][:, -1, :].detach()}) and None
        ),
        model.model.layers[35].mlp.gate_proj.register_forward_hook(
            lambda m, inp, out: cap.update({"x35_m": inp[0][:, -1, :].detach()}) and None
        ),
        model.model.layers[41].mlp.down_proj.register_forward_hook(
            lambda m, inp, out: cap.update({"m41_d": (inp[0][0, -1] - inp[0][1, -1]).detach()}) and None
        ),
    ]

    v_pert_span = np.zeros((N, 1024), dtype=np.float16)
    v_src_span = np.zeros((N, 1024), dtype=np.float16)
    v_pert_gene = np.zeros((N, 1024), dtype=np.float16)
    x35_sym = np.zeros((N, 2560), dtype=np.float16)
    m41_diff = np.zeros((N, 10240), dtype=np.float16)
    dz_base = np.zeros((N, len(common_genes)), dtype=np.float16)

    x29_a_p, x29_a_m = [], []
    x35_a_p, x35_a_m = [], []

    sa23 = model.model.layers[23].self_attn
    print("Extracting N=900 states via exact batch-2 SDPA...", flush=True)
    t_ex = time.perf_counter()
    with torch.inference_mode():
        for j, rec_i in enumerate(bank_idx.tolist()):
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
            ids = enc["input_ids"]
            offs = enc["offset_mapping"]
            g_line_start = p.find("Gene knockdown: ") + len("Gene knockdown: ")
            g_line_end = p.find("\n", g_line_start)
            pg_ts = [k for k, (a, b) in enumerate(offs) if b > g_line_start and a < g_line_end]
            pg_t = pg_ts[-1] if pg_ts else 62

            pair = torch.tensor([ids + [plus_sp], ids + [minus_sp]], dtype=torch.long, device=dev)
            out = model.model(input_ids=pair, use_cache=False)
            z = 30.0 * torch.tanh((out.last_hidden_state[:, -1, :].float() @ w_gene.T) / 30.0)
            dz_base[j] = (z[0] - z[1]).half().cpu().numpy()

            # Compute Layer 23 K_23 & V_23 on row 0
            x23 = cap["x23"]
            T = x23.shape[0]
            pos = torch.arange(T, device=dev).unsqueeze(0)
            cos23, sin23 = model.model.rotary_emb(x23.unsqueeze(0), pos, "full_attention")
            k23 = sa23.k_norm(sa23.k_proj(x23).view(1, T, 2, 512))
            k23 = apply_rotary_pos_emb(k23, cos23, sin23, unsqueeze_dim=2).transpose(1, 2)[0]  # [2, T, 512]
            v23 = sa23.v_norm(sa23.v_proj(x23).view(1, T, 2, 512)).transpose(1, 2)[0].float()  # [2, T, 512]

            # Exact attention pools using compiled queries over K_23[unrot_idx]
            k_p = k23[h_pert_hd // 4, :, unrot_t].float()  # [T, 384]
            aw_p = torch.softmax(k_p @ q_pert_eff, dim=0)    # [T]
            vp_pool = torch.einsum("t,ktd->kd", aw_p, v23).reshape(1024)

            k_s = k23[h_src_hd // 4, :, unrot_t].float()
            aw_s = torch.softmax(k_s @ q_src_eff, dim=0)
            vs_pool = torch.einsum("t,ktd->kd", aw_s, v23).reshape(1024)

            v_pert_span[j] = vp_pool.half().cpu().numpy()
            v_src_span[j] = vs_pool.half().cpu().numpy()
            v_pert_gene[j] = v23[:, pg_t, :].reshape(1024).half().cpu().numpy()
            x35_sym[j] = (0.5 * (cap["x35_m"][0] + cap["x35_m"][1])).half().cpu().numpy()
            m41_diff[j] = cap["m41_d"].half().cpu().numpy()

            if j < 72:
                x29_a_p.append(cap["x29_a"][0].float().cpu().numpy())
                x29_a_m.append(cap["x29_a"][1].float().cpu().numpy())
                x35_a_p.append(cap["x35_a"][0].float().cpu().numpy())
                x35_a_m.append(cap["x35_a"][1].float().cpu().numpy())

            if (j + 1) % 100 == 0 or (j + 1) == N:
                torch.cuda.empty_cache()
                el = time.perf_counter() - t_ex
                eta = (N - (j + 1)) * (el / (j + 1))
                print(f"  [bank {j+1:3d}/{N}] {el:5.1f}s ({el/(j+1):.3f}s/p) ETA={eta/60:.1f}m", flush=True)

    for h in hooks:
        h.remove()

    np.savez_compressed(
        OUT_BANK,
        bank_idx=bank_idx,
        is_val=is_val,
        v_pert_span=v_pert_span,
        v_src_span=v_src_span,
        v_pert_gene=v_pert_gene,
        x35_sym=x35_sym,
        m41_diff=m41_diff,
        dz_base=dz_base,
    )
    print(f"Saved {OUT_BANK} ({OUT_BANK.stat().st_size / 1024**2:.2f} MB)", flush=True)

    # Solve sign-invariant attention carrier vectors at L29 & L35 and append to hw_calib!
    def _attn_carrier(xp_l: list, xm_l: list, tag: str) -> tuple[np.ndarray, float]:
        Xp = np.stack(xp_l, axis=0)
        Xm = np.stack(xm_l, axis=0)
        # Solve ridge for +1 on both + and - simultaneously (invariant across '+' and '-' tokens!)
        X_all = np.vstack([Xp, Xm])
        y_all = np.ones(len(X_all), dtype=np.float64)
        w = _ridge(X_all.astype(np.float64), y_all, lam=10.0)
        # Scale so mean dot = 1.0, and check exact invariance on '+' vs '-'
        w = (w / np.mean(X_all @ w)).astype(np.float32)
        dp = Xp @ w
        dm = Xm @ w
        print(
            f"  {tag} attn carrier: +[{dp.min():.4f},{dp.max():.4f}] -[{dm.min():.4f},{dm.max():.4f}] |w|={np.linalg.norm(w):.4f}",
            flush=True,
        )
        return w, float(np.max(np.abs(dp - dm)))

    w_att_29, _ = _attn_carrier(x29_a_p, x29_a_m, "L29")
    w_att_35, _ = _attn_carrier(x35_a_p, x35_a_m, "L35")
    cal_dict = dict(np.load(CALIB_NPZ, allow_pickle=False))
    cal_dict["w_attn_carrier_29"] = w_att_29
    cal_dict["w_attn_carrier_35"] = w_att_35
    np.savez_compressed(CALIB_NPZ, **cal_dict)

    # Check alignment of extracted V_pert_span / x35_sym with h_pert_cache / h_target_cache
    hp_sub = h_pert_cache[bank_idx]
    ht_sub = h_target_cache[bank_idx]
    # Solve quick ridge R^2 from v_pert_span -> h_pert_cache and x35_sym -> h_target_cache
    print(f"Bank summary: elapsed={time.perf_counter()-t0:.1f}s | hp_norm={np.linalg.norm(hp_sub, axis=1).mean():.2f} | ht_norm={np.linalg.norm(ht_sub, axis=1).mean():.2f}", flush=True)


if __name__ == "__main__":
    main()
