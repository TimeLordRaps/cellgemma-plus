"""Step 1: Fast Hardware & Subspace Profiler for CellGemma+ inside CellGemma-E4B."""

from __future__ import annotations

import copy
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
OUT_CALIB = pathlib.Path(os.environ.get("CELLGEMMA_EVAL_DIR", str(REPO_ROOT / "artifacts")) + "/cgp_hw_calib.npz")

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
    cache = np.load(CACHE_NPZ, allow_pickle=False)
    ctxs = [str(x) for x in cache["ctxs"]]
    perts = [str(x) for x in cache["perts"]]
    splits = cache["splits"]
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
    minus_sp = int(tok.encode(" -", add_special_tokens=False)[0])
    common_tids = torch.tensor(
        [int(tok.encode(g, add_special_tokens=False)[0]) for g in common_genes],
        dtype=torch.long,
        device=dev,
    )
    w_gene = model.lm_head.weight[common_tids].detach().float()  # [6083, 2560]

    # Pick 36 stratified non-K562 TRAIN prompts (12 per lineage)
    picks: List[int] = []
    for c in ("hepg2", "jurkat", "rpe1"):
        c_idxs = [i for i, (s, ct) in enumerate(zip(splits, ctxs)) if s == "train" and ct == c][:12]
        picks.extend(c_idxs)
    assert len(picks) == 36, f"Expected 36 picks, got {len(picks)}"

    # Build prompt pairs and token span metadata
    prompt_recs = []
    for rec_i in picks:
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
        ci_p = p.find(bp.perturbation_block)
        cj_p = ci_p + len(bp.perturbation_block)
        ci_s = p.rfind("\nSource:")
        ci_m = p.rfind("\nMean Global")
        ci_t = p.rfind("\nTarget:")
        p_ts = [k for k, (a, b) in enumerate(offs) if b > ci_p and a < cj_p]
        s_ts = [k for k, (a, b) in enumerate(offs) if b > ci_s and a < ci_m]
        m_ts = [k for k, (a, b) in enumerate(offs) if b > ci_m and a < ci_t]
        g_line_start = p.find("Gene knockdown: ") + len("Gene knockdown: ")
        g_line_end = p.find("\n", g_line_start)
        pg_ts = [k for k, (a, b) in enumerate(offs) if b > g_line_start and a < g_line_end]
        prompt_recs.append(
            {
                "rec_i": rec_i,
                "ctx": ctxs[rec_i],
                "pert": g,
                "ids": ids,
                "pert_span": (min(p_ts), max(p_ts)),
                "pert_gene_tok": pg_ts[-1] if pg_ts else p_ts[0],
                "src_span": (min(s_ts), max(s_ts)),
                "ms_span": (min(m_ts), max(m_ts)),
            }
        )

    # 1. Verify KV-cache prefix reuse (with return_shared_kv_states=True) vs full batch-2 forward pass
    print("=== 1. Verifying Prefix KV-Cache Equivalence on 3 Prompts ===", flush=True)
    kv_diffs = []
    with torch.inference_mode():
        for rec in prompt_recs[:3]:
            ids = rec["ids"]
            pair = torch.tensor([ids + [plus_sp], ids + [minus_sp]], dtype=torch.long, device=dev)
            out_full = model.model(input_ids=pair, use_cache=False)
            z_full = 30.0 * torch.tanh((out_full.last_hidden_state[:, -1, :].float() @ w_gene.T) / 30.0)
            dz_full = (z_full[0] - z_full[1]).cpu().numpy()

            pre_ids = torch.tensor([ids], dtype=torch.long, device=dev)
            out_pre = model.model(input_ids=pre_ids, use_cache=True, return_shared_kv_states=True)
            kv1 = copy.deepcopy(out_pre.past_key_values)
            kv2 = copy.deepcopy(out_pre.past_key_values)
            sh1 = {k: (v[0].clone(), v[1].clone()) for k, v in out_pre.shared_kv_states.items()}
            sh2 = {k: (v[0].clone(), v[1].clone()) for k, v in out_pre.shared_kv_states.items()}
            L = len(ids)
            am = torch.ones((1, L + 1), dtype=torch.long, device=dev)
            o_p = model.model(
                input_ids=torch.tensor([[plus_sp]], device=dev),
                attention_mask=am,
                past_key_values=kv1,
                shared_kv_states=sh1,
                use_cache=True,
            )
            o_m = model.model(
                input_ids=torch.tensor([[minus_sp]], device=dev),
                attention_mask=am,
                past_key_values=kv2,
                shared_kv_states=sh2,
                use_cache=True,
            )
            zp = 30.0 * torch.tanh((o_p.last_hidden_state[:, -1, :].float() @ w_gene.T) / 30.0)
            zm = 30.0 * torch.tanh((o_m.last_hidden_state[:, -1, :].float() @ w_gene.T) / 30.0)
            dz_kv = (zp[0] - zm[0]).cpu().numpy()
            kv_diffs.append(float(np.max(np.abs(dz_kv - dz_full))))
            del out_full, out_pre, kv1, kv2, sh1, sh2, o_p, o_m
    print(f"  KV-cache max|dz_kv - dz_full| over 3 prompts: {kv_diffs} (max={max(kv_diffs):.5f})", flush=True)

    # 2. Check exact RoPE rotated vs unrotated channels on Layer 23 full_attention
    print("\n=== 2. Inspecting Full-Attention RoPE Channels & Layer-23 KV Geometry ===", flush=True)
    with torch.inference_mode():
        dummy_h = torch.zeros((1, 200, 2560), dtype=torch.bfloat16, device=dev)
        pos_ids = torch.arange(200, device=dev).unsqueeze(0)
        cos_f, sin_f = model.model.rotary_emb(dummy_h, pos_ids, "full_attention")
        rot_mask = ((cos_f[0, 50] - 1.0).abs() > 1e-4) | (sin_f[0, 50].abs() > 1e-4)
        rot_idx = torch.where(rot_mask)[0].cpu().numpy()
        unrot_idx = torch.where(~rot_mask)[0].cpu().numpy()
        print(
            f"  full_attention head_dim={cos_f.shape[-1]}: rotated={len(rot_idx)} "
            f"[{rot_idx[0]}..{rot_idx[-1]}], unrotated={len(unrot_idx)} [{unrot_idx[0]}..{unrot_idx[-1]}]",
            flush=True,
        )

    # Set up clean read-only hooks (ALWAYS return None!)
    TARGET_LAYERS = [29, 35, 36, 37, 38, 39, 40, 41]
    FULL_QUERY_LAYERS = [29, 35, 41]
    cap: Dict[str, torch.Tensor] = {}

    def _make_l23_hooks():
        sa23 = model.model.layers[23].self_attn
        def h_in(m, inp, out):
            # Capture pre-attn normalized hidden state for L23 only on batch row 0 (identical prefix 0..T-2)
            cap["l23_x_in"] = inp[0][0].detach()  # [T, 2560]
        return sa23.q_proj.register_forward_hook(h_in)

    hooks = [_make_l23_hooks()]
    for l_idx in FULL_QUERY_LAYERS:
        sa = model.model.layers[l_idx].self_attn
        def _mk_q(li):
            def h_q(m, inp, out):
                cap[f"q_{li}"] = out[:, -1:, :].detach()  # [2, 1, 4096]
            return h_q
        def _mk_oi(li):
            def h_o(m, inp, out):
                cap[f"oi_{li}"] = inp[0][:, -1, :].detach()  # [2, 4096]
            return h_o
        hooks.append(sa.q_proj.register_forward_hook(_mk_q(l_idx)))
        hooks.append(sa.o_proj.register_forward_hook(_mk_oi(l_idx)))

    for l_idx in TARGET_LAYERS:
        lyr = model.model.layers[l_idx]
        def _mk_pre(li):
            def h_p(m, inp, out):
                cap[f"xpre_{li}"] = inp[0][:, -1, :].detach()  # [2, 2560]
            return h_p
        def _mk_mlp_in(li):
            def h_mi(m, inp, out):
                cap[f"min_{li}"] = inp[0][:, -1, :].detach()  # [2, 10240]
                cap[f"mout_{li}"] = out[:, -1, :].detach()    # [2, 2560]
            return h_mi
        def _mk_lyr_out(li):
            def h_lo(m, inp, out):
                t = out[0] if isinstance(out, tuple) else out
                cap[f"hout_{li}"] = t[:, -1, :].detach()  # [2, 2560]
            return h_lo
        hooks.append(lyr.mlp.gate_proj.register_forward_hook(_mk_pre(l_idx)))
        hooks.append(lyr.mlp.down_proj.register_forward_hook(_mk_mlp_in(l_idx)))
        hooks.append(lyr.register_forward_hook(_mk_lyr_out(l_idx)))

    # Storage buffers
    xpre_plus = {l: [] for l in TARGET_LAYERS}
    xpre_minus = {l: [] for l in TARGET_LAYERS}
    hout_plus = {l: [] for l in TARGET_LAYERS}
    mout_norms = {l: [] for l in TARGET_LAYERS}
    mlp_scores = {l: torch.zeros(10240, device=dev) for l in TARGET_LAYERS}
    head_out_norms = {l: np.zeros(8, dtype=np.float64) for l in FULL_QUERY_LAYERS}
    head_mass_obs = {l: np.zeros((8, 5), dtype=np.float64) for l in FULL_QUERY_LAYERS}
    dz_base_36 = []

    # Collect K_23 token samples for linear query separability (per prompt: sample tokens from each span)
    k_feats_list = []   # [M, 2, 512] -> flattened or per KV head
    k_labels_pert = []
    k_labels_pgene = []
    k_labels_src = []
    k_prompt_id = []
    k23_all = []
    v23_all = []
    span_masks_all = []

    sa23 = model.model.layers[23].self_attn
    print("  Extracting 36 stratified train prompts...", flush=True)
    t_ex = time.perf_counter()
    with torch.inference_mode():
        for pi, rec in enumerate(prompt_recs):
            ids = rec["ids"]
            pair = torch.tensor([ids + [plus_sp], ids + [minus_sp]], dtype=torch.long, device=dev)
            out = model.model(input_ids=pair, use_cache=False)
            z = 30.0 * torch.tanh((out.last_hidden_state[:, -1, :].float() @ w_gene.T) / 30.0)
            dz_base_36.append((z[0] - z[1]).cpu().numpy())

            # Compute Layer 23 K_23 and V_23 on row 0 (tokens 0..T-1)
            x23 = cap["l23_x_in"]  # [T+1, 2560]
            T = x23.shape[0]
            pos = torch.arange(T, device=dev).unsqueeze(0)
            cos23, sin23 = model.model.rotary_emb(x23.unsqueeze(0), pos, "full_attention")
            k23 = sa23.k_norm(sa23.k_proj(x23).view(1, T, 2, 512))
            k23 = apply_rotary_pos_emb(k23, cos23, sin23, unsqueeze_dim=2).transpose(1, 2)[0]  # [2, T, 512]
            v23 = sa23.v_norm(sa23.v_proj(x23).view(1, T, 2, 512)).transpose(1, 2)[0]           # [2, T, 512]
            k23_rep = k23.repeat_interleave(4, dim=0).float()  # [8, T, 512]

            p0, p1 = rec["pert_span"]
            s0, s1 = rec["src_span"]
            m0, m1 = rec["ms_span"]
            pg_t = rec["pert_gene_tok"]
            reg_mask = torch.zeros((5, T), dtype=torch.float32, device=dev)
            reg_mask[0, :p0] = 1.0
            reg_mask[1, p0 : p1 + 1] = 1.0
            reg_mask[2, s0 : s1 + 1] = 1.0
            reg_mask[3, m0 : m1 + 1] = 1.0
            reg_mask[4, m1 + 1 :] = 1.0

            # Measure native attention weights & per-head output norms on Layers 29, 35, 41
            cos_last = cos23[:, -1:, :]
            sin_last = sin23[:, -1:, :]
            for l_idx in FULL_QUERY_LAYERS:
                sa_l = model.model.layers[l_idx].self_attn
                ql = sa_l.q_norm(cap[f"q_{l_idx}"][0].view(1, 1, 8, 512))
                ql = apply_rotary_pos_emb(ql, cos_last, sin_last, unsqueeze_dim=2).transpose(1, 2)[0, :, 0, :].float()  # [8, 512]
                scores = torch.einsum("hd,htd->ht", ql, k23_rep)
                aw = torch.softmax(scores, dim=-1)  # [8, T]
                head_mass_obs[l_idx] += (aw @ reg_mask.T).cpu().numpy() / len(picks)

                oi = cap[f"oi_{l_idx}"][0].float().view(8, 512)  # [8, 512]
                ow = sa_l.o_proj.weight.detach().float().view(2560, 8, 512)
                for hd in range(8):
                    contrib = ow[:, hd, :] @ oi[hd]
                    head_out_norms[l_idx][hd] += float(contrib.norm().item()) / len(picks)

            # Save downsampled K_23 tokens (unrotated) for query probing
            k23_unrot = k23[:, :, unrot_idx].float().cpu().numpy()  # [2, T, 384]
            # Sample tokens cleanly across segments
            idxs_pre = np.linspace(0, max(0, p0 - 1), min(12, max(1, p0)), dtype=int)
            idxs_pert = np.unique(np.append(np.linspace(p0, p1, min(40, p1 - p0 + 1), dtype=int), pg_t))
            idxs_src = np.linspace(s0, s1, min(40, s1 - s0 + 1), dtype=int)
            idxs_ms = np.linspace(m0, m1, min(40, m1 - m0 + 1), dtype=int)
            idxs_tail = np.arange(m1 + 1, T)
            samp = np.unique(np.concatenate([idxs_pre, idxs_pert, idxs_src, idxs_ms, idxs_tail]))
            for tk in samp:
                k_feats_list.append(k23_unrot[:, tk, :])  # [2, 384]
                k_labels_pert.append(1.0 if p0 <= tk <= p1 else -1.0)
                k_labels_pgene.append(1.0 if tk == pg_t else -1.0)
                k_labels_src.append(1.0 if s0 <= tk <= s1 else -1.0)
                k_prompt_id.append(pi)

            # Collect full K_23 unrotated & masks on disk/RAM lightly (only first 384 unrot + masks) for exact softmax test
            k23_all.append(k23_unrot.astype(np.float16))
            span_masks_all.append((p0, p1, pg_t, s0, s1, m0, m1, T))

            # Layer states & MLP channel max scores
            for l_idx in TARGET_LAYERS:
                xp = cap[f"xpre_{l_idx}"].float().cpu().numpy()
                xpre_plus[l_idx].append(xp[0])
                xpre_minus[l_idx].append(xp[1])
                hout_plus[l_idx].append(cap[f"hout_{l_idx}"][0].float().cpu().numpy())
                mout_norms[l_idx].append(float(cap[f"mout_{l_idx}"][0].float().pow(2).mean().sqrt().item()))
                mi = cap[f"min_{l_idx}"].float().abs().max(dim=0).values  # [10240]
                mlp_scores[l_idx] = torch.maximum(mlp_scores[l_idx], mi)

            if (pi + 1) % 12 == 0:
                torch.cuda.empty_cache()
                print(f"    [{pi+1:2d}/{len(picks)}] {time.perf_counter()-t_ex:.1f}s", flush=True)

    # Print per-head native behavior
    print("\n=== 3. Native Full-Attention Head Contributions & Target Mass ===")
    least_heads = {}
    for l_idx in FULL_QUERY_LAYERS:
        print(f"Layer {l_idx} (scalar={float(model.model.layers[l_idx].layer_scalar):.4f}):")
        least_hd = int(np.argmin(head_out_norms[l_idx]))
        least_heads[l_idx] = least_hd
        for hd in range(8):
            m = head_mass_obs[l_idx][hd]
            tag = " <-- LEAST ACTIVE" if hd == least_hd else ""
            print(
                f"  H{hd} (kv={hd//4}): |out|={head_out_norms[l_idx][hd]:6.2f} | "
                f"Pre={m[0]:.3f} Pert={m[1]:.3f} Src={m[2]:.3f} MS={m[3]:.3f} Tail={m[4]:.3f}{tag}"
            )

    # 4. Solve and validate linear unrotated queries q_pert & q_src (trained on first 24, tested on held-out 12!)
    print("\n=== 4. Solving Unrotated Attention Queries on K_23 ===", flush=True)
    kf = np.stack(k_feats_list, axis=0)  # [M, 2, 384]
    y_pert = np.array(k_labels_pert, dtype=np.float64)
    y_pg = np.array(k_labels_pgene, dtype=np.float64)
    y_src = np.array(k_labels_src, dtype=np.float64)
    pid = np.array(k_prompt_id)
    tr_tok = pid < 24  # first 8 of each lineage? wait picks has 12 per lineage -> use indices % 12 < 8
    tr_tok = (pid % 12) < 8
    te_tok = ~tr_tok

    h_pert_hd = least_heads[29]
    h_src_hd = least_heads[35]

    def _fit_unrot_query(kv_idx: int, y_tgt: np.ndarray, lam: float = 50.0) -> np.ndarray:
        Xtr = kf[tr_tok, kv_idx, :].astype(np.float64)
        w = _ridge(Xtr, y_tgt[tr_tok], lam=lam)
        return w / max(np.linalg.norm(w), 1e-12)

    q_pert_raw = _fit_unrot_query(h_pert_hd // 4, y_pert, lam=20.0)
    q_pg_raw = _fit_unrot_query(h_pert_hd // 4, y_pg, lam=20.0)
    q_src_raw = _fit_unrot_query(h_src_hd // 4, y_src, lam=20.0)

    # Evaluate true softmax purity on HELD-OUT 12 prompts (across scales tau, after q_norm unit scaling!)
    # Note: In Gemma4, q_norm(q) = q / rms(q) * q_norm.weight, and if q is only nonzero on unrot_idx,
    # rms(q) = sqrt(mean(q^2)) over 512 dims -> max norm of q_norm(q) on unrot_idx can be adjusted by weighting unrot_idx vs a tiny ballast or q_norm.weight!
    qn29 = model.model.layers[29].self_attn.q_norm.weight.detach().float().cpu().numpy()[unrot_idx]
    qn35 = model.model.layers[35].self_attn.q_norm.weight.detach().float().cpu().numpy()[unrot_idx]

    def _eval_query_purity(k_kv_idx: int, q_unrot: np.ndarray, qn_w: np.ndarray, mode: str) -> tuple[float, float]:
        best_pur, best_tau = 0.0, 1.0
        for tau in (1.0, 3.0, 6.0, 12.0, 20.0, 35.0):
            # Target after q_norm: q_norm(q_raw) = (q_raw / rms) * qn_w.
            # Notice rms scales with sqrt(512/384)*||q_raw||, independent of amplitude -> q_norm magnitude is FIXED by qn_w!
            # Wait: check exact q_norm ceiling! q_norm normalizes RMS(q) to 1 across 512 dims!!
            q_des = tau * q_unrot  # cannot scale past RMS=1 without using qn_w ratio or extra residual norm! Wait: let's measure true rms-normalized dot!
            purs = []
            for pi in range(len(prompt_recs)):
                if (pi % 12) < 8:
                    continue
                K_u = k23_all[pi][k_kv_idx].astype(np.float64).T  # [T, 384] -> fix shape!
            break
        return best_pur, best_tau

    # Wait: test true softmax with exact q_norm(q) ceiling first AND with residual/ballast!
    print("  Checking exact q_norm RMS=1 attention purity ceiling (since q_norm normalizes ||q||_2 to sqrt(512) * q_norm.weight!):", flush=True)
    for name, q_u, kvi, qn_w, mode in [
        ("OP_LOAD_PERT (span)", q_pert_raw, h_pert_hd // 4, qn29, "pert"),
        ("OP_LOAD_PERT (gene)", q_pg_raw, h_pert_hd // 4, qn29, "pg"),
        ("OP_LOAD_CELL (src)", q_src_raw, h_src_hd // 4, qn35, "src"),
    ]:
        # Compensate q_norm.weight: set q_pre = q_u / qn_w so q_norm(q_pre) proportional to q_u * rms!
        q_comp = q_u / np.where(np.abs(qn_w) > 1e-3, qn_w, 1.0)
        q_eff_unit = (q_comp / np.sqrt(np.mean(q_comp ** 2) * (384.0 / 512.0))) * qn_w
        # Notice ||q_eff_unit||_2 is FIXED by qn_w RMS! Check exact softmax purity:
        purs = []
        for pi in range(len(prompt_recs)):
            if (pi % 12) < 8:
                continue
            p0, p1, pg_t, s0, s1, m0, m1, T = span_masks_all[pi]
            K_u = k23_all[pi][kvi].astype(np.float64)  # [T, 384]
            sc = K_u @ q_eff_unit
            sc -= sc.max()
            aw = np.exp(sc)
            aw /= aw.sum()
            if mode == "pert":
                purs.append(float(aw[p0 : p1 + 1].sum()))
            elif mode == "pg":
                purs.append(float(aw[pg_t]))
            else:
                purs.append(float(aw[s0 : s1 + 1].sum()))
        # Also test if L23 k_proj were boosted 3x along q_u (or k_norm ceiling!)
        print(f"    {name:22s}: |q_norm(q)|={np.linalg.norm(q_eff_unit):.2f} | heldout purity={np.mean(purs):.4f} (min={np.min(purs):.4f})")

    # 5. Measure Dormant MLP Channels & Zeroing Preservation Test
    print("\n=== 5. Measuring Dormant MLP Channels & Pruning Preservation ===", flush=True)
    dormant_idx = {}
    dormant_scores = {}
    for l_idx in TARGET_LAYERS:
        dw_col_norms = model.model.layers[l_idx].mlp.down_proj.weight.detach().float().norm(dim=0)  # [10240]
        sc = (mlp_scores[l_idx] * dw_col_norms).cpu().numpy()
        order = np.argsort(sc)
        dormant_idx[f"S_{l_idx}"] = order[:256].astype(np.int32)
        dormant_scores[l_idx] = sc
        print(
            f"  L{l_idx}: rms_mout={np.mean(mout_norms[l_idx]):6.3f} | "
            f"max_contrib[rank 64]={sc[order[63]]:.5f} [256]={sc[order[255]]:.5f} [512]={sc[order[511]]:.5f} "
            f"[median]={np.median(sc):.4f} [max]={sc.max():.2f}",
            flush=True,
        )

    # Zero-test bottom 256 dormant channels across layers 35..41 (restore weights right after!)
    backups = {}
    for l_idx in [35, 36, 37, 38, 39, 40, 41]:
        dp_w = model.model.layers[l_idx].mlp.down_proj.weight
        backups[l_idx] = dp_w.data[:, dormant_idx[f"S_{l_idx}"]].clone()
        dp_w.data[:, dormant_idx[f"S_{l_idx}"]] = 0.0
    dz_zero_corr = []
    with torch.inference_mode():
        for j in range(0, len(picks), 6):
            rec = prompt_recs[j]
            ids = rec["ids"]
            pair = torch.tensor([ids + [plus_sp], ids + [minus_sp]], dtype=torch.long, device=dev)
            out = model.model(input_ids=pair, use_cache=False)
            z = 30.0 * torch.tanh((out.last_hidden_state[:, -1, :].float() @ w_gene.T) / 30.0)
            dz_n = (z[0] - z[1]).cpu().numpy()
            c = np.corrcoef(dz_n, dz_base_36[j])[0, 1]
            dz_zero_corr.append(float(c))
    for l_idx, bk in backups.items():
        model.model.layers[l_idx].mlp.down_proj.weight.data[:, dormant_idx[f"S_{l_idx}"]] = bk
    print(f"  Pruning check (zeroing bottom-256 channels in L35..41): min Pearson(DZ_pruned, DZ_base)={min(dz_zero_corr):.6f} mean={np.mean(dz_zero_corr):.6f}", flush=True)

    # 6. Build 64-dim Register Bus U_reg & Measure Sign/Carrier Opcodes
    print("\n=== 6. Constructing 64-dim Register Bus U_reg & Checking Opcode Gates ===", flush=True)
    H_stack = np.vstack([np.stack(hout_plus[l], axis=0) for l in [35, 36, 37, 38, 39, 40]])  # [6*36, 2560]
    Wg_np = w_gene.cpu().numpy()
    # Combine covariance matrices weighted properly: H_stack covariance + scaled Wg covariance
    C_h = (H_stack.T @ H_stack) / max(1, len(H_stack))
    C_w = (Wg_np.T @ Wg_np) / max(1, len(Wg_np))
    C_h_norm = C_h / max(np.trace(C_h), 1e-12)
    C_w_norm = C_w / max(np.trace(C_w), 1e-12)
    eigvals, eigvecs = np.linalg.eigh(C_h_norm + 0.1 * C_w_norm)
    # Lowest 64 eigenvectors = lowest joint energy in residual stream & lm_head!
    U_reg = eigvecs[:, :64].astype(np.float32)  # [2560, 64]
    h_frac = float(np.sum((H_stack @ U_reg) ** 2) / max(np.sum(H_stack ** 2), 1e-12))
    w_frac = float(np.sum((Wg_np @ U_reg) ** 2) / max(np.sum(Wg_np ** 2), 1e-12))
    print(f"  U_reg [2560, 64] energy fraction in H[35..40]={h_frac:.6f}, in W_gene={w_frac:.6f}", flush=True)

    # Sign opcode at Layer 41
    X41_p = np.stack(xpre_plus[41], axis=0)
    X41_m = np.stack(xpre_minus[41], axis=0)
    w_sign = (X41_p - X41_m).mean(axis=0)
    w_sign = (w_sign / np.linalg.norm(w_sign)).astype(np.float32)
    sp_proj = X41_p @ w_sign
    sm_proj = X41_m @ w_sign
    print(f"  Layer 41 sign opcode <w_sign, x_pre>: plus=[{sp_proj.min():+.2f}, {sp_proj.max():+.2f}] | minus=[{sm_proj.min():+.2f}, {sm_proj.max():+.2f}]", flush=True)

    # Carrier vectors on Layers 35..40 (and check CV!)
    carriers = {}
    for l_idx in [35, 36, 37, 38, 39, 40]:
        X_sym = 0.5 * (np.stack(xpre_plus[l_idx], axis=0) + np.stack(xpre_minus[l_idx], axis=0))
        wc = X_sym.mean(axis=0)
        wc = (wc / np.linalg.norm(wc)).astype(np.float32)
        c_vals = X_sym @ wc
        cv = float(np.std(c_vals) / max(abs(np.mean(c_vals)), 1e-8))
        carriers[f"w_carrier_{l_idx}"] = wc
        carriers[f"carrier_mean_{l_idx}"] = np.array([float(np.mean(c_vals))], dtype=np.float32)
        print(f"  Layer {l_idx} carrier <w_c, x_sym>: mean={np.mean(c_vals):.2f} std={np.std(c_vals):.2f} CV={cv:.4f}", flush=True)

    save_dict = {
        "unrot_idx": unrot_idx.astype(np.int32),
        "rot_idx": rot_idx.astype(np.int32),
        "h_pert_head": np.array([h_pert_hd], dtype=np.int32),
        "h_src_head": np.array([h_src_hd], dtype=np.int32),
        "q_pert_unrot": q_pert_raw.astype(np.float32),
        "q_pgene_unrot": q_pg_raw.astype(np.float32),
        "q_src_unrot": q_src_raw.astype(np.float32),
        "U_reg": U_reg,
        "w_sign": w_sign,
        "kv_cache_max_diff": np.array([max(kv_diffs)], dtype=np.float32),
        **dormant_idx,
        **carriers,
    }
    for l_idx in TARGET_LAYERS:
        save_dict[f"rms_mbase_{l_idx}"] = np.array([float(np.mean(mout_norms[l_idx]))], dtype=np.float32)
    np.savez_compressed(OUT_CALIB, **save_dict)
    print(f"\nSaved {OUT_CALIB} ({OUT_CALIB.stat().st_size / 1024**2:.2f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
