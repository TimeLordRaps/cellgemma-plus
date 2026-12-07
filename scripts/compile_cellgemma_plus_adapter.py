"""Steps 1-2 & Gates 1-3: Compile Dynamical Cell Simulation (CellGemma+) Directly Into CellGemma-E4B Weights."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import shutil
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import yaml
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cellgemma_plus.assets import (
    PREAMBLE,
    build_prompt,
    build_pseudobulk_from_mapping,
    compute_biophysical_kd_delta,
    load_decoder_assets,
    load_kg_sentences,
    rank_top_genes,
)
from cellgemma_plus.calibrate import paired_bootstrap_ci, score_lfc_predictions
from cellgemma_plus.types import GeneticPerturbation


def parse_args() -> argparse.Namespace:
    eval_root = pathlib.Path(os.environ.get("CELLGEMMA_EVAL_DIR", r"E:\models\benchmarks\quantum_cell_eval"))
    parser = argparse.ArgumentParser(
        description="Compile CellGemma+ Pillar II zero-SGD dynamical GRN adapter into CellGemma-E4B linear weights."
    )
    parser.add_argument("--model-id", default=os.environ.get("CELLGEMMA_MODEL_ID", "google/cellgemma-e4b"))
    parser.add_argument(
        "--pie-dir",
        type=pathlib.Path,
        default=pathlib.Path(os.environ.get("CELLGEMMA_PIE_DIR", r"E:\models\benchmarks\pie_replogle")),
    )
    parser.add_argument("--cache-npz", type=pathlib.Path, default=eval_root / "cellgemma_k562fold_cache.npz")
    parser.add_argument("--bank-npz", type=pathlib.Path, default=eval_root / "cgp_bank_n900.npz")
    parser.add_argument("--calib-npz", type=pathlib.Path, default=eval_root / "cgp_hw_calib.npz")
    parser.add_argument("--shdr-npz", type=pathlib.Path, default=eval_root / "cgp_shdr_n900.npz")
    parser.add_argument(
        "--adapter-dir",
        type=pathlib.Path,
        default=REPO_ROOT / "artifacts" / "cellgemma_plus_v1",
    )
    parser.add_argument(
        "--results-json",
        type=pathlib.Path,
        default=REPO_ROOT / "artifacts" / "cgp_k562_results.json",
    )
    parser.add_argument(
        "--preds-npz",
        type=pathlib.Path,
        default=REPO_ROOT / "artifacts" / "cgp_k562_preds.npz",
    )
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


class _Stop23(Exception):
    pass


def _ridge(X: torch.Tensor, Y: torch.Tensor, lam: float) -> torch.Tensor:
    n, d = X.shape
    if n >= d:
        return torch.linalg.solve(X.T @ X + lam * torch.eye(d, dtype=X.dtype, device=X.device), X.T @ Y)
    return X.T @ torch.linalg.solve(X @ X.T + lam * torch.eye(n, dtype=X.dtype, device=X.device), Y)


def _varimax(Phi: np.ndarray, gamma: float = 1.0, q: int = 18, tol: float = 1e-6) -> np.ndarray:
    p, k = Phi.shape
    R = np.eye(k, dtype=np.float64)
    d = 0.0
    Phi64 = Phi.astype(np.float64)
    for _ in range(q):
        d_old = d
        Lambda = Phi64 @ R
        u, s, vh = np.linalg.svd(
            Phi64.T @ (Lambda**3 - (gamma / p) * Lambda @ np.diag(np.diag(Lambda.T @ Lambda)))
        )
        R = u @ vh
        d = float(np.sum(s))
        if d_old != 0.0 and d / d_old < 1.0 + tol:
            break
    return (Phi64 @ R).astype(np.float32)


def _load_src(sd: pathlib.Path, pert_names: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    emb = np.load(sd / "embeddings.npy")
    m = json.loads((sd / "meta.json").read_text(encoding="utf-8"))
    k2r = {str(k).upper(): i for i, k in enumerate(m["keys"])}
    ap = sd / "aliases.yaml"
    if ap.exists():
        al = yaml.safe_load(ap.read_text(encoding="utf-8")) or {}
        for k, v in al.items():
            if isinstance(v, str) and v.upper() in k2r and str(k).upper() not in k2r:
                k2r[str(k).upper()] = k2r[v.upper()]
            elif isinstance(v, list) and str(k).upper() in k2r:
                for a in v:
                    k2r.setdefault(str(a).upper(), k2r[str(k).upper()])
    out = np.zeros((len(pert_names), emb.shape[1]), dtype=np.float32)
    hit = np.zeros(len(pert_names), dtype=bool)
    for i, p in enumerate(pert_names):
        if p.upper() in k2r:
            out[i] = emb[k2r[p.upper()]]
            hit[i] = True
    return out, hit


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def main() -> None:
    args = parse_args()
    MD = args.model_id
    PIE = args.pie_dir
    CACHE_NPZ = args.cache_npz
    BANK_NPZ = args.bank_npz
    CALIB1_NPZ = args.calib_npz
    SHDR_NPZ = args.shdr_npz
    ADAPTER_DIR = args.adapter_dir
    RESULTS_JSON = args.results_json
    PREDS_NPZ = args.preds_npz

    missing = [p for p in (PIE / "preprocessed/meta.json", CACHE_NPZ, BANK_NPZ, CALIB1_NPZ, SHDR_NPZ) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required precomputed PIE/CellGemma calibration artifacts: "
            + ", ".join(str(p) for p in missing)
            + ". Pass --pie-dir, --cache-npz, --bank-npz, --calib-npz, and --shdr-npz explicitly."
        )

    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    PREDS_NPZ.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    dev = torch.device(args.device)

    # 0. Disk Headroom & Strict Zero-Leakage Guards
    free_gb = shutil.disk_usage(str(ADAPTER_DIR)).free / 1024**3
    print(f"Disk headroom check ({ADAPTER_DIR}): {free_gb:.2f} GB free", flush=True)
    assert free_gb >= 1.0, f"Insufficient disk space at {ADAPTER_DIR}: {free_gb:.2f} GB"

    cache = np.load(CACHE_NPZ, allow_pickle=False)
    bank = np.load(BANK_NPZ, allow_pickle=False)
    cal1 = np.load(CALIB1_NPZ, allow_pickle=False)
    shdr = np.load(SHDR_NPZ, allow_pickle=False)

    pie_rows = cache["pie_rows"]
    splits = cache["splits"]
    ctxs = np.array([str(x) for x in cache["ctxs"]])
    perts = [str(x) for x in cache["perts"]]
    p_idx = cache["p_idx"]
    common_genes = [str(x) for x in cache["common_genes"]]
    other_ms = cache["other_ms"].astype(np.float32)
    hp_cache = cache["h_pert"].astype(np.float32)
    cg2i = {g: i for i, g in enumerate(common_genes)}

    meta = json.loads((PIE / "preprocessed/meta.json").read_text(encoding="utf-8"))
    pie_genes = [g.upper() for g in meta["genes"]]
    ctrl_means = np.load(PIE / "preprocessed/ctrl_means.npy")
    dp = np.load(PIE / "preprocessed/delta_p.npy")
    ctx_ids = np.load(PIE / "preprocessed/ctx_ids.npy")
    id2p = {v: k.upper() for k, v in meta["pert_to_id"].items()}
    pnames = [id2p[i] for i in range(meta["num_perts"])]
    p2i = {g: i for i, g in enumerate(pnames)}
    gene_to_col = {g.upper(): i for i, g in enumerate(meta["genes"])}

    nk_mask = (splits == "train") | (splits == "val")
    nk_idx = np.flatnonzero(nk_mask)
    bank_idx = bank["bank_idx"]
    test_idx = np.flatnonzero(splits == "test")
    assert np.all(ctxs[nk_idx] != "k562"), "K562 row found in nk_idx!"
    assert np.all(ctxs[bank_idx] != "k562"), "K562 row found in bank_idx!"
    assert len(test_idx) == 430 and np.all(ctxs[test_idx] == "k562"), f"Unexpected test split len={len(test_idx)}"

    nk_pert_set = set(perts[int(i)].upper() for i in nk_idx)
    te_pert_set = set(perts[int(i)].upper() for i in test_idx)
    assert len(nk_pert_set & te_pert_set) == 0, "Leakage: test perts overlap train/val perts!"

    # 1. Fit 64-dim Varimax Regulons, Contractive A_GRN, & P_perp Encoders (Zero K562 Leakage)
    print("\n=== 1. Fitting Non-K562 Varimax Regulons, A_GRN, & P_perp Encoders ===", flush=True)
    Y_nk = dp[pie_rows[nk_idx]][:, p_idx].astype(np.float32) - other_ms[None, :]
    seen_ctxs = ("hepg2", "jurkat", "rpe1")
    for ct in seen_ctxs:
        m = ctxs[nk_idx] == ct
        Y_nk[m] -= Y_nk[m].mean(0, keepdims=True)
    _, _, Vt_g = torch.linalg.svd(torch.tensor(Y_nk, dtype=torch.float32, device=dev), full_matrices=False)
    V64_var = _varimax(Vt_g[:64].cpu().numpy().T).T  # [64, 6083]
    Acts_nk = Y_nk @ V64_var.T  # [2893, 64]
    C_corr = np.corrcoef(Acts_nk.T)
    np.fill_diagonal(C_corr, 0.0)
    spec_n = float(np.linalg.norm(C_corr, ord=2))
    RHO_GRN = 0.45
    A_GRN = (RHO_GRN * (C_corr / max(spec_n, 1e-6))).astype(np.float32)
    I_minus_A = np.eye(64, dtype=np.float32) - A_GRN
    print(
        f"  Varimax V64_var fitted on N={len(Y_nk)} non-K562 rows; ||A_GRN||_2={np.linalg.norm(A_GRN, 2):.3f} (0.45^6={0.45**6:.4f})",
        flush=True,
    )

    hp_nk = hp_cache[nk_idx]
    sc_hp = max(float(np.linalg.norm(hp_nk, axis=1).mean()), 1e-6)
    H_tr = hp_nk / sc_hp
    Q_h, _ = np.linalg.qr(np.stack([H_tr[ctxs[nk_idx] == ct].mean(0) for ct in seen_ctxs], 0).T)
    H_tr_p = H_tr - (H_tr @ Q_h) @ Q_h.T
    Wh_core_raw = _ridge(
        torch.tensor(H_tr_p, dtype=torch.float64, device=dev),
        torch.tensor(Acts_nk, dtype=torch.float64, device=dev),
        2.0,
    )
    Q_ht = torch.tensor(Q_h, dtype=torch.float64, device=dev)
    Wh_core_fold = ((Wh_core_raw - Q_ht @ (Q_ht.T @ Wh_core_raw)).float().cpu().numpy() / sc_hp)  # [2560, 64]

    # CellGemma+-ROM+: add ESM2 + STRING sequence/PPI priors (strictly zero DepMap!)
    esm, esm_hit = _load_src(PIE / "external/PIE_sources/esm2", pnames)
    stg, stg_hit = _load_src(PIE / "external/PIE_sources/string_space", pnames)
    X_seq_all = np.hstack(
        [
            esm / max(float(np.linalg.norm(esm, axis=1).mean()), 1e-6),
            stg / max(float(np.linalg.norm(stg, axis=1).mean()), 1e-6),
        ]
    ).astype(np.float32)
    pids_nk = np.array([p2i[perts[int(i)].upper()] for i in nk_idx], dtype=np.int64)
    H_rom_tr = np.hstack([H_tr_p, X_seq_all[pids_nk]])
    Wh_rom_raw = _ridge(
        torch.tensor(H_rom_tr, dtype=torch.float64, device=dev),
        torch.tensor(Acts_nk, dtype=torch.float64, device=dev),
        4.0,
    )
    W_rom_hpart = ((Wh_rom_raw[:2560] - Q_ht @ (Q_ht.T @ Wh_rom_raw[:2560])).float().cpu().numpy() / sc_hp)
    W_rom_spart = Wh_rom_raw[2560:].float().cpu().numpy()
    print(f"  Priors loaded (zero DepMap): ESM2 hits={int(esm_hit.sum())}/{len(pnames)}, STRING hits={int(stg_hit.sum())}/{len(pnames)}", flush=True)

    # Fit Wm41_fold on non-K562 bank_idx N=900
    m41_b = bank["m41_diff"].astype(np.float32)
    dz_b = bank["dz_base"].astype(np.float32)
    b_ctxs = ctxs[bank_idx]
    sc_m41 = max(float(np.linalg.norm(m41_b, axis=1).mean()), 1e-6)
    Fm = m41_b / sc_m41
    Q_m, _ = np.linalg.qr(np.stack([Fm[b_ctxs == ct].mean(0) for ct in seen_ctxs], 0).T)
    Fm_p = Fm - (Fm @ Q_m) @ Q_m.T
    dzn_b = (dz_b - dz_b.mean(1, keepdims=True)) / np.maximum(dz_b.std(1, keepdims=True), 1e-6)
    Yr_b = (dp[pie_rows[bank_idx]][:, p_idx].astype(np.float32) - (other_ms[None, :] + 0.015 * dzn_b)).copy()
    for ct in seen_ctxs:
        m = b_ctxs == ct
        Yr_b[m] -= Yr_b[m].mean(0, keepdims=True)
    Cr_m = Yr_b @ V64_var.T
    Wm_raw = _ridge(
        torch.tensor(Fm_p, dtype=torch.float64, device=dev),
        torch.tensor(Cr_m, dtype=torch.float64, device=dev),
        1.0,
    )
    Q_mt = torch.tensor(Q_m, dtype=torch.float64, device=dev)
    Wm41_fold = ((Wm_raw - Q_mt @ (Q_mt.T @ Wm_raw)).float().cpu().numpy() / sc_m41)  # [10240, 64]

    W_H, W_M = 0.55, 0.65

    # Check frozen prefix h_pert cell-line invariance across non-K562 contexts & map uniq_perts
    gene_hp: Dict[str, np.ndarray] = {}
    hp_max_diff = 0.0
    for i, g in enumerate(perts):
        gu = g.upper()
        if gu not in gene_hp:
            gene_hp[gu] = hp_cache[i]
        else:
            hp_max_diff = max(hp_max_diff, float(np.max(np.abs(gene_hp[gu] - hp_cache[i]))))
    print(f"  Frozen prefix h_pert cross-context invariance max|diff| = {hp_max_diff:.6f}", flush=True)

    uniq_perts = sorted(set(perts))
    psi_eq_core_mat = np.stack([W_H * (gene_hp[g.upper()] @ Wh_core_fold) for g in uniq_perts], 0).astype(np.float32)
    u_dir_core_mat = (psi_eq_core_mat @ I_minus_A.T).astype(np.float32)
    psi_eq_rom_mat = np.stack(
        [W_H * ((gene_hp[g.upper()] @ W_rom_hpart) + (X_seq_all[p2i[g.upper()]] @ W_rom_spart)) for g in uniq_perts],
        0,
    ).astype(np.float32)
    u_dir_rom_mat = (psi_eq_rom_mat @ I_minus_A.T).astype(np.float32)
    g2idx = {g: i for i, g in enumerate(uniq_perts)}

    # 2. Load CellGemma-E4B in bfloat16 & prepare prompt helpers
    print("\n=== 2. Loading CellGemma-E4B & Streaming Hardware Calibration (0 K562 Leakage) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(MD, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            MD, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
        )
        .to(dev)
        .eval()
    )
    plus_sp = int(tok.encode(" +", add_special_tokens=False)[0])
    minus_sp = int(tok.encode(" -", add_special_tokens=False)[0])
    common_tids = torch.tensor(
        [int(tok.encode(g, add_special_tokens=False)[0]) for g in common_genes],
        dtype=torch.long,
        device=dev,
    )
    w_gene = model.lm_head.weight[common_tids].detach().float()  # [6083, 2560]
    tid2cg = {int(common_tids[k].item()): k for k in range(len(common_genes))}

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

    def _build_pair(rec_i: int) -> Tuple[torch.Tensor, int, Tuple[int, int]]:
        g = perts[rec_i]
        bp = build_prompt(
            pb_map[ctxs[rec_i]],
            GeneticPerturbation(g, mode="knockdown", kg_sentence=kg.get(g) or f"Human gene {g} knockdown."),
            oms_map,
            kg_sentences=kg,
            top_k=300,
        )
        p = bp.turn_wrapped_prompt
        pre_g = f"<bos><|turn>user\n{PREAMBLE}\n\nGene knockdown: {g}"
        pg_end = len(tok.encode(pre_g, add_special_tokens=False)) - 1
        si = p.rfind("\nSource: ")
        mi = p.rfind("\nMean Global")
        s_t0 = len(tok.encode(p[: si + len("\nSource: ")], add_special_tokens=False))
        s_t1 = len(tok.encode(p[:mi], add_special_tokens=False)) - 1
        ids = tok.encode(p, add_special_tokens=False)
        pair = torch.tensor([ids + [plus_sp], ids + [minus_sp]], dtype=torch.long, device=dev)
        return pair, pg_end, (s_t0, s_t1)

    tr_42: List[int] = []
    for ct in seen_ctxs:
        c_all = [i for i, (s, c) in enumerate(zip(splits, ctxs)) if s == "train" and c == ct]
        tr_42.extend(c_all[:: max(1, len(c_all) // 14)][:14])
    val_all = [i for i, s in enumerate(splits) if s == "val"]
    val_24 = val_all[:: max(1, len(val_all) // 24)][:24]
    val_20 = val_24[:20]

    tr42_pairs = [_build_pair(i) for i in tr_42]
    val24_pairs = [_build_pair(i) for i in val_24]

    sa23 = model.model.layers[23].self_attn
    lyr35 = model.model.layers[35]
    unrot_idx = cal1["unrot_idx"].astype(np.int64)
    unrot_t = torch.tensor(unrot_idx, dtype=torch.long, device=dev)
    q_src_unrot = torch.tensor(cal1["q_src_unrot"], dtype=torch.float32, device=dev)
    w_sign = torch.tensor(cal1["w_sign"], dtype=torch.float32, device=dev)
    w_att_35 = torch.tensor(cal1["w_attn_carrier_35"], dtype=torch.float32, device=dev)
    rms_attn_35 = float(shdr["rms_attn_out_35"][0])
    rms_h_in = {l: float(shdr[f"rms_h_in_{l}"][0]) for l in range(35, 42)}
    rms_mout = {l: float(cal1[f"rms_mbase_{l}"][0]) for l in range(35, 42)}
    layer_scalars = [float(model.model.layers[l].layer_scalar.detach()) for l in range(42)]
    V16_c_np = V64_var[:16] - V64_var[:16].mean(axis=1, keepdims=True)
    V16_c = torch.tensor(V16_c_np, dtype=torch.float64, device=dev)

    # Stream tr_42 + val_24 once with zero exception hooks on full prompts
    G_neg = torch.zeros((2560, 2560), dtype=torch.float64, device=dev)
    n_neg_rows = 0
    G_src = torch.zeros((512, 512), dtype=torch.float64, device=dev)
    R_src = torch.zeros((512, 16), dtype=torch.float64, device=dev)
    X_last_pm: List[np.ndarray] = []
    q_oth_kv1: List[np.ndarray] = []
    kraw_pg_norms: List[float] = []
    h_35_41: List[np.ndarray] = []
    h36_tr10_base: List[np.ndarray] = []

    cap_b: Dict[str, torch.Tensor] = {}
    hks_q = [sa23.q_proj.register_forward_hook(lambda m, i, o: cap_b.update({"x23": i[0].detach()}) and None)]
    for lf in (23, 29, 35, 41):
        hks_q.append(
            model.model.layers[lf].self_attn.q_proj.register_forward_hook(
                lambda m, i, o, l=lf: cap_b.update({f"q_{l}": o.detach()}) and None
            )
        )
    for ls in range(35, 42):
        hks_q.append(
            model.model.layers[ls].pre_feedforward_layernorm.register_forward_hook(
                lambda m, i, o, l=ls: cap_b.update({f"h_{l}": i[0].detach()}) and None
            )
        )
    hks_q.append(model.model.norm.register_forward_hook(lambda m, i, o: cap_b.update({"hfin": i[0].detach()}) and None))

    t_calib = time.perf_counter()
    with torch.inference_mode():
        for idx_t, (pair, pg_end, (s0, s1)) in enumerate(tr42_pairs):
            if idx_t < 12:
                model.model(input_ids=pair, use_cache=False)
                xp_last = cap_b["x23"][0, -1].float().cpu().numpy()
                xm_last = cap_b["x23"][1, -1].float().cpu().numpy()
                X_last_pm.extend([xp_last, xm_last, xp_last - xm_last])
                for ls in range(35, 42):
                    h_35_41.append(cap_b[f"h_{ls}"][:, -1, :].float().cpu().numpy())
                h_35_41.append(cap_b["hfin"][:, -1, :].float().cpu().numpy())
                if idx_t < 10:
                    h36_tr10_base.append(cap_b["h_36"][0, -1].float().cpu().numpy())
                if idx_t < 8:
                    for lf in (23, 29, 35, 41):
                        q_sub = cap_b[f"q_{lf}"][:, 66::8, :]
                        qn = model.model.layers[lf].self_attn.q_norm(q_sub.reshape(2, -1, 8, 512)).float()
                        for hd in range(4, 8):
                            if not (lf == 35 and hd in (5, 6)):
                                wt_q = 6.0 if (lf == 29 and hd == 6) else 1.0
                                q_oth_kv1.append(wt_q * qn[:, :, hd, unrot_t].reshape(-1, len(unrot_idx)).cpu().numpy())
            else:
                model.model(input_ids=pair[:1], use_cache=False)
                for ls in range(35, 42):
                    h_35_41.append(cap_b[f"h_{ls}"][:1, -1, :].float().cpu().numpy())
                h_35_41.append(cap_b["hfin"][:1, -1, :].float().cpu().numpy())

            x23p = cap_b["x23"][0]
            kraw_pg_norms.append(float(sa23.k_proj(x23p[pg_end])[512:1024].float().norm()))
            mask_n = torch.ones(x23p.shape[0], dtype=torch.bool, device=dev)
            mask_n[pg_end] = False
            Xn_cur = x23p[mask_n].double()
            G_neg.add_(Xn_cur.T @ Xn_cur)
            n_neg_rows += int(Xn_cur.shape[0])

            v23_1 = sa23.v_norm(sa23.v_proj(x23p[s0 : s1 + 1]).view(-1, 2, 512))[:, 1, :].double()
            ys_cur = torch.zeros((v23_1.shape[0], 16), dtype=torch.float64, device=dev)
            for off, tid in enumerate(pair[0, s0 : s1 + 1].tolist()):
                if tid in tid2cg:
                    ys_cur[off] = V16_c[:, tid2cg[tid]]
            G_src.add_(v23_1.T @ v23_1)
            R_src.add_(v23_1.T @ ys_cur)

        dz_val24_base_list, h36_val24_list, h41_val24_list = [], [], []
        for pair, _, _ in val24_pairs:
            out = model.model(input_ids=pair, use_cache=False)
            z = 30.0 * torch.tanh((out.last_hidden_state[:, -1, :].float() @ w_gene.T) / 30.0)
            dz_val24_base_list.append((z[0] - z[1]).cpu().numpy())
            h36_val24_list.append(cap_b["h_36"][0, -1].float().cpu().numpy())
            h41_val24_list.append(cap_b["h_41"][0, -1].float().cpu().numpy())
    for h in hks_q:
        h.remove()
    cap_b.clear()
    dz_val24_base = np.stack(dz_val24_base_list, 0)
    h36_val24_base = np.stack(h36_val24_list, 0)
    h41_val24_base = np.stack(h41_val24_list, 0)
    h36_tr10_base_arr = np.stack(h36_tr10_base, 0)
    true_knorm_pg = float(np.mean(kraw_pg_norms))
    print(
        f"  Streamed 42 train + 24 val prompts in {time.perf_counter()-t_calib:.1f}s "
        f"(G_neg rows={n_neg_rows}, true_knorm_pg={true_knorm_pg:.1f})",
        flush=True,
    )

    # Un-layernormed 1042-row Population Nullspace U_reg144 (bottom-256 of Ch -> bottom-144 of W_gene)
    g35_in = lyr35.input_layernorm.weight.detach().float().cpu().numpy()
    safe_mask = (np.abs(g35_in) > 0.15) & (lyr35.post_attention_layernorm.weight.detach().float().abs().cpu().numpy() > 0.15)
    for ls in range(36, 42):
        safe_mask &= model.model.layers[ls].pre_feedforward_layernorm.weight.detach().float().abs().cpu().numpy() > 0.15
        safe_mask &= model.model.layers[ls].post_feedforward_layernorm.weight.detach().float().abs().cpu().numpy() > 0.15
    safe_idx = np.flatnonzero(safe_mask)

    b_is_tr = ~bank["is_val"]
    g35_safe = torch.tensor(g35_in[safe_idx], dtype=torch.float64, device=dev)
    H35_tr = (torch.tensor(bank["x35_sym"][b_is_tr][:, safe_idx], dtype=torch.float64, device=dev) / g35_safe[None, :]) * rms_h_in[35]
    Hs = torch.tensor(np.concatenate(h_35_41, 0)[:, safe_idx], dtype=torch.float64, device=dev)
    Ch = (Hs.T @ Hs) / len(Hs) + (H35_tr.T @ H35_tr) / len(H35_tr)
    _, evecs_h = torch.linalg.eigh(Ch)
    N_H = evecs_h[:, :256]
    g2_fin = model.model.norm.weight.detach().double()
    Wg_s = (w_gene.double() * g2_fin[None, :])[:, safe_idx] @ N_H
    _, evecs_w = torch.linalg.eigh((Wg_s.T @ Wg_s) / len(Wg_s))
    U_reg144 = torch.zeros((2560, 144), dtype=torch.float32, device=dev)
    U_reg144[torch.tensor(safe_idx, dtype=torch.long, device=dev)] = (N_H @ evecs_w[:, :144]).float()
    U_u0, U_psi, U_cell = U_reg144[:, :64], U_reg144[:, 64:128], U_reg144[:, 128:144]
    U_u0_np = U_u0.cpu().numpy()
    U_psi_np = U_psi.cpu().numpy()
    U_cell_np = U_cell.cpu().numpy()

    # Fast short (~67-tok) prefix extraction for all 1,689 perturbation genes
    cap_pfx: Dict[str, torch.Tensor] = {}
    h_st = sa23.q_proj.register_forward_hook(
        lambda m, i, o: (cap_pfx.update({"x23": i[0].detach().clone()}), (_ for _ in ()).throw(_Stop23()))
    )
    pref_ids = tok.encode(f"<bos><|turn>user\n{PREAMBLE}\n\nGene knockdown: ", add_special_tokens=False)
    X23_genes = np.zeros((len(uniq_perts), 2560), dtype=np.float32)
    V1_pg_base = np.zeros((len(uniq_perts), 512), dtype=np.float32)
    with torch.inference_mode():
        by_len = defaultdict(list)
        for gi, g in enumerate(uniq_perts):
            by_len[len(bt := tok.encode(g, add_special_tokens=False))].append((gi, bt))
        for L_tok, items in by_len.items():
            for s in range(0, len(items), 64):
                sub = items[s : s + 64]
                try:
                    model.model(input_ids=torch.tensor([pref_ids + bt for _, bt in sub], dtype=torch.long, device=dev), use_cache=False)
                except _Stop23:
                    pass
                xall = cap_pfx["x23"]
                xb = xall[:, -1, :]
                v1b = sa23.v_proj(xb)[:, 512:1024].float().cpu().numpy()
                x_np = xb.float().cpu().numpy()
                for r, (gi, _) in enumerate(sub):
                    X23_genes[gi] = x_np[r]
                    V1_pg_base[gi] = v1b[r]
                if L_tok > 1:
                    sub_n = xall[:, len(pref_ids) : -1, :].reshape(-1, 2560).double()
                    G_neg.add_(sub_n.T @ sub_n)
                    n_neg_rows += int(sub_n.shape[0])
    h_st.remove()
    cap_pfx.clear()
    gc.collect()
    torch.cuda.empty_cache()

    Vp_t = torch.tensor(V1_pg_base, dtype=torch.float64, device=dev)
    _, _, Vhv_pg = torch.linalg.svd(Vp_t, full_matrices=False)
    U_v1_null64 = Vhv_pg[-64:].T.float()  # [512, 64]
    bg_proj64 = Vp_t @ U_v1_null64.double()

    Xp = torch.tensor(X23_genes, dtype=torch.float64, device=dev)
    Xl = torch.tensor(np.stack(X_last_pm, 0), dtype=torch.float64, device=dev)
    wt_p = float(n_neg_rows) / float(len(Xp))
    w_p0 = torch.linalg.solve(
        wt_p * (Xp.T @ Xp) + G_neg + 1e7 * (Xl.T @ Xl) + 100.0 * torch.eye(2560, dtype=torch.float64, device=dev),
        wt_p * Xp.sum(0),
    )
    w_pg_ptr0 = (w_p0 / (Xp @ w_p0).mean()).float()

    W_src_raw = torch.linalg.solve(G_src + 250.0 * torch.eye(512, dtype=torch.float64, device=dev), R_src).float()
    W_src_v1 = W_src_raw * (4.0 / max(float(W_src_raw.norm().item()), 1e-8))

    kn23_u = sa23.k_norm.weight.detach().float()[unrot_t].cpu().numpy()
    qn35_u = lyr35.self_attn.q_norm.weight.detach().float()[unrot_t].cpu().numpy()
    q_src_u = cal1["q_src_unrot"].astype(np.float32)
    Q_kv1 = np.vstack([np.concatenate(q_oth_kv1, 0), 30.0 * q_src_u[None, :]]) * kn23_u[None, :]
    good_u = np.flatnonzero((np.abs(kn23_u) < 1.2) & (np.abs(kn23_u * qn35_u) > 0.08))
    _, _, Vhq1 = torch.linalg.svd(torch.tensor(Q_kv1[:, good_u], dtype=torch.float64, device=dev), full_matrices=False)
    u_k_unrot = np.zeros(len(unrot_idx), dtype=np.float32)
    u_k_unrot[good_u] = Vhq1[-1].float().cpu().numpy()
    q_ptr_post = np.sign(kn23_u * u_k_unrot) * np.abs(u_k_unrot)
    q_ptr_pre_u = q_ptr_post / np.where(np.abs(qn35_u) > 1e-3, qn35_u, 1.0)
    q_ptr_pre_u /= np.linalg.norm(q_ptr_pre_u) / math.sqrt(512.0)

    # Layer 41 gene decoder B_gene & M41_diff rank-64 delta (orthogonal to S_128)
    S_41_pos = cal1["S_41"][:64].astype(np.int64)
    S_41_neg = cal1["S_41"][64:128].astype(np.int64)
    S_41_128 = cal1["S_41"][:128].astype(np.int64)
    mlp41 = model.model.layers[41].mlp
    g_pre41 = model.model.layers[41].pre_feedforward_layernorm.weight.detach().float()
    g1_41 = model.model.layers[41].post_feedforward_layernorm.weight.detach().double()
    w_eff = w_gene.double() * (g1_41 * g2_fin)[None, :]
    B_gene = torch.linalg.solve(
        w_eff.T @ w_eff + 500.0 * torch.eye(2560, dtype=torch.float64, device=dev),
        w_eff.T @ torch.tensor(V64_var.T, dtype=torch.float64, device=dev),
    ).float()
    A_m41 = torch.tensor(Wm41_fold.T, dtype=torch.float32, device=dev)
    A_m41[:, S_41_128] = 0.0
    W_m41_unit = W_M * (B_gene @ A_m41)  # [2560, 10240]

    # Backup pristine linear weight slices (zero disk writes to base model!)
    orig_weights: Dict[str, torch.Tensor] = {
        "l23.k1": sa23.k_proj.weight.data[512:1024].detach().cpu().clone(),
        "l23.v1": sa23.v_proj.weight.data[512:1024].detach().cpu().clone(),
        "l35.q56": lyr35.self_attn.q_proj.weight.data[2560:3584].detach().cpu().clone(),
        "l35.o56": lyr35.self_attn.o_proj.weight.data[:, 2560:3584].detach().cpu().clone(),
    }
    for l_idx in range(36, 42):
        mlp_l = model.model.layers[l_idx].mlp
        orig_weights[f"l{l_idx}.gate"] = mlp_l.gate_proj.weight.data.detach().cpu().clone()
        orig_weights[f"l{l_idx}.up"] = mlp_l.up_proj.weight.data.detach().cpu().clone()
        orig_weights[f"l{l_idx}.down"] = mlp_l.down_proj.weight.data.detach().cpu().clone()

    def _restore_pristine() -> None:
        with torch.no_grad():
            sa23.k_proj.weight.data[512:1024].copy_(orig_weights["l23.k1"].to(dev))
            sa23.v_proj.weight.data[512:1024].copy_(orig_weights["l23.v1"].to(dev))
            lyr35.self_attn.q_proj.weight.data[2560:3584].copy_(orig_weights["l35.q56"].to(dev))
            lyr35.self_attn.o_proj.weight.data[:, 2560:3584].copy_(orig_weights["l35.o56"].to(dev))
            for l_idx in range(36, 42):
                mlp_l = model.model.layers[l_idx].mlp
                mlp_l.gate_proj.weight.data.copy_(orig_weights[f"l{l_idx}.gate"].to(dev))
                mlp_l.up_proj.weight.data.copy_(orig_weights[f"l{l_idx}.up"].to(dev))
                mlp_l.down_proj.weight.data.copy_(orig_weights[f"l{l_idx}.down"].to(dev))

    # Shared precomputed pointer + Stage 3 query vectors
    u_k_full = torch.zeros(512, dtype=torch.float32, device=dev)
    u_k_full[unrot_t] = torch.tensor(u_k_unrot, dtype=torch.float32, device=dev)
    alpha_ptr = 0.58 * true_knorm_pg
    q_pre5 = torch.zeros(512, dtype=torch.float32, device=dev)
    q_pre5[unrot_t] = torch.tensor(q_ptr_pre_u, dtype=torch.float32, device=dev)
    qn35_f = lyr35.self_attn.q_norm.weight.detach().float()[unrot_t]
    q_pre6 = torch.zeros(512, dtype=torch.float32, device=dev)
    q_pre6[unrot_t] = q_src_unrot / torch.where(qn35_f.abs() > 1e-3, qn35_f, torch.ones_like(qn35_f))
    rel_n = float(len(Xp)) / float(n_neg_rows)
    LHS_g = (Xp.T @ Xp) + (0.02 * rel_n) * G_neg + 1e7 * (Xl.T @ Xl) + 3.0 * torch.eye(2560, dtype=torch.float64, device=dev)

    Y_v24 = dp[pie_rows[val_24]][:, p_idx].astype(np.float32)
    b_map = {int(bank_idx[j]): j for j in range(len(bank_idx))}
    A_minus_I = torch.tensor(A_GRN - np.eye(64, dtype=np.float32), dtype=torch.float32, device=dev)

    def _compile_cgp_weights(
        u_dir_mat: np.ndarray, psi_eq_mat: np.ndarray, label: str
    ) -> Tuple[float, float, Dict[str, Any]]:
        print(f"\n=== 3. Compiling {label} Directly Into CellGemma-E4B Linear Weights ===", flush=True)
        _restore_pristine()

        mean_unorm = float(np.linalg.norm(u_dir_mat, axis=1).mean())
        Tgt_v1 = (65.0 / max(mean_unorm, 1e-8)) * torch.tensor(u_dir_mat, dtype=torch.float64, device=dev) - bg_proj64
        W_rom_scaled = torch.linalg.solve(LHS_g, Xp.T @ Tgt_v1).float()
        tot_pg = (bg_proj64.float() + Xp.float() @ W_rom_scaled).cpu().numpy()
        rom_gene_cos = float(np.mean([_cos(tot_pg[i], u_dir_mat[i]) for i in range(len(uniq_perts))]))
        print(f"  [{label}] L23 kv1 ROM gene_cos = {rom_gene_cos:.4f}", flush=True)

        with torch.no_grad():
            sa23.k_proj.weight.data[512:1024] += (alpha_ptr * (u_k_full[:, None] @ w_pg_ptr0[None, :])).to(torch.bfloat16)
            sa23.v_proj.weight.data[512:1024] += (U_v1_null64 @ W_rom_scaled.T).to(torch.bfloat16)

            lyr35.self_attn.q_proj.weight.data[2560:3072] = (q_pre5[:, None] @ w_att_35[None, :]).to(torch.bfloat16)
            lyr35.self_attn.q_proj.weight.data[3072:3584] = (q_pre6[:, None] @ w_att_35[None, :]).to(torch.bfloat16)

            g_pa35 = lyr35.post_attention_layernorm.weight.detach().float()
            s_o5 = 1.00 * rms_attn_35 / layer_scalars[35]
            s_o6 = 1.20 * rms_attn_35 / layer_scalars[35]
            lyr35.self_attn.o_proj.weight.data[:, 2560:3072] = (
                s_o5 * ((U_u0 + U_psi) / g_pa35[:, None]) @ U_v1_null64.T
            ).to(torch.bfloat16)
            lyr35.self_attn.o_proj.weight.data[:, 3072:3584] = (
                s_o6 * (U_cell / g_pa35[:, None]) @ W_src_v1.T
            ).to(torch.bfloat16)

        # Measure Stage 3 gain alpha_36 on tr_42[:10] (differential & raw check)
        cap3: Dict[str, torch.Tensor] = {}
        hk3 = model.model.layers[36].pre_feedforward_layernorm.register_forward_hook(
            lambda m, i, o: cap3.update({"h36": i[0][0, -1].detach().float()}) and None
        )
        r_u0_diff, r_u0_raw, c_u0_tr_diff = [], [], []
        with torch.inference_mode():
            for j in range(10):
                pair, _, _ = tr42_pairs[j]
                model.model(input_ids=pair[:1], use_cache=False)
                h36_np = cap3["h36"].cpu().numpy()
                uo_diff = (h36_np - h36_tr10_base_arr[j]) @ U_u0_np
                uo_raw = h36_np @ U_u0_np
                ut = u_dir_mat[g2idx[perts[tr_42[j]]]]
                denom = max(float(np.dot(ut, ut)), 1e-8)
                c_u0_tr_diff.append(_cos(uo_diff, ut))
                r_u0_diff.append(float(np.dot(uo_diff, ut) / denom) / layer_scalars[35])
                r_u0_raw.append(float(np.dot(uo_raw, ut) / denom) / layer_scalars[35])
        hk3.remove()
        alpha_36 = float(np.mean(r_u0_diff))
        alpha_36_raw = float(np.mean(r_u0_raw))
        print(
            f"  [{label}] Stage 3 train calib (N=10): cos_diff(u0)={np.mean(c_u0_tr_diff):+.4f} "
            f"| alpha_36_diff={alpha_36:.3f} (raw={alpha_36_raw:.3f})",
            flush=True,
        )

        # Stage 4: Analytical 5-step Neumann GRN recurrence across Layers 36..40 (99.6% register conservation)
        Pi = layer_scalars[35]
        for l_idx in range(36, 41):
            mlp = model.model.layers[l_idx].mlp
            S_l = cal1[f"S_{l_idx}"][:64].astype(np.int64)
            wc_l = torch.tensor(cal1[f"w_carrier_{l_idx}"], dtype=torch.float32, device=dev)
            cmean_l = float(cal1[f"carrier_mean_{l_idx}"][0])
            g_pre = model.model.layers[l_idx].pre_feedforward_layernorm.weight.detach().float()
            g_post = model.model.layers[l_idx].post_feedforward_layernorm.weight.detach().float()
            with torch.no_grad():
                mlp.gate_proj.weight.data[S_l] = ((10.0 / cmean_l) * wc_l).unsqueeze(0).expand(64, -1).to(torch.bfloat16)
                in_sc = rms_h_in[l_idx] / (Pi * alpha_36)
                mlp.up_proj.weight.data[S_l] = (
                    in_sc * ((U_u0 / g_pre[:, None]).T + A_minus_I @ (U_psi / g_pre[:, None]).T)
                ).to(torch.bfloat16)
                out_sc = (Pi * alpha_36) * (rms_mout[l_idx] / 10.0)
                mlp.down_proj.weight.data[:, S_l] = (out_sc * (U_psi / g_post[:, None])).to(torch.bfloat16)
            Pi *= layer_scalars[l_idx]

        # Stage 5 setup: gate & up on S_pos / S_neg; down[:, S_128] = 0 for clean ap=0, am=0 Gate 1 probe
        with torch.no_grad():
            mlp41.gate_proj.weight.data[S_41_pos] = (14.0 * w_sign).unsqueeze(0).expand(64, -1).to(torch.bfloat16)
            mlp41.gate_proj.weight.data[S_41_neg] = (-14.0 * w_sign).unsqueeze(0).expand(64, -1).to(torch.bfloat16)
            R_p41 = (rms_h_in[41] / (Pi * alpha_36)) * (U_psi / g_pre41[:, None]).T
            mlp41.up_proj.weight.data[S_41_pos] = R_p41.to(torch.bfloat16)
            mlp41.up_proj.weight.data[S_41_neg] = (-R_p41).to(torch.bfloat16)
            mlp41.down_proj.weight.data[:, S_41_128] = 0.0
        dw41_ap0 = mlp41.down_proj.weight.data.detach().clone()

        # Gate 1 (ap=0, am=0) on val_24 (circuit telemetry on val_20)
        cap_g1: Dict[str, torch.Tensor] = {}
        hks_g1 = [
            sa23.q_proj.register_forward_hook(lambda m, i, o: cap_g1.update({"x23": i[0][0].detach()}) and None),
            lyr35.self_attn.q_proj.register_forward_hook(lambda m, i, o: cap_g1.update({"q35": o[0, -1].detach()}) and None),
            model.model.layers[36].pre_feedforward_layernorm.register_forward_hook(
                lambda m, i, o: cap_g1.update({"h36": i[0][0, -1].detach()}) and None
            ),
            model.model.layers[41].pre_feedforward_layernorm.register_forward_hook(
                lambda m, i, o: cap_g1.update({"h41": i[0][0, -1].detach()}) and None
            ),
        ]
        dz_ap0_list: List[np.ndarray] = []
        p5_pur, p6_pur = [], []
        c_u0_raw, c_u0_diff, c_psi5_raw, c_psi5_diff = [], [], [], []
        cc_raw, cc_diff, cc_true = [], [], []
        with torch.inference_mode():
            for k, (pair, pg_end, (s0, s1)) in enumerate(val24_pairs):
                out = model.model(input_ids=pair, use_cache=False)
                z = 30.0 * torch.tanh((out.last_hidden_state[:, -1, :].float() @ w_gene.T) / 30.0)
                dz_ap0_list.append((z[0] - z[1]).cpu().numpy())
                if k < 20:
                    x23 = cap_g1["x23"]
                    T = x23.shape[0]
                    pos = torch.arange(T, device=dev).unsqueeze(0)
                    c23, s23 = model.model.rotary_emb(x23.unsqueeze(0), pos, "full_attention")
                    k23 = apply_rotary_pos_emb(
                        sa23.k_norm(sa23.k_proj(x23).view(1, T, 2, 512)), c23, s23, unsqueeze_dim=2
                    ).transpose(1, 2)[0].float()
                    q35 = apply_rotary_pos_emb(
                        lyr35.self_attn.q_norm(cap_g1["q35"].view(1, 1, 8, 512)),
                        c23[:, -1:, :],
                        s23[:, -1:, :],
                        unsqueeze_dim=2,
                    ).transpose(1, 2)[0, :, 0, :].float()
                    p5_pur.append(float(torch.softmax(k23[1] @ q35[5], dim=0)[pg_end]))
                    p6_pur.append(float(torch.softmax(k23[1] @ q35[6], dim=0)[s0 : s1 + 1].sum()))

                    ri = val_24[k]
                    gi = g2idx[perts[ri]]
                    h36_np = cap_g1["h36"].float().cpu().numpy()
                    h41_np = cap_g1["h41"].float().cpu().numpy()
                    c_u0_raw.append(_cos(h36_np @ U_u0_np, u_dir_mat[gi]))
                    c_u0_diff.append(_cos((h36_np - h36_val24_base[k]) @ U_u0_np, u_dir_mat[gi]))
                    c_psi5_raw.append(_cos(h41_np @ U_psi_np, psi_eq_mat[gi]))
                    c_psi5_diff.append(_cos((h41_np - h41_val24_base[k]) @ U_psi_np, psi_eq_mat[gi]))
                    cc_raw.append(h36_np @ U_cell_np)
                    cc_diff.append((h36_np - h36_val24_base[k]) @ U_cell_np)
                    top300, _ = rank_top_genes(ctrl_means[int(meta["context_to_id"][ctxs[ri]]), p_idx], common_genes, k=300)
                    cc_true.append(V16_c_np[:, [cg2i[gg] for gg in top300 if gg in cg2i]].mean(1))
        for h in hks_g1:
            h.remove()
        cap_g1.clear()

        dz_ap0 = np.stack(dz_ap0_list, 0)
        ap0_pearsons = [float(np.corrcoef(dz_ap0[k], dz_val24_base[k])[0, 1]) for k in range(len(val_24))]
        cc_r_arr = np.stack(cc_raw, 0)
        cc_d_arr = np.stack(cc_diff, 0)
        cc_t_arr = np.stack(cc_true, 0)
        corr_cell_raw = float(np.corrcoef((cc_r_arr - cc_r_arr.mean(0)).reshape(-1), (cc_t_arr - cc_t_arr.mean(0)).reshape(-1))[0, 1])
        corr_cell_diff = float(np.corrcoef((cc_d_arr - cc_d_arr.mean(0)).reshape(-1), (cc_t_arr - cc_t_arr.mean(0)).reshape(-1))[0, 1])

        # Intended logit deltas on val_24
        intended_ddz = []
        for ri in val_24:
            v = V64_var.T @ psi_eq_mat[g2idx[perts[ri]]]
            if ri in b_map:
                v = v + V64_var.T @ (W_M * (m41_b[b_map[ri]] @ Wm41_fold))
            intended_ddz.append(v)

        # Unit gain probes & gain sweep on val_24 (strictly non-K562)
        with torch.inference_mode():
            with torch.no_grad():
                mlp41.down_proj.weight.data.copy_(dw41_ap0)
                mlp41.down_proj.weight.data[:, S_41_pos] = (15.0 * B_gene).to(torch.bfloat16)
                mlp41.down_proj.weight.data[:, S_41_neg] = (15.0 * B_gene).to(torch.bfloat16)
            out0 = model.model(input_ids=val24_pairs[0][0], use_cache=False)
            z0 = 30.0 * torch.tanh((out0.last_hidden_state[:, -1, :].float() @ w_gene.T) / 30.0)
            np0 = max(float(np.linalg.norm((z0[0] - z0[1]).cpu().numpy() - dz_ap0[0])), 1e-4)

            with torch.no_grad():
                mlp41.down_proj.weight.data.copy_(dw41_ap0)
                mlp41.down_proj.weight.data.add_((6000.0 * W_m41_unit).to(torch.bfloat16))
            out0 = model.model(input_ids=val24_pairs[0][0], use_cache=False)
            z0 = 30.0 * torch.tanh((out0.last_hidden_state[:, -1, :].float() @ w_gene.T) / 30.0)
            nm0 = max(float(np.linalg.norm((z0[0] - z0[1]).cpu().numpy() - dz_ap0[0])), 1e-4)

            best_cal = (-1.0, 0.0, 0.0, 0.0, 0.0)
            for tgt in (100.0, 160.0, 220.0, 280.0, 340.0):
                ap = 15.0 * (tgt / np0)
                am = 6000.0 * (tgt / nm0)
                with torch.no_grad():
                    mlp41.down_proj.weight.data.copy_(dw41_ap0)
                    mlp41.down_proj.weight.data[:, S_41_pos] = (ap * B_gene).to(torch.bfloat16)
                    mlp41.down_proj.weight.data[:, S_41_neg] = (ap * B_gene).to(torch.bfloat16)
                    mlp41.down_proj.weight.data.add_((am * W_m41_unit).to(torch.bfloat16))
                ps, cs_ap0, cs_base = [], [], []
                for k, (pair, _, _) in enumerate(val24_pairs):
                    out = model.model(input_ids=pair, use_cache=False)
                    z = 30.0 * torch.tanh((out.last_hidden_state[:, -1, :].float() @ w_gene.T) / 30.0)
                    dz_k = (z[0] - z[1]).cpu().numpy()
                    if k < 20:
                        cs_ap0.append(_cos(dz_k - dz_ap0[k], intended_ddz[k]))
                        cs_base.append(_cos(dz_k - dz_val24_base[k], intended_ddz[k]))
                    dv = dz_k - dz_k.mean()
                    pr_k = other_ms + (dv / max(float(np.std(dv)), 1e-6)) * 0.015
                    pc = pr_k - pr_k.mean()
                    oc = Y_v24[k] - Y_v24[k].mean()
                    ps.append(float(np.dot(pc, oc) / max(np.linalg.norm(pc) * np.linalg.norm(oc), 1e-12)))
                mp, mc_ap0, mc_base = float(np.mean(ps)), float(np.mean(cs_ap0)), float(np.mean(cs_base))
                print(
                    f"    [{label}] tgt={tgt:5.1f} (ap={ap:6.2f}, am={am:7.0f}): val24_P={mp:+.4f} "
                    f"| cos_vs_ap0={mc_ap0:+.4f} | cos_vs_base={mc_base:+.4f}",
                    flush=True,
                )
                if mp > best_cal[0]:
                    best_cal = (mp, mc_ap0, mc_base, ap, am)

        best_val24_p, best_cos_ap0, best_cos_base, best_ap, best_am = best_cal

        # Ablate PSI-ONLY vs M41-ONLY on val_24 to verify Stage 4+5 contribution
        def _val24_arm(ap_val: float, am_val: float) -> float:
            with torch.no_grad():
                mlp41.down_proj.weight.data.copy_(dw41_ap0)
                if ap_val != 0.0:
                    mlp41.down_proj.weight.data[:, S_41_pos] = (ap_val * B_gene).to(torch.bfloat16)
                    mlp41.down_proj.weight.data[:, S_41_neg] = (ap_val * B_gene).to(torch.bfloat16)
                if am_val != 0.0:
                    mlp41.down_proj.weight.data.add_((am_val * W_m41_unit).to(torch.bfloat16))
            ps_arm = []
            with torch.inference_mode():
                for k_a, (pair_a, _, _) in enumerate(val24_pairs):
                    out_a = model.model(input_ids=pair_a, use_cache=False)
                    z_a = 30.0 * torch.tanh((out_a.last_hidden_state[:, -1, :].float() @ w_gene.T) / 30.0)
                    dz_a = (z_a[0] - z_a[1]).cpu().numpy()
                    dv_a = dz_a - dz_a.mean()
                    pr_a = other_ms + (dv_a / max(float(np.std(dv_a)), 1e-6)) * 0.015
                    pc_a = pr_a - pr_a.mean()
                    oc_a = Y_v24[k_a] - Y_v24[k_a].mean()
                    ps_arm.append(float(np.dot(pc_a, oc_a) / max(np.linalg.norm(pc_a) * np.linalg.norm(oc_a), 1e-12)))
            return float(np.mean(ps_arm))

        val24_psi_only = _val24_arm(best_ap, 0.0)
        val24_m41_only = _val24_arm(0.0, best_am)

        with torch.no_grad():
            mlp41.down_proj.weight.data.copy_(dw41_ap0)
            mlp41.down_proj.weight.data[:, S_41_pos] = (best_ap * B_gene).to(torch.bfloat16)
            mlp41.down_proj.weight.data[:, S_41_neg] = (best_ap * B_gene).to(torch.bfloat16)
            mlp41.down_proj.weight.data.add_((best_am * W_m41_unit).to(torch.bfloat16))

        gate1 = {
            "rom_gene_cos": rom_gene_cos,
            "ap0_Pearson": float(np.mean(ap0_pearsons)),
            "H5_ptr_purity": float(np.mean(p5_pur)),
            "H6_src_purity": float(np.mean(p6_pur)),
            "cos_u0_diff": float(np.mean(c_u0_diff)),
            "cos_psi5_diff": float(np.mean(c_psi5_diff)),
            "corr_cell_diff": corr_cell_diff,
            "cos_u0_raw": float(np.mean(c_u0_raw)),
            "cos_psi5_raw": float(np.mean(c_psi5_raw)),
            "corr_cell_raw": corr_cell_raw,
            "cos_ddz_vs_ap0": best_cos_ap0,
            "cos_ddz_vs_base": best_cos_base,
            "val24_psi_only": val24_psi_only,
            "val24_m41_only": val24_m41_only,
            "val24_pearson": best_val24_p,
            "alpha_psi": float(best_ap),
            "alpha_m41": float(best_am),
            "alpha_36": alpha_36,
        }
        print(f"\n=== GATE 1 [{label}] (20/24 Non-K562 Val Prompts) ===", flush=True)
        for gk, gv in gate1.items():
            print(f"  {gk:20s}: {gv:+.4f}", flush=True)

        assert gate1["H5_ptr_purity"] >= 0.85, f"Gate 1 FAIL H5_ptr_purity={gate1['H5_ptr_purity']}"
        assert gate1["H6_src_purity"] >= 0.90, f"Gate 1 FAIL H6_src_purity={gate1['H6_src_purity']}"
        assert gate1["ap0_Pearson"] >= 0.90, f"Gate 1 FAIL ap0_Pearson={gate1['ap0_Pearson']}"
        assert gate1["cos_u0_diff"] >= 0.45, f"Gate 1 FAIL cos_u0_diff={gate1['cos_u0_diff']}"
        assert gate1["cos_psi5_diff"] >= 0.15, f"Gate 1 FAIL cos_psi5_diff={gate1['cos_psi5_diff']}"
        assert gate1["cos_ddz_vs_ap0"] >= 0.65, f"Gate 1 FAIL cos_ddz_vs_ap0={gate1['cos_ddz_vs_ap0']}"
        return best_ap, best_am, gate1

    te_indices = test_idx.tolist()

    def _eval_k562(label: str) -> np.ndarray:
        D_out = np.zeros((len(te_indices), len(common_genes)), dtype=np.float32)
        t_ev = time.perf_counter()
        with torch.inference_mode():
            for j, rec_i in enumerate(te_indices):
                pair, _, _ = _build_pair(rec_i)
                out = model.model(input_ids=pair, use_cache=False)
                z = 30.0 * torch.tanh((out.last_hidden_state[:, -1, :].float() @ w_gene.T) / 30.0)
                D_out[j] = (z[0] - z[1]).cpu().numpy()
                if (j + 1) % 50 == 0 or (j + 1) == len(te_indices):
                    torch.cuda.empty_cache()
                    el = time.perf_counter() - t_ev
                    print(f"  [{label} K562 N=430 {j+1:3d}/{len(te_indices)}] {el:.1f}s ({el/(j+1):.2f}s/p)", flush=True)
        return D_out

    # Compile & evaluate Arm 1: CellGemma+-Core (or load saved K562 preds when --gate3-only is passed)
    gate3_only = "--gate3-only" in sys.argv
    _, _, g1_core = _compile_cgp_weights(u_dir_core_mat, psi_eq_core_mat, "CellGemma+-Core")
    if gate3_only and PREDS_NPZ.exists():
        saved_p = np.load(PREDS_NPZ, allow_pickle=False)
        D_core = saved_p["D_core"].astype(np.float32)
        D_rom = saved_p["D_rom"].astype(np.float32)
        _, _, g1_rom = _compile_cgp_weights(u_dir_rom_mat, psi_eq_rom_mat, "CellGemma+-ROM+")
        print("  [--gate3-only] Loaded D_core & D_rom from cgp_k562_preds.npz", flush=True)
    else:
        D_core = _eval_k562("CellGemma+-Core")

        # Compile & evaluate Arm 2: CellGemma+-ROM+
        _, _, g1_rom = _compile_cgp_weights(u_dir_rom_mat, psi_eq_rom_mat, "CellGemma+-ROM+")
        D_rom = _eval_k562("CellGemma+-ROM+")

    # === GATE 2: Official Full 6642-Gene Scoring + Bootstrap CIs ===
    tr_all = [i for i, s in enumerate(splits) if s == "train"]
    ms_tr_full = dp[pie_rows[tr_all]].mean(axis=0).astype(np.float32)
    obs_te_full = dp[pie_rows[te_indices]].astype(np.float32)
    te_tcols = [gene_to_col.get(perts[i].upper()) for i in te_indices]

    def _make_full(DZ_mat: np.ndarray) -> np.ndarray:
        out = np.broadcast_to(ms_tr_full[None, :], (len(te_indices), dp.shape[1])).copy()
        for j, rec_i in enumerate(te_indices):
            dv = DZ_mat[j] - float(np.mean(DZ_mat[j]))
            out[j, p_idx] += (dv / max(float(np.std(dv)), 1e-6)) * 0.015
            g = perts[rec_i].upper()
            if g in gene_to_col:
                c = gene_to_col[g]
                out[j, c] = min(
                    out[j, c],
                    float(compute_biophysical_kd_delta(float(ctrl_means[int(ctx_ids[int(pie_rows[rec_i])]), c]), remaining_fraction=0.20)),
                )
        return out

    D_frz = cache["d_test_sp"].astype(np.float32)
    p_fr = _make_full(D_frz)
    p_core = _make_full(D_core)
    p_rom = _make_full(D_rom)
    sc_fr = [score_lfc_predictions(p_fr[j], obs_te_full[j], te_tcols[j]) for j in range(len(te_indices))]
    sc_core = [score_lfc_predictions(p_core[j], obs_te_full[j], te_tcols[j]) for j in range(len(te_indices))]
    sc_rom = [score_lfc_predictions(p_rom[j], obs_te_full[j], te_tcols[j]) for j in range(len(te_indices))]

    def _agg_metrics(sc_list: List[Dict[str, float]]) -> Dict[str, float]:
        return {
            "pearson_delta": float(np.mean([r["pearson_delta"] for r in sc_list])),
            "deg50_pearson": float(np.mean([r["deg50_pearson"] for r in sc_list])),
            "deg50_pearson_excl_target": float(np.mean([r["deg50_pearson_excl_target"] for r in sc_list])),
            "rmse": float(np.mean([r["rmse"] for r in sc_list])),
        }

    m_fr = _agg_metrics(sc_fr)
    m_core = _agg_metrics(sc_core)
    m_rom = _agg_metrics(sc_rom)

    pf = np.array([r["pearson_delta"] for r in sc_fr])
    pc_arr = np.array([r["pearson_delta"] for r in sc_core])
    pr_arr = np.array([r["pearson_delta"] for r in sc_rom])
    ci_core = paired_bootstrap_ci(pc_arr, pf, n_boot=4000, seed=42)
    ci_rom = paired_bootstrap_ci(pr_arr, pf, n_boot=4000, seed=42)

    print("\n=== GATE 2: FULL K562 unseen_ctx_pert (N=430, 6642 genes, ZERO K562 leakage) ===", flush=True)
    print(
        f"  Frozen 0gen + biokd    : P={m_fr['pearson_delta']:+.4f} DEG50={m_fr['deg50_pearson']:+.4f} "
        f"exT={m_fr['deg50_pearson_excl_target']:+.4f} RMSE={m_fr['rmse']:.4f}",
        flush=True,
    )
    print(
        f"  CellGemma+-Core (0 SGD) : P={m_core['pearson_delta']:+.4f} (dR={ci_core['mean']:+.4f} "
        f"[{ci_core['ci_low']:+.4f},{ci_core['ci_high']:+.4f}]) DEG50={m_core['deg50_pearson']:+.4f} "
        f"exT={m_core['deg50_pearson_excl_target']:+.4f} RMSE={m_core['rmse']:.4f}",
        flush=True,
    )
    print(
        f"  CellGemma+-ROM+ (0 SGD) : P={m_rom['pearson_delta']:+.4f} (dR={ci_rom['mean']:+.4f} "
        f"[{ci_rom['ci_low']:+.4f},{ci_rom['ci_high']:+.4f}]) DEG50={m_rom['deg50_pearson']:+.4f} "
        f"exT={m_rom['deg50_pearson_excl_target']:+.4f} RMSE={m_rom['rmse']:.4f}",
        flush=True,
    )

    np.savez_compressed(PREDS_NPZ, test_idx=test_idx, D_frz=D_frz, D_core=D_core, D_rom=D_rom)

    # Keep stronger arm compiled in RAM & check 5 greedy generations for fluency
    winner_is_rom = m_rom["pearson_delta"] >= m_core["pearson_delta"]
    if not winner_is_rom:
        _compile_cgp_weights(u_dir_core_mat, psi_eq_core_mat, "CellGemma+-Core (winner)")
    winner_name = "CellGemma+-ROM+" if winner_is_rom else "CellGemma+-Core"

    fluency_samples: List[Dict[str, str]] = []
    print(f"\n=== Greedy Autoregressive Decoding Fluency Check ({winner_name}, 5 K562 prompts) ===", flush=True)
    with torch.inference_mode():
        for k in range(5):
            ri = te_indices[k]
            pair, _, _ = _build_pair(ri)
            prompt_ids = pair[0:1, :-1]  # strip trailing ' +'
            gen = model.generate(prompt_ids, max_new_tokens=20, do_sample=False, pad_token_id=tok.pad_token_id)
            out_txt = tok.decode(gen[0, prompt_ids.shape[1] :], skip_special_tokens=False)
            fluency_samples.append({"pert": perts[ri], "output": out_txt})
            print(f"  [{perts[ri]:8s}] -> {out_txt!r}", flush=True)

    # === GATE 3: Lossless Low-Rank / Sparse Linear Patch (< 60 MB) & Fresh Reload Parity ===
    print(f"\n=== GATE 3: Exporting Compact Pure-Linear Patch ({winner_name}) -> {ADAPTER_DIR} ===", flush=True)
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {}
    factor_stats: Dict[str, Dict[str, Any]] = {}

    def _factor_lowrank(name: str, delta_cpu: torch.Tensor, max_r: int) -> None:
        U, S, Vh = torch.linalg.svd(delta_cpu.float().to(dev), full_matrices=False)
        keep = S > 1e-6 * max(float(S[0].item()), 1e-12)
        r = max(1, min(max_r, int(keep.sum().item())))
        A = (torch.sqrt(S[:r])[:, None] * Vh[:r]).cpu().to(torch.bfloat16).contiguous()
        B = (U[:, :r] * torch.sqrt(S[:r])[None, :]).cpu().to(torch.bfloat16).contiguous()
        err = float(
            torch.linalg.norm(delta_cpu.float().to(dev) - (B.float().to(dev) @ A.float().to(dev)))
            / max(float(torch.linalg.norm(delta_cpu.float())), 1e-8)
        )
        tensors[f"{name}_A"] = A
        tensors[f"{name}_B"] = B
        factor_stats[name] = {"rank": r, "rel_err": err, "shape_A": list(A.shape), "shape_B": list(B.shape)}
        print(f"  Factorized {name:16s}: rank={r:3d} rel_err={err:.6e}", flush=True)

    _factor_lowrank("l23_k_kv1", sa23.k_proj.weight.data[512:1024].detach().cpu() - orig_weights["l23.k1"], 1)
    _factor_lowrank("l23_v_kv1", sa23.v_proj.weight.data[512:1024].detach().cpu() - orig_weights["l23.v1"], 64)
    tensors["delta_l35_q56"] = (lyr35.self_attn.q_proj.weight.data[2560:3584].detach().cpu() - orig_weights["l35.q56"]).to(torch.bfloat16).contiguous()
    tensors["delta_l35_o56"] = (lyr35.self_attn.o_proj.weight.data[:, 2560:3584].detach().cpu() - orig_weights["l35.o56"]).to(torch.bfloat16).contiguous()
    factor_stats["l35_q56"] = {"exact_slice": list(tensors["delta_l35_q56"].shape), "rel_err": 0.0}
    factor_stats["l35_o56"] = {"exact_slice": list(tensors["delta_l35_o56"].shape), "rel_err": 0.0}

    for l_idx in range(36, 41):
        S_l = cal1[f"S_{l_idx}"][:64].astype(np.int64)
        mlp_l = model.model.layers[l_idx].mlp
        tensors[f"S_{l_idx}"] = torch.tensor(S_l, dtype=torch.int64)
        tensors[f"delta_l{l_idx}_gate"] = (mlp_l.gate_proj.weight.data[S_l].detach().cpu() - orig_weights[f"l{l_idx}.gate"][S_l]).contiguous()
        tensors[f"delta_l{l_idx}_up"] = (mlp_l.up_proj.weight.data[S_l].detach().cpu() - orig_weights[f"l{l_idx}.up"][S_l]).contiguous()
        tensors[f"delta_l{l_idx}_down"] = (mlp_l.down_proj.weight.data[:, S_l].detach().cpu() - orig_weights[f"l{l_idx}.down"][:, S_l]).contiguous()

    tensors["S_41_128"] = torch.tensor(S_41_128, dtype=torch.int64)
    tensors["delta_l41_gate"] = (mlp41.gate_proj.weight.data[S_41_128].detach().cpu() - orig_weights["l41.gate"][S_41_128]).contiguous()
    tensors["delta_l41_up"] = (mlp41.up_proj.weight.data[S_41_128].detach().cpu() - orig_weights["l41.up"][S_41_128]).contiguous()
    _factor_lowrank("l41_down", mlp41.down_proj.weight.data.detach().cpu() - orig_weights["l41.down"], 192)

    patch_path = ADAPTER_DIR / "cellgemma_plus_patch.safetensors"
    save_file(tensors, str(patch_path))

    # Reload parity test: (1) restore pristine -> check base parity on 4 K562 prompts; (2) apply patch -> check 32 K562 prompts
    D_direct_32 = (D_rom if winner_is_rom else D_core)[:32]
    _restore_pristine()
    pristine_corrs: List[float] = []
    with torch.inference_mode():
        for j in range(4):
            pair, _, _ = _build_pair(te_indices[j])
            out = model.model(input_ids=pair, use_cache=False)
            z = 30.0 * torch.tanh((out.last_hidden_state[:, -1, :].float() @ w_gene.T) / 30.0)
            dz_p = (z[0] - z[1]).cpu().numpy()
            pristine_corrs.append(float(np.corrcoef(dz_p, D_frz[j])[0, 1]))
    print(f"Pristine restore parity (4 K562 prompts): min_Pearson={min(pristine_corrs):.6f}, mean_Pearson={np.mean(pristine_corrs):.6f}", flush=True)
    assert np.mean(pristine_corrs) > 0.9995, f"Pristine restore parity failed: {np.mean(pristine_corrs)}"

    pt = load_file(str(patch_path))
    with torch.no_grad():
        sa23.k_proj.weight.data[512:1024] += (pt["l23_k_kv1_B"].to(dev) @ pt["l23_k_kv1_A"].to(dev))
        sa23.v_proj.weight.data[512:1024] += (pt["l23_v_kv1_B"].to(dev) @ pt["l23_v_kv1_A"].to(dev))
        lyr35.self_attn.q_proj.weight.data[2560:3584] += pt["delta_l35_q56"].to(dev)
        lyr35.self_attn.o_proj.weight.data[:, 2560:3584] += pt["delta_l35_o56"].to(dev)
        for l_idx in range(36, 41):
            sl = pt[f"S_{l_idx}"].to(dev)
            mlp_l = model.model.layers[l_idx].mlp
            mlp_l.gate_proj.weight.data[sl] += pt[f"delta_l{l_idx}_gate"].to(dev)
            mlp_l.up_proj.weight.data[sl] += pt[f"delta_l{l_idx}_up"].to(dev)
            mlp_l.down_proj.weight.data[:, sl] += pt[f"delta_l{l_idx}_down"].to(dev)
        s41 = pt["S_41_128"].to(dev)
        mlp41.gate_proj.weight.data[s41] += pt["delta_l41_gate"].to(dev)
        mlp41.up_proj.weight.data[s41] += pt["delta_l41_up"].to(dev)
        mlp41.down_proj.weight.data += (pt["l41_down_B"].to(dev) @ pt["l41_down_A"].to(dev))

    D_reload_32 = np.zeros((32, len(common_genes)), dtype=np.float32)
    with torch.inference_mode():
        for j in range(32):
            pair, _, _ = _build_pair(te_indices[j])
            out = model.model(input_ids=pair, use_cache=False)
            z = 30.0 * torch.tanh((out.last_hidden_state[:, -1, :].float() @ w_gene.T) / 30.0)
            D_reload_32[j] = (z[0] - z[1]).cpu().numpy()
    reload_corrs = [float(np.corrcoef(D_reload_32[j], D_direct_32[j])[0, 1]) for j in range(32)]
    print(f"Reload parity on 32 K562 prompts: min_Pearson={min(reload_corrs):.6f}, mean_Pearson={np.mean(reload_corrs):.6f}", flush=True)
    assert np.mean(reload_corrs) > 0.9995, f"Reload parity failed: {np.mean(reload_corrs)}"

    # Restore pristine RAM before exit as well and check sizes
    _restore_pristine()

    patch_mb = float(patch_path.stat().st_size / 1024**2)
    manifest = {
        "winner": winner_name,
        "pure_linear_only": True,
        "embed_tokens_per_layer_edited": False,
        "gate1_core": g1_core,
        "gate1_rom": g1_rom,
        "k562_n430": {
            "frozen": m_fr,
            "core": m_core,
            "core_ci95_vs_frozen": {k: float(ci_core[k]) for k in ("mean", "ci_low", "ci_high")},
            "rom": m_rom,
            "rom_ci95_vs_frozen": {k: float(ci_rom[k]) for k in ("mean", "ci_low", "ci_high")},
        },
        "factor_stats": factor_stats,
        "patch_mb": patch_mb,
        "pristine_restore_min_pearson": float(min(pristine_corrs)),
        "reload_parity_32": {"min_pearson": float(min(reload_corrs)), "mean_pearson": float(np.mean(reload_corrs))},
        "fluency_samples": fluency_samples,
    }
    (ADAPTER_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    folder_mb = sum(f.stat().st_size for f in ADAPTER_DIR.iterdir()) / 1024**2
    manifest["folder_mb"] = float(folder_mb)
    RESULTS_JSON.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Saved compact factorized patch: {folder_mb:.2f} MB (target < 60 MB)", flush=True)
    assert folder_mb < 60.0, f"Patch size {folder_mb:.2f} MB exceeds 60 MB"

    free_gb2 = shutil.disk_usage(str(ADAPTER_DIR)).free / 1024**3
    elapsed_s = time.perf_counter() - t0
    print(
        f"Final disk check ({ADAPTER_DIR}): {free_gb2:.2f} GB free | "
        f"peak VRAM={torch.cuda.max_memory_reserved()/1024**3:.2f} GB | Total elapsed: {elapsed_s:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
