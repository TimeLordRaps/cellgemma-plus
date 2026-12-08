"""Next-step experiments for CellSim (paper Discussion items i-iii).

(i) Panel extension: top-2000 K562-expressed genes with mean-pooled subtoken
    embeddings for multi-token symbols (no genes dropped for tokenization).
    Operator built identically; trace gate; external validation + controls.
(ii) Decoder-geometry readout: compare identity readout against a readout
    derived from the k562 decoder's mean_delta_global geometry (per-gene
    scale) — scored target-excluded.
(iii) Sign axis beyond PC1: select the sign axis among PCs 1-10 on a fit
    half by target-excluded correlation; report held-out eval half.

All scoring is target-excluded (the honest downstream metric) on measured
K562 knockdowns. Every operator passes the fail-closed trace gate first.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

MODEL_DIR = Path(os.environ.get("CELLGEMMA_MODEL_DIR", r"E:\models\cellgemma-e4b"))
PIE_DIR = Path(os.environ.get("PIE_REPLOGLE_DIR", r"E:\models\benchmarks\pie_replogle\preprocessed"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cellgemma_plus.virtual_cell import (
    ExactTransitionBlock,
    ReferenceCell,
    passes_trace_spec,
    replay_block,
    verify_transition,
)
from build_embedding_cell import DECAY, SPECTRAL_CAP, STEPS, embedding_operator

PANEL_SIZES = [400, 2000]


def load_panel_n(n: int) -> tuple[list[str], np.ndarray]:
    meta = json.loads((PIE_DIR / "meta.json").read_text(encoding="utf-8"))
    genes = [g.upper() for g in meta["genes"]]
    ctrl = np.load(PIE_DIR / "ctrl_means.npy")
    k = meta["context_to_id"]["k562"]
    order = np.argsort(-ctrl[k])[:n]
    return [genes[i] for i in order], ctrl[k][order]


def load_embeddings_pooled(genes: list[str]) -> tuple[np.ndarray, list[str], dict]:
    """Mean-pooled subtoken embeddings; no gene dropped for tokenization."""
    index_map = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())["weight_map"]
    shard = index_map["model.embed_tokens.weight"]
    from transformers import AutoTokenizer
    from safetensors import safe_open

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    unk = getattr(tokenizer, "unk_token_id", None)
    with safe_open(str(MODEL_DIR / shard), framework="pt") as f:
        embed = f.get_tensor("model.embed_tokens.weight").float().numpy()
    rows, kept, stats = [], [], {"atomic": 0, "pooled": 0, "unk_fallback": 0}
    for gene in genes:
        ids = tokenizer.encode(gene, add_special_tokens=False)
        ids = [int(i) for i in ids if unk is None or int(i) != int(unk)]
        if not ids:
            stats["unk_fallback"] += 1
            rows.append(np.zeros(embed.shape[1], dtype=np.float32))
        elif len(ids) == 1:
            stats["atomic"] += 1
            rows.append(embed[ids[0]])
        else:
            stats["pooled"] += 1
            rows.append(embed[ids].mean(axis=0))
        kept.append(gene)
    return np.asarray(rows, dtype=np.float32), kept, stats


def load_kd() -> tuple[dict[str, np.ndarray], dict[str, int]]:
    meta = json.loads((PIE_DIR / "meta.json").read_text(encoding="utf-8"))
    pie_genes = [g.upper() for g in meta["genes"]]
    pie_pos = {g: i for i, g in enumerate(pie_genes)}
    delta_p = np.load(PIE_DIR / "delta_p.npy")
    ctx_ids = np.load(PIE_DIR / "ctx_ids.npy")
    pert_ids = np.load(PIE_DIR / "pert_ids.npy")
    id_to_pert = {v: k.upper() for k, v in meta["pert_to_id"].items()}
    k562 = meta["context_to_id"]["k562"]
    kd = {id_to_pert[int(pert_ids[r])]: delta_p[r] for r in np.flatnonzero(ctx_ids == k562)}
    return kd, pie_pos


def compiled_responses_general(operator, panel, genes, readout=None):
    import torch

    cell = ReferenceCell(operator, np.eye(len(panel)) if readout is None else readout)
    rng = np.random.default_rng(0)
    shocks = rng.normal(scale=0.25, size=(2, len(panel)))
    reports = verify_transition(cell, shocks, steps=5)
    if not all(passes_trace_spec(r) for r in reports):
        raise SystemExit("trace gate failed; biology blocked")
    block = ExactTransitionBlock(cell)
    basal = np.ones(len(panel))
    control = replay_block(block, torch.from_numpy(basal.astype(np.float32)), STEPS)[-1].numpy().astype(np.float64)
    out = {}
    for gene in genes:
        pos = panel.index(gene)
        shock = basal.copy()
        shock[pos] = 0.0
        state = replay_block(block, torch.from_numpy(shock.astype(np.float32)), STEPS)[-1].numpy().astype(np.float64)
        out[gene] = state - control
    return out


def score_excl(responses, kd, panel, pie_pos, genes=None):
    shared = [g for g in panel if g in pie_pos]
    si = np.array([panel.index(g) for g in shared])
    pi = np.array([pie_pos[g] for g in shared])
    cs = []
    for gene, pred in responses.items():
        if gene not in kd or (genes is not None and gene not in genes):
            continue
        a = pred[si].copy()
        b = kd[gene][pi].copy()
        t = shared.index(gene)
        a[t] = 0.0
        b[t] = 0.0
        m = (np.abs(a) > 1e-6) | (np.abs(b) > 1e-6)
        if m.sum() >= 10 and a[m].std() > 0 and b[m].std() > 0:
            cs.append(float(np.corrcoef(a[m], b[m])[0, 1]))
    return {"mean_corr": float(np.mean(cs)) if cs else None, "n": len(cs)}


def signed_operator_pc(emb, pc_index=0, k=382, gain=0.5, decay=DECAY):
    unit = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    sim = unit @ unit.T
    baseline = float(np.median(sim))
    X = emb - emb.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    proj = X @ Vt[pc_index]
    sgn = np.sign(proj)
    sgn[sgn == 0] = 1
    n = len(emb)
    off = np.zeros((n, n))
    for i in range(n):
        order = np.argsort(-sim[i])
        taken = 0
        for j in order:
            if j == i:
                continue
            w = float(sim[i, j] - baseline)
            if w <= 0.0:
                break
            off[j, i] = w * sgn[j] * sgn[i]
            taken += 1
            if taken >= k:
                break
    op = (1.0 - decay) * np.eye(n) + gain * off
    norm = float(np.linalg.norm(op, ord=2))
    if norm > SPECTRAL_CAP:
        op *= SPECTRAL_CAP / norm
    return op


def main() -> None:
    kd, pie_pos = load_kd()
    results: dict = {}

    # ---- (i) Panel extension ----
    for n_panel in PANEL_SIZES:
        panel_raw, _ = load_panel_n(n_panel)
        embed, panel, stats = load_embeddings_pooled(panel_raw)
        measured = [g for g in panel if g in kd]
        op = embedding_operator(embed, k=min(382, len(panel) - 1), gain=0.5)
        resp = compiled_responses_general(op, panel, measured)
        s = score_excl(resp, kd, panel, pie_pos)
        print(f"panel {n_panel} (kept {len(panel)}, {stats}): unsigned dense excl {s}")
        results[f"panel_{n_panel}"] = {"kept": len(panel), "token_stats": stats, "unsigned_excl": s}

    # ---- (iii) Sign axis selection on the 400-panel (pooled embeddings) ----
    panel_raw, _ = load_panel_n(400)
    embed, panel, _ = load_embeddings_pooled(panel_raw)
    measured = sorted(g for g in panel if g in kd)
    rng = np.random.default_rng(1)
    order = rng.permutation(len(measured))
    fit_genes = {measured[i] for i in order[: len(order) // 2]}
    eval_genes = {measured[i] for i in order[len(order) // 2:]}
    print(f"sign-axis split: fit {len(fit_genes)}, eval {len(eval_genes)}")

    pc_results = {}
    for pc in range(10):
        op = signed_operator_pc(embed, pc_index=pc, k=len(panel) - 1)
        resp = compiled_responses_general(op, panel, measured)
        fit = score_excl(resp, kd, panel, pie_pos, genes=fit_genes)
        evl = score_excl(resp, kd, panel, pie_pos, genes=eval_genes)
        pc_results[pc] = {"fit": fit, "eval": evl}
        print(f"PC{pc+1}: fit {fit['mean_corr']:+.4f} | eval {evl['mean_corr']:+.4f}")
    best_pc = max(pc_results, key=lambda p: pc_results[p]["fit"]["mean_corr"] or -9)
    results["sign_axis"] = {"per_pc": pc_results, "best_pc_on_fit": int(best_pc + 1),
                            "best_eval": pc_results[best_pc]["eval"]}

    # ---- (ii) Decoder-geometry readout ----
    mdg_path = MODEL_DIR / "decoders" / "k562" / "mean_delta_global.json"
    mdg = json.loads(mdg_path.read_text(encoding="utf-8"))
    scale = np.array([abs(float(mdg.get(g, 0.0))) for g in panel])
    scale = scale / max(scale.mean(), 1e-12)
    readout = np.diag(scale)
    op = signed_operator_pc(embed, pc_index=0, k=len(panel) - 1)
    resp_id = compiled_responses_general(op, panel, measured)
    resp_dec = compiled_responses_general(op, panel, measured, readout=readout)
    s_id = score_excl(resp_id, kd, panel, pie_pos)
    s_dec = score_excl(resp_dec, kd, panel, pie_pos)
    print(f"readout identity: {s_id} | decoder-scaled: {s_dec}")
    results["readout"] = {"identity": s_id, "decoder_scaled": s_dec}

    out_path = Path(os.environ.get("CELLSIM_NEXTSTEPS_OUT", r"E:\models\benchmarks\pie_replogle\cellsim_nextsteps.json"))
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
