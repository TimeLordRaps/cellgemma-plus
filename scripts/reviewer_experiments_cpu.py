"""CPU reviewer experiments for CellSim (no GPU, no model load beyond embeddings).

1. Contamination probe: target-excluded score stratified by gene fame proxy.
   Fame proxies available without external data: (a) embedding norm,
   (b) control expression level. Memorization predicts higher scores for
   famous/highly-studied genes; a flat profile argues against pure
   memorization (weak evidence either way, reported as such).
2. Co-expression operator baseline: gene-gene correlation graph estimated
   from control pseudobulk profiles across the 4 PIE lines (ctrl_means),
   same operator form (top-8 positive, cap 0.8), scored on K562.
   Note: ctrl_means gives one profile per line (4 points) -- too few for
   correlation. Fallback: correlation across lines of *mean knockdown
   response* is the cross-line data operator already reported; here we use
   per-line control means plus per-line mean deltas as 8 observations.
   Reported honestly as a low-n control-graph estimate.
3. Amplitude calibration: fit scalar alpha on fit half minimizing RMSE
   (pred*alpha vs measured), apply on eval half; report calibrated RMSE
   and sign accuracy vs uncalibrated.

Output: E:\\models\\benchmarks\\pie_replogle\\reviewer_experiments_cpu.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

MODEL_DIR = Path(os.environ.get("CELLGEMMA_MODEL_DIR", r"E:\models\cellgemma-e4b"))
PIE_DIR = Path(os.environ.get("PIE_REPLOGLE_DIR", r"E:\models\benchmarks\pie_replogle\preprocessed"))
OUT = Path(os.environ.get("REVIEWER_EXP_CPU_OUT", r"E:\models\benchmarks\pie_replogle\reviewer_experiments_cpu.json"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_embedding_cell import embedding_operator, load_embeddings, load_panel
from generalization_sweep import build_operator, load_kd_lines, resolvent_responses, sign_vectors, sim_matrix
from reviewer_baselines import boot_ci, per_kd_scores

CAP = 0.8


def main() -> None:
    panel_raw, ctrl_expr = load_panel(400)
    embed, panel = load_embeddings(panel_raw)
    embed = np.asarray(embed, dtype=np.float32)
    lines, pie_pos = load_kd_lines()
    kd = lines["k562"]
    shared = [g for g in panel if g in pie_pos]
    measured = [g for g in shared if g in kd]
    print(f"panel {len(panel)}, shared {len(shared)}, measured {len(measured)}")

    sim = sim_matrix(embed, "raw")
    op_pc1 = build_operator(sim, sign_vectors(embed, "pc1"), len(panel) - 1, 0.45)
    resp_pc1 = resolvent_responses(op_pc1, panel, measured)
    rows_pc1 = per_kd_scores(resp_pc1, kd, shared, panel, pie_pos)

    results: dict = {}

    # --- 1. Contamination probe: stratify by fame proxies ---
    norms = np.linalg.norm(embed, axis=1)
    norm_by_gene = {g: float(norms[panel.index(g)]) for g in panel}
    expr_by_gene = {g: float(ctrl_expr[panel_raw.index(g)]) if g in panel_raw else 0.0 for g in panel}
    # ctrl_expr aligns with panel_raw order from load_panel; rebuild safely:
    panel_all, ctrl_all = load_panel(400)
    expr_by_gene = {g: float(ctrl_all[i]) for i, g in enumerate(panel_all) if g in panel}

    def stratify(proxy: dict, name: str) -> dict:
        genes = [g for g in measured if g in rows_pc1 and rows_pc1[g]["excl_r"] is not None]
        vals = np.array([proxy[g] for g in genes])
        qs = np.quantile(vals, [0.25, 0.5, 0.75])
        out = {}
        bins = [(-np.inf, qs[0]), (qs[0], qs[1]), (qs[1], qs[2]), (qs[2], np.inf)]
        for bi, (lo, hi) in enumerate(bins):
            sel = [g for g in genes if (proxy[g] <= hi if bi == 0 else (proxy[g] > lo and proxy[g] <= hi))]
            if bi == 3:
                sel = [g for g in genes if proxy[g] > lo]
            r = np.array([rows_pc1[g]["excl_r"] for g in sel])
            out[f"Q{bi+1}"] = boot_ci(r) if len(r) else {"n": 0}
        # correlation between proxy and per-knockdown score
        scores = np.array([rows_pc1[g]["excl_r"] for g in genes])
        out["spearman_proxy_vs_score"] = round(float(np.corrcoef(np.argsort(np.argsort(vals)), np.argsort(np.argsort(scores)))[0, 1]), 4)
        return out

    results["contamination_probe"] = {
        "by_embedding_norm": stratify(norm_by_gene, "norm"),
        "by_control_expression": stratify(expr_by_gene, "expr"),
        "note": "Fame proxies are weak (embedding norm, expression). A flat profile argues against pure memorization-driven scores; a fame gradient would be consistent with (not proof of) pretraining exposure. Neither direction is decisive.",
    }
    print("contamination:", json.dumps(results["contamination_probe"], indent=1))

    # --- 2. Co-expression operator from control means across lines ---
    meta = json.loads((PIE_DIR / "meta.json").read_text(encoding="utf-8"))
    ctrl_means = np.load(PIE_DIR / "ctrl_means.npy")  # [n_ctx, n_genes_pie]
    pie_genes = [g.upper() for g in meta["genes"]]
    # Observations: per-line control mean (4) + per-line mean delta over all
    # measured knockdowns in that line (4) = 8 profiles over shared genes.
    pi = np.array([pie_pos[g] for g in shared])
    obs = []
    for name, cid in meta["context_to_id"].items():
        obs.append(ctrl_means[cid][pi].astype(np.float64))
        kd_l = lines.get(name, {})
        if kd_l:
            obs.append(np.mean(np.stack([kd_l[g][pi] for g in kd_l if g in shared]), axis=0))
    O = np.stack(obs)  # [8, n_shared]
    Oc = O - O.mean(axis=0, keepdims=True)
    sd = Oc.std(axis=0, keepdims=True); sd[sd == 0] = 1.0
    C = (Oc / sd).T @ (Oc / sd) / max(len(O) - 1, 1)
    W = np.zeros((len(panel), len(panel)))
    for a, ga in enumerate(shared):
        for b, gb in enumerate(shared):
            if a != b:
                W[panel.index(ga), panel.index(gb)] = C[a, b]
    off = np.zeros_like(W)
    for i in range(len(panel)):
        order = np.argsort(-W[:, i])
        taken = 0
        for j in order:
            if j == i or W[j, i] <= 0:
                continue
            off[j, i] = W[j, i]
            taken += 1
            if taken >= 8:
                break
    op_coexp = 0.55 * np.eye(len(panel)) + 0.05 * off
    nrm = float(np.linalg.norm(op_coexp, ord=2))
    if nrm > CAP:
        op_coexp *= CAP / nrm
    resp_coexp = resolvent_responses(op_coexp, panel, measured)
    rows_coexp = per_kd_scores(resp_coexp, kd, shared, panel, pie_pos)
    excl = np.array([r["excl_r"] for r in rows_coexp.values() if r["excl_r"] is not None])
    results["coexpression_operator"] = {
        "excl_r": boot_ci(excl),
        "n_observations": int(len(O)),
        "note": "Correlation graph from 8 aggregate profiles (4 control means + 4 line-mean deltas). Low-n estimate; a weak result does not rule out single-cell co-expression graphs, which we cannot build from pseudobulk-only data.",
    }
    print("coexpression operator excl:", results["coexpression_operator"]["excl_r"])

    # --- 3. Amplitude calibration ---
    rng = np.random.default_rng(1)
    order = rng.permutation(len(measured))
    fit_genes = [measured[i] for i in order[: len(order) // 2]]
    eval_genes = [measured[i] for i in order[len(order) // 2:]]
    si = np.array([panel.index(g) for g in shared])

    def fit_alpha(resp, genes):
        num, den = 0.0, 0.0
        for g in genes:
            if g not in kd or g not in resp:
                continue
            a = resp[g][si].astype(np.float64); b = kd[g][pi].astype(np.float64)
            num += float(a @ b); den += float(a @ a)
        return num / den if den > 0 else 1.0

    def eval_calibrated(resp, genes, alpha):
        rmses, signs = [], []
        for g in genes:
            if g not in kd or g not in resp:
                continue
            a = resp[g][si].astype(np.float64) * alpha; b = kd[g][pi].astype(np.float64)
            rmses.append(float(np.sqrt(np.mean((a - b) ** 2))))
            top = np.argsort(-np.abs(b))[:50]
            signs.append(float(np.mean(np.sign(a[top]) == np.sign(b[top]))))
        return round(float(np.mean(rmses)), 4), round(float(np.mean(signs)), 4)

    op_unsigned = embedding_operator(embed)
    resp_u = resolvent_responses(op_unsigned, panel, measured)
    amp = {}
    for name, resp in (("unsigned", resp_u), ("pc1_signed", resp_pc1)):
        alpha = fit_alpha(resp, fit_genes)
        rmse_cal, sign_cal = eval_calibrated(resp, eval_genes, alpha)
        rmse_raw, sign_raw = eval_calibrated(resp, eval_genes, 1.0)
        amp[name] = {"alpha_fit": round(float(alpha), 4), "rmse_uncal_eval": rmse_raw, "rmse_cal_eval": rmse_cal,
                     "sign_uncal_eval": sign_raw, "sign_cal_eval": sign_cal}
    results["amplitude_calibration"] = amp
    print("amplitude:", json.dumps(amp, indent=1))

    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
