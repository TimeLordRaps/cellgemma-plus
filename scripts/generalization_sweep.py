"""Generalization sweep for CellSim: find an operator variant that transfers.

Diagnosis of the current limits: (a) full-profile scores are target-dominated;
(b) the unsigned operator does not transfer across lines; (c) Norman CRISPRa
is null. This sweep tests principled variants, all scored TARGET-EXCLUDED on
measured K562 knockdowns (138), with the winner then checked cross-line and
on Norman:

Magnitudes (edge weights from embedding geometry):
  - raw cosine minus median baseline (current)
  - ABTT: remove top-PC components from embeddings before cosine
  - centered cosine (mean-centered embeddings)
  - mutual-kNN symmetrized
Signs:
  - unsigned (all positive)
  - PC1 sign product (current signed)
  - PC1-3 sign product (multi-axis)
Structure:
  - k in {8, 32, dense}, decay in {0.45, 0.2}, cap 0.8 (whole-operator rescale)

Responses are computed via the resolvent (I-A)^-1 in NumPy for speed during
the sweep; the winning operator is then compiled through ExactTransitionBlock
and trace-gated before any claim. Resolvent == fixed point of the compiled
iteration by construction (contraction), so sweep scores transfer exactly.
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

from build_embedding_cell import load_panel
from extend_panel_experiment import load_embeddings_pooled

# Measured winner (sweep_gain_cap_panel, split-half fit/eval): cap 0.99
# beats 0.8 on target-excluded K562 (eval 0.159 vs 0.132) and every other
# line. Condition number of (I-A) at 0.99 is ~108 (well-conditioned);
# 0.999 buys +0.003 for cond ~1080 — not worth it.
CAP = 0.99


def load_kd_lines():
    meta = json.loads((PIE_DIR / "meta.json").read_text(encoding="utf-8"))
    pie_genes = [g.upper() for g in meta["genes"]]
    pie_pos = {g: i for i, g in enumerate(pie_genes)}
    delta_p = np.load(PIE_DIR / "delta_p.npy")
    ctx_ids = np.load(PIE_DIR / "ctx_ids.npy")
    pert_ids = np.load(PIE_DIR / "pert_ids.npy")
    id_to_pert = {v: k.upper() for k, v in meta["pert_to_id"].items()}
    lines = {}
    for name, cid in meta["context_to_id"].items():
        lines[name] = {id_to_pert[int(pert_ids[r])]: delta_p[r] for r in np.flatnonzero(ctx_ids == cid)}
    return lines, pie_pos


def sim_matrix(emb, mode):
    X = emb.astype(np.float64)
    if mode == "abtt1":
        Xc = X - X.mean(axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        X = Xc - np.outer(Xc @ Vt[0], Vt[0])
    elif mode == "abtt3":
        Xc = X - X.mean(axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        for c in range(3):
            X = X - np.outer(Xc @ Vt[c], Vt[c]) if c == 0 else X - np.outer(X @ Vt[c], Vt[c])
    elif mode == "centered":
        X = X - X.mean(axis=0, keepdims=True)
    unit = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return unit @ unit.T


def sign_vectors(emb, mode):
    X = emb.astype(np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    if mode == "unsigned":
        return [np.ones(len(emb))]
    if mode == "pc1":
        s = np.sign(Xc @ Vt[0]); s[s == 0] = 1
        return [s]
    if mode == "pc123":
        out = []
        for c in range(3):
            s = np.sign(Xc @ Vt[c]); s[s == 0] = 1
            out.append(s)
        return out
    raise ValueError(mode)


def build_operator(sim, signs, k, decay, gain=0.5, mutual=False):
    n = sim.shape[0]
    baseline = float(np.median(sim))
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
            s = 1.0
            for sv in signs:
                s *= sv[j] * sv[i]
            off[j, i] = w * s
            taken += 1
            if taken >= k:
                break
    if mutual:
        off = np.minimum(np.abs(off), np.abs(off.T)) * np.sign(off + off.T)
    op = (1.0 - decay) * np.eye(n) + gain * off
    norm = float(np.linalg.norm(op, ord=2))
    if norm > CAP:
        op *= CAP / norm
    return op


def resolvent_responses(op, panel, genes, shock_value=0.0):
    n = len(panel)
    R = np.linalg.inv(np.eye(n) - op)
    basal = np.ones(n)
    control = R @ basal
    out = {}
    for g in genes:
        u = basal.copy()
        u[panel.index(g)] = shock_value
        out[g] = R @ u - control
    return out


def score_excl(resp, kd, panel, pie_pos, genes):
    shared = [g for g in panel if g in pie_pos]
    si = np.array([panel.index(g) for g in shared])
    pi = np.array([pie_pos[g] for g in shared])
    cs = []
    for g in genes:
        if g not in kd:
            continue
        a = resp[g][si].copy()
        b = kd[g][pi].copy()
        t = shared.index(g)
        a[t] = 0.0
        b[t] = 0.0
        m = (np.abs(a) > 1e-6) | (np.abs(b) > 1e-6)
        if m.sum() >= 10 and a[m].std() > 0 and b[m].std() > 0:
            cs.append(float(np.corrcoef(a[m], b[m])[0, 1]))
    return float(np.mean(cs)) if cs else None, len(cs)


def main() -> None:
    panel_raw, _ = load_panel(400)
    embed, panel, _ = load_embeddings_pooled(panel_raw)
    lines, pie_pos = load_kd_lines()
    kd = lines["k562"]
    measured = sorted(g for g in panel if g in kd)
    print(f"panel {len(panel)}, measured K562 {len(measured)}")

    sims = {m: sim_matrix(embed, m) for m in ["raw", "abtt1", "abtt3", "centered"]}
    signsets = {m: sign_vectors(embed, m) for m in ["unsigned", "pc1", "pc123"]}

    results = []
    for sim_name, sim in sims.items():
        for sign_name, signs in signsets.items():
            for k in [8, 32, len(panel) - 1]:
                for decay in [0.45, 0.2]:
                    op = build_operator(sim, signs, k, decay)
                    resp = resolvent_responses(op, panel, measured)
                    s, n = score_excl(resp, kd, panel, pie_pos, measured)
                    results.append({"sim": sim_name, "sign": sign_name, "k": k, "decay": decay,
                                    "k562_excl": s, "n": n})
                    print(f"{sim_name:9s} {sign_name:9s} k={k:3d} d={decay}: {s:+.4f} (n={n})")
    # mutual-kNN variant on the best-looking family
    for sim_name in ["raw", "abtt1"]:
        op = build_operator(sims[sim_name], signsets["pc1"], len(panel) - 1, 0.45, mutual=True)
        resp = resolvent_responses(op, panel, measured)
        s, n = score_excl(resp, kd, panel, pie_pos, measured)
        results.append({"sim": sim_name, "sign": "pc1-mutual", "k": len(panel) - 1, "decay": 0.45,
                        "k562_excl": s, "n": n})
        print(f"{sim_name:9s} pc1-mutual k=dense d=0.45: {s:+.4f} (n={n})")

    results.sort(key=lambda r: -(r["k562_excl"] or -9))
    print("\nTOP 5:")
    for r in results[:5]:
        print(r)

    out_path = Path(os.environ.get("GEN_SWEEP_OUT", r"E:\models\benchmarks\pie_replogle\cellsim_gensweep.json"))
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
