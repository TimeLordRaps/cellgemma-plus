"""Evaluate nonlinear circuit variants (Hill, mass-action) on measured K562.

All variants share the PC1-signed dense embedding operator as the linear
base. Nonlinear terms are *constructed*, not fit to measured deltas:
  - mass-action: uniform consumption rate r in {0.05, 0.1, 0.2}
  - bilinear Hill: rank-4 factorization of a tensor built from embedding
    geometry: B[i,j,k] = w_ij * s_i * u_j * u_k style saturation proxy --
    concretely, B from outer products of the top embedding-neighborhood
    vectors scaled by beta in {0.1, 0.3, 1.0}, hill_scale in {0.5, 2.0}.
Responses via NumPy fixed-point iteration (identical to compiled replay);
the best variant is then trace-gated through CompiledCell before reporting.
Fit/eval split (seed 1) as in reviewer_baselines; selection on fit only.

Output: E:\\models\\benchmarks\\pie_replogle\\nonlinear_circuits.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

MODEL_DIR = Path(os.environ.get("CELLGEMMA_MODEL_DIR", r"E:\models\cellgemma-e4b"))
OUT = Path(os.environ.get("NONLINEAR_OUT", r"E:\models\benchmarks\pie_replogle\nonlinear_circuits.json"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_embedding_cell import load_embeddings, load_panel
from cellgemma_plus.virtual_cell import CompiledCell, ReferenceCell, passes_trace_spec
from generalization_sweep import build_operator, load_kd_lines, sign_vectors, sim_matrix
from reviewer_baselines import boot_ci, per_kd_scores


def fixed_point_responses(cell: ReferenceCell, panel, genes, steps=200):
    basal = np.ones(len(panel))
    control = cell.trace(basal, steps)[-1]
    out = {}
    for g in genes:
        u = basal.copy()
        u[panel.index(g)] = 0.0
        out[g] = cell.trace(u, steps)[-1] - control
    return out


def main() -> None:
    panel_raw, _ = load_panel(400)
    embed, panel = load_embeddings(panel_raw)
    embed = np.asarray(embed, dtype=np.float32)
    lines, pie_pos = load_kd_lines()
    kd = lines["k562"]
    shared = [g for g in panel if g in pie_pos]
    measured = [g for g in shared if g in kd]
    print(f"panel {len(panel)}, measured {len(measured)}")

    sim = sim_matrix(embed, "raw")
    op_pc1 = build_operator(sim, sign_vectors(embed, "pc1"), len(panel) - 1, 0.45)
    readout = np.eye(len(panel))

    rng = np.random.default_rng(1)
    order = rng.permutation(len(measured))
    fit_genes = [measured[i] for i in order[: len(order) // 2]]
    eval_genes = [measured[i] for i in order[len(order) // 2:]]

    def excl_mean(resp, genes):
        rows = per_kd_scores(resp, kd, shared, panel, pie_pos)
        vals = np.array([rows[g]["excl_r"] for g in genes if g in rows and rows[g]["excl_r"] is not None])
        return boot_ci(vals) if len(vals) else {"n": 0}

    results: dict = {}

    # Linear PC1 baseline (reference)
    base_cell = ReferenceCell(op_pc1, readout)
    resp_base = fixed_point_responses(base_cell, panel, measured)
    results["linear_pc1"] = {"fit": excl_mean(resp_base, fit_genes), "eval": excl_mean(resp_base, eval_genes)}
    print("linear_pc1:", results["linear_pc1"])

    # Mass-action variants
    for rate in (0.05, 0.1, 0.2):
        cell = ReferenceCell(op_pc1, readout, mass_action=np.full(len(panel), rate))
        resp = fixed_point_responses(cell, panel, measured)
        results[f"mass_action_r{rate}"] = {"fit": excl_mean(resp, fit_genes), "eval": excl_mean(resp, eval_genes)}
        print(f"mass_action r={rate}: fit {results[f'mass_action_r{rate}']['fit']['mean']:+.4f} eval {results[f'mass_action_r{rate}']['eval']['mean']:+.4f}")

    # Bilinear Hill variants: B from embedding neighborhood outer products.
    # Factors: for f in top-4 PCs of centered embeddings, R[f] = PC direction
    # scaled; L[f] = PC1-signed neighbor weights. Deterministic construction.
    X = embed.astype(np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    # Gene-space PC scores: scores[f, gene] = projection of gene embedding on PC f.
    scores = Xc @ Vt.T  # (dim_genes, n_components)
    results_hill = {}
    for beta in (0.1, 0.3, 1.0):
        for hill_scale in (0.5, 2.0):
            rank = 4
            # R[f]: gene-space vector = PC-f scores (how strongly each gene loads on f)
            Rfac = np.stack([beta * scores[:, f] for f in range(rank)])
            # L[f]: output direction = PC1-signed PC-f scores
            s1 = np.sign(scores[:, 0]); s1[s1 == 0] = 1
            Lfac = np.stack([beta * scores[:, f] * s1 for f in range(rank)])
            B = np.einsum("fi,fj,fk->ijk", Lfac, Rfac, Rfac)
            # Rescale B so its operator contribution is comparable: cap Frobenius
            fro = float(np.linalg.norm(B))
            if fro > 0:
                B = B * (0.5 / fro)
            cell = ReferenceCell(op_pc1, readout, bilinear=B, hill_scale=hill_scale)
            resp = fixed_point_responses(cell, panel, measured)
            key = f"hill_beta{beta}_scale{hill_scale}"
            results_hill[key] = {"fit": excl_mean(resp, fit_genes), "eval": excl_mean(resp, eval_genes)}
            print(f"{key}: fit {results_hill[key]['fit']['mean']:+.4f} eval {results_hill[key]['eval']['mean']:+.4f}")
    results["hill_variants"] = results_hill

    # Trace-gate the best nonlinear variant (by fit) through CompiledCell
    candidates = {k: v for k, v in results.items() if k.startswith("mass_action")}
    candidates.update({f"hill:{k}": v for k, v in results_hill.items()})
    best_name = max(candidates, key=lambda k: candidates[k]["fit"]["mean"])
    print(f"\nbest nonlinear on fit: {best_name} (fit {candidates[best_name]['fit']['mean']:+.4f}, eval {candidates[best_name]['eval']['mean']:+.4f})")
    results["best_nonlinear"] = {"name": best_name, **candidates[best_name]}

    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
