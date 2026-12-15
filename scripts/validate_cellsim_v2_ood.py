"""Validate GeneralCellSim across arbitrary panels, asymmetric Jacobian, LOO, and cross-line OOD.

Tests strictly without target-response leakage:
  1. Arbitrary non-K562 panels (HepG2 top-400, K562 top-1000) via
     ``GeneralCellSim.from_embeddings``, verified through the fail-closed
     ``CompiledCell`` trace gate.
  2. K562 Pillar@8192 Jacobian operator (asymmetric vs symmetric):
     - In-sample surrogate fidelity (n=138 K562)
     - Strict Leave-One-Column-Out (zeroing target gene's column in J)
     - Zero-shot cross-cell-line OOD transfer to HepG2, Jurkat, and RPE1
       vs v1 sparse (k=8) and v1 dense + mass-action (r=0.05).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cellgemma_plus.calibrate import score_lfc_predictions
from cellgemma_plus.general_cellsim import GeneralCellSim, PerturbationSpec
from extend_panel_experiment import load_embeddings_pooled
from generalization_sweep import load_kd_lines
from hybrid_offline import decoder_shared
from sweep_gain_cap_panel import load_panel_cached

PIE_DIR = Path(os.environ.get("PIE_REPLOGLE_DIR", r"E:\models\benchmarks\pie_replogle\preprocessed"))
CACHE = Path(r"G:\My Drive\cellgemma-plus-runs\unified_head_to_head_8192.json")


def _load_top_panel_for_context(ctx_name: str, n: int) -> list[str]:
    meta = json.loads((PIE_DIR / "meta.json").read_text(encoding="utf-8"))
    genes = [g.upper() for g in meta["genes"]]
    ctrl = np.load(PIE_DIR / "ctrl_means.npy")
    cid = meta["context_to_id"][ctx_name]
    order = np.argsort(-ctrl[cid])[:n]
    return [genes[i] for i in order]


def _score_arm(sim: GeneralCellSim, kd_map: dict[str, np.ndarray], pie_pos: dict[str, int]) -> dict:
    shared = [g for g in sim.genes if g in pie_pos]
    idx_s = np.array([sim.gene_to_idx[g] for g in shared], dtype=int)
    pie_idx = np.array([pie_pos[g] for g in shared], dtype=int)
    genes = sorted(g for g in kd_map if g in sim.gene_to_idx)
    if not genes:
        return {"n": 0}
    rows = []
    for g in genes:
        pred = sim.simulate(PerturbationSpec(kind="knockdown", targets=(g,)), use_resolvent=True)[idx_s]
        obs = kd_map[g][pie_idx]
        t_idx = shared.index(g) if g in shared else None
        rows.append(score_lfc_predictions(pred, obs, t_idx))
    return {
        "n": len(rows),
        "n_shared": len(shared),
        "full_pearson": float(np.mean([r["pearson_delta"] for r in rows])),
        "deg50_excl_target": float(np.mean([r["deg50_pearson_excl_target"] for r in rows])),
        "sign_acc": float(np.mean([r["deg50_sign_acc"] for r in rows])),
    }


def main() -> None:
    lines, pie_pos = load_kd_lines()
    panel400, embed400 = load_panel_cached(400)
    shared = decoder_shared(panel400, pie_pos)

    # 1. Arbitrary panels (HepG2-400 and K562-1000) via pooled embeddings
    hepg2_raw = _load_top_panel_for_context("hepg2", 400)
    emb_hep, genes_hep, _ = load_embeddings_pooled(hepg2_raw)
    sim_hep400 = GeneralCellSim.from_embeddings(
        genes_hep, emb_hep, mode="dense_massaction", context_name="hepg2"
    )
    print(f"Arbitrary HepG2-400 panel: {len(genes_hep)} genes, trace_err={sim_hep400.trace_gate_max_abs_error:.2e}", flush=True)

    k562_1000_raw = _load_top_panel_for_context("k562", 1000)
    emb_1000, genes_1000, _ = load_embeddings_pooled(k562_1000_raw)
    sim_k1000 = GeneralCellSim.from_embeddings(
        genes_1000, emb_1000, mode="dense_massaction", context_name="k562_1000"
    )
    print(f"Arbitrary K562-1000 panel: {len(genes_1000)} genes, trace_err={sim_k1000.trace_gate_max_abs_error:.2e}", flush=True)

    # 2. v1 baselines on panel400
    sim_v1_sparse = GeneralCellSim.from_embeddings(panel400, embed400, mode="sparse_k8", context_name="k562")
    sim_v1_dense = GeneralCellSim.from_embeddings(panel400, embed400, mode="dense_massaction", context_name="k562")

    # 3. K562 Pillar@8192 Jacobian (Asymmetric vs Symmetric)
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    j_cols = {
        k[len("cgplus8192::"):]: np.asarray(v, dtype=np.float64)
        for k, v in cache.items()
        if k.startswith("cgplus8192::")
    }
    n = len(panel400)
    pos_in_panel = {g: i for i, g in enumerate(panel400)}
    idx_shared = np.array([pos_in_panel[g] for g in shared], dtype=int)
    j_full = np.zeros((n, n), dtype=np.float64)
    for g, col_vec in j_cols.items():
        if g in pos_in_panel:
            j_col = pos_in_panel[g]
            # Knockdown sets u[j]=0 (delta_u=-e_j), so J[:, j] stores -col_vec to predict +col_vec
            j_full[idx_shared, j_col] = -col_vec
    np.fill_diagonal(j_full, 0.0)

    asym_ratio = float(np.linalg.norm(j_full - j_full.T) / max(np.linalg.norm(j_full), 1e-12))
    sim_j_asym = GeneralCellSim.from_jacobian(
        panel400, j_full, symmetrize=False, decay=0.45, gain=1.0, spectral_cap=0.99, mass_action_r=0.05, context_name="k562_jac_asym"
    )
    sim_j_sym = GeneralCellSim.from_jacobian(
        panel400, j_full, symmetrize=True, decay=0.45, gain=1.0, spectral_cap=0.99, mass_action_r=0.05, context_name="k562_jac_sym"
    )
    print(f"Jacobian asymmetry ||J-J^T||/||J||={asym_ratio:.4f}", flush=True)

    # Strict LOO on K562: for each gene g, zero column g of J before simulating g!
    shared_set = set(shared)
    shared_panel_idx = np.array([pos_in_panel[g] for g in shared], dtype=int)
    pie_idx_shared = np.array([pie_pos[g] for g in shared], dtype=int)
    kd_k562 = lines["k562"]
    k562_genes = sorted(g for g in kd_k562 if g in pos_in_panel)

    loo_asym_rows, loo_sym_rows = [], []
    for g in k562_genes:
        g_idx = pos_in_panel[g]
        j_loo = j_full.copy()
        j_loo[:, g_idx] = 0.0
        # Evaluate via linear resolvent (matching GeneralCellSim.from_jacobian contract)
        for sym_flag, bucket in [(False, loo_asym_rows), (True, loo_sym_rows)]:
            jm = 0.5 * (j_loo + j_loo.T) if sym_flag else j_loo
            op = 0.55 * np.eye(n) + 1.0 * jm
            sn = float(np.linalg.norm(op, ord=2))
            if sn > 0.99:
                op = op * (0.99 / sn)
            eff = np.eye(n) - op + np.diag(np.full(n, 0.05))
            u0 = np.ones(n)
            u_kd = u0.copy()
            u_kd[g_idx] = 0.0
            pred = (np.linalg.solve(eff, u_kd) - np.linalg.solve(eff, u0))[shared_panel_idx]
            obs = kd_k562[g][pie_idx_shared]
            t_idx = shared.index(g) if g in shared_set else None
            bucket.append(score_lfc_predictions(pred, obs, t_idx))

    loo_summary = {
        "asym": {
            "n": len(loo_asym_rows),
            "full_pearson": float(np.mean([r["pearson_delta"] for r in loo_asym_rows])),
            "deg50_excl_target": float(np.mean([r["deg50_pearson_excl_target"] for r in loo_asym_rows])),
        },
        "sym": {
            "n": len(loo_sym_rows),
            "full_pearson": float(np.mean([r["pearson_delta"] for r in loo_sym_rows])),
            "deg50_excl_target": float(np.mean([r["deg50_pearson_excl_target"] for r in loo_sym_rows])),
        },
    }
    print("K562 strict column-LOO:", loo_summary, flush=True)

    # Cross-line evaluation across all 4 cell lines
    arms = {
        "v1_sparse_k8": sim_v1_sparse,
        "v1_dense_massaction": sim_v1_dense,
        "v2_jacobian_asym": sim_j_asym,
        "v2_jacobian_sym": sim_j_sym,
    }
    matrix = {}
    for arm_name, sim in arms.items():
        matrix[arm_name] = {
            "trace_gate_max_abs_error": sim.trace_gate_max_abs_error,
            "lines": {},
        }
        for line_name in ("k562", "hepg2", "jurkat", "rpe1"):
            sc = _score_arm(sim, lines[line_name], pie_pos)
            matrix[arm_name]["lines"][line_name] = sc
            print(
                f"  [{arm_name:20s}] {line_name:6s} (n={sc['n']:3d}): "
                f"full={sc['full_pearson']:+.4f} deg50excl={sc['deg50_excl_target']:+.4f}",
                flush=True,
            )

    # Also score arbitrary panels on their native lines
    hep_on_hep = _score_arm(sim_hep400, lines["hepg2"], pie_pos)
    k1000_on_k562 = _score_arm(sim_k1000, lines["k562"], pie_pos)
    print(f"  [arbitrary HepG2-400 ] hepg2 : full={hep_on_hep['full_pearson']:+.4f} deg50excl={hep_on_hep['deg50_excl_target']:+.4f}", flush=True)
    print(f"  [arbitrary K562-1000 ] k562  : full={k1000_on_k562['full_pearson']:+.4f} deg50excl={k1000_on_k562['deg50_excl_target']:+.4f}", flush=True)

    out_dir = ROOT / "benchmarks"
    out_dir.mkdir(exist_ok=True)
    results = {
        "jacobian_asymmetry_frobenius": asym_ratio,
        "k562_strict_column_loo": loo_summary,
        "cross_line_matrix": matrix,
        "arbitrary_panels": {
            "hepg2_400": {"n_genes": len(genes_hep), "trace_gate_max_abs_error": sim_hep400.trace_gate_max_abs_error, "score_hepg2": hep_on_hep},
            "k562_1000": {"n_genes": len(genes_1000), "trace_gate_max_abs_error": sim_k1000.trace_gate_max_abs_error, "score_k562": k1000_on_k562},
        },
    }
    (out_dir / "cellsim_v2_ood_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    np.save(out_dir / "cellsim_dense_massaction_operator.npy", sim_v1_dense.operator.astype(np.float64))
    np.save(out_dir / "cellsim_jacobian_asym_k562.npy", sim_j_asym.operator.astype(np.float64))
    print("Saved cellsim_v2_ood_results.json and operators in benchmarks/", flush=True)


if __name__ == "__main__":
    main()
