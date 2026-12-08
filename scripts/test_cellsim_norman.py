"""Non-PIE validation: CellSim operator on Norman et al. 2019 (GSE133344).

Norman is a CRISPRa overexpression Perturb-seq screen in K562 (different
assay, different lab, different preprocessing from PIE Replogle). We build
pseudobulk deltas per single-guide perturbation (log1p CP10k, protein-coding
subset by symbol availability), then score the CellSim operator — built from
frozen CellGemma embeddings only — target-excluded, against random-Gaussian
and shuffled-label controls through the identical pipeline.

Overexpression shock: target coordinate set to 2.0 (basal 1.0), i.e. the
mirror of the knockdown shock. Sign convention is handled by the signed
operator; the unsigned operator is scored as-is for comparison.
"""

from __future__ import annotations

import gzip
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

NORMAN_DIR = Path(os.environ.get("NORMAN_DIR", r"E:\models\benchmarks\norman"))
MODEL_DIR = Path(os.environ.get("CELLGEMMA_MODEL_DIR", r"E:\models\cellgemma-e4b"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_embedding_cell import DECAY, PIE_DIR, SPECTRAL_CAP, embedding_operator, load_panel
from extend_panel_experiment import compiled_responses_general, load_embeddings_pooled, signed_operator_pc


def build_norman_deltas(panel: list[str]) -> dict[str, np.ndarray]:
    """Pseudobulk log1p CP10k deltas per single-guide perturbation, panel genes only."""
    import scipy.sparse as sp
    from scipy.io import mmread

    genes = []
    with gzip.open(NORMAN_DIR / "genes.tsv.gz", "rt") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            genes.append(parts[1].upper() if len(parts) > 1 else parts[0].upper())
    gene_pos = {g: i for i, g in enumerate(genes)}
    panel_rows = [gene_pos[g] for g in panel if g in gene_pos]
    panel_kept = [g for g in panel if g in gene_pos]
    print(f"panel genes in Norman matrix: {len(panel_kept)}/{len(panel)}")

    # cell -> perturbation (single-guide only: guide == guide, no NegCtrl mix)
    import csv

    cell_pert: dict[str, str] = {}
    with gzip.open(NORMAN_DIR / "identities.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            gid = row["guide_identity"]
            parts = gid.split("__")
            if len(parts) != 2 or parts[0] != parts[1]:
                continue
            gene = parts[0].split("_")[0].upper()
            if gene == "NEGCTRL0":
                gene = "CONTROL"
            cell_pert[row["cell_barcode"]] = gene

    with gzip.open(NORMAN_DIR / "matrix.mtx.gz", "rb") as f:
        mat = mmread(f).tocsc()  # genes x cells
    print(f"matrix: {mat.shape}")

    # barcodes order = columns of the filtered matrix (10x convention)
    barcodes = []
    with gzip.open(NORMAN_DIR / "identities.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            barcodes.append(row["cell_barcode"])
    # identities file may not be in matrix column order; fall back to barcodes file if present
    bc_path = NORMAN_DIR / "barcodes.tsv.gz"
    if bc_path.exists():
        with gzip.open(bc_path, "rt") as f:
            barcodes = [line.strip() for line in f]
    col_of = {b: i for i, b in enumerate(barcodes)}

    sub = mat[panel_rows, :]
    lib = np.asarray(mat.sum(axis=0)).ravel()
    lib[lib == 0] = 1.0

    sums: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(len(panel_kept)))
    counts: dict[str, int] = defaultdict(int)
    for bc, pert in cell_pert.items():
        j = col_of.get(bc)
        if j is None:
            continue
        col = sub[:, j].toarray().ravel() / lib[j] * 1e4
        sums[pert] += np.log1p(col)
        counts[pert] += 1

    ctrl = sums["CONTROL"] / max(counts["CONTROL"], 1)
    deltas = {}
    for pert, s in sums.items():
        if pert == "CONTROL" or counts[pert] < 20:
            continue
        deltas[pert] = s / counts[pert] - ctrl
    print(f"perturbations with >=20 cells: {len(deltas)}")
    return deltas, panel_kept


def score_excl_general(responses, deltas, panel, panel_kept, genes):
    kept_pos = {g: i for i, g in enumerate(panel_kept)}
    cs = []
    for gene in genes:
        if gene not in deltas or gene not in kept_pos:
            continue
        a_full = responses[gene]
        a = np.array([a_full[panel.index(g)] for g in panel_kept])
        b = deltas[gene].copy()
        t = kept_pos[gene]
        a[t] = 0.0
        b[t] = 0.0
        m = (np.abs(a) > 1e-6) | (np.abs(b) > 1e-6)
        if m.sum() >= 10 and a[m].std() > 0 and b[m].std() > 0:
            cs.append(float(np.corrcoef(a[m], b[m])[0, 1]))
    return {"mean_corr": float(np.mean(cs)) if cs else None, "n": len(cs)}


def main() -> None:
    # Norman perturbs 107 genes, mostly transcription factors outside the
    # top-expressed panel. Build the operator on the union panel: top-400
    # expressed (the CellSim panel) + every Norman-perturbed gene present in
    # the PIE gene list, so all 107 perturbations are scorable. The operator
    # construction is unchanged (embeddings only); only the panel widens.
    panel400, _ = load_panel(400)
    import csv as _csv
    norman_perts = set()
    with gzip.open(NORMAN_DIR / "identities.csv.gz", "rt") as f:
        for row in _csv.DictReader(f):
            parts = row["guide_identity"].split("__")
            if len(parts) == 2 and parts[0] == parts[1]:
                g = parts[0].split("_")[0].upper()
                if g != "NEGCTRL0":
                    norman_perts.add(g)
    meta = json.loads((PIE_DIR / "meta.json").read_text(encoding="utf-8"))
    pie_genes = {g.upper() for g in meta["genes"]}
    extra = sorted(g for g in norman_perts if g in pie_genes and g not in panel400)
    panel_all = list(panel400) + extra
    print(f"union panel: {len(panel_all)} genes ({len(extra)} Norman-perturbed added)")
    embed, panel, _ = load_embeddings_pooled(panel_all)
    deltas, panel_kept = build_norman_deltas(panel)
    measured = sorted(g for g in deltas if g in panel)
    print(f"measured Norman perturbations on panel: {len(measured)}")

    # Overexpression responses: reuse compiled machinery with shock=2 at target.
    # compiled_responses_general uses shock 0 (knockdown); for overexpression we
    # negate: delta_OE = -(response to knockdown shock) under a linear operator
    # only if basal is symmetric — it is not. Instead run a dedicated replay.
    import torch

    from cellgemma_plus.virtual_cell import (
        ExactTransitionBlock,
        ReferenceCell,
        passes_trace_spec,
        replay_block,
        verify_transition,
    )

    def oe_responses(operator, genes):
        cell = ReferenceCell(operator, np.eye(len(panel)))
        rng = np.random.default_rng(0)
        shocks = rng.normal(scale=0.25, size=(2, len(panel)))
        reports = verify_transition(cell, shocks, steps=5)
        if not all(passes_trace_spec(r) for r in reports):
            raise SystemExit("trace gate failed; biology blocked")
        block = ExactTransitionBlock(cell)
        basal = np.ones(len(panel))
        control = replay_block(block, torch.from_numpy(basal.astype(np.float32)), 100)[-1].numpy().astype(np.float64)
        out = {}
        for gene in genes:
            shock = basal.copy()
            shock[panel.index(gene)] = 2.0
            state = replay_block(block, torch.from_numpy(shock.astype(np.float32)), 100)[-1].numpy().astype(np.float64)
            out[gene] = state - control
        return out

    rng = np.random.default_rng(0)
    norms = np.linalg.norm(embed, axis=1, keepdims=True)
    gauss = rng.normal(size=embed.shape).astype(np.float32)
    gauss *= norms / np.maximum(np.linalg.norm(gauss, axis=1, keepdims=True), 1e-12)
    shuf = embed[rng.permutation(len(embed))].copy()

    results = {}
    for name, emb in [("real", embed), ("gauss", gauss), ("shuffled", shuf)]:
        op_u = embedding_operator(np.asarray(emb, dtype=np.float32), k=len(panel) - 1, gain=0.5)
        resp_u = oe_responses(op_u, measured)
        s_u = score_excl_general(resp_u, deltas, panel, panel_kept, measured)
        op_s = signed_operator_pc(np.asarray(emb, dtype=np.float32), pc_index=0, k=len(panel) - 1)
        resp_s = oe_responses(op_s, measured)
        s_s = score_excl_general(resp_s, deltas, panel, panel_kept, measured)
        results[name] = {"unsigned_excl": s_u, "signed_excl": s_s}
        print(f"{name}: unsigned {s_u} | signed {s_s}")

    out_path = Path(os.environ.get("NORMAN_OUT", r"E:\models\benchmarks\norman\cellsim_norman.json"))
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
