"""Generalization: panel variants x datasets for the CellSim operator.

Panels:
  - atomic400: top-400 expressed, atomic-token filter (shipped model)
  - pooled400: top-400, mean-pooled subtokens (no drops)
  - pooled2000: top-2000 expressed, pooled
  - union: pooled400 + all Norman-perturbed genes in PIE (428)
Operators: raw+PC1 dense (sweep winner) and raw unsigned dense.
Datasets: PIE K562/HepG2/Jurkat/RPE1 (target-excluded), Norman CRISPRa
(union panel, overexpression shock). All via resolvent; winner gets compiled
+ trace-gated in the ship step.
"""

from __future__ import annotations

import gzip
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

MODEL_DIR = Path(os.environ.get("CELLGEMMA_MODEL_DIR", r"E:\models\cellgemma-e4b"))
PIE_DIR = Path(os.environ.get("PIE_REPLOGLE_DIR", r"E:\models\benchmarks\pie_replogle\preprocessed"))
NORMAN_DIR = Path(os.environ.get("NORMAN_DIR", r"E:\models\benchmarks\norman"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_embedding_cell import load_panel
from extend_panel_experiment import load_embeddings_pooled
from generalization_sweep import build_operator, load_kd_lines, resolvent_responses, score_excl, sign_vectors, sim_matrix


def norman_deltas(panel):
    import csv

    import scipy.sparse as sp  # noqa: F401
    from scipy.io import mmread

    genes = []
    with gzip.open(NORMAN_DIR / "genes.tsv.gz", "rt") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            genes.append(parts[1].upper() if len(parts) > 1 else parts[0].upper())
    gene_pos = {g: i for i, g in enumerate(genes)}
    panel_rows = [gene_pos[g] for g in panel if g in gene_pos]
    panel_kept = [g for g in panel if g in gene_pos]

    cell_pert = {}
    with gzip.open(NORMAN_DIR / "identities.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            parts = row["guide_identity"].split("__")
            if len(parts) != 2 or parts[0] != parts[1]:
                continue
            gene = parts[0].split("_")[0].upper()
            cell_pert[row["cell_barcode"]] = "CONTROL" if gene == "NEGCTRL0" else gene
    with gzip.open(NORMAN_DIR / "matrix.mtx.gz", "rb") as f:
        mat = mmread(f).tocsc()
    barcodes = []
    with gzip.open(NORMAN_DIR / "barcodes.tsv.gz", "rt") as f:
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
    deltas = {p: s / counts[p] - ctrl for p, s in sums.items() if p != "CONTROL" and counts[p] >= 20}
    return deltas, panel_kept


def score_norman(resp, deltas, panel, panel_kept, genes):
    coords = [g for g in panel_kept if g in panel]
    coord_pos = {g: i for i, g in enumerate(coords)}
    panel_idx = [panel.index(g) for g in coords]
    kept_idx = {g: i for i, g in enumerate(panel_kept)}
    cs = []
    for g in genes:
        if g not in deltas or g not in coord_pos:
            continue
        a = np.asarray(resp[g])[panel_idx].astype(np.float64).copy()
        b = np.asarray(deltas[g])[[kept_idx[x] for x in coords]].astype(np.float64).copy()
        t = coord_pos[g]
        a[t] = 0.0
        b[t] = 0.0
        m = (np.abs(a) > 1e-6) | (np.abs(b) > 1e-6)
        if m.sum() >= 10 and a[m].std() > 0 and b[m].std() > 0:
            cs.append(float(np.corrcoef(a[m], b[m])[0, 1]))
    return float(np.mean(cs)) if cs else None, len(cs)


def main() -> None:
    lines, pie_pos = load_kd_lines()
    panel400_raw, _ = load_panel(400)
    panel2000_raw, _ = load_panel(2000)

    # union panel genes
    import csv

    norman_perts = set()
    with gzip.open(NORMAN_DIR / "identities.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            parts = row["guide_identity"].split("__")
            if len(parts) == 2 and parts[0] == parts[1]:
                g = parts[0].split("_")[0].upper()
                if g != "NEGCTRL0":
                    norman_perts.add(g)
    meta = json.loads((PIE_DIR / "meta.json").read_text(encoding="utf-8"))
    pie_genes = {g.upper() for g in meta["genes"]}
    union_raw = list(panel400_raw) + sorted(g for g in norman_perts if g in pie_genes and g not in panel400_raw)

    panels = {}
    emb400, p400, _ = load_embeddings_pooled(panel400_raw)
    panels["pooled400"] = (p400, emb400)
    emb2000, p2000, _ = load_embeddings_pooled(panel2000_raw)
    panels["pooled2000"] = (p2000, emb2000)
    embU, pU, _ = load_embeddings_pooled(union_raw)
    panels["union428"] = (pU, embU)
    # atomic400 = shipped panel (383)
    from build_embedding_cell import load_embeddings

    embA, pA = load_embeddings(panel400_raw)
    panels["atomic383"] = (pA, np.asarray(embA, dtype=np.float32))

    results = {}
    norman_cache = {}
    for pname, (panel, emb) in panels.items():
        sim = sim_matrix(emb, "raw")
        for sign_name in ["pc1", "unsigned"]:
            signs = sign_vectors(emb, sign_name)
            op = build_operator(sim, signs, len(panel) - 1, 0.45)
            entry = {}
            for line in ["k562", "hepg2", "jurkat", "rpe1"]:
                kd = lines[line]
                genes = sorted(g for g in panel if g in kd)
                resp = resolvent_responses(op, panel, genes)
                s, n = score_excl(resp, kd, panel, pie_pos, genes)
                entry[line] = {"excl": s, "n": n}
            # Norman (only meaningful on union/pooled panels with TF genes)
            if pname in ("union428", "pooled2000"):
                if "deltas" not in norman_cache:
                    d, kept = norman_deltas(panel)
                    norman_cache["deltas"] = d
                    norman_cache["kept"] = kept
                deltas, kept = norman_cache["deltas"], norman_cache["kept"]
                genes = sorted(g for g in deltas if g in panel)
                resp = resolvent_responses(op, panel, genes, shock_value=2.0)
                s, n = score_norman(resp, deltas, panel, kept, genes)
                entry["norman_oe"] = {"excl": s, "n": n}
            results[f"{pname}|{sign_name}"] = entry
            print(f"{pname:11s} {sign_name:9s} " +
                  " ".join(f"{ln}={entry[ln]['excl']:+.3f}(n={entry[ln]['n']})" for ln in entry))

    out_path = Path(os.environ.get("GEN_PANELS_OUT", r"E:\models\benchmarks\pie_replogle\cellsim_genpanels.json"))
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
