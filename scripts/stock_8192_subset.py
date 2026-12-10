"""Stock CellGemma at the model card's recommended max_new_tokens=8192 on a paired subset.

The fair head-to-head caps generation at 512 tokens. The card recommends 8192,
so this script reruns stock CellGemma on the first N knockdowns of the same
seeded ordering, with the same pseudobulk conditioning, T=0.7, K=1 and seeds,
changing only the token cap. It records each trajectory's generated token count
and whether it stopped before the cap, which the 512-token cache did not keep.

Results are cached per knockdown in their own file, so the run is resumable and
the 512-token cache is never modified.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

MODEL_DIR = Path(os.environ.get("CELLGEMMA_MODEL_DIR", r"E:\models\cellgemma-e4b"))
PIE_DIR = Path(os.environ.get("PIE_REPLOGLE_DIR", r"E:\models\benchmarks\pie_replogle\preprocessed"))
CACHE_512 = Path(os.environ.get("FAIR_HEAD_TO_HEAD_OUT", r"E:\models\benchmarks\pie_replogle\fair_head_to_head.json"))
OUT = Path(os.environ.get("STOCK_8192_OUT", r"E:\models\benchmarks\pie_replogle\stock_8192_subset.json"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cellgemma_plus.assets import build_pseudobulk_control
from cellgemma_plus.fsm import CellGemmaPlusEngine
from cellgemma_plus.types import GeneticPerturbation, RunConfig
from build_embedding_cell import embedding_operator, load_embeddings, load_panel
from fair_head_to_head import load_measured
from head_to_head_embedding_cell import compiled_responses

PANEL_SIZE = 400
MAX_NEW_TOKENS = 8192
N_SUBSET = int(os.environ.get("STOCK_8192_N", "10"))


def corr_excluding_nothing(a: np.ndarray, b: np.ndarray) -> float | None:
    mask = (np.abs(a) > 1e-6) | (np.abs(b) > 1e-6)
    if mask.sum() < 10:
        return None
    c = float(np.corrcoef(a[mask], b[mask])[0, 1])
    return c if np.isfinite(c) else None


def main() -> None:
    panel, _ = load_panel(PANEL_SIZE)
    embed, panel = load_embeddings(panel)
    embed = np.asarray(embed, dtype=np.float32)
    kd, pie_pos = load_measured()
    measured_all = [g for g in panel if g in kd]
    rng = np.random.default_rng(0)
    order = rng.permutation(len(measured_all))
    measured = [measured_all[i] for i in order[:N_SUBSET]]
    print(f"paired subset: {len(measured)} knockdowns -> {measured}", flush=True)

    cache512 = json.loads(CACHE_512.read_text(encoding="utf-8"))
    cache = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}

    engine = CellGemmaPlusEngine(model_dir=MODEL_DIR)
    engine.ensure_loaded()
    pb_ctrl = build_pseudobulk_control("k562", model_dir=MODEL_DIR)
    cg_g2i = {g: j for j, g in enumerate(pb_ctrl.genes)}
    shared = [g for g in panel if g in pie_pos]

    for i, gene in enumerate(measured, 1):
        key = f"cg8192::{gene}"
        if key in cache:
            continue
        t0 = time.perf_counter()
        # Same seed as fair_head_to_head.py, which uses 3100 + position in this ordered subset.
        seed_index = i
        bundle = engine.predict_batch(
            pb_ctrl,
            GeneticPerturbation(gene, mode="knockdown"),
            config=RunConfig(
                do_sample=True,
                temperature=0.7,
                max_new_tokens=MAX_NEW_TOKENS,
                seed=3100 + seed_index,
                constrained=False,
                prevent_duplicate_genes=False,
            ),
        )[0]
        lfc = bundle.reconstruction.predicted_lfc
        vec = [float(lfc[cg_g2i[g]]) for g in shared if g in cg_g2i]
        n_tok = int(bundle.prompt.raw_token_count) if hasattr(bundle, "prompt") else -1
        cache[key] = {
            "lfc": vec,
            "generated_text_tokens": len(str(bundle.raw_text).split()),
            "hit_cap_8192": len(str(bundle.raw_text).split()) >= MAX_NEW_TOKENS - 8,
            "seconds": time.perf_counter() - t0,
        }
        OUT.write_text(json.dumps(cache), encoding="utf-8")
        print(f"[{i}/{len(measured)}] {gene}: {time.perf_counter() - t0:.1f}s, "
              f"gene tokens={cache[key]['generated_text_tokens']}", flush=True)

    # Paired scoring on identical coordinates.
    cg_genes = [g for g in shared if g in cg_g2i]
    cg_pie_idx = np.array([pie_pos[g] for g in cg_genes])
    cg_panel_idx = np.array([panel.index(g) for g in cg_genes])
    op = embedding_operator(embed)
    responses = compiled_responses(op, panel, measured)

    rows = []
    for gene in measured:
        b = kd[gene][cg_pie_idx]
        r512 = corr_excluding_nothing(np.array(cache512[f"cg::{gene}"], dtype=np.float64), b)
        r8192 = corr_excluding_nothing(np.array(cache[f"cg8192::{gene}"]["lfc"], dtype=np.float64), b)
        rsim = corr_excluding_nothing(responses[gene][cg_panel_idx], b)
        rows.append({"gene": gene, "stock_512": r512, "stock_8192": r8192, "cellsim": rsim,
                     "gene_tokens_8192": cache[f"cg8192::{gene}"]["generated_text_tokens"]})
        print(f"{gene:10s} 512={r512:+.3f} 8192={r8192:+.3f} cellsim={rsim:+.3f} gene_tokens={rows[-1]['gene_tokens_8192']}")

    def mean(key: str) -> float:
        vals = [r[key] for r in rows if r[key] is not None]
        return float(np.mean(vals)) if vals else float("nan")

    summary = {
        "n": len(rows),
        "mean_stock_512": mean("stock_512"),
        "mean_stock_8192": mean("stock_8192"),
        "mean_cellsim": mean("cellsim"),
        "rows": rows,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
    cache["_summary"] = summary
    OUT.write_text(json.dumps(cache), encoding="utf-8")


if __name__ == "__main__":
    main()
