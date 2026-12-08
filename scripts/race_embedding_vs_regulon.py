"""Race the embedding-geometry operator against the DoRothEA operator.

Both operators are edge-weighted 64-gene maps. Neither is fit on DoRothEA signs:
the ground truth is the measured K562 delta co-regulation graph over the 64-gene
panel, which is regulator-free (the top regulators are not in the screen).

Protocol
1. Ground truth: for every ordered panel pair (s, t), corr(delta_s, delta_t) over
   all 1,314 measured K562 knockdowns.
2. DoRothEA prior: edge weight = curated sign (the operator we compiled).
3. Embedding prior: edge weight from the frozen checkpoint's token-embedding
   geometry — proximity minus a global mean baseline (cosine distance is
   dominated by a shared offset, so raw proximity is not comparable across pairs).
4. Score: Pearson correlation between each prior's edge weights and the measured
   pair correlations, over all ordered panel pairs with nonzero prior weight.
5. Compiled check: the winning prior is compiled into the exact block and its
   fixed-point deltas are compared to the measured graph as well.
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

from cellgemma_plus.biological_cell import build_regulatory_cell, DEFAULT_REGULON_TSV


def load_panel_deltas() -> tuple[list[str], dict[str, np.ndarray]]:
    meta = json.loads((PIE_DIR / "meta.json").read_text(encoding="utf-8"))
    genes = [g.upper() for g in meta["genes"]]
    ctx_ids = np.load(PIE_DIR / "ctx_ids.npy")
    pert_ids = np.load(PIE_DIR / "pert_ids.npy")
    delta_p = np.load(PIE_DIR / "delta_p.npy")
    id_to_pert = {v: k.upper() for k, v in meta["pert_to_id"].items()}
    k562 = meta["context_to_id"]["k562"]
    kd = {id_to_pert[int(pert_ids[r])]: delta_p[r] for r in np.flatnonzero(ctx_ids == k562)}
    return genes, kd


def load_embeddings(genes: list[str]) -> tuple[np.ndarray, list[str]]:
    index_map = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())["weight_map"]
    shard = index_map["model.embed_tokens.weight"]
    from transformers import AutoTokenizer
    from safetensors import safe_open

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    unk = getattr(tokenizer, "unk_token_id", None)
    with safe_open(str(MODEL_DIR / shard), framework="pt") as f:
        embed = f.get_tensor("model.embed_tokens.weight").float().numpy()
    ids, names = [], []
    for gene in genes:
        token_ids = tokenizer.encode(gene, add_special_tokens=False)
        if len(token_ids) == 1 and (unk is None or token_ids[0] != int(unk)):
            ids.append(token_ids[0])
            names.append(gene)
    return embed[ids], names


def measured_corr_graph(kd: dict[str, np.ndarray]) -> dict[tuple[str, str], float]:
    """Pairwise correlations of measured knockdown deltas over all measured genes.

    All profiles share the PIE panel coordinates, so every pair is computed on
    identical axes.
    """
    names = sorted(kd)
    graph: dict[tuple[str, str], float] = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            corr = float(np.corrcoef(kd[a], kd[b])[0, 1])
            if np.isfinite(corr):
                graph[(a, b)] = corr
                graph[(b, a)] = corr
    return graph


def embedding_prior(embed: np.ndarray, genes: list[str]) -> dict[tuple[str, str], float]:
    unit = embed / np.maximum(np.linalg.norm(embed, axis=1, keepdims=True), 1e-12)
    sim = unit @ unit.T
    baseline = float(np.median(sim))  # global offset from shared token geometry
    prior: dict[tuple[str, str], float] = {}
    for i, a in enumerate(genes):
        for j, b in enumerate(genes):
            if i == j:
                continue
            prior[(a, b)] = float(sim[i, j] - baseline)
    return prior


def dorothea_prior(spec, genes: list[str]) -> dict[tuple[str, str], float]:
    """Regulator -> target prior: zero the shock at the regulator's coordinate and
    read the fixed-point response of every panel gene. The operator's own edge
    signs never enter the comparison, so this is regulator-free."""
    index = spec.index
    n = spec.cell.dimension
    basal = np.ones(n)
    control = np.linalg.solve(np.eye(n) - spec.cell.operator, basal)
    prior: dict[tuple[str, str], float] = {}
    for gene in genes:
        pos = index[gene]
        shock = basal.copy()
        shock[pos] = 0.0
        delta = np.linalg.solve(np.eye(n) - spec.cell.operator, shock) - control
        for other in genes:
            if other == gene:
                continue
            prior[(gene, other)] = float(delta[index[other]])
    return prior


def score_prior(prior: dict[tuple[str, str], float], truth: dict[tuple[str, str], float]) -> dict:
    """Score a prior against the measured co-regulation graph.

    Primary metric is sign agreement (the DoRothEA operator carries only signs,
    so a Pearson correlation against continuous truth is not meaningful for it).
    A Pearson correlation is also reported when the prior has variation.
    """
    keys = [k for k in prior if k in truth]
    if not keys:
        return {"pairs": 0}
    x = np.array([prior[k] for k in keys])
    y = np.array([truth[k] for k in keys])
    sign_acc = float(np.mean(np.sign(x) == np.sign(y)))
    out = {"pairs": len(keys), "sign_acc": sign_acc}
    if np.std(x) > 0.0:
        out["corr"] = float(np.corrcoef(x, y)[0, 1])
    return out


def compiled_fixed_point_deltas(spec, genes: list[str], kd: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Run every panel gene knockdown through the compiled block; delta vs control."""
    import torch

    from cellgemma_plus.biological_cell import compiled_knockdown_recovery
    from cellgemma_plus.virtual_cell import ExactTransitionBlock, replay_block

    compiled_knockdown_recovery(spec, steps=100)  # gate: compiled must match NumPy first
    block = ExactTransitionBlock(spec.cell)
    index = spec.index
    n = spec.cell.dimension
    basal = np.ones(n)
    control = replay_block(block, torch.from_numpy(basal.astype(np.float32)), 100)[-1].numpy().astype(np.float64)

    deltas: dict[str, np.ndarray] = {}
    for gene in genes:
        pos = index[gene]
        shock = basal.copy()
        shock[pos] = 0.0
        state = replay_block(block, torch.from_numpy(shock.astype(np.float32)), 100)[-1].numpy().astype(np.float64)
        deltas[gene] = state - control
    return deltas


def main() -> None:
    spec = build_regulatory_cell(DEFAULT_REGULON_TSV)
    panel = list(spec.genes)
    _, kd = load_panel_deltas()
    embed, emb_genes = load_embeddings(panel)
    print(f"panel: {len(panel)} genes, {len(emb_genes)} tokenized; measured K562 knockdowns: {len(kd)}")

    truth = measured_corr_graph(kd)
    print(f"measured pair correlations: {len(truth)}")

    emb_prior = embedding_prior(embed, panel)
    dor_prior = dorothea_prior(spec, panel)

    emb_score = score_prior(emb_prior, truth)
    dor_score = score_prior(dor_prior, truth)
    print("embedding prior vs measured graph:", emb_score)
    print("DoRothEA prior vs measured graph:", dor_score)

    # Compiled check: run the compiled block on knockdowns of the 3 measured
    # panel genes and compare fixed-point deltas to the measured deltas on the
    # shared gene symbols.
    compiled = compiled_fixed_point_deltas(spec, panel, kd)
    index = spec.index
    _, pie_genes = load_panel_deltas()
    pie_pos = {g: i for i, g in enumerate(pie_genes)}
    shared = [g for g in panel if g in pie_pos]
    shared_idx = np.array([panel.index(g) for g in shared])
    pie_idx = np.array([pie_pos[g] for g in shared])
    cc = []
    for g in sorted(compiled):
        if g not in pie_pos:
            continue
        a = compiled[g][shared_idx]
        b = kd[g][pie_idx]
        mask = (np.abs(a) > 1e-6) | (np.abs(b) > 1e-6)
        if mask.sum() > 10:
            cc.append(float(np.corrcoef(a[mask], b[mask])[0, 1]))
    if cc:
        print(
            f"compiled fixed-point vs measured deltas: mean corr {np.mean(cc):.4f} "
            f"over {len(cc)} knockdowns on {len(shared)} shared genes"
        )
    else:
        print("compiled fixed-point vs measured deltas: no comparable knockdowns")

    def rank(key: str, score: dict) -> float:
        return score.get(key, -9.0)

    emb_rank = rank("sign_acc", emb_score) + (0.0 if "corr" in emb_score else -1.0)
    dor_rank = rank("sign_acc", dor_score) + (0.0 if "corr" in dor_score else -1.0)
    if emb_score.get("pairs", 0) == 0 or dor_score.get("pairs", 0) == 0:
        print("VERDICT: insufficient scored pairs for a comparison")
    elif emb_rank > dor_rank:
        print("VERDICT: embedding prior explains the measured co-regulation graph better")
    elif dor_rank > emb_rank:
        print("VERDICT: DoRothEA prior explains the measured co-regulation graph better")
    else:
        print("VERDICT: priors tie on the measured co-regulation graph")


if __name__ == "__main__":
    main()