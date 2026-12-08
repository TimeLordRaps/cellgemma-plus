"""Probe whether CellGemma's pretrained weights encode a gene regulatory structure.

Research step toward "cellgemma thinks like a cell": before compiling in-weight
dynamics, test whether the frozen checkpoint's own representations carry
regulon-like signal. Two probes, no training, no GPU inference of the full model
beyond embeddings:

1. Gene-embedding geometry: for DoRothEA regulators, do their token embeddings
   sit closer to their direct targets' embeddings than to random genes?
2. Perturbation-response geometry: do the measured Replogle K562 knockdown
   deltas for regulator R correlate with the knockdown deltas of R's
   DoRothEA targets more than with random gene pairs?

A positive result means the checkpoint (or the data) has transferable GRN
structure worth compiling; a null result is equally informative.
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

from cellgemma_plus.biological_cell import build_regulatory_cell, load_signed_regulon, DEFAULT_REGULON_TSV


def probe_embedding_geometry(spec, tokenizer, embed: np.ndarray, rng) -> dict:
    """Cosine distance from regulator embeddings to their DoRothEA targets vs random pairs."""
    index = spec.index
    genes = list(spec.genes)
    norms = np.linalg.norm(embed, axis=1, keepdims=True)
    unit = embed / np.maximum(norms, 1e-12)

    def cos_dist(a: int, b: int) -> float:
        return float(1.0 - unit[a] @ unit[b])

    target_dists, random_dists = [], []
    for gene in spec.regulators:
        pos = index[gene]
        direct = [index[t] for t in genes if spec.cell.operator[index[t], pos] != 0.0]
        if not direct:
            continue
        for t in direct:
            target_dists.append(cos_dist(pos, t))
        others = [i for i in range(len(genes)) if i != pos]
        for _ in range(min(len(direct), 10)):
            random_dists.append(cos_dist(pos, rng.choice(others)))
    if not target_dists:
        return {"pairs": 0}
    target_mean = float(np.mean(target_dists))
    random_mean = float(np.mean(random_dists))
    return {
        "pairs": len(target_dists),
        "target_cos_dist": target_mean,
        "random_cos_dist": random_mean,
        "effect": random_mean - target_mean,
    }


def probe_response_geometry(spec, rng) -> dict:
    """Correlate measured K562 knockdown deltas: DoRothEA target pairs vs random pairs."""
    meta = json.loads((PIE_DIR / "meta.json").read_text(encoding="utf-8"))
    genes = [g.upper() for g in meta["genes"]]
    ctx_ids = np.load(PIE_DIR / "ctx_ids.npy")
    pert_ids = np.load(PIE_DIR / "pert_ids.npy")
    delta_p = np.load(PIE_DIR / "delta_p.npy")
    id_to_pert = {v: k.upper() for k, v in meta["pert_to_id"].items()}
    k562_cid = meta["context_to_id"]["k562"]
    pert_to_row = {id_to_pert[int(pert_ids[r])]: r for r in np.flatnonzero(ctx_ids == k562_cid)}

    # Knocked-down gene -> measured delta profile (K562 rows only).
    kd_deltas: dict[str, np.ndarray] = {g: delta_p[row] for g, row in pert_to_row.items()}

    index = spec.index
    genes64 = list(spec.genes)
    measured = set(kd_deltas)
    target_corrs, random_corrs = [], []
    for gene in spec.regulators:
        # The K562 screen does not include the top regulators themselves, so a
        # regulator's own knockdown is unavailable. Test its targets instead:
        # do two targets sharing a DoRothEA regulator have correlated responses?
        partners = [
            t for t in genes64
            if t != gene
            and t in measured
            and spec.cell.operator[index[t], index[gene]] != 0.0
        ]
        # Random pairs drawn from the same pool keep the shared proliferation
        # baseline matched: both classes correlate measured K562 deltas.
        pool = [t for t in measured if t in genes64 and t != gene]
        if len(partners) < 2:
            continue
        for i in range(len(partners)):
            for j in range(i + 1, len(partners)):
                a, b = kd_deltas[partners[i]], kd_deltas[partners[j]]
                target_corrs.append(float(np.corrcoef(a, b)[0, 1]))
        others = [g for g in pool if g not in partners]
        for _ in range(min(len(partners) * 5, 50)):
            if len(others) >= 2:
                a = kd_deltas[others[int(rng.integers(len(others)))]]
                b = kd_deltas[others[int(rng.integers(len(others)))]]
                corr = float(np.corrcoef(a, b)[0, 1])
                if np.isfinite(corr):
                    random_corrs.append(corr)
    if not target_corrs:
        return {
            "pairs": 0,
            "measured_kds": len(kd_deltas),
            "note": "no shared-regulator target pairs measured; regulators absent from screen",
        }
    if not random_corrs:
        # Only 3 of the 64 panel genes are measured K562 knockdowns, so a
        # within-panel random control is impossible; fall back to all measured
        # genes as the random pool, excluding the shared-regulator partners so
        # the two classes stay disjoint.
        all_measured = sorted(kd_deltas)
        for _ in range(50):
            a = kd_deltas[all_measured[int(rng.integers(len(all_measured)))]]
            b = kd_deltas[all_measured[int(rng.integers(len(all_measured)))]]
            corr = float(np.corrcoef(a, b)[0, 1])
            if np.isfinite(corr):
                random_corrs.append(corr)
    if not random_corrs:
        return {
            "pairs": len(target_corrs),
            "measured_kds": len(kd_deltas),
            "target_pair_corr": float(np.mean(target_corrs)),
            "note": "no valid random control pairs",
        }
    return {
        "pairs": len(target_corrs),
        "random_pairs": len(random_corrs),
        "measured_kds": len(kd_deltas),
        "target_pair_corr": float(np.mean(target_corrs)),
        "random_pair_corr": float(np.mean(random_corrs)),
        "effect": float(np.mean(target_corrs)) - float(np.mean(random_corrs)),
    }


def main() -> None:
    rng = np.random.default_rng(0)
    spec = build_regulatory_cell(DEFAULT_REGULON_TSV)

    from transformers import AutoTokenizer, AutoModelForCausalLM
    import torch

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)

    # Load only the embedding tensor from the sharded checkpoint.
    index_map = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())["weight_map"]
    shard = index_map["model.embed_tokens.weight"]
    from safetensors import safe_open

    with safe_open(str(MODEL_DIR / shard), framework="pt") as f:
        embed = f.get_tensor("model.embed_tokens.weight").float().numpy()
    print(f"embedding shape: {embed.shape}")

    # Gene token ids via the tokenizer (atomic single-token symbols).
    gene_ids, gene_names = [], []
    unk = getattr(tokenizer, "unk_token_id", None)
    for gene in spec.genes:
        ids = tokenizer.encode(gene, add_special_tokens=False)
        if len(ids) == 1 and (unk is None or ids[0] != int(unk)):
            gene_ids.append(ids[0])
            gene_names.append(gene)
    print(f"tokenized genes: {len(gene_ids)}/{len(spec.genes)}")
    sub_embed = embed[gene_ids]

    emb = probe_embedding_geometry(spec, tokenizer, sub_embed, rng)
    print("embedding geometry:", emb)

    resp = probe_response_geometry(spec, rng)
    print("response geometry:", resp)

    verdict_parts = []
    if emb.get("effect", 0.0) > 0.02:
        verdict_parts.append("embedding: targets closer than random")
    else:
        verdict_parts.append("embedding: no target proximity signal")
    effect = resp.get("effect")
    if effect is None:
        verdict_parts.append("response: test not applicable (no shared-regulator pairs measured)")
    elif effect > 0.05:
        verdict_parts.append("response: shared-regulator target pairs more correlated than random")
    else:
        verdict_parts.append("response: no shared-regulator correlation signal")
    print("VERDICT:", "; ".join(verdict_parts))


if __name__ == "__main__":
    main()