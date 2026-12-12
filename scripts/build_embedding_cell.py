"""Build and validate an embedding-derived in-weight cell against measured data.

Pipeline (same build order as the DoRothEA cell):
1. Panel: top-N K562-expressed genes from PIE ctrl_means.
2. Operator: edge weights from the frozen checkpoint's token-embedding geometry
   (cosine similarity minus a global baseline), sparsified to k per gene. No
   DoRothEA signs are used anywhere.
3. Compile into the exact transition block and pass the trace gate.
4. External validation: knock down panel genes through the compiled block and
   compare fixed-point responses to measured K562 knockdown deltas on shared genes.

Operator presets (measured, split-half fit/eval, target-excluded K562):
- ``embedding_operator`` (default, sparse k=8): full-profile +0.586,
  target-excluded +0.036, cross-line ~0.008. Wins the target-dominated
  full-profile protocol; does not transfer across lines.
- ``dense_embedding_operator`` (dense, PC1-signed, cap 0.99): full-profile
  +0.396, target-excluded +0.169, cross-line mean +0.104. Wins the
  scientifically meaningful protocol and transfers.
- dense + mass-action r=0.05 (via ``ReferenceCell(mass_action=...)``):
  full-profile +0.592, target-excluded +0.173 (fit) / +0.150 (eval),
  cross-line +0.095 — the single-machine hedge between protocols,
  trace-gated through ``CompiledCell``.
The two scoring protocols disagree (ab_sparse_vs_dense_full); the
shipped default stays sparse. See sweep_operator_shape.py,
sweep_shape_round2.py, evaluate_massaction_cap099.py.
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

from cellgemma_plus.virtual_cell import (
    ExactTransitionBlock,
    ReferenceCell,
    passes_trace_spec,
    replay_block,
    verify_transition,
)

PANEL_SIZE = 400
SPARSITY_K = 8
DECAY = 0.45
GAIN = 0.05
# Cap 0.99 (was 0.8): measured winner for the DENSE operator
# (sweep_gain_cap_panel). For the default sparse k=8 operator the norm
# is ~0.73, so the cap never binds and behavior is unchanged. Note the
# protocol tradeoff (ab_sparse_vs_dense_full): sparse wins full-profile
# (0.586 vs 0.396), dense wins target-excluded (0.169 vs 0.036) — the
# shipped default stays sparse; dense+cap0.99 is available via
# generalization_sweep.build_operator. Dense replay at cap 0.99 needs
# ~2000 steps to converge (0.99^2000 ~ 2e-9); use the resolvent instead.
SPECTRAL_CAP = 0.99
STEPS = 100


def load_panel(n: int = PANEL_SIZE) -> tuple[list[str], np.ndarray]:
    meta = json.loads((PIE_DIR / "meta.json").read_text(encoding="utf-8"))
    genes = [g.upper() for g in meta["genes"]]
    ctrl = np.load(PIE_DIR / "ctrl_means.npy")
    k = meta["context_to_id"]["k562"]
    order = np.argsort(-ctrl[k])[:n]
    return [genes[i] for i in order], ctrl[k][order]


def load_embeddings(genes: list[str]) -> tuple[np.ndarray, list[str]]:
    index_map = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())["weight_map"]
    shard = index_map["model.embed_tokens.weight"]
    from transformers import AutoTokenizer
    from safetensors import safe_open

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    unk = getattr(tokenizer, "unk_token_id", None)
    with safe_open(str(MODEL_DIR / shard), framework="pt") as f:
        embed = f.get_tensor("model.embed_tokens.weight").float().numpy()
    ids, kept = [], []
    for gene in genes:
        token_ids = tokenizer.encode(gene, add_special_tokens=False)
        if len(token_ids) == 1 and (unk is None or token_ids[0] != int(unk)):
            ids.append(int(token_ids[0]))
            kept.append(gene)
    if len(kept) < len(genes):
        print(f"note: {len(genes) - len(kept)} genes do not tokenize atomically; dropped from panel")
    return embed[ids], kept


def embedding_operator(
    embed: np.ndarray,
    k: int = SPARSITY_K,
    gain: float = GAIN,
    decay: float = DECAY,
) -> np.ndarray:
    """Cosine similarity minus global baseline, sparsified to k outgoing edges per gene."""
    unit = embed / np.maximum(np.linalg.norm(embed, axis=1, keepdims=True), 1e-12)
    sim = unit @ unit.T
    baseline = float(np.median(sim))
    n = len(embed)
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
            off[j, i] = w  # off[target, source]: source affects target
            taken += 1
            if taken >= k:
                break
    operator = (1.0 - decay) * np.eye(n) + gain * off
    norm = float(np.linalg.norm(operator, ord=2))
    if norm > SPECTRAL_CAP:
        # Rescale the whole operator (not just the interaction block) so the
        # cap binds for any decay: scaling only `off` cannot fix a decay whose
        # diagonal alone exceeds the cap.
        operator *= SPECTRAL_CAP / norm
    return operator


def dense_embedding_operator(
    embed: np.ndarray,
    decay: float = DECAY,
    gain: float = 2.0,
    cap: float = SPECTRAL_CAP,
    baseline_mode: str = "median",
) -> np.ndarray:
    """Dense PC1-signed operator (the measured target-excluded winner).

    Edge weights are cosine-minus-baseline over ALL positive edges,
    signed by the PC1 sign product. ``baseline_mode="zero"`` scored
    best target-excluded (eval +0.169) at some full-profile cost;
    ``"median"`` is the balanced default. Pair with
    ``ReferenceCell(mass_action=0.05)`` for the protocol hedge.
    """
    X = embed.astype(np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    s1 = np.sign(Xc @ Vt[0])
    s1[s1 == 0] = 1
    unit = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    sim = unit @ unit.T
    if baseline_mode == "median":
        baseline = float(np.median(sim))
    elif baseline_mode == "mean":
        baseline = float(np.mean(sim))
    elif baseline_mode == "zero":
        baseline = 0.0
    else:
        raise ValueError(f"unknown baseline_mode {baseline_mode!r}")
    n = len(embed)
    w = np.maximum(sim - baseline, 0.0)
    np.fill_diagonal(w, 0.0)
    off = w * np.outer(s1, s1)
    operator = (1.0 - decay) * np.eye(n) + gain * off
    norm = float(np.linalg.norm(operator, ord=2))
    if norm > cap:
        operator *= cap / norm
    return operator


def main() -> None:
    panel, _ = load_panel()
    print(f"panel: {len(panel)} genes")
    embed, panel = load_embeddings(panel)
    embed = np.asarray(embed, dtype=np.float32)
    if embed.ndim == 1:
        embed = embed.reshape(1, -1)
    print(f"panel after tokenization filter: {len(panel)} genes, embedding {embed.shape}")
    operator = embedding_operator(embed)
    print(f"spectral norm: {float(np.linalg.norm(operator, ord=2)):.4f}")

    cell = ReferenceCell(operator, np.eye(len(panel)))

    # Trace gate before any biology.
    rng = np.random.default_rng(0)
    shocks = rng.normal(scale=0.25, size=(3, len(panel)))
    reports = verify_transition(cell, shocks, steps=5)
    if not all(passes_trace_spec(r) for r in reports):
        raise SystemExit("trace gate failed; biology blocked")
    print(f"trace gate: max abs err {max(r['max_abs_error'] for r in reports):.2e}")

    # Compiled fixed-point responses.
    import torch

    block = ExactTransitionBlock(cell)
    n = len(panel)
    basal = np.ones(n)
    control = replay_block(block, torch.from_numpy(basal.astype(np.float32)), STEPS)[-1].numpy().astype(np.float64)

    responses: dict[str, np.ndarray] = {}
    for gene in panel:
        pos = panel.index(gene)
        shock = basal.copy()
        shock[pos] = 0.0
        state = replay_block(block, torch.from_numpy(shock.astype(np.float32)), STEPS)[-1].numpy().astype(np.float64)
        responses[gene] = state - control
    print(f"compiled responses for {len(responses)} knockdowns")

    # External validation against measured K562 deltas.
    meta = json.loads((PIE_DIR / "meta.json").read_text(encoding="utf-8"))
    pie_genes = [g.upper() for g in meta["genes"]]
    pie_pos = {g: i for i, g in enumerate(pie_genes)}
    delta_p = np.load(PIE_DIR / "delta_p.npy")
    ctx_ids = np.load(PIE_DIR / "ctx_ids.npy")
    pert_ids = np.load(PIE_DIR / "pert_ids.npy")
    id_to_pert = {v: k.upper() for k, v in meta["pert_to_id"].items()}
    k562 = meta["context_to_id"]["k562"]
    kd = {id_to_pert[int(pert_ids[r])]: delta_p[r] for r in np.flatnonzero(ctx_ids == k562)}

    shared = [g for g in panel if g in pie_pos]
    shared_idx = np.array([panel.index(g) for g in shared])
    pie_idx = np.array([pie_pos[g] for g in shared])
    corr_values = []
    for gene in shared:
        if gene not in kd:
            continue
        a = responses[gene][shared_idx]
        b = kd[gene][pie_idx]
        mask = (np.abs(a) > 1e-6) | (np.abs(b) > 1e-6)
        if mask.sum() >= 10:
            corr_values.append(float(np.corrcoef(a[mask], b[mask])[0, 1]))
    if corr_values:
        print(
            f"external validation: mean corr {np.mean(corr_values):+.4f} "
            f"over {len(corr_values)} measured knockdowns on {len(shared)} shared genes"
        )
    else:
        print("external validation: no comparable knockdowns")


if __name__ == "__main__":
    main()