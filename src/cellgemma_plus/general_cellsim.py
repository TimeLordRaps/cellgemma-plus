"""GeneralCellSim: arbitrary-panel, context-conditioned, asymmetric & multi-perturbation CellSim.

Generalizes the fixed 383-gene K562 single-knockdown CellSim artifact into a
reusable, fail-closed simulator machine supporting:
  1. Arbitrary user-supplied gene panels (via frozen embeddings or response Jacobians).
  2. Directed (asymmetric) or symmetric regulatory operators.
  3. Rich perturbation primitives: single CRISPRi knockdowns, combinatorial
     multi-gene knockdowns, gene overexpression, and arbitrary vector shocks
     (e.g., drug/cytokine target signatures).
  4. Exact trace-gated PyTorch compilation via ``ReferenceCell`` + ``CompiledCell``
     (fail-closed ``verify_transition`` before any biological output).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping, Sequence

import numpy as np

from .virtual_cell import (
    CompiledCell,
    ReferenceCell,
    passes_trace_spec,
    verify_transition,
)


@dataclass(frozen=True)
class PerturbationSpec:
    """Declarative perturbation input for ``GeneralCellSim``."""

    kind: Literal["knockdown", "combo_knockdown", "overexpression", "vector"]
    targets: tuple[str, ...] = ()
    strength: float | tuple[float, ...] = 1.0
    vector: np.ndarray | None = None
    metadata: dict[str, str] = field(default_factory=dict)


def build_embedding_operator(
    embed_matrix: np.ndarray,
    *,
    decay: float = 0.45,
    gain: float = 0.05,
    spectral_cap: float = 0.99,
    sparsity_k: int | None = None,
    subtract_median: bool = True,
    signed_pc1: bool = False,
) -> np.ndarray:
    """Construct a contractive regulatory operator from arbitrary gene embeddings."""
    emb = np.asarray(embed_matrix, dtype=np.float64)
    if emb.ndim != 2 or emb.shape[0] < 2:
        raise ValueError(f"embed_matrix must be 2D with >= 2 genes, got {emb.shape}")
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb_n = emb / np.maximum(norms, 1e-12)
    sim = emb_n @ emb_n.T
    np.fill_diagonal(sim, 0.0)
    if subtract_median:
        iu = np.triu_indices(sim.shape[0], k=1)
        sim = sim - float(np.median(sim[iu]))
    w = np.maximum(sim, 0.0)
    if signed_pc1:
        Xc = emb - emb.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        s = np.sign(Xc @ vt[0])
        s[s == 0] = 1.0
        w = w * np.outer(s, s)
    np.fill_diagonal(w, 0.0)

    n = w.shape[0]
    if sparsity_k is not None:
        if sparsity_k < 1 or sparsity_k >= n:
            raise ValueError(f"sparsity_k must be in [1, {n - 1}], got {sparsity_k}")
        mask = np.zeros_like(w, dtype=bool)
        for i in range(n):
            idx = np.argsort(w[i])[-sparsity_k:]
            mask[i, idx] = True
        mask = mask | mask.T
        np.fill_diagonal(mask, False)
        w = np.where(mask, w, 0.0)

    op = (1.0 - float(decay)) * np.eye(n, dtype=np.float64) + float(gain) * w
    sn = float(np.linalg.norm(op, ord=2))
    if sn > spectral_cap:
        op = op * (spectral_cap / sn)
    return op


def build_jacobian_operator(
    jacobian_matrix: np.ndarray,
    *,
    symmetrize: bool = False,
    decay: float = 0.45,
    gain: float = 1.0,
    spectral_cap: float = 0.99,
) -> np.ndarray:
    """Construct a contractive operator from a response Jacobian ``J``.

    Convention: ``J[i, j]`` is the response of target gene ``i`` when source
    gene ``j`` is perturbed (so ``J @ u`` propagates perturbation ``u``).
    """
    j = np.asarray(jacobian_matrix, dtype=np.float64).copy()
    if j.ndim != 2 or j.shape[0] != j.shape[1] or j.shape[0] < 2:
        raise ValueError(f"jacobian_matrix must be square 2D (>=2), got {j.shape}")
    np.fill_diagonal(j, 0.0)
    if symmetrize:
        j = 0.5 * (j + j.T)
    op = (1.0 - float(decay)) * np.eye(j.shape[0], dtype=np.float64) + float(gain) * j
    sn = float(np.linalg.norm(op, ord=2))
    if sn > spectral_cap:
        op = op * (spectral_cap / sn)
    return op


class GeneralCellSim:
    """Fail-closed compiled virtual-cell simulator over arbitrary panels and perturbations."""

    def __init__(
        self,
        genes: Sequence[str],
        operator: np.ndarray,
        *,
        mass_action_r: float = 0.05,
        context_name: str = "custom",
        source: str = "unknown",
        gate_steps: int = 5,
    ) -> None:
        gene_list = [str(g) for g in genes]
        if len(set(gene_list)) != len(gene_list):
            raise ValueError("genes must be unique")
        op = np.asarray(operator, dtype=np.float64)
        n = len(gene_list)
        if op.shape != (n, n):
            raise ValueError(f"operator shape {op.shape} does not match {n} genes")
        if mass_action_r < 0.0:
            raise ValueError(f"mass_action_r must be >= 0, got {mass_action_r}")

        self.genes = tuple(gene_list)
        self.gene_to_idx = {g: i for i, g in enumerate(self.genes)}
        self.operator = op
        self.mass_action_r = float(mass_action_r)
        self.context_name = str(context_name)
        self.source = str(source)

        ma_vec = np.full(n, self.mass_action_r, dtype=np.float64) if self.mass_action_r > 0.0 else None
        self.reference = ReferenceCell(op, np.eye(n, dtype=np.float64), mass_action=ma_vec)

        self.compiled = CompiledCell(self.reference)
        rng = np.random.default_rng(0)
        shocks = rng.normal(scale=0.25, size=(3, n))
        reports = self.compiled.verify(shocks, steps=gate_steps)
        if not all(passes_trace_spec(r) for r in reports):
            raise RuntimeError("GeneralCellSim trace gate FAILED; uncertified simulator blocked")
        self.trace_gate_max_abs_error = max(float(r["max_abs_error"]) for r in reports)

        # Precompute steady-state basal vector and exact linear resolvent (I - A + rI)^{-1}
        eff_op = np.eye(n, dtype=np.float64) - op
        if ma_vec is not None:
            eff_op = eff_op + np.diag(ma_vec)
        self._resolvent_lu = eff_op
        self._basal_shock = np.ones(n, dtype=np.float64)
        self._basal_state = np.linalg.solve(self._resolvent_lu, self._basal_shock)

    @classmethod
    def from_embeddings(
        cls,
        genes: Sequence[str],
        embed_matrix: np.ndarray,
        *,
        mode: Literal["dense_massaction", "sparse_k8"] = "dense_massaction",
        decay: float = 0.45,
        gain: float = 0.05,
        spectral_cap: float | None = None,
        mass_action_r: float | None = None,
        sparsity_k: int | None = None,
        context_name: str = "custom",
    ) -> "GeneralCellSim":
        if mode == "sparse_k8":
            k = 8 if sparsity_k is None else sparsity_k
            cap = 0.80 if spectral_cap is None else spectral_cap
            r = 0.0 if mass_action_r is None else mass_action_r
        else:
            k = sparsity_k
            cap = 0.99 if spectral_cap is None else spectral_cap
            r = 0.05 if mass_action_r is None else mass_action_r
        op = build_embedding_operator(
            embed_matrix,
            decay=decay,
            gain=gain,
            spectral_cap=cap,
            sparsity_k=k,
            signed_pc1=(mode == "dense_massaction"),
        )
        return cls(
            genes,
            op,
            mass_action_r=r,
            context_name=context_name,
            source=f"embeddings:{mode}",
        )

    @classmethod
    def from_jacobian(
        cls,
        genes: Sequence[str],
        jacobian_matrix: np.ndarray,
        *,
        symmetrize: bool = False,
        decay: float = 0.45,
        gain: float = 1.0,
        spectral_cap: float = 0.99,
        mass_action_r: float = 0.05,
        context_name: str = "custom",
    ) -> "GeneralCellSim":
        op = build_jacobian_operator(
            jacobian_matrix,
            symmetrize=symmetrize,
            decay=decay,
            gain=gain,
            spectral_cap=spectral_cap,
        )
        tag = "jacobian:sym" if symmetrize else "jacobian:directed"
        return cls(
            genes,
            op,
            mass_action_r=mass_action_r,
            context_name=context_name,
            source=tag,
        )

    def build_shock(self, pert: PerturbationSpec) -> np.ndarray:
        """Convert a ``PerturbationSpec`` into an input shock vector ``u0``."""
        u = self._basal_shock.copy()
        if pert.kind == "vector":
            if pert.vector is None:
                raise ValueError("vector perturbation requires pert.vector")
            vec = np.asarray(pert.vector, dtype=np.float64).ravel()
            if vec.shape != (len(self.genes),):
                raise ValueError(f"vector must have length {len(self.genes)}, got {vec.shape}")
            return u + vec

        if not pert.targets:
            raise ValueError(f"{pert.kind} perturbation requires at least one target gene")
        strengths = (
            (float(pert.strength),) * len(pert.targets)
            if isinstance(pert.strength, (int, float, np.integer, np.floating))
            else tuple(float(s) for s in pert.strength)
        )
        if len(strengths) != len(pert.targets):
            raise ValueError("strength tuple length must match targets length")

        for g, s in zip(pert.targets, strengths):
            if g not in self.gene_to_idx:
                raise KeyError(f"target gene {g!r} not in panel ({len(self.genes)} genes)")
            idx = self.gene_to_idx[g]
            if pert.kind in ("knockdown", "combo_knockdown"):
                u[idx] = max(0.0, 1.0 - s)
            elif pert.kind == "overexpression":
                u[idx] = 1.0 + s
            else:
                raise ValueError(f"unknown perturbation kind: {pert.kind!r}")
        return u

    def simulate(
        self,
        pert: PerturbationSpec,
        *,
        steps: int = 2000,
        use_resolvent: bool = True,
        target_genes: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Simulate steady-state perturbation delta ``psi(u) - psi(basal)``."""
        u = self.build_shock(pert)
        if use_resolvent:
            psi = np.linalg.solve(self._resolvent_lu, u)
            delta = psi - self._basal_state
        else:
            psi_ctrl = self.reference.trace(self._basal_shock, steps=steps)[-1]
            psi_pert = self.reference.trace(u, steps=steps)[-1]
            delta = psi_pert - psi_ctrl

        if target_genes is None:
            return delta
        out = np.zeros(len(target_genes), dtype=np.float64)
        for i, g in enumerate(target_genes):
            if g in self.gene_to_idx:
                out[i] = delta[self.gene_to_idx[g]]
        return out

    def hybrid_predict(
        self,
        pillar_lfc: np.ndarray | Mapping[str, float],
        pert: PerturbationSpec,
        *,
        alpha: float = 0.179,
    ) -> np.ndarray:
        """Apply CellSim residual correction ``pred_pillar + alpha * pred_cellsim``."""
        delta_cs = self.simulate(pert)
        if isinstance(pillar_lfc, Mapping):
            base = np.array([float(pillar_lfc.get(g, 0.0)) for g in self.genes], dtype=np.float64)
        else:
            base = np.asarray(pillar_lfc, dtype=np.float64).ravel()
            if base.shape != (len(self.genes),):
                raise ValueError(f"pillar_lfc must have length {len(self.genes)}, got {base.shape}")
        return base + float(alpha) * delta_cs
