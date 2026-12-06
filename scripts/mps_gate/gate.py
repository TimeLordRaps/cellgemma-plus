"""Gate harness for the 'coupled-module (MPS) model for combination effects' experiment.

Everything here is a synthetic harness: it checks whether coupled quantum-circuit models
(QAOA / truncated Aer MPS) beat strong classical baselines on held-out combinations without
privileged latent inputs BEFORE touching real biological combination datasets. It makes no
claim about biology.

All candidate models receive ONLY observable noisy single-arm responses (y_A, y_B):
  additive : y_A + y_B
  bilinear : ridge on [y_A + y_B, (y_A outer y_B).flatten(), 1]  (full L^2 cross-terms)
  mlp      : 2-layer MLP on [y_A, y_B, y_A * y_B]
  ising    : Boltzmann marginals of H(y_A, y_B) with learned field encoder & affine readout
  qaoa     : p-layer QAOA <Z_i> on H(y_A, y_B) (exact batched statevector + Aer MPS parity/scaling)
"""
from __future__ import annotations

import contextlib
import itertools
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch


@contextlib.contextmanager
def float64_default():
    """Temporarily set float64 default dtype and restore on exit cleanly."""
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


def _spins(L: int) -> torch.Tensor:
    bits = torch.tensor(list(itertools.product([0, 1], repeat=L)), dtype=torch.float64)
    return 1.0 - 2.0 * bits  # [2^L, L], values +/-1


def _pair_energy_batch(h_batch: torch.Tensor, J: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    """Compute Ising energies [B, 2^L] for batch of local fields h_batch [B, L]."""
    Jsym = torch.triu(J, 1)
    pair_term = ((S @ Jsym) * S).sum(dim=-1)  # [2^L]
    return h_batch @ S.T + pair_term.unsqueeze(0)  # [B, 2^L]


def _encode_fields_batch(
    y_a: torch.Tensor,
    y_b: Optional[torch.Tensor],
    w_lin: torch.Tensor,
    w_sat: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """Invert observable single-arm responses [B, L] to effective Hamiltonian fields cleanly."""
    def _one(y: torch.Tensor) -> torch.Tensor:
        z = torch.clamp(y, -0.95, 0.95)
        return y @ w_lin + torch.atanh(z) @ w_sat

    out = _one(y_a)
    if y_b is not None:
        out = out + _one(y_b)
    return out + bias


def ising_marginals(h: torch.Tensor, J: torch.Tensor, beta: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    """Single-sample Ising Boltzmann marginal <s_i> in [-1, 1]^L."""
    return ising_marginals_batch(h.unsqueeze(0), J, beta, S)[0]


def ising_marginals_batch(
    h_batch: torch.Tensor, J: torch.Tensor, beta: torch.Tensor, S: torch.Tensor
) -> torch.Tensor:
    """Batched Ising Boltzmann marginals [B, L]."""
    e = _pair_energy_batch(h_batch, J, S)
    p = torch.softmax(-beta * e, dim=-1)
    return p @ S


def qaoa_marginals(
    h: torch.Tensor, J: torch.Tensor, gammas: torch.Tensor, betas: torch.Tensor, S: torch.Tensor
) -> torch.Tensor:
    """Single-sample p-layer QAOA <Z_i> in [-1, 1]^L."""
    return qaoa_marginals_batch(h.unsqueeze(0), J, gammas, betas, S)[0]


def qaoa_marginals_batch(
    h_batch: torch.Tensor, J: torch.Tensor, gammas: torch.Tensor, betas: torch.Tensor, S: torch.Tensor
) -> torch.Tensor:
    """Batched statevector QAOA marginals [B, L] matching Aer MPS exactly at finite L."""
    bsz, L = h_batch.shape
    n = 2 ** L
    psi = torch.full((bsz, n), 1.0 / np.sqrt(n), dtype=torch.complex128)
    Jsym = torch.triu(J, 1)
    pair_e = ((S @ Jsym) * S).sum(dim=-1)  # [2^L]
    lin_e = h_batch @ S.T  # [B, 2^L]
    e = lin_e + pair_e.unsqueeze(0)
    for g, b in zip(gammas, betas):
        psi = psi * torch.exp(-1j * g * e)
        psi = psi.reshape([bsz] + [2] * L)
        c, s = torch.cos(b), torch.sin(b)
        for q in range(L):
            dim = q + 1
            a0 = psi.select(dim, 0)
            a1 = psi.select(dim, 1)
            psi = torch.stack([c * a0 - 1j * s * a1, c * a1 - 1j * s * a0], dim=dim)
        psi = psi.reshape(bsz, n)
    prob = (psi.conj() * psi).real
    return prob @ S


def fiedler_qubit_order(J: Sequence[Sequence[float]] | np.ndarray | torch.Tensor) -> np.ndarray:
    """Order qubits along a 1D chain via the graph Laplacian Fiedler vector of |J|."""
    mat = np.asarray(J.detach().cpu().numpy() if isinstance(J, torch.Tensor) else J, dtype=np.float64)
    L = mat.shape[0]
    if L < 3:
        return np.arange(L, dtype=np.int64)
    w = np.abs(mat) + np.abs(mat.T)
    np.fill_diagonal(w, 0.0)
    deg = np.diag(w.sum(axis=1))
    lap = deg - w
    _, eigvecs = np.linalg.eigh(lap)
    return np.argsort(eigvecs[:, 1]).astype(np.int64)


def aer_mps_qaoa_marginals(
    h: Sequence[float] | np.ndarray | torch.Tensor,
    J: Sequence[Sequence[float]] | np.ndarray | torch.Tensor,
    gammas: Sequence[float] | np.ndarray | torch.Tensor,
    betas: Sequence[float] | np.ndarray | torch.Tensor,
    *,
    max_bond_dimension: int = 16,
    qubit_order: Optional[Sequence[int] | np.ndarray] = None,
) -> np.ndarray:
    """Evaluate p-layer QAOA <Z_i> using Qiskit Aer's truncated 1D MPS backend."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import SparsePauliOp
    from qiskit_aer import AerSimulator

    h_np = np.asarray(h.detach().cpu().numpy() if isinstance(h, torch.Tensor) else h, dtype=np.float64)
    J_np = np.asarray(J.detach().cpu().numpy() if isinstance(J, torch.Tensor) else J, dtype=np.float64)
    g_np = np.asarray(gammas.detach().cpu().numpy() if isinstance(gammas, torch.Tensor) else gammas, dtype=np.float64)
    b_np = np.asarray(betas.detach().cpu().numpy() if isinstance(betas, torch.Tensor) else betas, dtype=np.float64)
    L = int(h_np.shape[0])

    order = np.arange(L, dtype=np.int64) if qubit_order is None else np.asarray(qubit_order, dtype=np.int64)
    if sorted(order.tolist()) != list(range(L)):
        raise ValueError(f"qubit_order must be a permutation of 0..{L-1}")
    phys_of = np.empty(L, dtype=np.int64)
    for pos, logical_q in enumerate(order.tolist()):
        phys_of[logical_q] = pos

    Jsym = np.triu(J_np, 1)
    nz_pairs = [(i, j, float(Jsym[i, j])) for i in range(L) for j in range(i + 1, L) if abs(float(Jsym[i, j])) > 1e-12]

    qc = QuantumCircuit(L)
    qc.h(range(L))
    for g, b in zip(g_np, b_np):
        for i in range(L):
            if abs(float(h_np[i])) > 1e-12:
                qc.rz(2.0 * float(g) * float(h_np[i]), int(phys_of[i]))
        for i, j, jij in nz_pairs:
            qc.rzz(2.0 * float(g) * jij, int(phys_of[i]), int(phys_of[j]))
        for pos in range(L):
            qc.rx(2.0 * float(b), pos)

    for logical_i in range(L):
        pos = int(phys_of[logical_i])
        label = ["I"] * L
        label[L - 1 - pos] = "Z"
        qc.save_expectation_value(SparsePauliOp("".join(label)), list(range(L)), label=f"z{logical_i}")

    sim = AerSimulator(
        method="matrix_product_state",
        matrix_product_state_max_bond_dimension=int(max_bond_dimension),
    )
    data = sim.run(qc).result().data()
    return np.array([float(np.real(data[f"z{i}"])) for i in range(L)], dtype=np.float64)


def make_truth(L: int, kind: str, rng: np.random.Generator, p: int = 2) -> Callable[[torch.Tensor], torch.Tensor]:
    Jt = torch.tensor(rng.normal(0, 0.9, (L, L)), dtype=torch.float64)
    gam = torch.tensor(rng.uniform(0.3, 0.9, p), dtype=torch.float64)
    bet = torch.tensor(rng.uniform(0.2, 0.7, p), dtype=torch.float64)
    W_grn = torch.tensor(rng.normal(0, 0.35, (L, L)), dtype=torch.float64)
    W_grn.fill_diagonal_(0.0)
    S = _spins(L)

    if kind == "additive":
        return lambda h: torch.tanh(h)
    if kind == "grn_coupled":
        def f_grn(h: torch.Tensor) -> torch.Tensor:
            y = torch.tanh(h)
            for _ in range(3):
                y = torch.tanh(h + y @ W_grn)
            return y
        return f_grn
    if kind == "qaoa":
        return lambda h: qaoa_marginals(h, Jt, gam, bet, S)
    raise ValueError(f"Unknown synthetic truth kind {kind!r}")


def make_data(
    L: int, n_single: int, n_pair: int, kind: str, seed: int, noise: float = 0.02
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    f = make_truth(L, kind, rng)
    H = torch.tensor(rng.normal(0, 0.8, (n_single, L)), dtype=torch.float64)
    ys = torch.stack([f(h) for h in H]) + noise * torch.tensor(rng.normal(size=(n_single, L)), dtype=torch.float64)
    pairs = [tuple(rng.choice(n_single, 2, replace=False)) for _ in range(n_pair)]
    ia = torch.tensor([a for a, _ in pairs], dtype=torch.long)
    ib = torch.tensor([b for _, b in pairs], dtype=torch.long)
    if kind == "additive":
        yc = torch.stack([f(H[a]) + f(H[b]) for a, b in pairs]) + noise * torch.tensor(
            rng.normal(size=(n_pair, L)), dtype=torch.float64
        )
    else:
        yc = torch.stack([f(H[a] + H[b]) for a, b in pairs]) + noise * torch.tensor(
            rng.normal(size=(n_pair, L)), dtype=torch.float64
        )
    # Keep latent H internal/separate from inference helpers cleanly; gate_obs strips it.
    return dict(H=H, ys=ys, ia=ia, ib=ib, yc=yc)


def split_pairs_unseen_drug(
    d: Dict[str, torch.Tensor], *, n_single: int, seed: int = 0, test_frac: float = 0.3
) -> Tuple[torch.Tensor, torch.Tensor, List[int], List[int]]:
    """Split pairs so train drugs and test drugs are completely disjoint."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_single).tolist()
    n_te_drugs = max(2, int(round(n_single * test_frac)))
    te_drugs = set(perm[:n_te_drugs])
    tr_drugs = set(perm[n_te_drugs:])
    ia = d["ia"].tolist()
    ib = d["ib"].tolist()
    tr = [i for i, (a, b) in enumerate(zip(ia, ib)) if a in tr_drugs and b in tr_drugs]
    te = [i for i, (a, b) in enumerate(zip(ia, ib)) if a in te_drugs and b in te_drugs]
    return (
        torch.tensor(tr, dtype=torch.long),
        torch.tensor(te, dtype=torch.long),
        sorted(tr_drugs),
        sorted(te_drugs),
    )


def nonadditivity(d: Dict[str, torch.Tensor]) -> torch.Tensor:
    return (d["yc"] - d["ys"][d["ia"]] - d["ys"][d["ib"]]).abs().sum(dim=-1)


def fit_bilinear_ridge(d: Dict[str, torch.Tensor], idx: torch.Tensor, lam: float = 2.0):
    """Full cross-gene bilinear ridge baseline on [a + b, vec(a outer b), 1]."""
    def feats(ix: torch.Tensor) -> torch.Tensor:
        a, b = d["ys"][d["ia"][ix]], d["ys"][d["ib"][ix]]
        outer = (a.unsqueeze(2) * b.unsqueeze(1)).reshape(len(ix), -1)
        return torch.cat([a + b, outer, torch.ones(len(ix), 1, dtype=a.dtype)], dim=1)

    X, Y = feats(idx), d["yc"][idx]
    eye = torch.eye(X.shape[1], dtype=X.dtype)
    eye[-1, -1] = 1e-4
    W = torch.linalg.solve(X.T @ X + float(lam) * eye, X.T @ Y)
    return lambda ix: feats(ix) @ W


def fit_ridge_pairwise(d: Dict[str, torch.Tensor], idx: torch.Tensor, lam: float = 2.0):
    """Alias preserved cleanly for full cross-gene bilinear pairwise baseline."""
    return fit_bilinear_ridge(d, idx, lam=lam)


def fit_mlp_pairwise(
    d: Dict[str, torch.Tensor], idx: torch.Tensor, L: int, seed: int = 0, steps: int = 120
):
    """Classical 2-layer nonlinear MLP over observable single-arm [a + b, a * b, |a - b|]."""
    g = torch.Generator().manual_seed(seed)
    w1 = (0.1 * torch.randn(3 * L, 32, generator=g)).requires_grad_()
    b1 = torch.zeros(32, requires_grad=True)
    w2 = (0.1 * torch.randn(32, L, generator=g)).requires_grad_()
    b2 = torch.zeros(L, requires_grad=True)

    def _x(ix: torch.Tensor) -> torch.Tensor:
        a, b = d["ys"][d["ia"][ix]], d["ys"][d["ib"][ix]]
        return torch.cat([a + b, a * b, torch.abs(a - b)], dim=1)

    X_tr, Y_tr = _x(idx), d["yc"][idx]
    opt = torch.optim.Adam([w1, b1, w2, b2], lr=0.04, weight_decay=1e-4)
    for _ in range(steps):
        opt.zero_grad()
        pred = torch.tanh(X_tr @ w1 + b1) @ w2 + b2
        loss = ((pred - Y_tr) ** 2).mean()
        loss.backward()
        opt.step()

    return lambda ix: (torch.tanh(_x(ix) @ w1 + b1) @ w2 + b2).detach()


def _fit_batched_energy_model(
    single_forward_fn: Callable[[torch.Tensor], torch.Tensor],
    pair_forward_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    params: Iterable[torch.Tensor],
    d: Dict[str, torch.Tensor],
    idx: torch.Tensor,
    steps: int = 160,
    lr: float = 0.05,
) -> float:
    opt = torch.optim.Adam(list(params), lr=lr)
    train_drugs = torch.unique(torch.cat([d["ia"][idx], d["ib"][idx]]))
    ys_tr = d["ys"][train_drugs]
    ya_tr = d["ys"][d["ia"][idx]]
    yb_tr = d["ys"][d["ib"][idx]]
    yc_tr = d["yc"][idx]
    loss_val = 0.0
    for _ in range(steps):
        opt.zero_grad()
        loss_s = ((single_forward_fn(ys_tr) - ys_tr) ** 2).mean()
        loss_p = ((pair_forward_fn(ya_tr, yb_tr) - yc_tr) ** 2).mean()
        loss = 0.35 * loss_s + loss_p
        loss.backward()
        opt.step()
        loss_val = float(loss.item())
    return loss_val


def fit_ising(
    d: Dict[str, torch.Tensor], idx: torch.Tensor, L: int, seed: int = 0, steps: int = 160
):
    """Fit classical Ising Boltzmann model strictly from noisy observable ys."""
    g = torch.Generator().manual_seed(seed)
    S = _spins(L)
    w_lin = torch.eye(L, requires_grad=True)
    w_sat = (0.1 * torch.eye(L)).requires_grad_()
    h_bias = torch.zeros(L, requires_grad=True)
    J = (0.1 * torch.randn(L, L, generator=g)).requires_grad_()
    beta = torch.tensor(1.0, requires_grad=True)
    out_scale = torch.tensor(1.0, requires_grad=True)
    out_bias = torch.zeros(L, requires_grad=True)

    def _single(y: torch.Tensor) -> torch.Tensor:
        hb = _encode_fields_batch(y, None, w_lin, w_sat, h_bias)
        return out_scale * ising_marginals_batch(hb, J, beta, S) + out_bias

    def _pair(ya: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
        hb = _encode_fields_batch(ya, yb, w_lin, w_sat, h_bias)
        return out_scale * ising_marginals_batch(hb, J, beta, S) + out_bias

    _fit_batched_energy_model(
        _single, _pair, [w_lin, w_sat, h_bias, J, beta, out_scale, out_bias], d, idx, steps=steps
    )
    return lambda ix: _pair(d["ys"][d["ia"][ix]], d["ys"][d["ib"][ix]]).detach()


def fit_qaoa(
    d: Dict[str, torch.Tensor], idx: torch.Tensor, L: int, p: int = 2, seed: int = 0, steps: int = 160
):
    """Fit p-layer QAOA coupled-module model strictly from noisy observable ys."""
    g = torch.Generator().manual_seed(seed)
    S = _spins(L)
    w_lin = torch.eye(L, requires_grad=True)
    w_sat = (0.1 * torch.eye(L)).requires_grad_()
    h_bias = torch.zeros(L, requires_grad=True)
    J = (0.1 * torch.randn(L, L, generator=g)).requires_grad_()
    gam = torch.full((p,), 0.5, requires_grad=True)
    bet = torch.full((p,), 0.4, requires_grad=True)
    out_scale = torch.tensor(1.0, requires_grad=True)
    out_bias = torch.zeros(L, requires_grad=True)

    def _single(y: torch.Tensor) -> torch.Tensor:
        hb = _encode_fields_batch(y, None, w_lin, w_sat, h_bias)
        return out_scale * qaoa_marginals_batch(hb, J, gam, bet, S) + out_bias

    def _pair(ya: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
        hb = _encode_fields_batch(ya, yb, w_lin, w_sat, h_bias)
        return out_scale * qaoa_marginals_batch(hb, J, gam, bet, S) + out_bias

    _fit_batched_energy_model(
        _single, _pair, [w_lin, w_sat, h_bias, J, gam, bet, out_scale, out_bias], d, idx, steps=steps
    )
    return lambda ix: _pair(d["ys"][d["ia"][ix]], d["ys"][d["ib"][ix]]).detach()


def paired_bootstrap(diff: np.ndarray, n_boot: int = 4000, seed: int = 0) -> Tuple[float, float, float]:
    """95% CI of mean(diff) where diff = per-item error(baseline) - error(candidate)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(diff, dtype=float)
    means = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)])
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run_gate(
    kind: str,
    L: int = 6,
    n_single: int = 24,
    n_pair: int = 120,
    seed: int = 0,
    split_mode: str = "unseen_pair",
) -> Dict[str, Any]:
    with float64_default():
        return _run_gate(kind, L=L, n_single=n_single, n_pair=n_pair, seed=seed, split_mode=split_mode)


def _run_gate(
    kind: str, *, L: int, n_single: int, n_pair: int, seed: int, split_mode: str
) -> Dict[str, Any]:
    d_full = make_data(L, n_single, n_pair, kind, seed)
    # Strip privileged ground-truth latent H so EVERY model sees only observable ys!
    d = {k: v for k, v in d_full.items() if k != "H"}
    na = nonadditivity(d)

    if split_mode == "unseen_pair":
        order = np.arange(n_pair)
        rng = np.random.default_rng(seed + 1)
        rng.shuffle(order)
        tr = torch.tensor(order[: n_pair // 2], dtype=torch.long)
        te_all = torch.tensor(order[n_pair // 2 :], dtype=torch.long)
    elif split_mode == "unseen_drug":
        tr, te_all, _, _ = split_pairs_unseen_drug(d, n_single=n_single, seed=seed + 1)
    else:
        raise ValueError(f"Unsupported split_mode {split_mode!r}")

    thr = float(np.quantile(na[te_all].numpy(), 0.75)) if len(te_all) > 3 else 0.0
    te = torch.tensor([i for i in te_all.tolist() if float(na[i]) >= thr], dtype=torch.long)

    preds = {
        "additive": lambda ix: d["ys"][d["ia"][ix]] + d["ys"][d["ib"][ix]],
        "bilinear": fit_bilinear_ridge(d, tr),
        "mlp": fit_mlp_pairwise(d, tr, L=L, seed=seed),
        "ising": fit_ising(d, tr, L, seed),
        "qaoa": fit_qaoa(d, tr, L, seed=seed),
    }
    err = {k: ((f(te) - d["yc"][te]) ** 2).mean(dim=-1).numpy() for k, f in preds.items()}
    out: Dict[str, Any] = {
        "kind": kind,
        "split_mode": split_mode,
        "n_test": int(len(te)),
        "mse": {k: float(v.mean()) for k, v in err.items()},
        "qaoa_beats": {},
    }
    for base in ("additive", "bilinear", "mlp", "ising"):
        m, lo, hi = paired_bootstrap(err[base] - err["qaoa"])
        out["qaoa_beats"][base] = dict(mean_gain=m, ci=(lo, hi), significant=bool(lo > 0))
    out["gate_pass"] = all(v["significant"] for v in out["qaoa_beats"].values())
    return out


if __name__ == "__main__":
    import json
    import sys

    kind_arg = sys.argv[1] if len(sys.argv) > 1 else "qaoa"
    split_arg = sys.argv[2] if len(sys.argv) > 2 else "unseen_pair"
    print(json.dumps(run_gate(kind_arg, split_mode=split_arg), indent=2))
