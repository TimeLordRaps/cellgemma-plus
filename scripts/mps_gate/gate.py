"""Gate harness for the 'coupled-module (MPS) model for combination effects' experiment.

Everything here is a synthetic harness: it checks that the gate logic can tell a real
coupling effect from none (positive and negative control) BEFORE real combination data
is used. It makes no claim about biology.

Models predict the module-level response y in R^L of a combination (A, B) from the
single-arm fields h_A, h_B (and, for the additive/pairwise baselines, the observed
single responses y_A, y_B):
  additive   : y_A + y_B
  pairwise   : ridge on [y_A, y_B, y_A*y_B]          (classical, small)
  ising      : Boltzmann marginals of H = sum h s + sum J s s   (classical, same fields/couplings)
  qaoa       : p-layer QAOA expectation <Z_i> with the same H    (statevector; == MPS at this L)
"""
from __future__ import annotations

import itertools
import numpy as np
import torch

import contextlib


@contextlib.contextmanager
def float64_default():
    """Temporarily make float64 the torch default dtype (restored on exit, so importing this
    module never changes global state for other code or tests)."""
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


def _spins(L: int) -> torch.Tensor:
    bits = torch.tensor(list(itertools.product([0, 1], repeat=L)), dtype=torch.float64)
    return 1.0 - 2.0 * bits  # [2^L, L], values +/-1


def _energy(h: torch.Tensor, J: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    Jsym = torch.triu(J, 1)
    return S @ h + ((S @ Jsym) * S).sum(-1)


def ising_marginals(h, J, beta, S):
    e = _energy(h, J, S)
    p = torch.softmax(-beta * e, dim=0)
    return p @ S


def qaoa_marginals(h, J, gammas, betas, S):
    L = S.shape[1]
    n = 2 ** L
    psi = torch.full((n,), 1.0 / np.sqrt(n), dtype=torch.complex128)
    e = _energy(h, J, S)
    for g, b in zip(gammas, betas):
        psi = psi * torch.exp(-1j * g * e)
        psi = psi.reshape([2] * L)
        c, s = torch.cos(b), torch.sin(b)
        for q in range(L):  # exp(-i b X) on qubit q
            a0 = psi.select(q, 0)
            a1 = psi.select(q, 1)
            psi = torch.stack([c * a0 - 1j * s * a1, c * a1 - 1j * s * a0], dim=q)
        psi = psi.reshape(n)
    prob = (psi.conj() * psi).real
    return prob @ S


def make_truth(L, kind, rng, p=2):
    Jt = torch.tensor(rng.normal(0, 0.9, (L, L)))
    gam = torch.tensor(rng.uniform(0.3, 0.9, p))
    bet = torch.tensor(rng.uniform(0.2, 0.7, p))
    S = _spins(L)
    if kind == "additive":
        def f(h):  # linear response: no interaction between arms
            return torch.tanh(h)
    else:
        def f(h):
            return qaoa_marginals(h, Jt, gam, bet, S)
    return f


def make_data(L, n_single, n_pair, kind, seed, noise=0.02):
    rng = np.random.default_rng(seed)
    f = make_truth(L, kind, rng)
    H = torch.tensor(rng.normal(0, 0.8, (n_single, L)))
    ys = torch.stack([f(h) for h in H]) + noise * torch.tensor(rng.normal(size=(n_single, L)))
    pairs = [tuple(rng.choice(n_single, 2, replace=False)) for _ in range(n_pair)]
    ia = torch.tensor([a for a, _ in pairs])
    ib = torch.tensor([b for _, b in pairs])
    if kind == "additive":  # negative control: combination effect is exactly the sum of arms
        yc = torch.stack([f(H[a]) + f(H[b]) for a, b in pairs]) + noise * torch.tensor(rng.normal(size=(n_pair, L)))
    else:
        yc = torch.stack([f(H[a] + H[b]) for a, b in pairs]) + noise * torch.tensor(rng.normal(size=(n_pair, L)))
    return dict(H=H, ys=ys, ia=ia, ib=ib, yc=yc)


def nonadditivity(d):
    return (d["yc"] - d["ys"][d["ia"]] - d["ys"][d["ib"]]).abs().sum(-1)


def fit_ridge_pairwise(d, idx, lam=1e-2):
    def feats(ix):
        a, b = d["ys"][d["ia"][ix]], d["ys"][d["ib"][ix]]
        return torch.cat([a + b, a * b, torch.ones(len(ix), 1)], 1)
    X, Y = feats(idx), d["yc"][idx]
    W = torch.linalg.solve(X.T @ X + lam * torch.eye(X.shape[1]), X.T @ Y)
    return lambda ix: feats(ix) @ W


def _fit(model_fn, params, d, idx, steps=150, lr=0.08):
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        pred = torch.stack([model_fn(d["H"][d["ia"][i]] + d["H"][d["ib"][i]]) for i in idx.tolist()])
        loss = ((pred - d["yc"][idx]) ** 2).mean()
        loss.backward()
        opt.step()
    return loss.item()


def fit_ising(d, idx, L, seed=0):
    g = torch.Generator().manual_seed(seed)
    S = _spins(L)
    J = (0.1 * torch.randn(L, L, generator=g)).requires_grad_()
    beta = torch.tensor(1.0, requires_grad=True)
    fn = lambda h: ising_marginals(h, J, beta, S)
    _fit(fn, [J, beta], d, idx)
    return lambda ix: torch.stack([fn(d["H"][d["ia"][i]] + d["H"][d["ib"][i]]) for i in ix.tolist()]).detach()


def fit_qaoa(d, idx, L, p=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    S = _spins(L)
    J = (0.1 * torch.randn(L, L, generator=g)).requires_grad_()
    gam = torch.full((p,), 0.5, requires_grad=True)
    bet = torch.full((p,), 0.4, requires_grad=True)
    fn = lambda h: qaoa_marginals(h, J, gam, bet, S)
    _fit(fn, [J, gam, bet], d, idx, steps=120)
    return lambda ix: torch.stack([fn(d["H"][d["ia"][i]] + d["H"][d["ib"][i]]) for i in ix.tolist()]).detach()


def paired_bootstrap(diff, n_boot=4000, seed=0):
    """95% CI of mean(diff) where diff = per-item error(baseline) - error(candidate)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(diff, dtype=float)
    means = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)])
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run_gate(kind, L=6, n_single=24, n_pair=120, seed=0):
    with float64_default():
        return _run_gate(kind, L, n_single, n_pair, seed)


def _run_gate(kind, L, n_single, n_pair, seed):
    d = make_data(L, n_single, n_pair, kind, seed)
    na = nonadditivity(d)
    order = np.arange(n_pair)
    rng = np.random.default_rng(seed + 1)
    rng.shuffle(order)
    tr = torch.tensor(order[: n_pair // 2])
    te_all = torch.tensor(order[n_pair // 2:])
    thr = np.quantile(na[te_all].numpy(), 0.75)
    te = torch.tensor([i for i in te_all.tolist() if na[i] >= thr])  # top-quartile non-additive held-out pairs

    preds = {
        "additive": lambda ix: d["ys"][d["ia"][ix]] + d["ys"][d["ib"][ix]],
        "pairwise": fit_ridge_pairwise(d, tr),
        "ising": fit_ising(d, tr, L, seed),
        "qaoa": fit_qaoa(d, tr, L, seed=seed),
    }
    err = {k: ((f(te) - d["yc"][te]) ** 2).mean(-1).numpy() for k, f in preds.items()}
    out = {"n_test": int(len(te)), "mse": {k: float(v.mean()) for k, v in err.items()}}
    out["qaoa_beats"] = {}
    for base in ("additive", "pairwise", "ising"):
        m, lo, hi = paired_bootstrap(err[base] - err["qaoa"])
        out["qaoa_beats"][base] = dict(mean_gain=m, ci=(lo, hi), significant=bool(lo > 0))
    out["gate_pass"] = all(v["significant"] for v in out["qaoa_beats"].values())
    return out


if __name__ == "__main__":
    import json, sys
    kind = sys.argv[1] if len(sys.argv) > 1 else "qaoa"
    print(json.dumps(run_gate(kind), indent=2))
