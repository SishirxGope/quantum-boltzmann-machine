"""
qbm.py — Quantum Boltzmann Machine
===================================

An energy-based generative model whose probability distribution is defined by
the thermal (Gibbs) state of a parameterized Hamiltonian:

        rho(theta) = exp(-H(theta)) / Z,     Z = Tr exp(-H(theta))
        p_theta(v) = <v| rho(theta) |v>       (computational-basis probabilities)

The Hamiltonian is an Ising model with tunable biases and couplings, optionally
with a transverse field that makes it genuinely quantum (non-diagonal):

        H = sum_i b_i Z_i + sum_{i<j} w_ij Z_i Z_j + Gamma sum_i X_i

- Gamma = 0  -> CLASSICAL Boltzmann machine: H is diagonal, p(v) = e^{-E(v)}/Z.
- Gamma != 0 -> QUANTUM Boltzmann machine: off-diagonal terms create coherence,
  and the model can represent distributions a pairwise classical BM cannot.

Training minimizes the KL divergence from a target data distribution to
p_theta. Because the system is small we build H as an explicit matrix and use
scipy's matrix exponential and optimizer.

Reference: Amin, Andriyash, Rolfe, Kulchytskyy & Melko (2018),
"Quantum Boltzmann Machine."
"""

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], dtype=float)
Z = np.array([[1, 0], [0, -1]], dtype=float)


def _op(single, i, n):
    """Single-qubit operator `single` on wire i, identity elsewhere."""
    mats = [single if j == i else I2 for j in range(n)]
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def _operators(n):
    Zs = [_op(Z, i, n) for i in range(n)]
    Xs = [_op(X, i, n) for i in range(n)]
    ZZ = {(i, j): Zs[i] @ Zs[j] for i in range(n) for j in range(i + 1, n)}
    return Zs, Xs, ZZ


def build_hamiltonian(params, n, quantum):
    """params packs biases b_i, couplings w_ij, and (if quantum) a transverse Gamma."""
    Zs, Xs, ZZ = _operators(n)
    idx = 0
    b = params[idx:idx + n]; idx += n
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    w = params[idx:idx + len(pairs)]; idx += len(pairs)
    H = np.zeros((2 ** n, 2 ** n))
    for i in range(n):
        H = H + b[i] * Zs[i]
    for (i, j), wij in zip(pairs, w):
        H = H + wij * ZZ[(i, j)]
    if quantum:
        gamma = params[idx]
        for i in range(n):
            H = H + gamma * Xs[i]
    return H


def n_params(n, quantum):
    return n + n * (n - 1) // 2 + (1 if quantum else 0)


def gibbs_probs(params, n, quantum):
    H = build_hamiltonian(params, n, quantum)
    rho = expm(-H)
    rho = rho / np.trace(rho)
    return np.clip(np.real(np.diag(rho)), 1e-12, None)


def kl_divergence(target, p):
    t = np.clip(target, 1e-12, None)
    return float(np.sum(t * np.log(t / np.clip(p, 1e-12, None))))


def fit(target, n, quantum, seed=0, maxiter=400):
    rng = np.random.default_rng(seed)
    x0 = 0.5 * rng.standard_normal(n_params(n, quantum))
    history = []

    def obj(x):
        return kl_divergence(target, gibbs_probs(x, n, quantum))

    def cb(xk):
        history.append(obj(xk))

    res = minimize(obj, x0, method="L-BFGS-B", callback=cb,
                   options={"maxiter": maxiter})
    return res.x, gibbs_probs(res.x, n, quantum), history, float(res.fun)
