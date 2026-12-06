"""Synthetic directed degree-corrected SBM graphs (ground truth for tests)."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def generate_dcsbm_graph(n: int = 120, K: int = 3, c_in: float = 6.0,
                         c_out: float = 0.4, sigma: float = 0.6, seed: int = 0):
    """Return (A, z). Expected mean out-degree inside a block ~ c_in, across ~ c_out."""
    rng = np.random.default_rng(seed)
    z = np.repeat(np.arange(K), int(np.ceil(n / K)))[:n]
    rng.shuffle(z)
    nr = np.bincount(z, minlength=K).astype(float)
    th_o = rng.lognormal(0, sigma, size=n)
    th_i = rng.lognormal(0, sigma, size=n)
    for r in range(K):
        th_o[z == r] /= th_o[z == r].sum()
        th_i[z == r] /= th_i[z == r].sum()
    omega = np.full((K, K), 0.0)
    for r in range(K):
        for s in range(K):
            omega[r, s] = (c_in if r == s else c_out) * nr[r]
    mu = np.outer(th_o, th_i) * omega[z][:, z]
    np.fill_diagonal(mu, 0.0)
    A = rng.poisson(mu).astype(float)
    return sp.csr_matrix(A), z
