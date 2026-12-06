"""Spectral initialization for a directed degree-corrected SBM."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.cluster.vq import kmeans2
from scipy.sparse.linalg import svds


def _fix_empty(labels: np.ndarray, K: int, rng) -> np.ndarray:
    labels = labels.copy()
    n = len(labels)
    for k in range(K):
        if not np.any(labels == k):
            counts = np.bincount(labels, minlength=K)
            donor = int(np.argmax(counts))
            idx = np.flatnonzero(labels == donor)
            if len(idx) > 1:
                labels[rng.choice(idx)] = k
    return labels


def spectral_init(A: sp.spmatrix, K: int, seed: int = 0) -> np.ndarray:
    A = sp.csr_matrix(A, dtype=float)
    n = A.shape[0]
    rng = np.random.default_rng(seed)
    if K <= 1 or n == 0:
        return np.zeros(n, dtype=int)
    if n <= K:
        return np.arange(n) % K
    d_out = np.asarray(A.sum(1)).ravel()
    d_in = np.asarray(A.sum(0)).ravel()
    tau = 0.5 * (d_out.mean() + d_in.mean()) + 1e-9
    Do = sp.diags(1.0 / np.sqrt(d_out + tau))
    Di = sp.diags(1.0 / np.sqrt(d_in + tau))
    L = Do @ A @ Di
    k = min(K, n - 1)
    if n <= 400:
        U, s, Vt = np.linalg.svd(L.toarray(), full_matrices=False)
        U, s, V = U[:, :k], s[:k], Vt[:k].T
    else:
        U, s, Vt = svds(L, k=k, random_state=seed)
        V = Vt.T
    X = np.hstack([U * s, V * s])
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / np.maximum(norms, 1e-12)
    _, labels = kmeans2(X, K, minit="++", seed=int(rng.integers(2**31 - 1)),
                        missing="warn")
    return _fix_empty(np.asarray(labels, dtype=int), K, rng)
