"""Mean-field variational EM for the directed degree-corrected Poisson SBM.

A_ij ~ Poisson(theta_out_i * theta_in_j * omega_{z_i z_j}).
Soft normalisation: theta_out_i = dout_i / sum_r tau_ir kappa_out_r (same for in).
The soft normalisation is an approximation, so monotonicity of the ELBO is
tracked (``nonmonotone``) and reported rather than assumed.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..types import FitResult
from .init_spectral import spectral_init

EPS = 1e-12


def _softmax_rows(L: np.ndarray) -> np.ndarray:
    L = L - L.max(axis=1, keepdims=True)
    P = np.exp(L)
    P /= P.sum(axis=1, keepdims=True)
    return P


def _onehot(labels: np.ndarray, K: int, smooth: float = 0.1) -> np.ndarray:
    n = len(labels)
    T = np.full((n, K), smooth / K)
    T[np.arange(n), labels] += 1.0 - smooth
    return T


def _mstep(A, T, dout, din):
    kap_o = T.T @ dout
    kap_i = T.T @ din
    th_o = dout / (T @ kap_o + EPS)
    th_i = din / (T @ kap_i + EPS)
    Lo = T.T @ th_o
    Li = T.T @ th_i
    AT = A @ T
    M = T.T @ AT
    omega = np.maximum(M / (np.outer(Lo, Li) + EPS), EPS)
    pi = np.maximum(T.mean(axis=0), EPS)
    pi = pi / pi.sum()
    return th_o, th_i, Lo, Li, AT, M, omega, pi


def _elbo(T, pi, omega, th_o, th_i, Lo, Li, M, dout, din) -> float:
    ent = -(T * np.log(T + EPS)).sum()
    tz = (T * np.log(pi)[None, :]).sum()
    ta = (M * np.log(omega)).sum() - (omega * np.outer(Lo, Li)).sum()
    po, pin = dout > 0, din > 0
    ta += (dout[po] * np.log(th_o[po] + EPS)).sum()
    ta += (din[pin] * np.log(th_i[pin] + EPS)).sum()
    return float(ent + tz + ta)


def fit_dcsbm(A, K: int, init_labels: np.ndarray, max_iter: int = 200,
              tol: float = 1e-7, smooth: float = 0.1) -> FitResult:
    A = sp.csr_matrix(A, dtype=float)
    At = A.T.tocsr()
    n = A.shape[0]
    dout = np.asarray(A.sum(1)).ravel()
    din = np.asarray(A.sum(0)).ravel()
    T = _onehot(np.asarray(init_labels, dtype=int), K, smooth)
    prev = -np.inf
    nonmono = 0
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        th_o, th_i, Lo, Li, AT, M, omega, pi = _mstep(A, T, dout, din)
        elbo = _elbo(T, pi, omega, th_o, th_i, Lo, Li, M, dout, din)
        if elbo < prev - 1e-9 * (1 + abs(prev)):
            nonmono += 1
        if abs(elbo - prev) <= tol * (1 + abs(elbo)):
            converged = True
            break
        prev = elbo
        B = np.log(omega)
        ATt = At @ T
        L = (np.log(pi)[None, :] + AT @ B.T + ATt @ B
             - np.outer(th_o, omega @ Li) - np.outer(th_i, omega.T @ Lo))
        T = _softmax_rows(L)
    th_o, th_i, Lo, Li, AT, M, omega, pi = _mstep(A, T, dout, din)
    elbo = _elbo(T, pi, omega, th_o, th_i, Lo, Li, M, dout, din)
    return FitResult(tau=T, pi=pi, omega=omega, theta_out=th_o, theta_in=th_i,
                     elbo=elbo, n_iter=it, converged=converged,
                     nonmonotone=nonmono, labels=T.argmax(axis=1))


def fit_best(A, K: int, n_restarts: int = 5, seed: int = 0, **kw) -> FitResult:
    A = sp.csr_matrix(A, dtype=float)
    n = A.shape[0]
    rng = np.random.default_rng(seed)
    best = None
    for r in range(max(1, n_restarts)):
        if r < max(1, n_restarts) - 1 or n_restarts == 1:
            init = spectral_init(A, K, seed=seed + r)
        else:
            init = rng.integers(0, K, size=n)
        res = fit_dcsbm(A, K, init, **kw)
        if best is None or res.elbo > best.elbo:
            best = res
    return best


def profile_loglik(A, labels: np.ndarray, K: int) -> float:
    """l(z) = sum_rs m_rs log(m_rs / (kappa_out_r kappa_in_s)) (constants dropped)."""
    A = sp.coo_matrix(A)
    labels = np.asarray(labels, dtype=int)
    m = np.zeros((K, K))
    np.add.at(m, (labels[A.row], labels[A.col]), A.data)
    ko = m.sum(1)
    ki = m.sum(0)
    denom = np.outer(ko, ki)
    mask = (m > 0) & (denom > 0)
    return float((m[mask] * np.log(m[mask] / denom[mask])).sum())
