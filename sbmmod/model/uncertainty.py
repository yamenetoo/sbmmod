"""Posterior uncertainty scores per component."""
from __future__ import annotations

import numpy as np


def entropy_scores(tau: np.ndarray) -> np.ndarray:
    K = tau.shape[1]
    if K < 2:
        return np.zeros(tau.shape[0])
    return -(tau * np.log(tau + 1e-12)).sum(axis=1) / np.log(K)


def margin_scores(tau: np.ndarray) -> np.ndarray:
    if tau.shape[1] < 2:
        return np.ones(tau.shape[0])
    s = np.sort(tau, axis=1)
    return s[:, -1] - s[:, -2]


def flag_shared(tau: np.ndarray, h_thr: float = 0.5, m_thr: float = 0.3):
    H, M = entropy_scores(tau), margin_scores(tau)
    return (H > h_thr) | (M < m_thr)
