"""Run-to-run stability of the fitted partition."""
from __future__ import annotations

import itertools

import numpy as np

from ..evalkit.metrics import ari
from .vem import fit_best


def stability_ari(A, K: int, n_seeds: int = 5, seed: int = 0, n_restarts: int = 1) -> float:
    labs = [fit_best(A, K, n_restarts=n_restarts, seed=seed + 101 * s).labels
            for s in range(n_seeds)]
    vals = [ari(a, b) for a, b in itertools.combinations(labs, 2)]
    return float(np.mean(vals)) if vals else 1.0
