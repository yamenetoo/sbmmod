"""Partition comparison metrics."""
from __future__ import annotations

import numpy as np


def _contingency(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    ua, ia = np.unique(a, return_inverse=True)
    ub, ib = np.unique(b, return_inverse=True)
    C = np.zeros((len(ua), len(ub)))
    np.add.at(C, (ia, ib), 1)
    return C


def ari(a, b) -> float:
    C = _contingency(a, b)
    n = C.sum()
    if n < 2:
        return 1.0
    comb = lambda x: x * (x - 1) / 2.0
    sum_c = comb(C).sum()
    sum_a = comb(C.sum(1)).sum()
    sum_b = comb(C.sum(0)).sum()
    expected = sum_a * sum_b / comb(n)
    maxi = 0.5 * (sum_a + sum_b)
    if maxi == expected:
        return 1.0
    return float((sum_c - expected) / (maxi - expected))


def nmi(a, b) -> float:
    C = _contingency(a, b)
    n = C.sum()
    pa = C.sum(1) / n
    pb = C.sum(0) / n
    pab = C / n
    mask = pab > 0
    mi = (pab[mask] * np.log(pab[mask] / np.outer(pa, pb)[mask])).sum()
    ha = -(pa[pa > 0] * np.log(pa[pa > 0])).sum()
    hb = -(pb[pb > 0] * np.log(pb[pb > 0])).sum()
    if ha + hb == 0:
        return 1.0
    return float(2 * mi / (ha + hb))
