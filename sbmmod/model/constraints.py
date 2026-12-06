"""DAG-aware refinement: reduce back-edges between modules at bounded likelihood cost."""
from __future__ import annotations

import numpy as np

from .vem import profile_loglik


def _order(m, K):
    """Rank modules so that dependencies point to lower ranks (Eades-style net-flow sort)."""
    net = m.sum(1) - m.sum(0)           # out - in : modules that depend on others go last
    return np.argsort(net)               # ascending: sinks (pure providers) first


def back_weight(m):
    K = m.shape[0]
    rank = np.empty(K, dtype=int)
    rank[_order(m, K)] = np.arange(K)
    bw = 0.0
    for a in range(K):
        for b in range(K):
            if a != b and m[a, b] > 0 and rank[a] < rank[b]:   # a depends on b but a ranked below b
                bw += m[a, b]
    return bw


def _mmat(A_coo, labels, K):
    m = np.zeros((K, K))
    np.add.at(m, (labels[A_coo.row], labels[A_coo.col]), A_coo.data)
    np.fill_diagonal(m, 0.0)
    return m


def refine_for_dag(A, labels, K, loglik_budget=0.03, max_pass=10, protect=()):
    """Greedy single-node moves. Accept a move if it lowers back-edge weight and the
    profile log-likelihood stays within `loglik_budget` (relative) of its start."""
    import scipy.sparse as sp
    Acoo = sp.coo_matrix(A)
    lab = np.asarray(labels, dtype=int).copy()
    base_ll = profile_loglik(A, lab, K)
    floor = base_ll - loglik_budget * abs(base_ll)
    moves = []
    cur_bw = back_weight(_mmat(Acoo, lab, K))
    for _ in range(max_pass):
        improved = False
        for i in range(len(lab)):
            if i in protect:
                continue
            best, best_bw, best_ll = None, cur_bw, None
            for k in range(K):
                if k == lab[i] or np.sum(lab == lab[i]) <= 1:
                    continue
                old = lab[i]
                lab[i] = k
                bw = back_weight(_mmat(Acoo, lab, K))
                if bw < best_bw - 1e-9:
                    ll = profile_loglik(A, lab, K)
                    if ll >= floor:
                        best, best_bw, best_ll = k, bw, ll
                lab[i] = old
            if best is not None:
                moves.append((i, int(lab[i]), best, cur_bw - best_bw))
                lab[i] = best
                cur_bw = best_bw
                improved = True
        if not improved:
            break
    return lab, dict(moves=moves, back_weight_before=back_weight(_mmat(Acoo, np.asarray(labels), K)),
                     back_weight_after=cur_bw, loglik_before=base_ll,
                     loglik_after=profile_loglik(A, lab, K))
