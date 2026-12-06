"""Model selection for the number of modules K (BIC / ICL)."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .vem import fit_best, profile_loglik


def select_k(A, kmin: int = 2, kmax: int = 8, criterion: str = "icl",
             n_restarts: int = 5, seed: int = 0, parsimony: float = 0.004, **kw) -> dict:
    A = sp.csr_matrix(A, dtype=float)
    n = A.shape[0]
    m = float(A.sum())
    kmax = max(1, min(kmax, n - 1)) if n > 1 else 1
    kmin = max(1, min(kmin, kmax))
    rows, fits = [], {}
    for K in range(kmin, kmax + 1):
        fit = fit_best(A, K, n_restarts=n_restarts, seed=seed, **kw)
        ell = profile_loglik(A, fit.labels, K)
        dK = K * K + 2 * (n - K)
        bic = -2.0 * ell + dK * np.log(max(m, 2.0))
        ent = float(-(fit.tau * np.log(fit.tau + 1e-12)).sum())
        icl = bic + 2.0 * ent
        rows.append(dict(K=K, loglik=ell, bic=float(bic), icl=float(icl),
                         elbo=fit.elbo, n_iter=fit.n_iter,
                         converged=bool(fit.converged),
                         nonmonotone=int(fit.nonmonotone)))
        fits[K] = fit
    best = min(rows, key=lambda r: r[criterion])
    if parsimony > 0:   # smallest K whose score is within `parsimony` (relative) of the minimum
        lim = best[criterion] + parsimony * abs(best[criterion])
        best = min((r for r in rows if r[criterion] <= lim), key=lambda r: r["K"])
    at_boundary = best["K"] == kmax and kmax < n - 1
    return dict(K=best["K"], table=rows, fits=fits, criterion=criterion, at_boundary=at_boundary)
