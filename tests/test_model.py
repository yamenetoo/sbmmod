import numpy as np
from sbmmod.evalkit.metrics import ari
from sbmmod.evalkit.synthetic import generate_dcsbm_graph
from sbmmod.model.select import select_k
from sbmmod.model.vem import fit_best, profile_loglik


def test_recovers_planted_partition():
    A, z = generate_dcsbm_graph(n=150, K=3, c_in=8, c_out=0.5, seed=1)
    fit = fit_best(A, 3, n_restarts=4, seed=0)
    assert ari(z, fit.labels) > 0.9


def test_k_selection_finds_true_k():
    hits = 0
    for s in range(5):
        A, z = generate_dcsbm_graph(n=150, K=3, c_in=8, c_out=0.5, seed=10 + s)
        hits += select_k(A, 2, 6, n_restarts=3, seed=s)["K"] == 3
    assert hits >= 4


def test_plain_icl_overestimates_documented():
    """Known problem: raw ICL/BIC without the parsimony rule over-selects K."""
    wrong = 0
    for s in range(6):
        A, z = generate_dcsbm_graph(n=120, K=2, c_in=8, c_out=0.5, seed=300 + s)
        wrong += select_k(A, 2, 6, n_restarts=3, seed=s, parsimony=0.0)["K"] != 2
    assert wrong >= 3


def test_profile_loglik_prefers_truth():
    A, z = generate_dcsbm_graph(n=120, K=3, c_in=8, c_out=0.5, seed=3)
    rng = np.random.default_rng(0)
    assert profile_loglik(A, z, 3) > profile_loglik(A, rng.integers(0, 3, len(z)), 3)


def test_elbo_monotone_flag_exposed():
    A, _ = generate_dcsbm_graph(n=100, K=2, seed=4)
    fit = fit_best(A, 2, n_restarts=2)
    assert fit.nonmonotone >= 0 and fit.n_iter > 0
