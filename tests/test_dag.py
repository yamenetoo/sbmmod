import numpy as np
import scipy.sparse as sp

from sbmmod.dag.module_graph import build_module_dag
from sbmmod.types import Component


class G:  # minimal DepGraph stand-in
    def __init__(self, n, edges):
        self.nodes = [f"c{i}" for i in range(n)]
        self.index = {c: i for i, c in enumerate(self.nodes)}
        self.edges = [dict(src=f"c{a}", dst=f"c{b}", w=1.0) for a, b in edges]
        self.comps = {c: Component(id=c, loc=10) for c in self.nodes}


def test_chain_has_no_speedup():
    g = G(3, [(0, 1), (1, 2)])
    d = build_module_dag(g, [0, 1, 2])
    assert abs(d["speedup_bound"] - 1.0) < 1e-9 and d["n_levels"] == 3


def test_independent_modules_speedup_equals_width():
    g = G(3, [])
    d = build_module_dag(g, [0, 1, 2])
    assert abs(d["speedup_bound"] - 3.0) < 1e-9


def test_cycle_is_merged():
    g = G(2, [(0, 1), (1, 0)])
    d = build_module_dag(g, [0, 1])
    assert d["merged_groups"] == [[0, 1]] and abs(d["speedup_bound"] - 1.0) < 1e-9
