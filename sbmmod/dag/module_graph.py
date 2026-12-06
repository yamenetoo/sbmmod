"""Module-level graph: aggregate, condense cycles, levels, critical path, speedup bound."""
from __future__ import annotations

from collections import defaultdict

import networkx as nx
import numpy as np


def module_edges(dg, labels):
    """Weighted module->module edges from component edges."""
    w = defaultdict(float)
    for e in dg.edges:
        a, b = labels[dg.index[e["src"]]], labels[dg.index[e["dst"]]]
        if a != b:
            w[(int(a), int(b))] += e["w"]
    return dict(w)


def build_module_dag(dg, labels, merge_cycles=True):
    """Returns dict(modules, edges, merged_groups, levels, critical_path, work, span, speedup_bound)."""
    labels = np.asarray(labels, dtype=int)
    mods = sorted(set(labels.tolist()))
    work = {m: 0.0 for m in mods}
    for c, i in dg.index.items():
        work[int(labels[i])] += max(dg.comps[c].loc, 1)
    edges = module_edges(dg, labels)
    G = nx.DiGraph()
    G.add_nodes_from(mods)
    for (a, b), v in edges.items():
        G.add_edge(a, b, w=v)
    sccs = [sorted(s) for s in nx.strongly_connected_components(G)]
    merged = [s for s in sccs if len(s) > 1]
    rep = {}
    for s in sccs:
        for m in s:
            rep[m] = s[0]
    C = nx.DiGraph()
    cwork = defaultdict(float)
    for m in mods:
        C.add_node(rep[m])
        cwork[rep[m]] += work[m]
    for (a, b), v in edges.items():
        if rep[a] != rep[b]:
            C.add_edge(rep[a], rep[b], w=v)
    order = list(nx.topological_sort(C))
    # edge a->b means a depends on b; level 0 = no dependencies (built first)
    level = {}
    for n in reversed(order):
        level[n] = 1 + max((level[d] for d in C.successors(n)), default=-1)
    finish = {}
    best_prev = {}
    for n in reversed(order):
        deps = list(C.successors(n))
        base = max((finish[d] for d in deps), default=0.0)
        best_prev[n] = max(deps, key=lambda d: finish[d]) if deps else None
        finish[n] = base + cwork[n]
    total = sum(cwork.values())
    end = max(finish, key=finish.get) if finish else None
    path, cur = [], end
    while cur is not None:
        path.append(cur)
        cur = best_prev[cur]
    span = finish[end] if end is not None else 0.0
    return dict(modules=mods, edges=edges, merged_groups=merged, rep=rep,
                condensed_nodes=list(C.nodes), condensed_edges=list(C.edges),
                levels=level, critical_path=path[::-1], work=dict(cwork), total_work=total,
                span=span, speedup_bound=(total / span if span else 1.0),
                n_levels=(max(level.values()) + 1 if level else 0),
                max_width=max(np.bincount(list(level.values())).tolist() or [0]))


def component_cycles(dg):
    """Strongly connected components of the component graph (include cycles)."""
    G = nx.DiGraph()
    G.add_nodes_from(dg.nodes)
    for e in dg.edges:
        G.add_edge(e["src"], e["dst"])
    return [sorted(s) for s in nx.strongly_connected_components(G) if len(s) > 1]
