"""Shared-file (hub) detection: components referenced from several modules.

Posterior entropy H cannot flag these: a pure sink used by every module is placed
confidently in one block. The signal is the spread of *incoming* edges across
source modules.
"""
from __future__ import annotations

import numpy as np


def hub_scores(dg, labels, K):
    labels = np.asarray(labels, dtype=int)
    n = len(dg.nodes)
    inc = np.zeros((n, K))
    for e in dg.edges:
        i, j = dg.index[e["src"]], dg.index[e["dst"]]
        inc[j, labels[i]] += e["w"]
    out = []
    for j in range(n):
        tot = inc[j].sum()
        own = labels[j]
        ext = inc[j].copy()
        ext[own] = 0.0
        # modules (other than own) that reference j with a meaningful share
        src_mods = int((ext > 0).sum())
        share_ext = ext.sum() / tot if tot else 0.0
        p = inc[j] / tot if tot else inc[j]
        ent = float(-(p[p > 0] * np.log(p[p > 0])).sum() / np.log(K)) if K > 1 and tot else 0.0
        out.append(dict(component=dg.nodes[j], in_weight=float(tot), n_source_modules=src_mods,
                        external_share=float(share_ext), spread=ent))
    return out


def detect_hubs(dg, labels, K, min_in=3, min_ext_modules=2, min_spread=0.55):
    """Components used by >= min_ext_modules other modules with high spread."""
    sc = hub_scores(dg, labels, K)
    return [s for s in sc if s["in_weight"] >= min_in
            and s["n_source_modules"] >= min_ext_modules and s["spread"] >= min_spread]


def move_to_common(labels, dg, hubs, K):
    """Reassign hub components to a new module id K ('common'). Returns new labels."""
    new = np.asarray(labels, dtype=int).copy()
    for h in hubs:
        new[dg.index[h["component"]]] = K
    # compact ids
    uniq = sorted(set(new.tolist()))
    remap = {u: k for k, u in enumerate(uniq)}
    return np.array([remap[v] for v in new]), remap.get(K)
