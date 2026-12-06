"""Behavioural equivalence check + structural quality metrics."""
from __future__ import annotations

import numpy as np


def same_output(a: dict, b: dict) -> dict:
    return dict(equal=(a["rc"] == b["rc"] and a["stdout"] == b["stdout"]),
                rc=(a["rc"], b["rc"]))


def coupling_cohesion(dg, labels):
    labels = np.asarray(labels, dtype=int)
    intra = inter = 0.0
    for e in dg.edges:
        if labels[dg.index[e["src"]]] == labels[dg.index[e["dst"]]]:
            intra += e["w"]
        else:
            inter += e["w"]
    tot = intra + inter
    return dict(intra=intra, inter=inter, cohesion=(intra / tot if tot else 1.0))
