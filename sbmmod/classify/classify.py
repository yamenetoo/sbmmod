"""Classify modules by concurrency risk and decide the parallelism strategy."""
from __future__ import annotations

import numpy as np

RISK_TAGS = ("static_state", "singleton", "mutex", "atomic", "thread", "openmp", "thread_local", "file_io")


def classify_modules(dg, labels):
    labels = np.asarray(labels, dtype=int)
    out = {}
    for m in sorted(set(labels.tolist())):
        tags = {}
        names = []
        for c, i in dg.index.items():
            if labels[i] == m:
                names.append(c)
                for t, n in dg.comps[c].tags.items():
                    tags[t] = tags.get(t, 0) + n
        stateful = any(tags.get(t) for t in ("static_state", "singleton", "thread_local"))
        concurrent = any(tags.get(t) for t in ("mutex", "atomic", "thread", "openmp"))
        cls = "stateful" if stateful else ("concurrent" if concurrent else "pure")
        out[m] = dict(components=names, tags=tags, cls=cls,
                      runtime_parallel_safe=(cls == "pure"))
    return out
