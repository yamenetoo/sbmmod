"""Incremental-rebuild cost: how many translation units recompile when one file is edited.

Original build: editing file f recompiles every source that (transitively) includes f.
Modular build with narrowed interfaces: a header that no other module includes is *private*, so an edit
of it only recompiles sources of its own module; an edit of a *public* header (included from another
module) still propagates to dependent modules.  The metric therefore measures the *potential* that a
partition offers if its boundaries are enforced; it is not a measured build time.
"""
from __future__ import annotations

import os
from collections import defaultdict

from ..extract.graph import SRC_EXT


def _rev_closure(edges):
    """file -> set of files that (transitively) include it."""
    rev = defaultdict(set)
    for a, b in edges:
        rev[b].add(a)
    memo = {}

    def go(f, stack=()):
        if f in memo:
            return memo[f]
        out = set()
        for p in rev.get(f, ()):
            if p in stack:
                continue
            out.add(p)
            out |= go(p, stack + (f,))
        memo[f] = out
        return out

    return {f: go(f) for f in set(rev) | {a for a, _ in edges} | {b for _, b in edges}}


def rebuild_cost(file_edges, file_to_module, sources=None):
    """Return mean fraction of sources recompiled per edited file: (original, partitioned)."""
    files = sorted(set(file_to_module))
    srcs = set(sources) if sources is not None else {f for f in files if os.path.splitext(f)[1].lower() in SRC_EXT}
    if not srcs:
        return None
    clo = _rev_closure(file_edges)
    public = set()
    for a, b in file_edges:
        if file_to_module.get(a) is not None and file_to_module.get(a) != file_to_module.get(b):
            public.add(b)
    orig, part = [], []
    for f in files:
        dependents = {x for x in clo.get(f, ()) if x in srcs}
        if f in srcs:
            dependents = dependents | {f}
        orig.append(len(dependents) / len(srcs))
        if f in public:
            part.append(len(dependents) / len(srcs))
        else:
            own = file_to_module.get(f)
            keep = {x for x in dependents if file_to_module.get(x) == own}
            part.append(len(keep) / len(srcs))
    n = len(files)
    return dict(original=sum(orig) / n, partitioned=sum(part) / n, n_files=n, n_sources=len(srcs),
                n_public=len(public & set(files)))


def module_map_from_result(dg, labels, extra=None):
    """file -> module id from component labels (component id -> label)."""
    comp_label = dict(zip(dg.nodes, labels))
    out = {}
    for cid, c in dg.comps.items():
        if cid in comp_label:
            for f in c.files:
                out[f] = comp_label[cid]
    return out


def directory_map(files, depth=2):
    """Baseline partition: the first `depth` path components of each file."""
    return {f: "/".join(f.split("/")[:depth][:-1] or ["."]) if depth > 1 else f.split("/")[0] for f in files}
