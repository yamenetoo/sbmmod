"""Run sbmmod on one project and compare its partition with baselines on incremental-rebuild cost.

usage: python examples/evaluate_project.py <project_root> [kmax] > result.json
"""
import json
import os
import sys

import numpy as np

from sbmmod import pipeline
from sbmmod.evalkit.rebuild import rebuild_cost, module_map_from_result
from sbmmod.evalkit.metrics import ari


def main(root, kmax=12, n_rand=30, seed=0):
    res = pipeline.analyze(root, 2, kmax, "icl", 5, seed, True)
    dg, labels = res["dg"], res["labels"]
    summ = pipeline.summarize(res)
    fm = module_map_from_result(dg, labels)
    srcs = [f for f in fm if os.path.splitext(f)[1].lower() in {".cpp", ".cc", ".cxx", ".c"}]
    out = dict(project=os.path.basename(os.path.abspath(root)), n_components=summ["n_components"], K=summ["K"],
               stability_ari=summ["stability_ari"], cohesion=summ["cohesion"]["cohesion"],
               speedup_bound=summ["speedup_bound"], n_hubs=len(summ["hubs"]),
               unresolved_includes=len(summ["graph_report"]["unresolved_includes"]),
               n_files=len(fm), n_sources=len(srcs))
    if not srcs:
        out["rebuild"] = None
        return out
    edges = dg.file_edges
    out["rebuild_sbmmod"] = rebuild_cost(edges, fm, srcs)
    # baseline 1: developers' directory layout (two leading path components of the component id)
    comp_dir = {}
    for cid, c in dg.comps.items():
        d = "/".join(cid.split("/")[:-1][:2]) or "."
        for f in c.files:
            comp_dir[f] = d
    out["n_dirs"] = len(set(comp_dir.values()))
    out["rebuild_directory"] = rebuild_cost(edges, comp_dir, srcs)
    # baseline 2: random partition with the same module sizes
    rng = np.random.default_rng(seed)
    comps = [c for c in dg.nodes]
    lab = np.array(labels)
    cl = {}
    vals = []
    for _ in range(n_rand):
        perm = rng.permutation(lab)
        m = {}
        for cid, l in zip(dg.nodes, perm):
            for f in dg.comps[cid].files:
                m[f] = int(l)
        r = rebuild_cost(edges, {f: m.get(f, -1) for f in fm}, srcs)
        vals.append(r["partitioned"])
    out["rebuild_random_mean"] = float(np.mean(vals))
    out["rebuild_random_sd"] = float(np.std(vals))
    return out


if __name__ == "__main__":
    r = main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12)
    print(json.dumps(r, indent=2, default=float))
