"""usage: python examples/measure_incremental.py <project_root> <out_json> [n_edits] [kmax]"""
import json, os, shutil, sys
import numpy as np
from sbmmod import pipeline
from sbmmod.dag.module_graph import build_module_dag
from sbmmod.generate.cmake import generate_overlay
from sbmmod.verify.build import configure_and_build
from sbmmod.verify import incremental as inc

root, outp = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 20
kmax = int(sys.argv[4]) if len(sys.argv) > 4 else 10
work = outp + "_work"; shutil.rmtree(work, ignore_errors=True); os.makedirs(work)
res = pipeline.analyze(root, 2, kmax, "icl", 5, 0, True)
dg = res["dg"]
ovl = {}
ovl["sbmmod"] = pipeline.apply(res, root, os.path.join(work, "ovl_sbmmod"))
dirs = ["/".join(c.split("/")[:-1][:2]) or "." for c in dg.nodes]
ids = {d: i for i, d in enumerate(sorted(set(dirs)))}
lab = np.array([ids[d] for d in dirs])
dag_d = build_module_dag(dg, lab)
generate_overlay(dg, lab, dag_d, root, os.path.join(work, "ovl_directory"))
builds = {}
for name, src in (("original", root), ("sbmmod", os.path.join(work, "ovl_sbmmod")), ("directory", os.path.join(work, "ovl_directory"))):
    bd = os.path.join(work, "b_" + name)
    r = configure_and_build(src, bd, jobs=2)
    print(name, "ok" if r["ok"] else r["log"][-600:], flush=True)
    if not r["ok"]:
        sys.exit(2)
    builds[name] = bd
files = [f for c in dg.comps.values() for f in c.files]
edits = inc.sample_edits(files, n)
meas = inc.measure(root, builds, edits, jobs=2)
summ = inc.summarize(meas)
summ["project"] = os.path.basename(os.path.abspath(root)); summ["n_edits"] = len(edits)
summ["stability_ari"] = res["stability"]
json.dump(dict(summary=summ, raw=meas), open(outp, "w"), indent=1, default=float)
print(json.dumps(summ, indent=1, default=float))
