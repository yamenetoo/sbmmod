"""usage: python examples/speedup_project.py <project_root> <work_dir> <executable-name-in-build-dir> [reps]
Finds independent work in any function, measures, transforms a copy, verifies the output, reports the speedup."""
import json, sys
from sbmmod.parallel import speedup

root, work, exe = sys.argv[1], sys.argv[2], sys.argv[3]
reps = int(sys.argv[4]) if len(sys.argv) > 4 else 5
rep = speedup(root, work, ["{build}/" + exe], reps=reps)
json.dump(rep, open(work.rstrip("/") + "_report.json", "w"), indent=1, default=str)
keys = ("project", "cores", "n_candidates", "chosen", "baseline_seconds", "seq_median", "par_median", "speedup", "identical_output", "verdict")
print(json.dumps({k: rep[k] for k in keys if k in rep}, indent=1, default=str))
for r in rep.get("ranking", [])[:5]:
    print("rank", r)
for r in rep.get("refused", [])[:8]:
    print("refused", r)
