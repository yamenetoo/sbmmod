"""Make a project run faster: analyse, generate a parallel driver from main's task graph, measure.

usage: python examples/parallelize_project.py <project_root> <out_dir> [repeats]
"""
import json, os, re, statistics, subprocess, sys, time

from sbmmod import pipeline
from sbmmod.parallel import taskgraph as tg
from sbmmod.verify.build import configure_and_build

root, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 5
cores = os.cpu_count() or 1
os.makedirs(out, exist_ok=True)

res = pipeline.analyze(root, 2, 6, "icl", 8, 0, True)
dg = res["dg"]
mains = [c for c in dg.comps.values() if c.is_main]
if len(mains) != 1:
    sys.exit("expected exactly one main, found %d" % len(mains))
main_rel = next(f for f in mains[0].files if f.endswith((".cpp", ".cc", ".cxx")))
tasks, pre = tg.parse_main(root, main_rel)
stateful = {f for c in dg.comps.values() if res["classes"].get(int(res["labels"][dg.index[c.id]]) if c.id in dg.index else -1, {}).get("cls") == "stateful" for f in c.files}
tg.chain_stateful(tasks, stateful)

pipeline.apply(res, root, out)
open(os.path.join(out, "main_par.cpp"), "w").write(tg.render_driver(tasks, pre))
cm = open(os.path.join(out, "CMakeLists.txt")).read()
inc = re.search(r"target_include_directories\(app PRIVATE (.*)\)", cm).group(1)
libs = re.search(r"target_link_libraries\(app PRIVATE (.*)\)", cm)
cm += ("\nfind_package(Threads REQUIRED)\n" f'add_executable(app_par "{out}/main_par.cpp")\n'
       f"target_include_directories(app_par PRIVATE {inc})\n"
       f"target_link_libraries(app_par PRIVATE {(libs.group(1) + ' ') if libs else ''}Threads::Threads)\n")
open(os.path.join(out, "CMakeLists.txt"), "w").write(cm)
b = configure_and_build(out, os.path.join(out, "_build"), jobs=cores)
if not b["ok"]:
    sys.exit("build failed:\n" + b["log"][-1500:])
app, par = os.path.join(out, "_build", "app"), os.path.join(out, "_build", "app_par")

def run(exe, env=None):
    e = dict(os.environ, **(env or {}))
    t = time.time(); p = subprocess.run([exe], capture_output=True, text=True, env=e)
    return time.time() - t, p.stdout, p.stderr, p.returncode

# per-task cost (sequential run of the generated driver)
_, _, err, _ = run(par, {"SBMMOD_SEQ": "1", "SBMMOD_TRACE": "1"})
sec = {m.group(1): float(m.group(2)) for m in re.finditer(r"TASK (\S+) ([0-9.]+)", err)}
for t in tasks:
    t.seconds = sec.get(t.name, 0.0)
pred = tg.predict(tasks, cores)

ref = run(app)
t_seq, t_par, same = [], [], True
for _ in range(reps):
    a = run(app); t_seq.append(a[0])
    p = run(par); t_par.append(p[0])
    same = same and p[1] == ref[1] and p[3] == 0 and a[1] == ref[1]
report = dict(project=os.path.basename(root), cores=cores, n_tasks=len(tasks),
              tasks=[dict(name=t.name, deps=[tasks[d].name for d in t.deps], seconds=round(t.seconds, 4), files=t.files) for t in tasks],
              predicted=pred, seq_median=statistics.median(t_seq), par_median=statistics.median(t_par),
              seq_runs=t_seq, par_runs=t_par, speedup=statistics.median(t_seq) / statistics.median(t_par),
              identical_output=same)
json.dump(report, open(os.path.join(out, "parallel_report.json"), "w"), indent=1)
print(json.dumps({k: report[k] for k in ("cores", "predicted", "seq_median", "par_median", "speedup", "identical_output")}, indent=1))
for t in report["tasks"]:
    print(t["name"], t["deps"], t["seconds"])
