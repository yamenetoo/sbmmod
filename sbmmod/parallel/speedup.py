"""Make a program faster, whatever it is: find independent work in any function, measure, transform, verify.

Pipeline (``speedup``):
  1. scan every function definition of the project for a body made of declarations ``T x = call(...)``,
     call statements and a final return; keep those with at least two tasks that can run concurrently;
  2. build an instrumented copy that runs those tasks one after the other and records the time of each;
  3. rank the functions by the saving the task graph allows with the machine's cores (work / span);
  4. rewrite the selected function bodies in a second copy to run independent tasks with std::async;
  5. build it, require byte-identical output to the unmodified build, time both alternately;
  6. keep the change only if the measured speedup clears a threshold; otherwise report why there is none.
The source tree given by the user is never modified.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import statistics
import subprocess
import time
from dataclasses import dataclass, field

from ..extract.graph import SRC_EXT, TAG_RES
from ..verify.build import configure_and_build
from . import taskgraph as tg

HEAD = "#include <chrono>\n#include <cstdio>\n#include <cstdlib>\n#include <future>\n"
THREAD_FLAGS = ("-DCMAKE_CXX_FLAGS=-pthread", "-DCMAKE_C_FLAGS=-pthread", "-DCMAKE_EXE_LINKER_FLAGS=-pthread")


@dataclass
class Candidate:
    func: str
    rel: str
    start: int
    end: int
    tasks: list
    reasons: list = field(default_factory=list)
    seconds: dict = field(default_factory=dict)
    calls: int = 0
    saving: float = 0.0


def unsafe_files(dg, root):
    """Files whose code (or whose callees' code) uses shared state, console/file I/O, randomness or threads."""
    bad = set()
    for c in dg.comps.values():
        for f in c.files:
            try:
                txt = open(os.path.join(root, f), errors="replace").read()
            except OSError:
                continue
            if any(rx.search(txt) for rx in TAG_RES.values()) or tg.CONSOLE_RE.search(txt):
                bad.add(c.id)
    # components that reach an unsafe component through the dependency graph are unsafe too
    reach, changed = set(bad), True
    A = dg.A.tocsr()
    while changed:
        changed = False
        for cid in dg.nodes:
            if cid in reach:
                continue
            row = A[dg.index[cid]].indices
            if any(dg.nodes[j] in reach for j in row):
                reach.add(cid)
                changed = True
    return {f for c in dg.comps.values() if c.id in reach for f in c.files}


def levels_width(tasks):
    lv = {}
    for t in tasks:
        lv[t.idx] = 1 + max((lv[d] for d in t.deps), default=-1) if t.deps else 0
    width = {}
    for t in tasks:
        if t.kind == "task" and t.files:
            width[lv[t.idx]] = width.get(lv[t.idx], 0) + 1
    return max(width.values(), default=0)


def scan(root, dg, unsafe, log=None):
    """All functions with at least two concurrent tasks; also why each other function was refused."""
    from clang import cindex
    K = cindex.CursorKind
    cands, refused = [], []
    for rel in sorted({f for c in dg.comps.values() for f in c.files if os.path.splitext(f)[1].lower() in SRC_EXT}):
        try:
            src = open(os.path.join(root, rel), "rb").read()
            tu = tg._tu(root, rel, getattr(dg, "compdb", None))
        except Exception as e:  # noqa: BLE001
            refused.append((rel, "", f"parse failed: {type(e).__name__}"))
            continue
        own = os.path.normpath(os.path.join(root, rel))
        for cur in tu.cursor.get_children():
            if cur.kind != K.FUNCTION_DECL or not cur.is_definition() or cur.location.file is None \
                    or os.path.normpath(cur.location.file.name) != own:
                continue
            if cur.result_type.kind in (cindex.TypeKind.LVALUEREFERENCE, cindex.TypeKind.RVALUEREFERENCE):
                refused.append((rel, cur.spelling, "returns a reference"))
                continue
            body = next((c for c in cur.get_children() if c.kind == K.COMPOUND_STMT), None)
            if body is None:
                continue
            params = [p.spelling for p in cur.get_arguments()]
            try:
                tasks = tg.parse_body(src, body, root, params=params)
            except tg.NotParallelizable as e:
                refused.append((rel, cur.spelling, str(e)))
                continue
            tg.chain_stateful(tasks, unsafe)
            if levels_width(tasks) < 2:
                refused.append((rel, cur.spelling, "no two independent tasks"))
                continue
            cands.append(Candidate(cur.spelling, rel, body.extent.start.offset, body.extent.end.offset, tasks))
    return cands, refused


def render_body(c, trace=True):
    tasks = c.tasks
    var_of = {t.idx: t.name for t in tasks if t.kind == "task"}
    L = ["{",
         '  const bool seq_ = std::getenv("SBMMOD_SEQ") != nullptr;',
         '  const bool trace_ = std::getenv("SBMMOD_TRACE") != nullptr;',
         "  auto launch_ = [&](auto fn) { return std::async(seq_ ? std::launch::deferred : std::launch::async, fn).share(); };"]
    tr = lambda name: (f'    if (trace_) std::fprintf(stderr, "TASK {c.func}.{name} %.6f\\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count());\n')
    for t in tasks:
        gets = "".join(f"    const auto& {var_of[d]} = f_{var_of[d]}.get();\n" for d in t.deps if d in var_of)
        if t.kind == "task":
            L.append(f"  auto f_{t.name} = launch_([&] {{\n{gets}    auto t0_ = std::chrono::steady_clock::now();\n"
                     f"    auto r_ = ({t.expr});\n{tr(t.name)}    return r_;\n  }});")
        elif t.kind == "stmt":
            L.append(f"  {{\n{gets}    auto t0_ = std::chrono::steady_clock::now();\n    {t.text.rstrip(';')};\n{tr(t.name)}  }}")
        else:  # ret
            waits = "".join(f"    f_{n}.wait();\n" for n in var_of.values())
            if t.expr:
                L.append(f"  {{\n{gets}    auto t0_ = std::chrono::steady_clock::now();\n    auto ret_ = ({t.expr});\n{tr('ret')}{waits}    return ret_;\n  }}")
            else:
                L.append(f"  {{\n{waits}    return;\n  }}")
    if not any(t.kind == "ret" for t in tasks):
        L.append("  " + "".join(f"f_{n}.wait(); " for n in var_of.values()))
    L.append("}")
    return "\n".join(L)


def rewrite_copy(copy_root, cands):
    by = {}
    for c in cands:
        by.setdefault(c.rel, []).append(c)
    for rel, cs in by.items():
        p = os.path.join(copy_root, rel)
        b = open(p, "rb").read()
        for c in sorted(cs, key=lambda x: -x.start):
            b = b[:c.start] + render_body(c).encode() + b[c.end:]
        open(p, "wb").write((HEAD + "\n").encode() + b)


def copy_tree(root, dest):
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(root, dest, ignore=shutil.ignore_patterns(".git", "build", "_build", "*.o"))


def _run(cmd, env=None, timeout=1800):
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, **(env or {})), timeout=timeout)
    return time.time() - t, p.stdout, p.stderr, p.returncode


def speedup(root, work, run_cmd, kmax=6, reps=5, min_gain=1.05, cores=None, log=print):
    """run_cmd: command list; ``{build}`` is replaced by the build directory of each copy."""
    from ..extract.graph import build_graph
    cores = cores or os.cpu_count() or 1
    root = os.path.abspath(root)
    os.makedirs(work, exist_ok=True)
    rep = dict(project=os.path.basename(root), cores=cores, run_cmd=run_cmd)
    dg = build_graph(root, use_libclang=True, exclude_main=False)
    unsafe = unsafe_files(dg, root)
    cands, refused = scan(root, dg, unsafe)
    rep["n_candidates"] = len(cands)
    rep["refused"] = [dict(file=a, function=b, reason=c) for a, b, c in refused]
    log(f"candidates: {len(cands)}; refused functions: {len(refused)}")
    if not cands:
        rep["verdict"] = "no function has two independent tasks that can run concurrently; nothing to parallelise"
        return rep
    # baseline = unmodified copy built with the same flags
    base = os.path.join(work, "base"); copy_tree(root, base)
    inst = os.path.join(work, "inst"); copy_tree(root, inst); rewrite_copy(inst, cands)
    bb = configure_and_build(base, os.path.join(work, "b_base"), jobs=cores, extra=THREAD_FLAGS)
    if not bb["ok"]:
        rep["verdict"] = "the project does not build here: " + bb["log"][-400:]
        return rep
    bi = configure_and_build(inst, os.path.join(work, "b_inst"), jobs=cores, extra=THREAD_FLAGS)
    if not bi["ok"]:
        rep["verdict"] = "the instrumented copy does not build: " + bi["log"][-600:]
        return rep
    fmt = lambda b: [a.replace("{build}", b) for a in run_cmd]
    t_ref, out_ref, _, rc = _run(fmt(os.path.join(work, "b_base")))
    rep["baseline_seconds"] = t_ref
    rep["baseline_rc"] = rc
    t_inst, out_i, err_i, rc_i = _run(fmt(os.path.join(work, "b_inst")), {"SBMMOD_SEQ": "1", "SBMMOD_TRACE": "1"})
    times = {}
    for m in re.finditer(r"TASK (\S+) ([0-9.]+)", err_i):
        times.setdefault(m.group(1), []).append(float(m.group(2)))
    for c in cands:
        n = max((len(times.get(f"{c.func}.{t.name}", [])) for t in c.tasks), default=0)
        c.calls = n
        for t in c.tasks:
            v = times.get(f"{c.func}.{t.name}", [])
            t.seconds = (sum(v) / len(v)) if v else 0.0
        if n:
            pr = tg.predict([t for t in c.tasks], cores)
            c.saving = (pr["work"] - max(pr["work"] / cores, pr["span"])) * n
    ranked = sorted((c for c in cands if c.calls), key=lambda c: -c.saving)
    rep["ranking"] = [dict(function=c.func, file=c.rel, calls=c.calls, saving_s=round(c.saving, 4),
                           tasks={t.name: round(t.seconds, 5) for t in c.tasks}) for c in ranked]
    thresh = max(0.02 * t_ref, 0.02)
    chosen = []
    for c in ranked:
        if c.saving < thresh:
            break
        called = {x for ch in chosen for t in ch.tasks for x in t.calls}
        if c.func in called or any(x in {t2 for t in c.tasks for t2 in t.calls} for x in [ch.func for ch in chosen]):
            continue                       # nested in an already chosen function
        chosen.append(c)
    rep["chosen"] = [c.func for c in chosen]
    if not chosen:
        rep["verdict"] = ("independent tasks exist but none saves more than %.0f ms with %d cores "
                          "(Amdahl: too little of the run time sits inside them)" % (thresh * 1000, cores))
        return rep
    par = os.path.join(work, "par"); copy_tree(root, par); rewrite_copy(par, chosen)
    bp = configure_and_build(par, os.path.join(work, "b_par"), jobs=cores, extra=THREAD_FLAGS)
    if not bp["ok"]:
        rep["verdict"] = "the parallel copy does not build: " + bp["log"][-600:]
        return rep
    ts, tp, same = [], [], True
    for _ in range(reps):
        a = _run(fmt(os.path.join(work, "b_base"))); b = _run(fmt(os.path.join(work, "b_par")))
        ts.append(a[0]); tp.append(b[0])
        same = same and b[1] == out_ref and a[1] == out_ref and b[3] == rc
    rep.update(seq_runs=ts, par_runs=tp, seq_median=statistics.median(ts), par_median=statistics.median(tp),
               speedup=statistics.median(ts) / statistics.median(tp), identical_output=same, parallel_tree=par)
    if not same:
        rep["verdict"] = "REJECTED: the parallel program prints something different"
    elif rep["speedup"] < min_gain:
        rep["verdict"] = "REJECTED: measured speedup %.2fx is below the %.2fx threshold" % (rep["speedup"], min_gain)
    else:
        rep["verdict"] = "ACCEPTED: %.2fx faster, identical output" % rep["speedup"]
    return rep
