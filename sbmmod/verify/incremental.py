"""Measured incremental-rebuild cost: edit (touch) a file, rebuild, count recompiled steps and wall time.

Three builds of the same project are compared on the same sampled edits:
  original (the project's own CMake), sbmmod overlay, directory-layout overlay (developers' folders).
Counts come from `ninja -n` before the rebuild (compile steps that would run); times are measured wall-clock.
"""
from __future__ import annotations

import os
import random
import re
import shutil
import statistics
import subprocess
import time

from ..extract.graph import SRC_EXT, HDR_EXT


def _build(build_dir, jobs):
    t = time.time()
    p = subprocess.run(["cmake", "--build", build_dir, "-j", str(jobs)], capture_output=True, text=True)
    return p.returncode, time.time() - t


def _would_build(build_dir):
    p = subprocess.run(["ninja", "-n", "-C", build_dir], capture_output=True, text=True)
    return len(re.findall(r"Building (?:CXX|C) object", p.stdout))


def sample_edits(files, n, seed=0):
    """Half headers, half sources (as available), reproducible."""
    rng = random.Random(seed)
    hdr = sorted(f for f in files if os.path.splitext(f)[1].lower() in HDR_EXT)
    src = sorted(f for f in files if os.path.splitext(f)[1].lower() in SRC_EXT)
    h = rng.sample(hdr, min(len(hdr), n // 2))
    s = rng.sample(src, min(len(src), n - len(h)))
    return h + s


def measure(root, builds, edits, jobs=2):
    """builds: {name: build_dir} (already built once). Returns {name: [{file, steps, seconds}]}."""
    out = {k: [] for k in builds}
    for rel in edits:
        path = os.path.join(root, rel)
        for name, bdir in builds.items():
            os.utime(path, None)                       # edit = new mtime
            steps = _would_build(bdir)
            rc, sec = _build(bdir, jobs)
            out[name].append(dict(file=rel, steps=steps, seconds=sec, ok=rc == 0))
        os.utime(path, None)
        for name, bdir in builds.items():              # bring all builds back to a clean state
            _build(bdir, jobs)
    return out


def summarize(meas, baseline="directory", candidate="sbmmod", margin=0.10, alpha=0.05):
    from scipy.stats import wilcoxon
    res = {}
    for k, rows in meas.items():
        steps = [r["steps"] for r in rows]; secs = [r["seconds"] for r in rows]
        res[k] = dict(mean_steps=statistics.mean(steps), median_seconds=statistics.median(secs), n=len(rows))
    a = [r["steps"] for r in meas[candidate]]; b = [r["steps"] for r in meas[baseline]]
    ta = [r["seconds"] for r in meas[candidate]]; tb = [r["seconds"] for r in meas[baseline]]

    def paired(x, y):
        d = [u - v for u, v in zip(x, y)]
        if not any(d):
            return 1.0
        return float(wilcoxon(x, y).pvalue)

    res["test"] = dict(steps_ratio=res[candidate]["mean_steps"] / max(res[baseline]["mean_steps"], 1e-9),
                       time_ratio=res[candidate]["median_seconds"] / max(res[baseline]["median_seconds"], 1e-9),
                       p_steps=paired(a, b), p_time=paired(ta, tb))
    t = res["test"]
    t["success"] = bool(t["time_ratio"] <= 1 - margin and t["p_time"] < alpha
                        and t["steps_ratio"] <= 1 - margin and t["p_steps"] < alpha)
    t["rule"] = f"success only if, against the directory layout, median rebuild time AND mean recompiled steps are both >= {int(margin*100)}% lower with paired Wilcoxon p < {alpha}"
    return res
