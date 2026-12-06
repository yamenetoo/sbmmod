"""Configure/build/run helpers with timing."""
from __future__ import annotations

import os
import shutil
import subprocess
import time


def _run(cmd, cwd=None, timeout=600):
    t = time.time()
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr, time.time() - t


def configure_and_build(src_dir, build_dir, jobs=None, generator="Ninja", extra=()):
    if os.path.exists(build_dir):
        shutil.rmtree(build_dir)
    os.makedirs(build_dir)
    gen = ["-G", generator] if shutil.which(generator.lower()) else []
    rc, so, se, t_cfg = _run(["cmake", "-S", src_dir, "-B", build_dir, *gen,
                              "-DCMAKE_BUILD_TYPE=Release", *extra])
    if rc:
        return dict(ok=False, stage="configure", log=so + se)
    cmd = ["cmake", "--build", build_dir]
    if jobs:
        cmd += ["-j", str(jobs)]
    rc, so, se, t_b = _run(cmd)
    return dict(ok=rc == 0, stage="build", configure_s=t_cfg, build_s=t_b, log=(so + se)[-4000:])


def run_binary(path, args=(), timeout=60):
    rc, so, se, t = _run([path, *args], timeout=timeout)
    return dict(rc=rc, stdout=so, stderr=se, seconds=t)
