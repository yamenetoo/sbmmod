"""Obtain compile_commands.json for a CMake project (configure only, no build)."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile


def generate_compdb(root: str, timeout: int = 180):
    """Run `cmake -S root -B tmp -DCMAKE_EXPORT_COMPILE_COMMANDS=ON`; return (compdb|None, log)."""
    if not os.path.exists(os.path.join(root, "CMakeLists.txt")):
        return None, "no CMakeLists.txt"
    bdir = tempfile.mkdtemp(prefix="sbmmod_cfg_")
    try:
        p = subprocess.run(["cmake", "-S", root, "-B", bdir, "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
                            "-DBUILD_TESTING=OFF", "-DYAML_CPP_BUILD_TESTS=OFF"],
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "cmake configure timed out"
    path = os.path.join(bdir, "compile_commands.json")
    if p.returncode or not os.path.exists(path):
        return None, (p.stdout + p.stderr)[-1500:]
    with open(path) as f:
        return json.load(f), "ok"
