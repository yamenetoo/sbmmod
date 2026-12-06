"""Generate a modular CMake build: one static library per module, DAG-ordered links.

Files are NOT moved (mode 'overlay'); the original tree stays valid and the
generated CMake lives in a separate output directory pointing at the sources.
"""
from __future__ import annotations

import os
import re

import numpy as np


def _names(labels, names_by_mod):
    return {m: f"mod_{m}" for m in names_by_mod}


def generate_overlay(dg, labels, dag, root, out_dir, project="modularized", exe_name="app",
                     std="17", mod_names=None):
    labels = np.asarray(labels, dtype=int)
    os.makedirs(out_dir, exist_ok=True)
    root = os.path.abspath(root)
    rep = dag["rep"]
    by_target = {}
    for c, i in dg.index.items():
        t = rep[int(labels[i])]
        by_target.setdefault(t, []).append(c)
    tname = {t: (mod_names or {}).get(t, f"mod_{t}") for t in by_target}
    # all dirs containing headers become include dirs (robust against relative includes)
    hdr_dirs = sorted({os.path.dirname(f) for c in dg.comps.values() for f in c.files
                       if f.endswith((".h", ".hpp", ".hh", ".hxx"))} | {""})
    file_defs = getattr(dg, "file_defs", {})
    lines = [f"cmake_minimum_required(VERSION 3.16)", f"project({project} CXX)",
             f"set(CMAKE_CXX_STANDARD {std})", "set(CMAKE_CXX_STANDARD_REQUIRED ON)",
             "set(CMAKE_EXPORT_COMPILE_COMMANDS ON)", f'set(SRC_ROOT "{root}")', ""]
    real = [d for d in getattr(dg, "inc_dirs", []) if d.startswith(root)]
    inc_list = [f'"{d}"' for d in real] + [f'"${{SRC_ROOT}}/{d}"' if d else '"${SRC_ROOT}"' for d in hdr_dirs]
    inc = " ".join(dict.fromkeys(inc_list))
    # generated components belong to no module: put them in a 'gen' library
    gen = [c for c in dg.comps.values() if c.generated]
    for t, comps in sorted(by_target.items()):
        srcs = [f for c in comps for f in dg.comps[c].files if f.endswith((".cpp", ".cc", ".cxx", ".c"))]
        if not srcs:
            lines.append(f"add_library({tname[t]} INTERFACE)")
            lines.append(f"target_include_directories({tname[t]} INTERFACE {inc})")
        else:
            lines.append(f"add_library({tname[t]} STATIC " + " ".join(f'"${{SRC_ROOT}}/{s}"' for s in srcs) + ")")
            lines.append(f"target_include_directories({tname[t]} PUBLIC {inc})")
        lines.append("")
    gsrcs = [f for c in gen for f in c.files if f.endswith((".cpp", ".cc", ".cxx", ".c"))]
    if gsrcs:
        lines.append("add_library(mod_generated STATIC " + " ".join(f'"${{SRC_ROOT}}/{s}"' for s in gsrcs) + ")")
        lines.append(f"target_include_directories(mod_generated PUBLIC {inc})\n")
    # dependency links between condensed modules
    seen = set()
    for a, b in dag["condensed_edges"]:
        if (a, b) not in seen:
            seen.add((a, b))
            lines.append(f"target_link_libraries({tname[a]} PUBLIC {tname[b]})")
    lines.append("")
    # executables for each main
    mains = [c for c in dg.comps.values() if c.is_main]
    exe_srcs = []
    for k, c in enumerate(mains):
        name = exe_name if len(mains) == 1 else f"{exe_name}_{k}"
        srcs = [f for f in c.files if f.endswith((".cpp", ".cc", ".cxx", ".c"))]
        lines.append(f"add_executable({name} " + " ".join(f'"${{SRC_ROOT}}/{s}"' for s in srcs) + ")")
        libs = sorted({tname[rep[int(labels[dg.index[d]])]] for d in dg.main_deps.get(c.id, [])})
        if gsrcs:
            libs.append("mod_generated")
        lines.append(f"target_include_directories({name} PRIVATE {inc})")
        if libs:
            lines.append(f"target_link_libraries({name} PRIVATE " + " ".join(libs) + ")")
        exe_srcs.append(name)
    # per-source compile definitions (each file keeps the -D flags of its own compile command)
    for rel, defs in sorted(file_defs.items()):
        if defs and os.path.exists(os.path.join(root, rel)):
            lines.append(f'set_source_files_properties("${{SRC_ROOT}}/{rel}" PROPERTIES COMPILE_DEFINITIONS "' + ";".join(defs) + '")')
    with open(os.path.join(out_dir, "CMakeLists.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return dict(targets=tname, executables=exe_srcs, path=os.path.join(out_dir, "CMakeLists.txt"))
