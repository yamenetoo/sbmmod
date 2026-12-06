import json
import os
import subprocess
import sys

import pytest

from sbmmod import pipeline
from sbmmod.evalkit.metrics import ari

HERE = os.path.dirname(os.path.dirname(__file__))


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    d = tmp_path_factory.mktemp("smoke") / "proj"
    subprocess.run([sys.executable, os.path.join(HERE, "examples", "make_smoke_project.py"), str(d)], check=True)
    return str(d)


def test_graph_extraction(smoke):
    res = pipeline.analyze(smoke, kmin=2, kmax=5, n_restarts=3)
    dg = res["dg"]
    assert "src/version_gen" not in dg.nodes          # generated excluded
    assert "src/main" not in dg.nodes                 # entry point excluded
    assert dg.report["generated"] == ["src/version_gen"]
    assert res["cycles"] == [["src/util0", "src/util1"]]


def test_partition_matches_ground_truth(smoke):
    res = pipeline.analyze(smoke, kmin=2, kmax=5, n_restarts=3)
    truth = json.load(open(os.path.join(smoke, "ground_truth.json")))
    nodes = [c for c in res["dg"].nodes if truth[c] not in ("shared", "generated")]
    t = [truth[c] for c in nodes]
    lab = [res["labels"][res["dg"].index[c]] for c in nodes]
    assert ari(t, lab) > 0.85


def test_shared_logger_detected(smoke):
    res = pipeline.analyze(smoke, kmin=2, kmax=5, n_restarts=3)
    assert [h["component"] for h in res["hubs"]] == ["src/logger"]
    assert res["dag"]["merged_groups"] == []


def test_modular_build_equivalent(smoke, tmp_path):
    res = pipeline.analyze(smoke, kmin=2, kmax=5, n_restarts=3)
    out = str(tmp_path / "mod")
    pipeline.apply(res, smoke, out)
    rep = pipeline.verify(smoke, out)
    assert rep["orig_build"]["ok"] and rep["mod_build"]["ok"]
    assert rep["equivalence"]["equal"]


def test_sources_not_in_real_build_are_dropped(tmp_path):
    """A .cpp that the real build does not compile (option-guarded / C++20 module) must not enter the modular build."""
    p = tmp_path / "proj"
    (p / "src").mkdir(parents=True)
    for n in ("a", "b", "c"):
        (p / "src" / f"{n}.h").write_text(f"#pragma once\nint {n}_f();\n")
        (p / "src" / f"{n}.cpp").write_text(f'#include "{n}.h"\nint {n}_f() {{ return 1; }}\n')
    (p / "src" / "guarded.cpp").write_text("module;\nexport module guarded;\n")   # not compiled below
    (p / "src" / "main.cpp").write_text('#include "a.h"\n#include "b.h"\n#include "c.h"\nint main() { return a_f()+b_f()+c_f()-3; }\n')
    (p / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.16)\nproject(t CXX)\nset(CMAKE_CXX_STANDARD 17)\n"
        "add_executable(app src/main.cpp src/a.cpp src/b.cpp src/c.cpp)\ntarget_include_directories(app PRIVATE src)\n")
    res = pipeline.analyze(str(p), kmin=2, kmax=2, n_restarts=1)
    assert res["dg"].report["not_built_sources"] == ["src/guarded.cpp"]
    out = str(tmp_path / "mod")
    pipeline.apply(res, str(p), out)
    assert "guarded" not in open(os.path.join(out, "CMakeLists.txt")).read()
    rep = pipeline.verify(str(p), out)
    assert rep["mod_build"]["ok"]


def test_header_and_source_in_different_dirs_form_one_component():
    from sbmmod.extract.graph import component_ids
    files = ["include/pkg/emitter.h", "src/emitter.cpp", "include/pkg/node.h", "src/a.cpp", "src/b.cpp",
             "include/x/dup.h", "include/y/dup.h", "src/dup.cpp"]
    ids = component_ids(files)
    assert ids["include/pkg/emitter.h"] == ids["src/emitter.cpp"]      # unambiguous pair -> merged
    assert ids["include/pkg/node.h"] == "include/pkg/node"             # header only, stays alone
    assert ids["include/x/dup.h"] != ids["src/dup.cpp"]                # two headers: ambiguous, not merged
    assert component_ids(files, pair_headers=False)["include/pkg/emitter.h"] == "include/pkg/emitter"
