import os
import subprocess
import sys

import pytest

pytest.importorskip("clang.cindex")
from sbmmod.parallel import taskgraph as tg

HDR = """#pragma once
#include <vector>
std::vector<double> mk(int n);
double f(const std::vector<double>& v, int k);
void fill(std::vector<double>& v);
void show(double a, double b);
"""


def _proj(tmp_path, body):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "api.h").write_text(HDR)
    (tmp_path / "src" / "main.cpp").write_text('#include "api.h"\nint main() {\n' + body + "\n  return 0;\n}\n")
    return str(tmp_path)


def test_task_graph_dependencies(tmp_path):
    root = _proj(tmp_path, "  auto d = mk(10);\n  auto a = f(d, 1);\n  auto b = f(d, 2);\n  show(a, b);")
    tasks, _ = tg.parse_main(root, "src/main.cpp")
    byname = {t.name: t for t in tasks}
    assert byname["a"].deps == [byname["d"].idx] and byname["b"].deps == [byname["d"].idx]
    assert set(byname["stmt3"].deps) == {byname["a"].idx, byname["b"].idx}
    tasks[0].seconds, tasks[1].seconds, tasks[2].seconds, tasks[3].seconds = 0.0, 3.0, 3.0, 0.0
    p = tg.predict(tasks, 2)
    assert abs(p["bound_cores"] - 2.0) < 1e-9 and abs(p["span"] - 3.0) < 1e-9


def test_refuses_call_that_may_modify_a_local(tmp_path):
    root = _proj(tmp_path, "  auto d = mk(10);\n  fill(d);\n  auto a = f(d, 1);\n  show(a, a);")
    with pytest.raises(tg.NotParallelizable):
        tg.parse_main(root, "src/main.cpp")


def test_stateful_tasks_are_serialised():
    t1 = tg.Task(0, "x", "e", files=["s.cpp"]); t2 = tg.Task(1, "y", "e", files=["s.cpp"]); t3 = tg.Task(2, "z", "e", files=["o.cpp"])
    tg.chain_stateful([t1, t2, t3], {"s.cpp"})
    assert t2.deps == [0] and t3.deps == []


def test_parallel_driver_prints_same_report(tmp_path):
    here = os.path.dirname(os.path.dirname(__file__))
    src, out = tmp_path / "p", tmp_path / "o"
    subprocess.run([sys.executable, os.path.join(here, "examples", "make_stat_project.py"), str(src), "0.15"], check=True)
    r = subprocess.run([sys.executable, os.path.join(here, "examples", "parallelize_project.py"), str(src), str(out), "1"],
                       capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=here))
    assert r.returncode == 0, r.stderr[-800:]
    import json
    rep = json.load(open(out / "parallel_report.json"))
    assert rep["identical_output"] is True


PROG_A = {
    "CMakeLists.txt": "cmake_minimum_required(VERSION 3.16)\nproject(a CXX)\nset(CMAKE_CXX_STANDARD 17)\nif(NOT CMAKE_BUILD_TYPE)\n set(CMAKE_BUILD_TYPE Release)\nendif()\nadd_executable(app src/main.cpp src/w.cpp src/an.cpp)\ntarget_include_directories(app PRIVATE src)\n",
    "src/w.h": "#pragma once\n#include <vector>\nstd::vector<double> series(int n);\ndouble s1(const std::vector<double>& v, int r);\ndouble s2(const std::vector<double>& v, int r);\n",
    "src/w.cpp": '#include "w.h"\n#include <cmath>\nstd::vector<double> series(int n) { std::vector<double> v; for (int i = 0; i < n; ++i) v.push_back(std::sin(i)); return v; }\nstatic double burn(const std::vector<double>& v, int r, double a) { double s = 0; for (int k = 0; k < r; ++k) for (double x : v) s += std::sin(x * a + k); return s; }\ndouble s1(const std::vector<double>& v, int r) { return burn(v, r, 1.1); }\ndouble s2(const std::vector<double>& v, int r) { return burn(v, r, 2.2); }\n',
    "src/an.h": "#pragma once\ndouble analyse(int n, int r);\n",
    "src/an.cpp": '#include "an.h"\n#include "w.h"\ndouble analyse(int n, int r) {\n  std::vector<double> d = series(n);\n  double a = s1(d, r);\n  double b = s2(d, r);\n  return a + b;\n}\n',
    "src/main.cpp": '#include <cstdio>\n#include "an.h"\nint main() { double x = analyse(30000, 300); std::printf("%.6f\\n", x); return 0; }\n',
}
PROG_B = {
    "CMakeLists.txt": "cmake_minimum_required(VERSION 3.16)\nproject(b CXX)\nset(CMAKE_CXX_STANDARD 17)\nadd_executable(app src/main.cpp src/c.cpp)\ntarget_include_directories(app PRIVATE src)\n",
    "src/c.h": "#pragma once\n#include <vector>\nstd::vector<double> p1(int n);\nstd::vector<double> p2(const std::vector<double>& v);\ndouble p3(const std::vector<double>& v);\n",
    "src/c.cpp": '#include "c.h"\nstd::vector<double> p1(int n) { return std::vector<double>(n, 1.0); }\nstd::vector<double> p2(const std::vector<double>& v) { return v; }\ndouble p3(const std::vector<double>& v) { return v.size(); }\n',
    "src/main.cpp": '#include <cstdio>\n#include "c.h"\nint main() { auto a = p1(10); auto b = p2(a); auto c = p3(b); std::printf("%f\\n", c); return 0; }\n',
}


def _write(d, files):
    for rel, txt in files.items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt)


def test_speedup_finds_parallelism_inside_a_function(tmp_path):
    if (os.cpu_count() or 1) < 2:
        pytest.skip("needs two cores")
    from sbmmod.parallel import speedup
    _write(tmp_path / "a", PROG_A)
    rep = speedup(str(tmp_path / "a"), str(tmp_path / "w"), ["{build}/app"], reps=3, log=lambda *_: None)
    assert rep["n_candidates"] == 1 and rep["chosen"] == ["analyse"]
    assert rep["identical_output"] is True
    assert rep["speedup"] > 1.2, rep["verdict"]


def test_speedup_says_no_when_work_is_a_chain(tmp_path):
    from sbmmod.parallel import speedup
    _write(tmp_path / "b", PROG_B)
    rep = speedup(str(tmp_path / "b"), str(tmp_path / "w"), ["{build}/app"], reps=1, log=lambda *_: None)
    assert rep["n_candidates"] == 0 and "nothing to parallelise" in rep["verdict"]
