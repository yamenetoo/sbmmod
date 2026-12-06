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
