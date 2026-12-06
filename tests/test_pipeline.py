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
