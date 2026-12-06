"""End-to-end orchestration: analyze -> plan -> apply -> verify."""
from __future__ import annotations

import json
import os

import numpy as np

from .classify.classify import classify_modules
from .classify.hubs import detect_hubs, move_to_common
from .dag.module_graph import build_module_dag, component_cycles
from .extract.graph import build_graph
from .generate.cmake import generate_overlay
from .model.constraints import refine_for_dag
from .model.select import select_k
from .model.stability import stability_ari
from .model.uncertainty import entropy_scores, margin_scores
from .verify.build import configure_and_build, run_binary
from .verify.compare import coupling_cohesion, same_output


def analyze(root, kmin=2, kmax=6, criterion="icl", n_restarts=5, seed=0, use_libclang=False, handle_hubs=True, dag_refine=True, budget=0.05, parsimony=0.004):
    dg = build_graph(root, use_libclang=use_libclang)
    n = len(dg.nodes)
    if n < 3:
        raise ValueError(f"only {n} partitionable components; nothing to modularize")
    sel = select_k(dg.A, kmin=kmin, kmax=kmax, criterion=criterion, n_restarts=n_restarts, seed=seed, parsimony=parsimony)
    K = sel["K"]
    fit = sel["fits"][K]
    H, M = entropy_scores(fit.tau), margin_scores(fit.tau)
    raw_labels = fit.labels.copy()
    hubs = detect_hubs(dg, raw_labels, K) if handle_hubs else []
    labels, common_id = (move_to_common(raw_labels, dg, hubs, K) if hubs else (raw_labels, None))
    dag_raw = build_module_dag(dg, labels)
    refine = None
    if dag_refine and dag_raw["merged_groups"]:
        protect = {dg.index[h["component"]] for h in hubs}
        Kc = int(labels.max()) + 1
        labels, refine = refine_for_dag(dg.A, labels, Kc, loglik_budget=budget, protect=protect)
    dag = build_module_dag(dg, labels)
    res = dict(dg=dg, K=K, K_at_boundary=sel["at_boundary"], fit=fit, table=sel["table"], H=H, M=M, dag=dag, dag_raw=dag_raw,
               labels=labels, raw_labels=raw_labels, refine=refine, hubs=hubs, common_id=common_id,
               classes=classify_modules(dg, labels),
               cycles=component_cycles(dg),
               cohesion=coupling_cohesion(dg, labels),
               stability=stability_ari(dg.A, K, n_seeds=4, seed=seed))
    return res


def plan(res, h_thr=0.5, m_thr=0.3):
    dg, fit = res["dg"], res["fit"]
    hubset = {h["component"] for h in res["hubs"]}
    items = []
    for c, i in dg.index.items():
        shared = bool(res["H"][i] > h_thr or res["M"][i] < m_thr)
        items.append(dict(component=c, module=int(res["labels"][i]), H=float(res["H"][i]),
                          M=float(res["M"][i]), shared_candidate=shared or c in hubset,
                          hub=c in hubset))
    return dict(K=res["K"], components=items,
                merged_cycles=res["dag"]["merged_groups"],
                speedup_bound=res["dag"]["speedup_bound"],
                critical_path=res["dag"]["critical_path"])


def apply(res, root, out_dir, exe_name="app"):
    return generate_overlay(res["dg"], res["labels"], res["dag"], root, out_dir, exe_name=exe_name)


def verify(root, out_dir, exe_name="app", orig_exe=None, jobs=None, run_args=()):
    b0 = os.path.join(out_dir, "_build_orig")
    b1 = os.path.join(out_dir, "_build_mod")
    orig = configure_and_build(root, b0, jobs=jobs)
    mod = configure_and_build(out_dir, b1, jobs=jobs)
    rep = dict(orig_build=orig, mod_build=mod)
    if orig["ok"] and mod["ok"]:
        e0 = orig_exe or os.path.join(b0, exe_name)
        e1 = os.path.join(b1, exe_name)
        if os.path.exists(e0) and os.path.exists(e1):
            r0, r1 = run_binary(e0, run_args), run_binary(e1, run_args)
            rep["equivalence"] = same_output(r0, r1)
            rep["run_orig"], rep["run_mod"] = r0, r1
        else:
            rep["equivalence"] = "build-only (no executable named %s)" % exe_name
    return rep


def summarize(res):
    return dict(n_components=len(res["dg"].nodes), K=res["K"], K_at_boundary=res["K_at_boundary"],
                cohesion=res["cohesion"], stability_ari=res["stability"],
                speedup_bound=res["dag"]["speedup_bound"], speedup_bound_before_refine=res["dag_raw"]["speedup_bound"], merged_before_refine=res["dag_raw"]["merged_groups"], refine=(None if res["refine"] is None else {k: v for k, v in res["refine"].items() if k != "moves"} | {"n_moves": len(res["refine"]["moves"])}), hubs=[h["component"] for h in res["hubs"]], n_levels=res["dag"]["n_levels"],
                merged_cycles=res["dag"]["merged_groups"], component_cycles=res["cycles"],
                classes={m: v["cls"] for m, v in res["classes"].items()},
                graph_report=res["dg"].report, selection=res["table"])
