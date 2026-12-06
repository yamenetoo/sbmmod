# sbmmod — statistical modularization of C++ projects (v0.1, smoke-tested)

Directed degree-corrected SBM (Poisson, variational EM) -> modules -> module DAG ->
speedup bound -> generated CMake (one static library per module) -> build/run equivalence check.

## Install & run (Linux / WSL)
    pip install -e .            # numpy, scipy, networkx
    pip install libclang        # optional: symbol-level edges (--libclang)
    sbmmod fetch owner/repo ./src_repo            # git clone from GitHub (or local path)
    sbmmod analyze ./src_repo --out out --libclang  # analysis.json + plan.json
    sbmmod run ./src_repo --out out --exe app       # analyze + generate CMake + build both + compare
    python examples/make_smoke_project.py /tmp/smoke_project   # synthetic project with ground truth
    pytest -q

## What is implemented
fetch (git) · extract (components, #include, libclang refs, auto compile_commands via cmake,
generated-file/main detection, concurrency tags) · model (spectral init, DC-SBM VEM, BIC/ICL + parsimony,
H/M scores, stability) · hub detection (shared files -> common module) · DAG-aware refinement ·
module DAG (SCC merge, levels, critical path, work/span bound) · overlay CMake generation ·
build + output-equivalence check · synthetic generator + ARI/NMI · 12 tests.

## NOT implemented (honest list)
file moving / include rewriting / header splitting (generation is "overlay": sources stay in place) ·
human-review gate and per-commit git rollback · function-level SBM for shared files ·
runtime isolation of stateful modules · TSan/ASan runs · ctest integration · non-CMake build systems ·
per-target compile flags (flags are merged globally).

## Problems found by the smoke runs (see report)
1. Posterior entropy H/M cannot flag shared files (a sink used by all modules is placed with H=0) -> hub detector added.
2. Statistical partition can create module-level cycles -> merged -> speedup bound 1.0 -> greedy DAG-aware refinement added (partial).
3. No compile_commands.json -> 628 unresolved includes on yaml-cpp -> auto cmake configure + suffix matching.
4. Tests / third-party code / many main() pollute the graph -> default exclusions (heuristic).
5. Generated CMake used header dirs instead of real -I dirs -> take -I/-D from compile_commands.
6. libclang mode slow (31 s) and double-counted dependencies (K 3 -> 4) -> skip header subtrees, binary edge weights.
7. Raw BIC/ICL over-selects K (0% correct at K=2 on synthetic data) -> parsimony rule (0.4%), tuned on synthetic data only.
8. VEM ELBO non-monotone at larger K (up to 76 steps; soft normalisation approximation) -> counted and reported.
9. Real project (yaml-cpp): stability ARI ~0.55-0.59, cohesion 0.33-0.58 -> partitions are uncertain on real code.
10. No build-time gain: ninja already parallelises at file level; module-level bound was 1.0-1.27.
