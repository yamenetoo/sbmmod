<p align="center">
  <img src="assets/logo.svg" alt="sbmmod" width="560">
</p>

<p align="center">
  <b>Find the modules hidden in a monolithic C++ codebase — statistically — and turn them into a dependency DAG with a parallelism bound.</b>
</p>

<p align="center">
  <img alt="status" src="https://img.shields.io/badge/status-alpha%20(v0.1)-orange">
  <img alt="python" src="https://img.shields.io/badge/python-3.9%2B-blue">
  <img alt="tests" src="https://img.shields.io/badge/tests-12%20passing-brightgreen">
  <img alt="target" src="https://img.shields.io/badge/target-C%2B%2B%20%2B%20CMake-informational">
</p>

---

## What it does

`sbmmod` reads a C++ project (a GitHub URL or a local folder), builds a directed dependency graph between its
*components* (`foo.h` + `foo.cpp`), and fits a **directed degree-corrected stochastic block model (DC-SBM)** to find
modules. It then:

1. flags **shared files** (used by many modules) and moves them to a `common` module,
2. condenses the module graph into a **DAG** (cycles merged, levels, critical path),
3. reports a **work/span speedup bound** — how much parallelism the structure can allow at best,
4. generates a **modular CMake build** (one static library per module) and checks that it builds and
   behaves like the original.

Unlike heuristic clustering (Bunch, LIMBO, …), the partition comes from a probabilistic model, so every
component gets a **posterior** — you see not only *where* a file was placed but *how sure* the model is.

```mermaid
flowchart LR
    A[GitHub repo / folder] --> B[Extract graph<br/>#include · libclang · compile_commands]
    B --> C[DC-SBM fit<br/>spectral init + variational EM]
    C --> D[Select K<br/>ICL + parsimony]
    D --> E[Shared-file detection<br/>hubs → common module]
    E --> F[Module DAG<br/>SCC · levels · critical path]
    F --> G[Speedup bound]
    F --> H[Generate modular CMake]
    H --> I[Build both · compare output]
```

## Install

Linux or WSL (Windows Subsystem for Linux). Needs Python ≥ 3.9, `git`, `cmake`, and a C++ compiler (`ninja` is used when available).

```bash
git clone https://github.com/yamenetoo/sbmmod
cd sbmmod
python -m pip install -e ".[dev]"  # runtime dependencies + pytest
pip install libclang        # optional: symbol-level dependencies (--libclang)
pytest -q                   # 12 tests
```

## Quick start

```bash
# 1. get a project (GitHub 'owner/repo', a full URL, or a local path)
sbmmod fetch jbeder/yaml-cpp ./yaml-cpp

# 2. analyse: writes out/analysis.json and out/plan.json
sbmmod analyze ./yaml-cpp --out out --libclang --kmax 12

# 3. analyse + generate modular CMake + build both versions + compare
sbmmod run ./yaml-cpp --out out --exe app
```

A synthetic project with a **known ground truth** (3 clusters, a shared logger, an include cycle, a generated file)
is included for trying the tool end to end:

```bash
python examples/make_smoke_project.py /tmp/smoke_project
sbmmod run /tmp/smoke_project --out /tmp/out
```

### Colab

[Open the smoke example in Colab](https://colab.research.google.com/github/yamenetoo/sbmmod/blob/main/notebooks/sbmmod_smoke_colab.ipynb).

[`notebooks/sbmmod_smoke_colab.ipynb`](notebooks/sbmmod_smoke_colab.ipynb) runs the whole smoke example on Google Colab (Drive-backed, resumable) and saves tables, figures and the generated CMake to a Drive folder. For a private repo, add a Colab secret `GITHUB_TOKEN`.

### Run it on any GitHub project

```bash
sbmmod fetch gabime/spdlog ./spdlog            # any public 'owner/repo' (or a local folder)
sbmmod analyze ./spdlog --out out --libclang --kmax 12
```

In the Colab notebook set `GITHUB_PROJECT = 'owner/repo'` (cell 1). The tool needs a **CMake** project; it runs
`cmake` once to get `compile_commands.json`, so projects whose configure step needs missing dependencies or git
submodules (e.g. `leveldb` without googletest) end up with many unresolved includes — the report warns about it.

Tried so far: `jbeder/yaml-cpp` (80 components, builds modular), `fmtlib/fmt` (19 components, builds modular),
`gflags/gflags` (7 components — too small), `google/leveldb` (configure failed; 91 unresolved includes, stability ARI 0.17 — not usable).

### Outputs

| File | Content |
|---|---|
| `out/analysis.json` | selected K, cohesion, stability (ARI), speedup bound, cycles, hubs, graph-extraction report |
| `out/plan.json` | per component: module, posterior entropy `H`, margin `M`, `hub` / `shared_candidate` flags |
| `out/modular/CMakeLists.txt` | generated modular build (sources are **not** moved) |
| `out/verify.json` | build results and output-equivalence check |

### Useful options

| Option | Meaning |
|---|---|
| `--libclang` | add symbol-reference edges (more precise, slower) |
| `--kmin / --kmax` | range of module counts to try (a warning flag is set if K lands on `kmax`) |
| `--criterion icl|bic` | model-selection criterion |
| `--restarts` | number of VEM restarts per K |
| `--exe` | name of the executable used for the equivalence check |

## Make a program run faster (`sbmmod speedup`)

```bash
sbmmod speedup path/to/project --work out --exe app
```

Finds independent work in *any* function (not only `main`), times it on a real run, rewrites a copy to run it concurrently, and keeps the change only if the output is identical and the measured speedup is at least 1.05x. Measured: 1.76x on a program with hidden parallelism inside a function, 1.3-1.75x on a statistical pipeline (2 cores), and a clear "nothing to parallelise" on a dependent chain. Details, limits and what it refuses: [docs/results/speedup.md](docs/results/speedup.md).

## Explore the benchmark evidence

- [Benchmark results and interpretation](docs/results/README.md)
- [Incremental build measurements](docs/results/incremental.md)
- [Parallel execution experiments](docs/results/parallel.md)
- [Measured speedup experiments](docs/results/speedup.md)

The structural speedup bound is not a measured runtime improvement. Review the build and output checks before adopting generated changes.

## How it works

* **Graph.** Nodes are components. Edges come from `#include`, optionally from libclang symbol references.
  `compile_commands.json` is used when present and generated with `cmake` otherwise. Generated files and `main()`
  files are kept out of the partition; test and third-party folders are excluded by default.
* **Model.** `A_ij ~ Poisson(θᵢ^out θⱼ^in ω_{zᵢ zⱼ})`. Spectral initialisation, then mean-field variational EM
  with a closed-form M-step, `O(|E|K + nK²)` per iteration. The ELBO monotonicity is *tracked and reported*
  because the soft degree normalisation is an approximation.
* **K selection.** ICL/BIC with a **parsimony rule** (smallest K within 0.4 % of the best score), because
  raw ICL/BIC was found to over-select K (see Findings).
* **Shared files.** Posterior entropy cannot flag a sink that every module uses, so hubs are detected from the
  spread of *incoming* edges across source modules and moved to a `common` module.
* **DAG.** Strongly connected components are merged, a greedy refinement reduces back-edges within a likelihood
  budget, and the bound is `total work / critical-path work`.

## Findings from the first smoke runs

Measured on the synthetic project and on [yaml-cpp](https://github.com/jbeder/yaml-cpp) (80 partitioned components).
These are early results from one small project each — not a benchmark.

| | Synthetic | yaml-cpp |
|---|---|---|
| Recovered K / true K | 3 / 3 | 3 (libclang) — no ground truth |
| ARI vs. ground truth | ≈ 0.91 | n/a |
| Run-to-run stability (ARI) | 0.92 | ≈ 0.54–0.59 |
| Modular build succeeds | yes, output identical | yes (build-only check) |
| Speedup bound | 1.00 | 1.0 – 1.27 |

* On the synthetic data the model recovers the planted partition; on real code the partition is **much less stable**.
* **No build-time gain was observed**: with `ninja`, compilation is already parallel at file level
  (yaml-cpp: 20.6 s → 19.4 s with `-j1`, 10.9 s → 9.9 s with `-j2`; the two builds are not strictly like-for-like,
  so this is not a measured speedup). Plausible benefits of modularization lie in incremental rebuilds, test
  isolation and runtime task parallelism — none of which this version measures.
* Raw ICL/BIC chose the wrong K most of the time on easy synthetic data; the parsimony tolerance fixed that on
  the four settings tried, but it was tuned on the generator in this repo and needs validation on real projects.

## Status

**Implemented:** git fetch · graph extraction · DC-SBM VEM · K selection · stability · shared-file detection ·
DAG-aware refinement · module DAG & speedup bound · overlay CMake generation · build and output comparison ·
synthetic benchmark generator · ARI/NMI · tests.

**Not implemented yet:**

- moving files, rewriting includes, splitting headers (generation is currently *overlay*: sources stay in place)
- human-review gate and per-commit Git rollback
- function-level SBM for splitting shared files
- isolation of stateful modules for runtime parallelism; TSan/ASan runs; `ctest` integration
- build systems other than CMake; per-target compile flags (flags are currently merged globally)
- a constraint that makes the *model itself* produce a DAG (today it is repaired after the fit)

## Project layout

```
sbmmod/
  fetch/      git clone / local copy
  extract/    components, includes, libclang symbols, compile_commands, graph
  model/      spectral init, DC-SBM VEM, K selection, uncertainty, stability, DAG refinement
  classify/   concurrency tags, shared-file (hub) detection
  dag/        SCC condensation, levels, critical path, speedup bound
  generate/   modular CMake (overlay)
  verify/     build, run, output comparison, coupling/cohesion
  evalkit/    synthetic DC-SBM graphs, ARI / NMI
  pipeline.py cli.py
examples/make_smoke_project.py
tests/
assets/       logo
```

## Limitations to keep in mind

* The dependency graph is only as good as its edges: `#include` over-approximates, and in libclang mode code that
  lives inside headers is not attributed to the header's component.
* `#ifdef`-dependent edges are analysed under one configuration (flagged in the report, not unioned).
* Equivalence checking compares program output only; library-only projects get a build-only check.

## Citation

A paper describing the method is in preparation. Until it appears, please cite the repository:

```
@software{sbmmod,
  author = {Al-Mohamad, Mohamad Yamen},
  title  = {sbmmod: statistical modularization of C++ projects},
  year   = {2026},
  url    = {https://github.com/yamenetoo/sbmmod}
}
```

## License

No license has been chosen yet; until one is added, all rights are reserved by the author.

## Related source-code analysis tools

- [cppdep](https://github.com/yamenetoo/cppdep) — Dependency graphs, Markov runtime models and modularization.
- [CodeAnalyzer](https://github.com/yamenetoo/CodeAnalyzer) — C++ class scanning and timing experiments.
- [AEMT-OSCP](https://github.com/yamenetoo/AEMT-OSCP) — Proposed evolutionary modularization architecture.

If this software helps your research or teaching, consider starring the relevant repository and citing the applicable work.
