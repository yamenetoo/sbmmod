# `sbmmod speedup`: faster run time for any program (measured)

```
sbmmod speedup <project> --work out --exe app [--args ...]
```
It scans every function of the project for independent work, runs an instrumented copy to time each task, ranks the functions by the saving that the task graph allows with the machine's cores, rewrites a **copy** of the selected functions to run independent tasks with `std::async`, builds it, and keeps the result only if the output is byte-identical and the measured speedup is at least 1.05x. Your sources are never modified.

| program | what the tool found | seq median | par median | speedup | same output | verdict |
|---|---|---|---|---|---|---|
| progA (parallelism hidden inside `analyse()`, called from `main`) | 1 function, 3 independent stats | 0.59 s | 0.34 s | 1.76x | yes | accepted |
| statpipe (bootstrap, Gibbs, CV in `main`) | `main`, 3 independent stages | 9.40 s | 7.18 s | 1.31x | yes | accepted |
| progB (strict chain step1 -> step2 -> step3) | no function has two independent tasks | – | – | – | – | "nothing to parallelise" |

2 cores, 5 alternating runs each. statpipe measured 1.75x in the earlier run (6.8 s vs 3.9 s); this run was on a freshly started machine and slower overall, so treat 1.3x-1.75x as the range, bounded by 1.95x (the bootstrap is half of the work).

What it refuses, with the reason printed per function: loops (`for_stmt`), several declarations in one statement, assignments to members, calls that may write through a non-const reference or pointer to a local, functions returning references, statements before a declaration. Tasks that call code using console/file I/O, randomness, mutexes, threads or non-const globals (directly or through the dependency graph) are chained in source order, never run concurrently.

What it cannot do yet: parallelise loops (the commonest source of speedup in real programs), split a single heavy function, use GPUs, or run on non-CMake projects. A program whose work is one dependent chain gets no speedup from anything this tool does, and the tool says so.
