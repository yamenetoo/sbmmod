# Run-time speedup: statpipe (measured)

`examples/make_stat_project.py` builds a small statistical C++ program (16 components): data generation, OLS fit, bootstrap standard errors, a Gibbs sampler and repeated 10-fold cross-validation. The stages are independent given the data and all modules are stateless.

`examples/parallelize_project.py` reads `main()` with libclang, builds the task graph (who uses whose result), measures every task, generates `main_par.cpp` that runs independent tasks with `std::async`, builds both programs from the sbmmod CMake overlay (same flags) and compares them over 5 alternating runs on this machine (2 cores).

| | value |
|---|---|
| work (sum of task times) | 7.24 s |
| span (longest dependency path = the bootstrap) | 3.72 s |
| bound with 2 cores | 1.95x |
| measured median, sequential | 6.80 s |
| measured median, parallel | 3.88 s |
| measured speedup | 1.75x |
| output identical to the sequential program | yes (all runs) |

Per-run seconds, sequential: 6.94 6.76 7.28 6.73 6.80; parallel: 3.84 3.74 3.92 4.16 3.88.

Limits, stated plainly
- The speedup comes from the task graph of `main()`, not from the stochastic block model: on these 16 components the SBM puts everything in one block (it has too few components to separate the three branches), so the module partition played no role here.
- Only 2 cores were available, so 2x is the ceiling; the longest task (bootstrap, 3.7 s of 7.2 s) caps the speedup at 1.95x even with unlimited cores.
- One synthetic program written for the purpose; real programs may not have this shape. Supported `main()` shape: `auto x = f(...);` declarations and call statements; anything that could write to a local variable through a reference or pointer is refused (`NotParallelizable`), and tasks that call stateful modules are chained in source order.
- Speedups of this kind need independent work of similar size; a pipeline of dependent stages gets 1.0x (this is what the real libraries tested earlier showed).
