# Evaluation on real C++/C projects (2026-12-06)

Settings: default options, kmax 10-12, libclang on, seed 0. `orig` = mean fraction of sources recompiled per edited file (all headers propagate); `sbmmod`, `dir`, `rand` = same measure if module boundaries are enforced (a header included from another module stays public, otherwise an edit stays inside its module). It is a potential, not a measured build time.

| project | files | sources | components | K | stability ARI | cohesion | speedup bound | unresolved includes | orig | sbmmod | dir | random |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CLI11 | 30 | 0 | 30 | 2 | 0.52 | 0.75 | 1.00 | 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| benchmark | 42 | 21 | 29 | 2 | 0.40 | 1.00 | 1.00 | 73 | 0.166 | 0.166 | 0.142 | 0.166 |
| curl | 486 | 237 | 281 | 5 | 0.26 | 0.47 | 1.00 | 1 | 0.098 | 0.076 | 0.079 | 0.093 |
| fmt | 19 | 3 | 16 | 3 | 0.64 | 0.13 | 1.00 | 0 | 0.140 | 0.140 | 0.140 | 0.137 |
| jsoncpp | 18 | 5 | 16 | 2 | 0.50 | 1.00 | 1.00 | 1 | 0.100 | 0.100 | 0.090 | 0.100 |
| libgit2 | 493 | 211 | 353 | 9 | 0.36 | 0.42 | 1.00 | 316 | 0.122 | 0.121 | 0.116 | 0.121 |
| ninja | 75 | 32 | 46 | 6 | 0.16 | 0.52 | 1.00 | 4 | 0.138 | 0.131 | 0.135 | 0.137 |
| spdlog | 117 | 7 | 114 | 2 | 1.00 | 1.00 | 1.72 | 0 | 0.011 | 0.011 | 0.011 | 0.011 |

pugixml: only 2 partitionable components (rejected). CLI11 and spdlog are mostly header-only, so the rebuild measure is uninformative there.

Reading: stability is low on the larger projects (ARI 0.16-0.36 on ninja, curl, libgit2), the speedup bound is 1.0 everywhere except spdlog, and the rebuild potential of the sbmmod partition is about the same as the directory layout (curl 0.076 vs 0.079, libgit2 0.121 vs 0.116, ninja 0.131 vs 0.135). No advantage over the developers' own layout is shown.
