# Measured incremental rebuild (not a potential)

`examples/measure_incremental.py` builds the project three ways (its own CMake, the sbmmod overlay, an overlay built from the developers' folders), then for a reproducible sample of edited files (half headers, half sources) touches the file, counts the compile steps `ninja -n` would run, rebuilds and times it.

Success rule, fixed before the runs (`sbmmod.verify.incremental.summarize`): against the **directory layout**, both the median rebuild time and the mean number of recompiled steps must be at least 10% lower, with paired Wilcoxon p < 0.05.

| project | edits | steps sbmmod | steps directory | median s sbmmod | median s directory | time ratio | p (time) | success |
|---|---|---|---|---|---|---|---|---|
| yaml-cpp | 16 | 2.625 | 2.625 | 1.10 | 1.16 | 0.95 | 0.13 | no |
| fmt | 11 | 0.45 | 0.45 | 0.016 | 0.015 | 1.09 | 0.64 | no |

Notes
- The recompiled steps are identical for the two partitions: the overlay keeps the sources and include directories where they are, so a changed header recompiles the same files whatever the module boundaries are. The overlay cannot reduce rebuild work by construction. A gain needs enforced interfaces (private headers not visible to other modules), which means moving files, not implemented.
- The project's own build is listed in the JSON files but is not comparable: it also builds tests and examples that the overlay leaves out.
- ninja could not be measured (it generates headers during the build, which the overlay does not reproduce); fmt stopped at 11 edits (only 3 sources and 8 headers in the sample).
- Verdict under the rule: the tool is not successful.
