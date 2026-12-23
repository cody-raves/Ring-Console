# World’s Edge: reverse generation experiment

This tests a model, not the game's implementation. The replay paths have
measured R1–R5, not linked R6 endpoints. Draw 24 perturbed starts per historical
R5, sample locally matched outward steps R5 → R4 → R3 → R2 → R1, enforce
containment, then weight paths on the two visible centers. The candidate adds
25% of the simulated movement estimate to 75% of the pinned forecast movement.
Same split controls as [the audit](we-phase-audit.md); single seed, exploratory.

| Target | Hand mean % | S31 mean % | Mixed mean % | Mixed ≥80 | Mixed <30 |
|---|---:|---:|---:|---:|---:|
| R3 |67.73 → 67.80|74.97 → 74.14|71.82 → 71.10|126 → 111|9 → 7|
| R4 |48.73 → 49.14|47.91 → 47.44|46.26 → 46.12|30 → 25|96 → 94|
| R5 |49.29 → 47.78|48.26 → 46.65|43.95 → 43.73|17 → 11|82 → 84|

R3 parent-only weighting had 114 hits and 6 severe misses. Local mean-shift
instead of averaging with both inputs yielded 71.25%, 112 hits and 13 severe.
No promotion. Reverse bridge (whole-path comparison) and R3 counterpull
gate also lost mixed mean. R4 extra prefix lost on ambiguous S31 cases;
R5 repeat-location weighting improved hand but lost S31.

Private replay: we_reverse_chain columns are pinned, parent-only blend/full,
two-center blend/full, two-center local mode blend. No future query circles
are used to construct or select paths.
