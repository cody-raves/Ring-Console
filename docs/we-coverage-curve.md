# Fixed-cohort history size and coverage

Private replay: we_coverage_curve. Six nested random subsets per split
and separate farthest-first parent coverage subsets, retaining the Public
and tournament proportions to rounding. Same measured test inputs and
pinned research profile per phase, no recursive predictions. Scores are
mean circle IoU %. S31 n=79, hand n=9/9/6. Resampling does not add games.

| Phase | Random 25% | Coverage 25% | Random 50% | Coverage 50% | Full |
|---|---:|---:|---:|---:|---:|
| S31 R3 |69.91|70.19|73.06|72.29|74.97|
| S31 R4 |43.21|44.34|45.29|44.37|47.91|
| S31 R5 |41.54|38.69|43.47|47.53|48.26|
| Hand R3 |61.01|66.39|65.21|66.07|67.73|
| Hand R4 |50.33|47.03|50.39|50.90|48.73|
| Hand R5 |45.59|45.90|50.10|43.93|49.29|

Full beat random half in all six S31 runs per phase. Coverage sampling
did not beat full on S31. These are data removal effects, not new model
gains or an extrapolation to a larger sample. Retain rare and repeated
regions; no evidence for dropping half the data.

## Combining subsets

we_bagged: three complementary half-bank pairs; blend 25% of the
coordinate median (clipped to legal travel) into the full forecast.
Seed 641, same splits as the phase audit. Reject: all three S31 means
dropped (74.83, 47.75, 47.69). Mixed 306 R3 71.82 → 71.76 (126 → 122
hits, 9 → 8 severe), R4 46.26 → 45.84 (30 → 29 hits, 96 → 90 severe),
R5 43.95 → 43.86 (17 → 14 hits, 82 unchanged severe). Hand means
67.38, 49.78, 49.55. No production change.
