# World’s Edge: train the movement field against overlap

we_overlap_fit.py uses the existing historical features but fits their joint
weights against smoothed equal-radius IoU before downstream refinement. Each
historical example excludes its own target from the feature calculation.
Regularize toward the pinned ridge fit, clip movement to legal reach and
verify the analytic gradient numerically. The replay metric still uses
the actual measured circles. Private, single-process test only.

| Full refit | Hand mean % | S31 mean % | Mixed mean % | Mixed hits / severe |
|---|---|---|---|---|
| R3 |67.73 → 67.36|74.97 → 74.54|71.82 → 71.86|126/9 → 125/11|
| R4 |48.73 → 51.01|47.91 → 48.17|46.26 → 45.58|30/96 → 35/104|
| R5 |49.29 → 43.49|48.26 → 48.45|43.95 → 43.37|17/82 → 23/89|

Reject. The quarter blend also lost S31 R3 hits (38 to 37) and mixed
R4/R5 mean. With evaluate(t,split,aligned=True), use the grid's synthetic
radial query for each held-out training row while leaving historical
neighbors untouched. Full aligned R3 lost on hand and S31 split 1;
latest 20 rose 79.09 to 79.38 but hits fell 13 to 12. Aligned R4
improved S31 split 1 from 46.59 to 48.31 yet lost on split 2 from
51.81 to 47.72. R5 hand fell to 42.51. Stop aligned variant at
current-cohort screen; no mixed claim. No live changes.
