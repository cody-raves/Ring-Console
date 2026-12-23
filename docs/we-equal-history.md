# Same-size World’s Edge training history

we_equal_history: three random 17-fold partitions, holding out 18 whole
paths per fold. Only observed parent centers determine which training rows
are nearest to the test batch (minimum distance to any of the 18).
Retrospective diagnostic: training can include later seasons. Not a live
predictor, blind test or replacement for the chronological benchmark.

| Phase | Random 144 | Farthest 144 | Nearest 144 | All 288 |
|---|---:|---:|---:|---:|
| R3 |72.29|61.02|73.66|73.41|
| R4 |46.37|35.01|48.29|48.23|
| R5 |44.41|36.44|47.65|47.61|

Mean circle IoU % over 306 paths, averaged across partitions. Removing
local coverage hurts; this does not imply similar gains from new data.
Near-only selected training depends on other queries, so do not deploy.

## Single-query test

we_local_ridge: use the global fit as prior, then estimate a separate
ridge correction at each grid node from historical examples weighted by
parent distance (95 px scale). Retain pinned downstream refinements.
Same hand / S31 / mixed inputs and eligible training banks as phase audit.

| Phase | Hand | S31 | Mixed | Mixed hits / severe |
|---|---|---|---|---|
| R3 |67.73 → 67.25|74.97 → 74.47|71.82 → 71.92|126/9 → 128/9|
| R4 |48.73 → 47.95|47.91 → 47.93|46.26 → 45.84|30/96 → 33/98|
| R5 |49.29 → 48.11|48.26 → 48.26|43.95 → 43.45|17/82 → 21/98|

Reject. No production change. Collecting more nearby examples and fitting
more coefficients from the same few examples are different interventions.
