# How useful would a better estimate of R5 be?

The export importer checks a category marker beneath each accepted R5.
A sample of five original PNGs per public split yielded intact marker cores
within two panel pixels of 150 of 233 public R5 split memberships. Overlap,
highlights and the strict core detector limit recall. No independent R6
labels established. All checks use 1355 px panel coordinates.

## Hindsight only

we_finish_precision substitutes the actual R5 center with a fixed radius
30.4 and adds a fixed offset over 16 equally spaced bearings. Means across
306 World’s Edge replays, in IoU percent. Not forecasts or upper bounds.

| Method | Baseline | Exact center | 15 px | 30 px | 60 px | 90 px |
|---|---:|---:|---:|---:|---:|---:|
| R3 move toward containment |71.82|75.64|75.72|75.54|74.18|71.40|
| R3 historical movement in R5 frame |71.82|69.75|69.27|68.05|64.10|59.54|
| R4 move toward containment |46.26|67.35|65.64|62.35|52.69|41.73|
| R4 historical movement in R5 frame |46.26|73.07|70.47|63.30|47.18|36.76|

## Measured inputs only

we_finish_predict estimates R5 from R2/R3, rotates historical moves to
the estimated bearing, then blends 25% or 100% (width 35 or 75).
The least damaging challenger on development (35, 25%) still lost there:
46.41 to 45.67. Hand 48.73 to 54.71 with 7/9 better and +5.34 points
excluding the best gain. S31 47.91 to 48.05 but hits fell 6 to 5. Mixed
46.26 to 46.08 with hits unchanged at 30 and severe misses 96 to 95.
No promotion; hand games are retrospective. No evidence that exact
generation order can be established from these geometry tests.
