# Does Timmy-inspired geometry help select a whole sequence?

**No overall improvement.** Parallel projection helped R3 overlap on all three maps, but not R5 overall. Adding intersection geometry to R3 feasibility cost seven complete hits and 2.12 percentage points of mean overlap (paired 95% interval −4.17 to −0.11). Keep the existing selectors.

[Per-map and per-ring selection](timmy-pick.csv) · [Historical geometry by season and population](timmy-obs.csv) · [Scoring code](timmy_geometry.py) · [Feasibility control](future-space.md)

These are six explicit interpretations of [Timmy's explanation](https://www.youtube.com/watch?v=7FjdvPKGCpw&t=50s), not a verified reconstruction. The [marker discussion](https://www.youtube.com/watch?v=7FjdvPKGCpw&t=208s) leaves the original location uncertain. The clip is not a scored match.

## Frozen archive results

One path selected from the same 50 of 8,192 per match. Complete hit means all three predicted centers inside their corresponding observed rings. R3–5 columns are mean disk intersection-over-union (%). Deltas in percentage points use unrounded values against raw shortlist confidence.

| Rule | Changed / 193 | Hits | R3 | R4 | R5 | Mean | Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw confidence | 0 | 30 | 64.65 | 28.33 | 9.07 | 34.02 | — |
| Map edge | 110 | 21 | 64.08 | 25.04 | 7.20 | 32.11 | −1.91 |
| Equal length | 66 | 27 | 64.53 | 28.11 | 8.28 | 33.64 | −0.38 |
| Parallel | 66 | 29 | 65.48 | 28.05 | 8.47 | 34.00 | −0.02 |
| Tangent | 114 | 22 | 63.54 | 25.96 | 6.59 | 32.03 | −1.99 |
| Intersection | 105 | 23 | 63.56 | 26.17 | 6.87 | 32.20 | −1.82 |
| Intersection + feasibility | 104 | 24 | 63.83 | 26.19 | 6.95 | 32.32 | −1.69 |
| Feasibility only | 11 | 31 | 65.41 | 28.61 | 9.31 | 34.44 | +0.43 |
| Development choice | 38 | 29 | 64.53 | 26.90 | 8.63 | 33.35 | −0.67 |

Existing benchmarks: current with fallback 30 hits / 33.76%, hit-first 32 / 36.61%, repair 30 / 36.95%, independent recursive 35 / 36.65%. The experiment modifies raw confidence, not those comparators.

## Parallel projection: exploratory breakdown

| Slice | n | Hits raw → parallel | R3 IoU raw → parallel | Mean change pp [95%] |
|---|---:|---:|---:|---:|
| World's Edge | 93 | 10 → 13 | 68.13 → 68.32 | +0.61 [−1.25, 2.50] |
| Storm Point | 87 | 17 → 14 | 60.15 → 61.41 | −0.40 [−2.15, 1.25] |
| E-District | 13 | 3 → 2 | 69.96 → 72.36 | −1.95 [−12.05, 6.39] |
| Public S31 split 2 | 49 | 8 → 7 | 66.89 → 67.26 | −1.58 [−4.75, 1.16] |
| ALGS S30 | 144 | 22 → 22 | 63.89 → 64.87 | +0.51 [−1.01, 2.00] |
| Separate hand captures | 16 | 3 → 3 | 59.89 → 61.38 | −1.37 [−4.31, 1.04] |

World's Edge gained five and lost two complete hits, all in Pro League. Its ALGS overlap rose 1.34 pp but Public fell 2.05 pp. Do not promote a map-specific rule from this subgroup alone. A separate R3-only parallel bonus needs fresh evaluation; the table scores a whole-path reranker, not that proposed variant.

## Actual geometry versus rotated paths

Rotate the target and remaining centers about the previous center by 90°, 180° and 270°. Compare actual score to the mean of these controls. They preserve distances, not terrain legality or shortlist quality. Scores and differences in the observation CSV are multiplied by 100, **not** accuracy percentages. R3 parallel advantages were +11.61, +10.22, +5.57 and +9.66 in Public S30 split 1 through S31 split 2, and +8.81 in ALGS S30. Archive differences were +9.03 at R3, −0.78 at R4 and +2.99 at R5. The parallel measure treats opposite directions identically. Equal length is rotation-invariant, so that control is uninformative for length; use selection results instead.

## Definitions and safeguards

Use only observed R1–2 and proposed R3–5. For each next step divide displacement by the parent minus child radius to obtain q. The fixed axis runs from grid center (677.5,677.5) through R1.

1. Edge: project q toward the axis exit on the 1355-square grid, measured from the parent. This is not a coastline.
2. Equal: penalize absolute mismatch with the preceding step length capped at available movement. In 191/193 observed R3 transitions the cap binds or is met, so this mostly rewards maximum travel.
3. Parallel: penalize perpendicular distance from the line through the parent parallel to the fixed axis. Either sign is allowed; short steps can also score well.
4. Tangent: penalize distance to the tangent at maximum continuation on the reachable-center disk (normal = preceding step direction).
5. Intersection: penalize the Euclidean norm of the two line residuals, a soft compromise rather than requiring a reachable crossing.
6. Combined: add the prior R3 open-path fraction through R4 and R5 to intersection. Feasibility alone exactly reproduced prior locked indices.

Add 0.5 times each stage score to confidence scaled by within-list standard deviation. Independently search 750 settings/map on Public S31 split 1: six rules × five weights (0, ±0.25, ±0.75) at each stage. Maximize complete hits, then mean overlap, then minimize absolute weights. WE chose equal (0,0.25,0.75), SP combined (−0.25,0,0), ED parallel (−0.75,0.25,0). Verified candidate arrays and prior hashes; locked picks before validation scoring and replay-checked them. Local manifest SHA-256: fdaf217d73b786a4efc722b31f298bd2176a7b36da7a5c1660046a3b9727cbdd.

765 matches: Public S30 splits 1/2 (121/258 reference), Public S31 split 1 (177 development), archive (49 Public S31 split 2 + 112 Pro League + 32 Playoffs from ALGS S30 Y6 split 2), 16 separate hand captures. Reference and development are historical diagnostics only in the public tables. Map and population slices overlap. No E-District ALGS or Broken Moon comparison. Season and population vary together. Validation excluded from tuning but reused across research, not prospective. Paired match percentile bootstrap, 5,000 draws, seed 700, NA below ten, no multiple-testing correction. Only aggregate tables and scoring functions published.
