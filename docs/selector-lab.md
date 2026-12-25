# Can historical hotspots improve the next ring call?

A small terrain and triangle adjustment improved average overlap by **0.61 percentage points** across 660 historical calls. A fixed nudge toward common centers helped R3 on all three maps but hurt R5 on Storm Point and E-District. Keep the adjustment as a challenger; do not apply a blanket hotspot preference. No predictor was retrained or changed.

## Comparison on 229 separate matches

Overlap is circle intersection divided by union (IoU), averaged per reveal. Center distance uses the 1,355-pixel map. Severe means IoU below 20%; excellent means at least 80%. Intervals are paired 95% bootstrap intervals for the overlap change in percentage points, resampling whole matches 5,000 times (seed 417).

| Rule | Mean IoU | Center error | Severe | Excellent | Better / worse / tied vs control | Change interval |
|---|---:|---:|---:|---:|---:|---:|
| Frozen control | 54.11% | 32.94 px | 75 | 137 | — | — |
| Selected blend | 54.72% | 31.98 px | 67 | 136 | 419 / 241 / 0 | +0.31 to +0.90 |
| Same-stage heat, 25% | 53.88% | 32.02 px | 70 | 103 | 318 / 263 / 79 | −0.92 to +0.44 |
| R5 heat, 25% | 53.52% | 32.51 px | 71 | 93 | 294 / 257 / 109 | −1.30 to +0.08 |

The selected blend traded one excellent call for eight fewer severe misses in aggregate. Heat reduced average center error but lost many excellent calls. A smaller distance in pixels can matter more on a small late ring than on a large early ring.

| Slice | Calls | Control IoU % | Selected % | Same-stage heat % | R5 heat % |
|---|---:|---:|---:|---:|---:|
| Later Public S31S2 | 147 | 52.59 | 53.21 | 52.65 | 52.28 |
| ALGS PL / Playoffs | 432 | 54.85 | 55.41 | 54.24 | 53.90 |
| Hand-collected | 81 | 52.94 | 53.82 | 54.16 | 53.77 |
| World's Edge | 314 | 52.04 | 53.01 | 52.87 | 52.48 |
| Storm Point | 275 | 57.22 | 57.48 | 55.50 | 55.36 |
| E-District | 71 | 51.21 | 51.63 | 52.03 | 51.00 |
| R3 | 229 | 66.62 | 66.96 | 67.58 | 66.47 |
| R4 | 222 | 47.65 | 48.58 | 47.27 | 47.36 |
| R5 | 209 | 47.27 | 47.84 | 45.88 | 45.88 |

## How the heatmaps were tested

For each map, use earlier Public centers at the target stage or always R5. R5 is the last recorded stage, not a verified final closure. Weight centers by a Gaussian around the current ring center (45 px standard deviation). If total weight is below one, keep the control. Otherwise constrain the weighted center to keep the predicted disk inside its parent and move the control center 25% toward it. Radius stays fixed. These comparisons are against the control, not stacked on the selected blend.

| Same-stage heat vs control, pp (calls) | R3 | R4 | R5 |
|---|---:|---:|---:|
| World's Edge | +0.85 (108) | +1.08 (104) | +0.57 (102) |
| Storm Point | +0.32 (93) | −2.56 (93) | −2.97 (89) |
| E-District | +3.56 (28) | +1.68 (25) | −4.62 (18) |

Differences use displayed means. The R3 pattern is exploratory, especially on E-District. Test R3-only heat on new matches before adopting it.

## Selection and limits

- Development: 123 S31S1 Public matches on World's Edge and Storm Point, 369 calls. Frozen control: Hybrid V2 on those maps, Terrain V4 on E-District for comparison. No Broken Moon cohort or E-District ALGS sample here.
- Earlier Public reference banks: S30 for development and ALGS; through S31S1 for later Public and hand matches (211 World's Edge, 194 Storm Point, 151 E-District). Checked match IDs within map and opening pairs rounded to 0.001 px for separation between development and comparison. Rechecked all six archived forecasts per comparison call against stored overlap.
- Parallel search: 490 combinations of seven alternatives (original, triangle, mesh, terrain-first, Geo V1 and two heat rules), 14 conditions and five weights (10/25/50/75/100%). Conditions included stage, pull strength and change, bend, terrain pressure, mask status and sparse history. Then 117 nearby weights and 120 pairs. Some settings make identical calls or never activate.
- Require at least 20 changes, higher mean IoU, no worse mean center distance, no more severe misses and no fewer excellent calls on development. Rank by mean IoU + 0.25 × (excellent rate − severe rate) − 0.05 × mean distance in actual radii, using fractions. 53 of 727 settings passed including an improvement in this score. Development overlap rose from 52.98% to 53.70%.
- Locked before comparison: blend 10% terrain-first with 90% control. For R4/R5 when the last two moves fall on opposite sides of 90% of available travel (at least 90% vs below), average that proposal with a second proposal of 29% triangle mesh and 71% control. Blend center and radius. This tests the combination, not whether the mesh independently caused the gain.
- These archives have been explored before. ALGS is a transfer check, not a chronological holdout. Intervals describe sampling variation, not search bias or future performance. No fresh blind predictions were used.
