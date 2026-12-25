# Fifty generations per map and ring

**Keep the frozen predictors.** Mean overlap improved by 3.68 percentage points on development calls but just 0.006 points on separate historical comparison calls. The 50-generation strategy improved 232 calls, worsened 169 and tied 220. It prevented five severe misses in aggregate but lost eight excellent calls. Its balanced score was slightly lower (0.53997 vs 0.54075).

The clearest candidate for new blind matches remains **World's Edge R3**: same-stage heat after a bend plus a small terrain adjustment when the forward sector is clear. It gained 1.36 points across 108 comparison calls. Its unadjusted interval barely clears zero; this is not proof after so many searches.

## Did running longer help?

Each row combines nine independent development leaders at a fixed checkpoint. All were locked before comparison. Overlap is intersection over union (IoU), averaged equally per reveal. Severe is below 20%; excellent is at least 80%. Center distance uses the 1,355-pixel map.

| Generation | Development IoU % | Comparison IoU % | Change pp | 95% interval pp | Center error px | Severe | Excellent |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control | 52.75 | 54.329 | 0.00 | 0.00 to 0.00 | 32.72 | 73 | 135 |
| 10 | 56.47 | 53.959 | -0.37 | -1.40 to +0.64 | 32.76 | 75 | 125 |
| 25 | 56.43 | 54.332 | +0.00 | -0.93 to +0.93 | 32.28 | 68 | 127 |
| 50 | 56.43 | 54.335 | +0.01 | -0.92 to +0.94 | 32.28 | 68 | 127 |

Generation 25 to 50 added just 0.003 comparison points. Eight of nine final choices were found by generation 25. The last was Storm Point R4 at generation 28. Much of the apparent rebound from generation 10 came from E-District R4, with only 12 comparison calls. The search optimizes a balanced score, not mean IoU alone.

## Results on separate matches

All changes are percentage points vs the frozen control. WE = World's Edge, SP = Storm Point, ED = E-District.

| Target | Calls | Development change | Frozen % | Selected % | Comparison change | 95% interval | Severe | Excellent |
|---|---:|---:|---:|---:|---:|---|---|---|
| WE R3 | 108 | +1.69 | 69.03 | 70.39 | +1.36 | +0.02 to +2.77 | 0 → 0 | 42 → 43 |
| WE R4 | 104 | +2.26 | 42.37 | 41.33 | -1.04 | -4.48 to +2.48 | 25 → 20 | 9 → 3 |
| WE R5 | 102 | +2.85 | 43.91 | 44.55 | +0.63 | -1.09 to +2.36 | 17 → 16 | 9 → 7 |
| SP R3 | 93 | +3.83 | 64.61 | 63.43 | -1.18 | -3.19 to +0.78 | 5 → 6 | 29 → 27 |
| SP R4 | 93 | +5.31 | 56.09 | 55.20 | -0.89 | -4.46 to +2.26 | 12 → 15 | 23 → 23 |
| SP R5 | 89 | +3.66 | 50.68 | 50.96 | +0.29 | -1.73 to +2.15 | 12 → 7 | 20 → 18 |
| ED R3 | 15 | +7.85 | 63.72 | 66.97 | +3.25 | -1.95 to +8.03 | 0 → 0 | 3 → 5 |
| ED R4 | 12 | +5.43 | 39.30 | 41.60 | +2.30 | -3.18 to +7.97 | 2 → 2 | 0 → 1 |
| ED R5 | 5 | +8.40 | 46.73 | 45.01 | -1.73 | -11.36 to +7.89 | 0 → 2 | 0 → 0 |

The same five targets gained and four lost as in the [earlier repeatability study](ring-campaign.md). This is consistency on reused data. Switching back to control only for losing rows would select on the comparison results, so that is not the reported strategy.

## Combinations selected on development data

Read each component as proposal, percentage weight and activation condition. The last three columns are comparison changes vs control, not selection criteria.

| Target | Winning generation | A + B | Gen 10 | Gen 25 | Gen 50 |
|---|---:|---|---:|---:|---:|
| WE R3 | 4 | stageHeat 100@bend + terrainFirst 12@clear | +1.36 | +1.36 | +1.36 |
| WE R4 | 5 | stageHeat 100@bend + terrainFirst 19@tight | -1.04 | -1.04 | -1.04 |
| WE R5 | 6 | both 75@soft + forward 22@all | +0.63 | +0.63 | +0.63 |
| SP R3 | 19 | floor70 100@pressure + forward 100@soft | -1.21 | -1.18 | -1.18 |
| SP R4 | 28 | floor95 97@all + terrainFirst 64@soft | -0.91 | -0.91 | -0.89 |
| SP R5 | 24 | forward 29@switch + terrainFirst 56@bend | +0.10 | +0.29 | +0.29 |
| ED R3 | 15 | floor95 100@tight + stageHeat 63@all | +3.26 | +3.25 | +3.25 |
| ED R4 | 21 | GeoV1 41@tight + reverse 100@sparse | -15.40 | +2.30 | +2.30 |
| ED R5 | 11 | extend 53@all + terrainFirst 47@steady | -1.70 | -1.73 | -1.73 |

- Tight means at least 90% of available travel; soft means less. Switch and steady describe crossing or remaining on the same side of that threshold. Bend means a turn of at least 90°. Pressure means at least three of 15 forward probes hit mountains; clear means fewer. Sparse means the nearest reference parent center is at least 40 map pixels away.
- StageHeat uses historical centers for that ring. TerrainFirst weights motion by terrain. Both checks mountain and invalid centers. Floor70/95 proposes the closest sampled center meeting that percentage of mountain-clear area, with control fallback. It is not a hard rule on the final disk. GeoV1 is an archived alternative. Forward and reverse use the last heading or its opposite at control travel distance. Extend uses full travel along the control heading.
- Sum active weighted center offsets from control, dividing by the larger of one and total active fractional weight. Keep radius fixed and constrain containment. A zero offset can still dilute another component.

## What did each part contribute?

No retuning. A and B follow the order above. The last column shows the range of comparison changes when one weight moves by two points at a time, where feasible. These ranges are not confidence intervals.

| Target | A alone | B alone | Nearby weights |
|---|---:|---:|---:|
| WE R3 | +1.23 | +0.36 | +1.31 to +1.38 |
| WE R4 | -1.56 | +0.49 | -1.07 to -0.95 |
| WE R5 | +0.27 | +0.47 | +0.59 to +0.67 |
| SP R3 | -1.06 | -0.22 | -1.15 to -1.15 |
| SP R4 | -1.72 | +0.33 | -0.92 to -0.86 |
| SP R5 | +1.04 | +0.33 | +0.21 to +0.36 |
| ED R3 | -1.81 | +3.78 | +3.19 to +3.30 |
| ED R4 | +1.42 | +0.87 | +2.28 to +2.32 |
| ED R5 | -0.46 | -0.26 | -1.84 to -1.67 |

On WE R4, heat alone lost 1.56 points while the terrain adjustment alone gained 0.49. On SP R4 the clearance proposal alone lost 1.72 while the terrain adjustment alone gained 0.33. These are leads for future tests, not replacements chosen after scoring.

## All six runner finalists

Comparison changes in points. Runners share proposals, so these columns do not isolate individual effects. No substitutions based on these scores.

| Target | Triangle history | Masks | Area | Heat | Motion | Selector |
|---|---:|---:|---:|---:|---:|---:|
| WE R3 | +1.39 | -0.08 | +0.57 | +1.36 | +0.03 | +1.36 |
| WE R4 | -1.42 | -0.99 | -1.42 | -1.04 | -1.46 | -1.04 |
| WE R5 | +0.39 | +0.63 | +0.34 | +0.92 | +0.63 | +1.39 |
| SP R3 | -0.46 | -0.85 | -1.18 | +0.04 | -0.74 | +0.21 |
| SP R4 | -1.38 | -1.75 | -1.00 | -0.93 | -1.75 | -0.89 |
| SP R5 | +0.10 | +0.72 | +0.72 | +0.05 | +0.29 | +0.18 |
| ED R3 | +4.10 | +4.09 | +3.25 | +3.43 | +3.26 | +2.79 |
| ED R4 | -18.06 | -18.15 | -17.99 | -15.54 | +2.30 | -17.60 |
| ED R5 | -1.45 | -1.31 | -1.59 | +0.00 | -1.60 | -1.73 |

## Audit and limits

- Nine targets × 50 generations × six concurrent runners × 100 evaluations = **270,000 evaluations**. All 450 generation logs passed per-runner counts. Summing distinct rule specifications within each target gives 269,387. Different settings can yield identical predictions. No early stopping.
- Same [map splits and controls](parallel-campaign.md): 408 development calls from 136 matches. WE and SP use Hybrid V2 with 59 and 64 Public S31S1 matches for selection. ED uses Terrain V4 with 13 Public S31S2 matches for selection and no invalid mask. Comparison: 621 calls from 216 other matches, including later Public and ALGS for WE/SP and hand captures for all three. ED has only 15 comparison matches. Broken Moon lacks comparable paths.
- Split checks cover match IDs and opening rings within map. The runners received only development cases. Both stages use historical reference banks. No comparison score was used to advance a rule. All finalists, checkpoints and sensitivity rules were recorded before scoring; file hashes were checked. No retraining, deployment or use of new blind matches.
- Seeds 417 + 100 times zero-based target index in table order + runner index. Start at 10/25/50/75/100% weights, vary leading settings, combine peers' proposals, explore additional weights and pairs. Require five or more changes, improved development IoU and [balanced score](selector-lab.md), no higher mean center error or severe count and no fewer excellent calls. Otherwise retain control.
- Paired 95% intervals resample whole matches 5,000 times (seed 417). They do not account for multiple searches, archive reuse or selection bias. These are historical comparisons, not prospective performance estimates.
