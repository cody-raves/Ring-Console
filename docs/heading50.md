# Direction, distance and heading agreement

**Keep the frozen predictions.** All nine development targets improved angular error, but the selected headings averaged 49.12° error on comparison matches versus 48.85° frozen. The difference (+0.26°, paired 95% interval −2.20° to +2.64°) does not show a reliable improvement. Overlap dropped 0.71 percentage points. Combining the new headings with the [earlier distance rules](distance50.md) lost 2.12 points and produced 106 severe misses instead of 73.

## Comparison on 216 historical matches

Heading error is the absolute shortest turn from forecast to actual movement. Lower is better. One centered E-District R5 call has no measurable bearing; its position was left unchanged. Use 620 headings and all 621 circles for overlap (IoU), severe misses below 20% and excellent calls at or above 80%. Intervals below are paired 95% intervals for changes from control. Only the final three rows allow distance to vary.

| Rule | Error ° | Change ° | IoU % | Change interval pp | Severe | Excellent |
|---|---:|---:|---:|---|---:|---:|
| Frozen | 48.85 | 0.00 | 54.33 | 0.00 to 0.00 | 73 | 135 |
| Generation 10 | 50.77 | 1.91 | 52.59 | -2.88 to -0.65 | 84 | 122 |
| Generation 25 | 49.12 | 0.26 | 53.62 | -1.88 to +0.45 | 78 | 124 |
| Generation 50 | 49.12 | 0.26 | 53.62 | -1.88 to +0.45 | 78 | 124 |
| Angles | 52.67 | 3.82 | 52.41 | -2.97 to -0.91 | 85 | 117 |
| Mirror | 51.33 | 2.47 | 52.36 | -3.14 to -0.82 | 89 | 119 |
| Chain / path | 50.77 | 1.91 | 53.07 | -2.23 to -0.38 | 79 | 123 |
| Mountain | 48.89 | 0.03 | 54.24 | -0.32 to +0.11 | 73 | 134 |
| Directional history | 48.65 | -0.21 | 54.16 | -0.94 to +0.57 | 75 | 130 |
| Open space | 50.79 | 1.93 | 53.32 | -1.78 to -0.32 | 80 | 125 |
| Distance only | 48.85 | 0.00 | 52.29 | -2.56 to -1.54 | 100 | 128 |
| Joint | 49.12 | 0.26 | 52.21 | -3.51 to -0.77 | 106 | 129 |
| Agreement selection | 49.12 | 0.26 | 52.00 | -3.70 to -1.02 | 106 | 128 |

Every final direction rule was found by generation 23. Family rows use the leading standalone rule per target, retaining control if none qualifies. Directional history alone reduced angular error by 0.21° but also reduced overlap. The direction-only combination did not reproduce the development gains.

## By map and ring

WE = World's Edge, SP = Storm Point, ED = E-District. Negative angle changes and positive overlap changes are better. Joint uses the selected heading and full distance correction. Agreement selection is described below.

| Target | Headings | Frozen ° | Selected ° | Change ° | Interval ° | Direction IoU Δ pp | Joint Δ pp | Agreement Δ pp |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| WE R3 | 108 | 48.24 | 48.19 | -0.05 | -5.89 to +5.90 | -0.81 | -3.18 | -3.18 |
| WE R4 | 104 | 58.29 | 57.35 | -0.93 | -7.06 to +4.79 | -0.13 | -0.60 | -1.07 |
| WE R5 | 102 | 59.59 | 60.54 | +0.95 | -5.41 to +7.26 | +0.03 | -2.66 | -2.66 |
| SP R3 | 93 | 30.16 | 31.98 | +1.82 | -0.95 to +5.56 | -0.40 | -0.35 | -0.35 |
| SP R4 | 93 | 40.04 | 39.07 | -0.97 | -4.69 to +2.08 | -0.11 | -1.42 | -1.42 |
| SP R5 | 89 | 51.60 | 53.00 | +1.40 | -5.94 to +8.79 | -2.91 | -5.90 | -5.90 |
| ED R3 | 15 | 48.11 | 58.52 | +10.41 | -6.97 to +28.93 | -4.43 | -5.38 | -5.38 |
| ED R4 | 12 | 64.31 | 49.77 | -14.53 | -37.40 to +7.68 | +2.88 | +15.32 | +8.20 |
| ED R5 | 4 | 81.28 | 76.80 | -4.48 | -58.62 to +45.77 | -1.59 | -10.01 | -10.01 |

ED R4 gained 15.32 points of joint overlap, but there were only 12 calls and its directional interval spans zero. ED R5 lost 10.01 points of overlap across five calls. Do not promote individual comparison winners after seeing outcomes.

## Each standalone family: change in angular error (degrees)

| Target | Angles | Mirror | Chain | Mountain | History | Open space |
|---|---:|---:|---:|---:|---:|---:|
| WE R3 | +5.86 | +0.60 | +1.43 | -0.09 | -4.33 | +2.99 |
| WE R4 | +1.57 | -0.51 | +8.24 | 0.00 | -1.20 | -0.17 |
| WE R5 | +6.73 | +6.73 | +2.12 | 0.00 | +0.30 | +6.66 |
| SP R3 | +0.57 | +1.86 | +0.80 | +0.31 | +1.09 | +0.94 |
| SP R4 | 0.00 | +5.49 | +0.04 | 0.00 | -1.63 | -2.11 |
| SP R5 | +5.18 | -1.68 | -6.03 | 0.00 | +5.50 | +3.64 |
| ED R3 | +25.39 | +10.35 | +25.94 | 0.00 | +12.79 | 0.00 |
| ED R4 | -1.21 | +6.05 | -0.83 | 0.00 | -9.76 | 0.00 |
| ED R5 | +0.92 | +17.97 | +9.27 | 0.00 | -19.60 | 0.00 |

## Locked direction combinations

Each term is a proposed heading followed by a percent weight and activation condition. Add the shortest signed angular corrections from the control heading, dividing by the larger of one or total active fractional weight. The distance and radius remain fixed during direction search and evaluation.

| Target | Winning generation | Rule | Agreement selection |
|---|---:|---|---|
| WE R3 | 12 | relative30 76@pressure + reverse 75@bend | Full joint |
| WE R4 | 23 | half 14@straight + local60 100@bend | 45° / full |
| WE R5 | 17 | oldTurn 25@soft + relative120 100@sparse | Full joint |
| SP R3 | 14 | open60 26@pressure + relative60 70@soft | Full joint |
| SP R4 | 12 | open60 100@sparse + reverse 19@soft | Full joint |
| SP R5 | 5 | meanTurn 41@sparse + minusTip 59@alternating | Full joint |
| ED R3 | 11 | local30 100@clear + undo 100@tight | Full joint |
| ED R4 | 10 | change 65@switch + local60 90@tight | 45° / full |
| ED R5 | 23 | local30 100@soft + net 87@tight | Full joint |

- Angles rotate the last heading by half the last turn or the triangle tip angle, with either sign. Mirror includes continuation, reversal, reflection, repeating or undoing the turn.
- Chain uses the overall path from map center or its mean step direction. From R4 onward it also tests the previous turn, difference of turns and their arithmetic mean. R3 has only the opening path.
- Mountain searches one-degree bearings at fixed travel, balancing deviation against blocked endpoints and paths. Open space tests blocked shares within ±10°, 30° or 60°, sampled every 5°. It uses invalid zones alone or combined with mountains on WE/SP. ED has no verified invalid layer and uses mountains alone.
- Directional history takes a circular mean of earlier Public moves at the same stage and map, Gaussian weighted by distance to their parent centers (30, 60 or 120 map pixels). Local means absolute direction; relative means rotate historical moves to align previous headings. Keep control if total weight is below one or the vote cancels.
- Tight means the last move used at least 90% of available travel; soft means less. Switch means crossing that threshold. Bend is a turn of at least 90°, straight below it. Alternating means opposite turn signs. Sparse means nearest reference parent at least 40 pixels away. Pressure means at least three of 15 forward probes hit mountains; clear means fewer.

## Confidence and recombination

On development calls only, compare control, direction only, full joint, and applying 25%, 50% or 100% of the distance adjustment when the new and original headings agree within 10°, 25° or 45°. Outside the threshold keep the original distance with the new direction. Choose by the [balanced score](selector-lab.md). Seven targets chose full joint and two chose full distance within 45°. Agreement is not a calibrated probability. This selection averaged 52.00% overlap, below both full joint (52.21%) and control (54.33%).

## Protocol

- Six concurrent runners × 50 generations × 100 evaluations × nine targets = 270,000 evaluations. All 450 logs passed count checks. 259,327 distinct within-target specifications in total; different rules can make identical calls. Same seeded [search and match splits](triangle50.md). Rank only by smaller development angular error, requiring at least five changed measurable headings. No overlap criterion for direction selection.
- 408 development calls from 136 matches (405 measurable headings). WE and SP use frozen Hybrid V2 on 59 and 64 Public S31S1 development matches; ED uses frozen Terrain V4 with 13 S31S2 development matches. Comparison uses later Public and ALGS matches on WE/SP and hand-recorded matches across all three. No comparable Broken Moon sample.
- Lock all targets and agreement choices before scoring. Verify file hashes, unchanged travel and radius for direction-only predictions, and that changing target coordinates does not change development proposals. Equal weight per eligible call. Paired intervals resample whole matches 5,000 times, seed 417. These archives have been explored previously; intervals do not correct for repeated searches. No new blind evidence, retraining or deployment.
