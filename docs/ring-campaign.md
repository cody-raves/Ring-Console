# Ring-specific search and repeatability check

**Keep the frozen defaults.** Across 621 historical calls from 216 matches, the primary search changed mean overlap by −0.005 points and the repeat by −0.057. Both reduced severe misses but lost more excellent predictions. World's Edge R3 is the strongest candidate for a fresh test, not a confirmed upgrade.

| Strategy | Mean IoU % | Center error (px) | Below 20% | At least 80% | 95% interval for change (pp) |
|---|---:|---:|---:|---:|---:|
| Frozen | 54.329 | 32.72 | 73 | 135 | — |
| Primary | 54.324 | 32.29 | 68 | 127 | −0.94 to +0.93 |
| Repeat | 54.272 | 32.27 | 69 | 125 | −0.95 to +0.85 |

## What held up?

Both searches agreed on the sign of all nine comparisons, but only two picked exactly the same rule. All 64 small weight perturbations preserved the sign of their respective result. This is sensitivity on the same matches, not independent replication. Only WE R3's primary interval excludes zero, barely, before accounting for nine comparisons.

| Map / target | Calls | Frozen IoU % | Primary IoU % | Change pp | Primary 95% interval | Repeat change pp | Severe / excellent counts, frozen → primary |
|---|---:|---:|---:|---:|---:|---:|---|
| WE R3 | 108 | 69.03 | 70.39 | +1.36 | +0.02 to +2.77 | +1.36 | 0/42 → 0/43 |
| WE R4 | 104 | 42.37 | 41.33 | -1.04 | -4.48 to +2.48 | -1.04 | 25/9 → 20/3 |
| WE R5 | 102 | 43.91 | 44.55 | +0.63 | -1.09 to +2.36 | +0.63 | 17/9 → 16/7 |
| SP R3 | 93 | 64.61 | 63.35 | -1.26 | -3.29 to +0.72 | -0.73 | 5/29 → 6/27 |
| SP R4 | 93 | 56.09 | 55.11 | -0.98 | -4.29 to +1.94 | -1.74 | 12/23 → 15/22 |
| SP R5 | 89 | 50.68 | 50.96 | +0.29 | -1.73 to +2.15 | +0.29 | 12/20 → 7/18 |
| ED R3 | 15 | 63.72 | 67.83 | +4.11 | -1.33 to +9.44 | +3.65 | 0/3 → 0/6 |
| ED R4 | 12 | 39.30 | 41.26 | +1.95 | -3.33 to +7.50 | +2.01 | 2/0 → 2/1 |
| ED R5 | 5 | 46.73 | 45.09 | -1.64 | -11.43 to +8.10 | -2.71 | 0/0 → 2/0 |

- **World's Edge (WE):** On R3, heat after a bend alone gained 1.23 points; the blend gained 1.36. On R4 that heat rule alone lost 1.56. The repeat rediscovered both the R3 gain and R4 loss.
- **Storm Point (SP):** On R4, terrain-first after strength switches alone gained 0.77. Adding the 95% mountain-clear proposal turned that into a 0.98 loss. On R5 the two searches found similar gains using different direction signals.
- **E-District (ED):** R3 looks promising but has only 15 calls. The mountain proposal alone moved no comparison centers, yet its active weight diluted the heat adjustment on hard pulls. Do not attribute the gain to mountain avoidance. R5 has only five calls.

## Locked development winners, not hindsight picks

Read each component as proposal weight in percent @ condition. Add active offsets from the frozen center; divide by the larger of one or the sum of active fractional weights, even for a zero offset. Keep radius fixed and limit travel to containment. A clearance percentage is a proposal threshold, not the blend weight or a game rule.

| Map / target | Primary A + B | Repeat A + B |
|---|---|---|
| WE R3 | stageHeat 100@bend + terrainFirst 12@clear | stageHeat 100@bend + terrainFirst 12@clear |
| WE R4 | stageHeat 100@bend + terrainFirst 19@tight | stageHeat 100@bend + terrainFirst 19@tight |
| WE R5 | both 75@soft + forward 22@all | forward 22@all + invalidOnly 75@soft |
| SP R3 | floor70 99@tight + forward 100@soft | floor70 100@all + forward 89@soft |
| SP R4 | floor95 98@all + terrainFirst 42@switch | floor95 98@all + reverse 25@switch |
| SP R5 | forward 29@switch + terrainFirst 56@bend | mesh 19@switch + terrainFirst 56@bend |
| ED R3 | mountains 100@tight + stageHeat 91@all | extend 62@sparse + stageHeat 61@all |
| ED R4 | GeoV1 41@tight + reverse 63@sparse | original 41@tight + reverse 69@sparse |
| ED R5 | extend 53@all + terrainFirst 44@steady | extend 49@all + terrainFirst 78@steady |

- **Conditions:** all = always; tight = last move used at least 90% of available travel; soft = less; switch/steady = crossed/did not cross that threshold over the last two moves. Bend = last turn at least 90°, using map center as the starting point for R3. Clear = fewer than three of 15 forward samples blocked. Sparse = nearest historical parent center at least 40 map pixels away.
- **Proposals:** stageHeat = same-stage historical center estimate; terrainFirst = terrain-weighted motion; both = avoid mountain and invalid centers; invalidOnly or mountains = single center mask. Floor70/95 seeks at least 70/95% mountain-clear area. Forward/reverse follows/opposes the last heading at control travel distance; extend uses full travel along the control heading. Triangle uses recent geometry; mesh adds earlier triangles. GeoV1 and original are archived predictor alternatives.

## Remove or perturb one component

Changes vs frozen in percentage points. A and B refer to the primary order above. Ranges cover feasible one-weight-at-a-time changes of ±2 points within 1–100, without refitting. They are not confidence intervals.

| Map / target | A alone | B alone | Primary nearby | Repeat nearby |
|---|---:|---:|---|---|
| WE R3 | +1.23 | +0.36 | +1.31 to +1.38 | +1.31 to +1.38 |
| WE R4 | -1.56 | +0.49 | -1.07 to -0.95 | -1.07 to -0.95 |
| WE R5 | +0.27 | +0.47 | +0.59 to +0.67 | +0.59 to +0.67 |
| SP R3 | -1.05 | -0.22 | -1.23 to -1.23 | -0.73 to -0.70 |
| SP R4 | -1.74 | +0.77 | -1.02 to -0.94 | -1.78 to -1.71 |
| SP R5 | +1.04 | +0.33 | +0.21 to +0.36 | +0.22 to +0.36 |
| ED R3 | 0.00 | +0.23 | +4.10 to +4.12 | +3.48 to +3.80 |
| ED R4 | +1.42 | +0.53 | +1.93 to +1.97 | +1.98 to +2.02 |
| ED R5 | -0.46 | -0.24 | -1.70 to -1.59 | -2.82 to -2.60 |

## All six primary runner finalists

Change vs frozen in points. Each runner can borrow a second component from a peer, so columns are not isolated feature effects. Comparison leaders were not substituted for development winners.

| Map / target | History | Masks | Area | Heat | Motion | Selector |
|---|---:|---:|---:|---:|---:|---:|
| WE R3 | +1.39 | -0.03 | +0.56 | +1.36 | +0.03 | +1.36 |
| WE R4 | -1.42 | +0.37 | -0.46 | -1.04 | -1.46 | -1.04 |
| WE R5 | +0.59 | +0.63 | +0.34 | +0.83 | +0.63 | +1.15 |
| SP R3 | -0.42 | -0.81 | -1.26 | -0.50 | -0.71 | -0.56 |
| SP R4 | -1.38 | -1.73 | -1.00 | -0.93 | -1.82 | -0.98 |
| SP R5 | +0.24 | +0.07 | -0.04 | +0.05 | +0.29 | +0.24 |
| ED R3 | +4.90 | +4.11 | +3.42 | -2.60 | +3.45 | +5.16 |
| ED R4 | -10.31 | -10.17 | -8.78 | -10.58 | +1.95 | -9.67 |
| ED R5 | -1.45 | -1.40 | -1.88 | +0.02 | -2.35 | -1.64 |

## Protocol

Same [frozen controls, splits and eligibility](parallel-campaign.md) as the map campaign, now selecting independently for each target. WE and SP use 59 and 64 Public development matches, respectively, then later Public, ALGS and hand-recorded comparisons. ED uses 13 later Public development matches and 15 hand-recorded comparison matches, no invalid mask. Broken Moon lacks comparable paths. Only R3–R5 have matched inputs here.

Two searches × nine cells × ten generations × six concurrent runners × 48 attempts = **51,840 attempts**. Summing distinct rule specifications within cells gives 25,138 primary and 25,169 repeat; different rules may yield identical calls. Initial weights 10/25/50/75/100 vs 12/27/52/77/98. Seeds 417 vs 418 plus 100 per cell in table order and runner index. Adjacent seeds overlap across runners. After initial proposals, vary weights, combine leading singles across runners and explore new settings. Rank by the [balanced objective](selector-lab.md), requiring at least five changed development calls per cell.

Both sets of finalists and weight checks were saved before comparison. Equal weight per call. Intervals use 5,000 paired whole-match bootstrap draws, seed 417. The archives have been studied repeatedly; intervals do not correct for selection, multiple comparisons or archive reuse. No training, production changes or fresh blind calls.
