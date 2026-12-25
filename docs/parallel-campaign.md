# Six parallel searches, separate decisions for each map

Only World's Edge showed a clear historical mean overlap gain, mostly from the terrain-first adjustment. It still lost five excellent calls. Keep all three existing defaults. These are previously studied archives, not blind matches.

## Locked comparison

| Map | Matches / calls | Mean IoU % before → after | Change in points (95% interval) | Severe misses | Excellent |
|---|---:|---:|---:|---:|---:|
| World's Edge | 108 / 314 | 52.04 → 53.18 | +1.14 [+0.36, +1.94] | 42 → 35 | 60 → 55 |
| Storm Point | 93 / 275 | 57.22 → 57.21 | −0.01 [−1.45, +1.30] | 29 → 29 | 72 → 71 |
| E-District | 15 / 32 | 51.91 → 51.21 | −0.70 [−3.20, +1.99] | 2 → 3 | 3 → 3 |

Overlap is predicted/observed disk intersection over union per call. Severe is below 20%; excellent is at least 80%. Intervals resample paired matches 5,000 times, not individual rings. No adjustment for multiple searches or archive reuse.

| Map | R3 before → after % | R4 | R5 |
|---|---:|---:|---:|
| World's Edge | 69.03 → 69.16 | 42.37 → 44.58 | 43.91 → 45.03 |
| Storm Point | 64.61 → 64.64 | 56.09 → 55.21 | 50.68 → 51.55 |
| E-District | 63.72 → 62.34 | 39.30 → 39.63 | 46.73 → 45.62 |

## Remove one component at a time

Each column is the change in mean overlap points against the same frozen control. No retuning after removal.

| Map | A | B | A alone | B alone | Together |
|---|---|---|---:|---:|---:|
| World's Edge | 95% mountain-clear proposal, 100% weight | Terrain-first 21% when forward pressure is low | +0.03 | +1.06 | +1.14 |
| Storm Point | 95% mountain-clear proposal, 96% weight | Terrain-first 50% after a pull below 90% travel | −0.76 | +0.51 | −0.01 |
| E-District | Extend 50% in sparse areas | Triangle 25% after a pull of at least 90% travel | −0.73 | −0.04 | −0.70 |

The clearance proposal picks the closest qualifying center from the control plus a four-distance, 360-bearing grid, falling back to the control if none qualify. Area uses a rounded disk radius. This is a proposal, **not** a final veto or evidence of a 95% game rule. Added mask tests do not remove terrain already in the control. Low pressure means fewer than 3/15 forward samples blocked. Sparse means nearest reference parent center at least 40 map pixels away. Combine active offsets by addition, dividing by total active weight if above one. Keep the control radius and constrain travel to parent containment.

## Six runner finalists

Each cell is the historical change in overlap points for the runner's development finalist. Runners exchange proposals, so these are not isolated feature effects. The runner with the best comparison score was not substituted for the locked winner.

| Runner | World's Edge | Storm Point | E-District |
|---|---:|---:|---:|
| Triangle and mesh history | +0.15 | −0.18 | +1.60 |
| Center masks | +0.94 | +0.46 | +1.61 |
| Mountain-clear area | +1.14 | −0.01 | −0.55 |
| Historical heat | +0.46 | −0.38 | +0.68 |
| Direction and distance | +0.14 | −0.45 | −0.70 |
| Predictor selection | +0.97 | −0.01 | +0.48 |

## Protocol

Six independent workers per map, three generations, 32 attempts per worker per generation. Seed 417 plus map and worker offsets. Each worker keeps its own history, varies weights and conditions, and tests combinations with other workers' leading single proposals. The third generation can refine successful pairs. 1,728 attempts, 1,700 distinct within-map rule specifications; different specifications can produce identical predictions.

Use the [selector study](selector-lab.md) objective and balance requirements on development, except require at least the larger of five changes or 5% of calls rounded down. Retain the control if nothing passes. Lock all maps before scoring comparisons. No frozen predictor weights changed.

- World's Edge and Storm Point: Hybrid V2, selected separately using 59 and 64 Public S31S1 matches respectively. Compare on later Public, ALGS and hand-collected matches.
- E-District: Terrain V4 already used S31S1. Select on 13 Public S31S2 matches; compare only on 15 hand-collected matches, including just five R5 calls. No invalid-zone layer. This split differs from the selector study.
- Exclude Broken Moon for lack of comparable archived paths. Check for shared match IDs and opening pairs across splits. The results motivate fresh paired checks, not deployment.
