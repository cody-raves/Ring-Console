# Stage-specific terrain sweep: historical replay

**Decision: do not deploy.** Terrain-first raised mean circle overlap from 42.27% to 44.00%, but never predicted a hard pull in 660 comparisons. There were 323 actual hard pulls. Averaging directions shortened the forecast, even when individual candidates traveled the full distance. The gain over the original was +1.73 percentage points (95% match bootstrap −0.16 to +3.67), versus +1.61 points over correcting afterward (+1.15 to +2.06). Only +0.03 points separated terrain-first from the original in hand captures.

| Subset | Calls | Original IoU % | Correct after % | Terrain first % |
| --- | ---: | ---: | ---: | ---: |
| Later public | 147 | 40.37 | 42.23 | 43.41 |
| Tournament | 432 | 42.04 | 41.75 | 43.65 |
| Hand | 81 | 46.94 | 46.12 | 46.97 |
| World's Edge | 314 | 42.02 | 43.16 | 44.19 |
| Storm Point | 275 | 43.57 | 40.28 | 42.63 |
| E-District | 71 | 38.35 | 47.23 | 48.48 |
| R3 | 229 | 52.33 | 51.65 | 54.62 |
| R4 | 222 | 36.80 | 37.18 | 38.39 |
| R5 | 209 | 37.06 | 37.79 | 38.33 |

These are different slices of the same 660 reveals. Hand-only terrain-first vs original: WE 47.00 vs 48.42 (35), SP 39.03 vs 55.66 (14), ED 50.41 vs 41.51 (32). The ED improvement was also present on later public paths, but frozen Terrain V4 did better on both ED sets. Intervals resample whole matches 5,000 times, retaining all available stages, without adjustment for previous archive exploration.

## Setup and limits

Development: 556 public matches through S31S1 (1,668 measured transitions). Comparison: 49 later S31S2 public matches, 144 PL/Playoffs matches and 81 earlier hand-recorded calls across 36 matches. No fresh blind locks used. These are replays, **not** a new blind holdout: previous research had examined these cohorts. Tournament transfers are not time splits. No Broken Moon or E-District tournament data. Inputs stop at the last observed ring. All calls for a match stay together. No fitting, deployment or edits to existing predictors.

### 1. Interactions on development matches

- At R4, after two hard pulls, 23/39 reversed when mountains blocked the forward sector vs 64/298 below threshold. Without consecutive hard pulls, the corresponding counts were 32/39 vs 80/180. Even after a turn under 90°, reversal rose from 24.5% to 69.1% with obstruction.
- After a hard pull with the triangle centroid outside vs inside the current ring, the next hard-pull rates were R3 94.3% vs 60.8%, R4 74.6% vs 62.2%, R5 69.2% vs 29.6%. Map mix matters. Just four R5 forward sectors qualified as obstructed.
- From R3, the two-step diagonal pointed within 45° of R5 more often than the last heading on WE (38.4 vs 32.2%), SP (45.4 vs 39.2%) and ED (39.1 vs 37.8%). From R4 that advantage disappeared on WE and ED.

### 2. Terrain sweep

Scan every degree at 25/50/75/100% of available travel. Measure candidate disk coverage (radius rounded to nearest two pixels), center obstruction, clear distance along each ray, and angle to the last and two-step headings. Nominal radius ratios: R3 400/650 except SP 105/198; R4/R5 one half. Clear area means outside the union of mountain and invalid-zone masks, not confirmed playable ground. ED has mountains only. Forward pressure = at least three mountain hits among 15 samples at ±30°, ±15° and straight at half, three-quarter and full travel.

At the radial band nearest the actual move, revealed directions averaged 5.71/7.54/1.41 points more clear area than the angular mean for R3/R4/R5. Among **known** reversals with >5 points difference between the two side sectors (30°–150° on each side), the clearer side matched 44/68, 97/137 and 48/81. These are descriptive, not inputs from the future.

### 3. Fixed challengers

Heading uses the latest triangle bend, strength, two-step heading and centroid, plus consecutive hard pulls for R4. R4 mountain pressure favors backward motion; R5 forward disk mountain coverage above 20% reduces preferred travel by one fifth. The terrain cost penalizes masked area, masked centers and short clearance. Terrain-first weights all 1,440 positions jointly by geometry and terrain. Correct-after instead applies terrain to a distance penalty around the geometry-only mean. Neither is a hard veto; both return a weighted mean that can fall between distinct options. Terrain-only drops the heading and stage adjustments. Rules SHA-256 before comparison: `ac4d08589c8a68eb8b9306e5d33d8e781963e44fff919ce4d47058e7aa488e8a`.

### 4. Frozen comparison

9,462 method calls, not independent samples. Counter = travel >50% of available shift and turn >90°. Hard = travel ≥90%. Distances use each circle's radius decrease. Counts are true positives / false positives. On the full set there were 181 counters and 323 hard pulls. Error is center distance in pixels on a 1,355-pixel map. Δ is **terrain-first minus this row** in IoU points on exactly its eligible calls. Compare subsets using Δ rather than ranking unlike rows. Values rounded independently.

| Method | N | IoU % | Error | <20% | ≥80% | Counter TP/FP | Hard TP/FP | Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GeoV1 | 660 | 42.22 | 45.57 | 113 | 36 | 10/15 | 156/82 | 1.78 |
| adaptive_half_step | 39 | 45.02 | 43.56 | 2 | 1 | 0/0 | 0/0 | 1.88 |
| app | 589 | 39.11 | 50.27 | 139 | 46 | 16/29 | 223/128 | 4.35 |
| center-up | 39 | 41.98 | 44.91 | 0 | 0 | 0/0 | 0/0 | 4.92 |
| correctAfter | 660 | 42.4 | 42.23 | 28 | 8 | 3/2 | 0/0 | 1.61 |
| fieldGrid | 481 | 56.86 | 29.33 | 53 | 113 | 63/29 | 113/10 | -13.1 |
| heading | 660 | 42.2 | 42.86 | 51 | 10 | 0/0 | 0/0 | 1.8 |
| hybrid1 | 589 | 54.38 | 32.18 | 75 | 132 | 75/49 | 175/64 | -10.92 |
| hybrid2 | 589 | 54.46 | 32.16 | 71 | 132 | 75/48 | 174/64 | -11.0 |
| hybrid3 | 191 | 47.02 | 18.74 | 31 | 28 | 27/18 | 38/18 | -9.57 |
| hybrid4 | 102 | 43.76 | 21.12 | 17 | 7 | 18/9 | 14/11 | -5.96 |
| local | 589 | 52.73 | 34.15 | 69 | 104 | 61/45 | 193/83 | -9.27 |
| mesh | 660 | 43.6 | 42.94 | 84 | 30 | 6/8 | 64/10 | 0.4 |
| original | 660 | 42.27 | 45.48 | 113 | 36 | 10/14 | 156/82 | 1.73 |
| r3_local_v5 | 13 | 64.4 | 44.21 | 0 | 3 | 1/0 | 0/1 | -1.57 |
| soft | 660 | 43.67 | 42.85 | 79 | 31 | 6/7 | 64/10 | 0.33 |
| terrainFirst | 660 | 44.0 | 40.77 | 56 | 10 | 20/19 | 0/0 | 0.0 |
| terrainOnly | 660 | 40.4 | 44.93 | 33 | 9 | 4/0 | 0/0 | 3.6 |
| terrain_v1 | 71 | 48.61 | 42.64 | 6 | 10 | 6/8 | 5/9 | -0.13 |
| terrain_v2 | 71 | 50.51 | 39.92 | 1 | 8 | 3/3 | 4/2 | -2.03 |
| terrain_v3 | 39 | 50.14 | 37.26 | 1 | 3 | 2/2 | 0/2 | -3.24 |
| terrain_v4 | 71 | 51.21 | 39.39 | 4 | 5 | 0/1 | 9/5 | -2.72 |
| transferGrid | 49 | 54.73 | 35.56 | 6 | 11 | 7/4 | 7/0 | -10.01 |
| triangle | 660 | 43.64 | 42.91 | 79 | 31 | 6/7 | 64/10 | 0.36 |

Original = archived Pair v1 or ED primary geometry; app is a separate WE/SP default. Triangle and mesh use prior public archives only (S30 for tournament; public through S31S1 for hand and later public), with a 25% vote. Soft applies R3-50 (ED R4-50) to the triangle prediction. Geometry-only heading and terrain-only are controls. WE/SP local and Hybrid 1–2 use the frozen S30 banks; Hybrid 3 is R5 only, Hybrid 4 WE R5 only. The public field grid excludes public comparisons; transfer grid also excludes tournaments. ED V1/2/4 cover ED, V3 and Local V5 exclude hand data (V5 R3 only). ED Gap V6 includes the later public split in its counts and was not included. No runtime field fitting. Existing map layers and previously tuned rules may embed historical knowledge.

**Next test:** keep the predicted direction but estimate travel separately, against the same headings and a length-only control. Monitor lost ≥80% hits and hard-pull recall alongside severe misses. Require independent new matches before changing defaults.

[Previous triangle-chain tests](triangle-chains.md) · [Project](../README.md)
