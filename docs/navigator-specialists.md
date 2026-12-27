# Navigator specialists: R4 space and R5 turns

December 27, 2026. Two independent two-hour searches, declared before
launch. The [original Navigator](navigator.md) training results suggested
these questions. The specialists do not inherit its fitted rules, picks or
outcomes. Neither experiment changes an existing model.

## What to test

Use 64 directions, a radius half the parent radius and 87.5% of the
available center shift. Each model chooses one heading per match. Compare
each raw specialist against straight continuation snapped to the same grid.
The primary metric is the number of first picks at or above 80% intersection
over union (IoU), with no decline in average IoU. R4 and R5 stand alone.

- **R4 space.** Use only R1–R3 and a fixed obstruction map. For each
  proposed R4, probe 32 hypothetical nested R5s at the same travel fraction.
  A viable placement needs a clear center, eight clear inner samples and
  at least 12 of 16 clear outer samples. Learn whether a better spread of
  viable placements justifies turning, which sector to favor and where
  to aim within it. This tests a terrain proxy, not the game's actual
  constraints. Never use the observed R5.
- **R5 turns.** Use only R1–R4 and the fixed map. Learn whether to stay
  in the forward or adjacent sectors or switch to one of five wide
  sectors, including reversals. Rank sectors separately in each branch
  and select one of eight angles within the chosen sector. Use the last
  two bends and projected bearings. Give wide hits one extra point during
  training only. Protect combined forward/adjacent and wide hit counts
  separately against straight. A specialist success on wide turns also
  requires more wide hits without losing net forward/adjacent hits.

Train each complete decision on three folds per rotation. Require net gains
on at least two, no fold down more than one hit and no loss of pooled mean
IoU. Move from broad proposals to local changes at 40 and 80 minutes.
Count repeats. No checkpoint sharing, early stopping on checks or retries.

## Validation

Use five fixed whole-match rotations over the same 443 previously studied
development matches. Each game is evaluated once per specialist, excluded
from that rotation's training and checks. The design was informed by
earlier training diagnostics on this archive. This is development
cross-validation, **not a new blind test**. No reserved challenges,
tournament, final holdout or live blind games enter either run.

Freeze all five nominees before checking any of them. On a separate fold,
seal predictions before scoring. Require at least two net hits, gains
in two of three map-balanced batches, no batch or map down more than
one hit and no loss of mean overlap, wide hits or reversals. Report the
fallback to straight on failed rotations separately from raw performance.

Seal all evaluation choices before scoring. Include every game. Report
paired gains and losses, mean overlap, angle error, hits by map and turn,
and 95% intervals from 4,096 paired resamples of fixed predictions. Compare
the same rules with the extra space features disabled or the narrow branch
forced, without refitting. These diagnostics cannot replace the first pick.
Verify the stored predictions and scores by replay; never auto-promote.

## Run log (UTC)

**15:29:00 — Both searches started independently.** Search ends around
17:29:01, followed by checks, sealed scoring and replay. The original
Navigator continued on its own clock. All 22 synthetic and integration
tests passed. [Plan published before launch](https://github.com/cody-raves/Ring-Console/commit/74afe7618bbfb0cf45c47edf9cdb8ea0c3ee6673).

Protocol SHA-256:

- R4 space: `55b80802a35e6934086b099d525e42278e7c77bb698f338015625a9315b266f0`
- R5 turns: `fe88d35986b76500a0834f968d8a12d6063f3752c5a7ab85a4b3a36de89f0c63`

**15:29:13 — Training only.** Two checkpoints verified per specialist:
43,680 proposals for R4 and 44,640 for R5, including repeats. No
held-out results were used for training.

## Navigator specialists: 40-minute checkpoint

R4: 200 checkpoints verified; 8,749,440 proposals including repeats.

Training only (40.0 minutes): 316/1,329 first picks at ≥80% IoU vs 78 straight. Training appearances overlap; no held-out result yet.

R5: 200 checkpoints verified; 8,889,120 proposals including repeats.

Training only (40.0 minutes): 213/1,329 first picks at ≥80% IoU vs 102 straight. Training appearances overlap; no held-out result yet.

Wide turns in training: 60/594 hits.

## Navigator specialists: 80-minute checkpoint

R4: 399 checkpoints verified; 17,591,520 proposals including repeats.

Training only (80.0 minutes): 316/1,329 first picks at ≥80% IoU vs 78 straight. Training appearances overlap; no held-out result yet.

R5: 399 checkpoints verified; 17,760,480 proposals including repeats.

Training only (80.0 minutes): 219/1,329 first picks at ≥80% IoU vs 102 straight. Training appearances overlap; no held-out result yet.

Wide turns in training: 64/594 hits.

## Navigator specialists: verified results

R4: 598 checkpoints verified; 26,350,560 proposals including repeats.

### R4 specialist: 443 development matches

Checks passed in 3/5 rotations; fallback is straight. Without focus: added lookahead disabled, no refit. Hits require first-pick IoU of at least 80%. All matches count, including the 43 with no winning heading.

| Pick | Hits | Hit rate | Mean IoU |
|---|---:|---:|---:|
| Straight | 26 | 5.87% | 32.72% |
| Specialist | 52 | 11.74% | 38.22% |
| With fallback | 40 | 9.03% | 35.33% |
| Without focus | 38 | 8.58% | 33.76% |

| Paired change | Gained / lost | Net | Hit rate (pp) | Mean IoU (pp) |
|---|---:|---:|---:|---:|
| Specialist vs straight | 48 / 22 | +26 | +5.87 [+2.03, +9.48] | +5.50 [+2.65, +8.27] |
| Fallback policy vs straight | 29 / 15 | +14 | +3.16 [+0.23, +6.09] | +2.62 [+0.42, +4.82] |
| Specialist vs without focus | 19 / 5 | +14 | +3.16 [+1.13, +5.42] | +4.46 [+2.63, +6.33] |

95% intervals use 4,096 paired whole-match resamples of fixed picks, not refits. Reversals are included in wide turns.

| Hits | WE (164) | SP (146) | ED (133) | Forward (86) | Adjacent (138) | Wide (219) | Reverse (35) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Straight | 8 | 6 | 12 | 26 | 0 | 0 | 0 |
| Specialist | 13 | 21 | 18 | 22 | 11 | 19 | 5 |
| With fallback | 9 | 15 | 16 | 24 | 8 | 8 | 2 |
| Without focus | 11 | 16 | 11 | 22 | 10 | 6 | 2 |

On 443 moving rings, mean angular error was 66.87 degrees vs 74.62 straight. Specialist called 139 wide turns; 93 of 219 actual wide turns were called wide, 35 in the exact sector.

Prediction lock: 8c33f00d3a0622ae3bf580dceb943a9553beb166773ac4b1adf379ceadae2119. Report: bb5afecfd83bd5ed2f78d4df67602f4c4205a53385e85e641ed677b750c7be1e.

R5: 598 checkpoints verified; 26,508,480 proposals including repeats.

### R5 specialist: 443 development matches

Checks passed in 0/5 rotations; fallback is straight. Without focus: narrow branch forced, no refit. Hits require first-pick IoU of at least 80%. All matches count, including the 99 with no winning heading.

| Pick | Hits | Hit rate | Mean IoU |
|---|---:|---:|---:|
| Straight | 34 | 7.67% | 36.08% |
| Specialist | 24 | 5.42% | 33.27% |
| With fallback | 34 | 7.67% | 36.08% |
| Without focus | 29 | 6.55% | 34.93% |

| Paired change | Gained / lost | Net | Hit rate (pp) | Mean IoU (pp) |
|---|---:|---:|---:|---:|
| Specialist vs straight | 15 / 25 | -10 | -2.26 [-4.97, +0.45] | -2.81 [-5.19, -0.44] |
| Fallback policy vs straight | 0 / 0 | +0 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Specialist vs without focus | 0 / 5 | -5 | -1.13 [-2.26, -0.23] | -1.67 [-3.54, +0.13] |

95% intervals use 4,096 paired whole-match resamples of fixed picks, not refits. Reversals are included in wide turns.

| Hits | WE (164) | SP (146) | ED (133) | Forward (98) | Adjacent (147) | Wide (198) | Reverse (31) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Straight | 7 | 15 | 12 | 34 | 0 | 0 | 0 |
| Specialist | 4 | 9 | 11 | 15 | 9 | 0 | 0 |
| With fallback | 7 | 15 | 12 | 34 | 0 | 0 | 0 |
| Without focus | 7 | 9 | 13 | 19 | 10 | 0 | 0 |

On 443 moving rings, mean angular error was 74.04 degrees vs 70.99 straight. Specialist called 134 wide turns; 66 of 198 actual wide turns were called wide, 9 in the exact sector.

Prediction lock: a98f13af92e2c2bd150b299e6fd770cf73f0071ad3471d7d4f0ad45d5bc26380. Report: 67760e996603d4c4b592f4cf20a9caf382a9c3add34167376fc807ea2629d4ba.
