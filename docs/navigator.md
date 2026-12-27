# Navigator · when to turn and how far to move

December 27, 2026 · protocol declared before launch. Can a staged
direction decision and a separate estimate of travel beat continuing
straight? [Conductor V2](conductor-v2.md) and [the two specialist
tests](oracle-velocity.md) did not establish that improvement.

## Same matches, four forecasts

Each method gets only the map and measured prefix through R3 for R4,
or through R4 for R5. Use a forecast radius of half the parent radius.
Travel is the fraction of the available center shift. Snap incoming
motion to the nearest of 64 headings (east for no motion).

| First pick | Heading | Travel |
| --- | --- | --- |
| Control | Previous heading | 87.5% |
| Direction only | Navigator | 87.5% |
| Distance only | Previous heading | Navigator |
| Both | Same learned heading | Same learned travel |

**Primary test: R5, both versus control**, first-pick IoU ≥80%, with
no decrease in mean IoU. Report the four raw arms, then separately
compare each policy with its validation fallback. Also compare both
against each single change. R4 is secondary, never pooled with R5.
A better search or an isolated subgroup is not evidence of a win.

- Direction: classify continuation (the forward 45° sector) versus a
  turn. For turns choose one of the other seven sectors. Choose one of
  eight 5.625° headings within that sector. Search sparse scores using
  prefix motion, location, terrain and room. Require gains in at least
  two training folds, no fold down more than one hit and no pooled
  mean loss versus straight; keep straight if no rule qualifies.
- Distance: search simple threshold corrections to travel on a nine-bin
  grid (0% to 100% in 12.5-point steps). Favor lower travel error across
  training fold pairs, penalize extra rules and guard straight-line hit
  count, mean IoU and map travel error. The learner does not see the
  direction model's outputs. Crossing the same two decisions measures
  their interaction without fitting a third model.

## Isolation and scoring

Use the 443 previously studied development matches and five fixed
whole-match rotations. For each target and rotation, train independently
on three folds for a shared two-hour search, moving from broad to local
search at 40 and 80 minutes. No shared fitted state or historical lookup
tables. Freeze one pair of rules per rotation before any check results.
Training summaries count repeated appearances and are not evaluation.

Seal and read back all check picks. For each of the three alternatives
separately, require ≥2 net hits over control, gains in ≥2 of 3 check
batches, no batch or map down more than one hit, and no loss of mean IoU,
wide-turn hits or reversal hits. A veto falls back to the unchanged
control for that rotation. No retries. Seal all evaluation picks before
scoring. Each match is evaluated once per target, excluded from its own
training and checks. Replay the frozen predictions and verify hashes.

Report paired gains/losses, hit rates, mean overlap, map and turn results,
turn/sector and angle diagnostics, travel error, and paired 95% intervals
from 4,096 whole-match resamples of fixed predictions. Reversals are a
subset of wide turns. Keep misses even when no candidate can win.
Hindsight availability is not a prediction. This is development
cross-validation, **not fresh blind evidence**. No reserved challenges,
final games, tournaments, live tests, model replacements or automatic
promotion.

## Run log · UTC

**14:04:23 — Search started.** The two-hour window ends at 16:04:23,
followed by checks, scoring and verification. [The comparison plan](https://github.com/cody-raves/Ring-Console/commit/1b5851faea77808327eda17ff859c819ef9b98d4)
was published before launch. All 27 synthetic tests passed, including
rejection of altered predictions, prefix isolation and paired scoring.
Protocol SHA-256: `fb9c2da12abefeaa5aebe731d59f12152137f795f192862a1ae3e5969a203a5c`.

**14:04:48 — Training only.** Three checkpoints verified, 76 full
sweeps, 72,960 direction proposals and 350,133 distance proposals.
These counts include repeats. No held-out scores are available yet.

**40.0 minutes · training only.**

199 checkpoints verified; 7,633 full sweeps. Direction: 7,327,680 proposals. Distance: 35,149,916. Counts include repeats.

R4: first picks at ≥80% IoU per 1,329 training appearances: control 78, direction 307, distance 78.

R5: first picks at ≥80% IoU per 1,329 training appearances: control 102, direction 236, distance 115.

Training folds overlap. The combined pick and validation results await the freeze.

**80.0 minutes · training only.**

397 checkpoints verified; 15,073 full sweeps. Direction: 14,470,080 proposals. Distance: 65,978,846. Counts include repeats.

R4: first picks at ≥80% IoU per 1,329 training appearances: control 78, direction 310, distance 84.

R5: first picks at ≥80% IoU per 1,329 training appearances: control 102, direction 238, distance 118.

Training folds overlap. The combined pick and validation results await the freeze.

### Verified two-hour evaluation · development only

595 checkpoints verified; 22,107 full sweeps. Direction: 21,222,720 proposals. Distance: 95,146,307. Counts include repeats.

A hit means first-pick IoU of at least 0.80. Every match counts, even when the hindsight best misses. Travel MAE is the mean absolute distance error as a fraction of available travel; lower is better.

Changes are first method minus second. Brackets show 95% percentile intervals from 4,096 paired match resamples of fixed predictions, not refits. Rates and mean IoU changes use percentage points (pp).

The heading check compares straight ahead with raw direction on 64 headings. A turn leaves the forward sector. Wide turns span sectors 2 through 6 and include reversals (sector 4). Angular error uses the shorter arc.

### R4 (443 matches)

Rotations passing the gate: direction 3/5, distance 0/5, both 4/5.

| First pick | Hits | Hit rate | Mean IoU | Travel MAE |
|---|---:|---:|---:|---:|
| Straight 7/8 | 26 | 5.87% | 32.72% | 0.1046 |
| Direction | 47 | 10.61% | 36.09% | 0.1046 |
| Distance | 27 | 6.09% | 32.47% | 0.0999 |
| Both | 47 | 10.61% | 35.84% | 0.0999 |
| Gated direction | 34 | 7.67% | 34.13% | 0.1046 |
| Gated distance | 26 | 5.87% | 32.72% | 0.1046 |
| Gated both | 38 | 8.58% | 34.80% | 0.1018 |
| Hindsight best | 443 | 100.00% | 94.94% | - |

| Paired change | Gained / lost | Net | Hit rate (pp) | Mean IoU (pp) | Travel MAE |
|---|---:|---:|---:|---:|---:|
| Direction vs Straight 7/8 | 46 / 25 | +21 | +4.740 [+0.903, +8.578] | +3.368 [+0.332, +6.484] | +0.000 [+0.000, +0.000] |
| Distance vs Straight 7/8 | 2 / 1 | +1 | +0.226 [-0.451, +0.903] | -0.245 [-0.441, -0.048] | -0.005 [-0.011, +0.002] |
| Both vs Straight 7/8 | 46 / 25 | +21 | +4.740 [+0.903, +8.578] | +3.125 [+0.050, +6.270] | -0.005 [-0.011, +0.002] |
| Gated direction vs Straight 7/8 | 25 / 17 | +8 | +1.806 [-1.129, +4.740] | +1.417 [-1.026, +3.793] | +0.000 [+0.000, +0.000] |
| Gated distance vs Straight 7/8 | 0 / 0 | +0 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| Gated both vs Straight 7/8 | 32 / 20 | +12 | +2.709 [-0.451, +6.095] | +2.080 [-0.624, +4.814] | -0.003 [-0.009, +0.003] |
| Both vs Direction | 2 / 2 | +0 | +0.000 [-0.903, +0.903] | -0.243 [-0.468, -0.001] | -0.005 [-0.011, +0.002] |
| Both vs Distance | 45 / 25 | +20 | +4.515 [+0.677, +8.352] | +3.370 [+0.309, +6.495] | +0.000 [+0.000, +0.000] |
| Gated both vs Gated direction | 9 / 5 | +4 | +0.903 [-0.677, +2.709] | +0.662 [-0.514, +1.868] | -0.003 [-0.009, +0.003] |
| Gated both vs Gated distance | 32 / 20 | +12 | +2.709 [-0.451, +6.095] | +2.080 [-0.624, +4.814] | -0.003 [-0.009, +0.003] |

| Hits by group | WE (n=164) | SP (n=146) | ED (n=133) | Wide (n=219) | Reversal (n=35) |
|---|---:|---:|---:|---:|---:|
| Straight 7/8 | 8 | 6 | 12 | 0 | 0 |
| Direction | 15 | 17 | 15 | 18 | 2 |
| Distance | 8 | 8 | 11 | 0 | 0 |
| Both | 15 | 18 | 14 | 16 | 2 |
| Gated direction | 11 | 11 | 12 | 7 | 1 |
| Gated distance | 8 | 6 | 12 | 0 | 0 |
| Gated both | 13 | 15 | 10 | 8 | 1 |
| Hindsight best | 164 | 146 | 133 | 219 | 35 |

Heading check: 443 moving, 357 with an actual turn. Excluded 0 stationary matches from this check only.

| Heading | Predicted turns | Correct turns | False turns | Turn accuracy | Sector accuracy | Exact heading | Mean error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Straight 7/8 | 0 | 0 | 0 | 19.41% | 19.41% | 3.16% | 74.62 deg |
| Direction | 307 | 250 | 57 | 62.98% | 23.25% | 3.61% | 69.46 deg |

### R5 (443 matches)

Rotations passing the gate: direction 0/5, distance 0/5, both 0/5.

| First pick | Hits | Hit rate | Mean IoU | Travel MAE |
|---|---:|---:|---:|---:|
| Straight 7/8 | 34 | 7.67% | 36.08% | 0.1380 |
| Direction | 34 | 7.67% | 33.31% | 0.1380 |
| Distance | 39 | 8.80% | 36.84% | 0.1323 |
| Both | 38 | 8.58% | 34.08% | 0.1323 |
| Gated direction | 34 | 7.67% | 36.08% | 0.1380 |
| Gated distance | 34 | 7.67% | 36.08% | 0.1380 |
| Gated both | 34 | 7.67% | 36.08% | 0.1380 |
| Hindsight best | 443 | 100.00% | 94.46% | - |

| Paired change | Gained / lost | Net | Hit rate (pp) | Mean IoU (pp) | Travel MAE |
|---|---:|---:|---:|---:|---:|
| Direction vs Straight 7/8 | 23 / 23 | +0 | +0.000 [-2.935, +2.935] | -2.770 [-4.938, -0.571] | +0.000 [+0.000, +0.000] |
| Distance vs Straight 7/8 | 6 / 1 | +5 | +1.129 [+0.000, +2.483] | +0.757 [+0.513, +1.008] | -0.006 [-0.012, +0.001] |
| Both vs Straight 7/8 | 27 / 23 | +4 | +0.903 [-2.032, +4.063] | -2.000 [-4.195, +0.231] | -0.006 [-0.012, +0.001] |
| Gated direction vs Straight 7/8 | 0 / 0 | +0 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| Gated distance vs Straight 7/8 | 0 / 0 | +0 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| Gated both vs Straight 7/8 | 0 / 0 | +0 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| Both vs Direction | 4 / 0 | +4 | +0.903 [+0.226, +1.806] | +0.770 [+0.555, +0.992] | -0.006 [-0.012, +0.001] |
| Both vs Distance | 26 / 27 | -1 | -0.226 [-3.386, +2.935] | -2.757 [-4.984, -0.517] | +0.000 [+0.000, +0.000] |
| Gated both vs Gated direction | 0 / 0 | +0 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| Gated both vs Gated distance | 0 / 0 | +0 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

| Hits by group | WE (n=164) | SP (n=146) | ED (n=133) | Wide (n=198) | Reversal (n=31) |
|---|---:|---:|---:|---:|---:|
| Straight 7/8 | 7 | 15 | 12 | 0 | 0 |
| Direction | 11 | 12 | 11 | 5 | 0 |
| Distance | 10 | 16 | 13 | 0 | 0 |
| Both | 12 | 13 | 13 | 6 | 0 |
| Gated direction | 7 | 15 | 12 | 0 | 0 |
| Gated distance | 7 | 15 | 12 | 0 | 0 |
| Gated both | 7 | 15 | 12 | 0 | 0 |
| Hindsight best | 164 | 146 | 133 | 198 | 31 |

Heading check: 443 moving, 345 with an actual turn. Excluded 0 stationary matches from this check only.

| Heading | Predicted turns | Correct turns | False turns | Turn accuracy | Sector accuracy | Exact heading | Mean error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Straight 7/8 | 0 | 0 | 0 | 22.12% | 22.12% | 2.03% | 70.99 deg |
| Direction | 214 | 162 | 52 | 46.95% | 18.74% | 1.81% | 75.64 deg |

Prediction lock: f8935968458f3603d5576588779ed37de50cc76d20d14e4a2767c80699f3b906.

Report: 7126598440b09d574a844a1923e085553a8e85107683b22580c0611ef6ee502d.
