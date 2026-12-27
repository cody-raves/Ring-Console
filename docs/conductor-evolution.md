# Evolutionary Conductor: can a combination beat a single rule?

December 27, 2026. Two hours of search after the [baseline Conductor](https://github.com/cody-raves/Ring-Console/commit/fead593fe6c01e29c61c52cca47e17981cd07a93)
completes and replays. Waiting and preparation do not use the search budget.
The original Navigator, R4 Space, R5 Turns and baseline Conductor stay frozen.

## Before looking at results

- Repeat the same five rotations on 443 historical development matches.
  For each round and rotation, the two advisers trained on three folds.
  Use only their raw predictions from the fourth fold to develop the switch.
  Split that fold by the existing map-balanced batches: 0 and 1 for
  discovery, 2 for a single veto check. Never pool across rotations.
  The fifth fold tests the final decision. Each game counts once per round.
- Pick original Navigator or the round specialist, never a new center.
  Both travel 87.5%. Ties stay with original. R4 sees only R1–R3; R5 sees
  measured R1–R4. Test map, movement and turn history, difference between
  forecasts, obstacles, room, viable follow-ups (R4) and angle trends (R5).
- Evolve signed conditions in combinations of two to four, including
  conjunctions, exceptions and alternative paths. Mutate survivors,
  cross them and introduce fresh candidates. Expand the limit from two
  to three to four every 40 minutes. Prefer more first picks at ≥80% IoU,
  then more overlap, then simpler rules. Counts of proposals include repeats.

## Try to break each discovery

- On discovery games, require at least six genuine switches, at least two
  net hits over original, no mean decline, and no net hit loss on either
  discovery batch. Require a positive hit advantage after removing one
  rescue. Beat or tie each simpler version obtained by deleting one
  ingredient, and a single-condition control fit on discovery games only.
- Freeze one nominee per round and rotation before opening any veto batch.
  Stress it by randomly exchanging adviser outcomes within games 255 times.
  Report how often shuffled gains match or beat the nominee; this uses
  discovery data and is a diagnostic, not a significance claim.
- On the untouched veto batch, require at least two switches, a net hit
  gain over original without lower mean IoU, and no loss in hits or mean
  against the discovery-only single-rule control. No second nominee,
  feedback or retry. A veto or no qualifying rule keeps frozen baseline
  Conductor for that rotation.
- Seal all ten final decision sets before pooled scoring. Primary comparison:
  more first picks at ≥80% IoU without lower mean IoU versus frozen baseline
  Conductor per round. Show the unguarded proposal separately (if no nominee,
  use baseline). Report changed picks, rescues and losses, map and turn
  breakdowns, and paired 95% intervals with 4,096 fixed-pick match resamples.

This is development cross-validation on a previously studied archive, not
fresh blind evidence. No live or reserved data, no promotion. Publish only
aggregate notes after verification; no inputs, individual picks or weights.

## Launch after verified baseline

The three adviser replays and [frozen Conductor](navigator-conductor.md) replay passed. Ten independent populations, 28 signals each. Setup SHA-256: 1915c23d9dae4697e826d38d6d3d00f80cc97bef64487366c7af3945ef99f630. Protocol: fdfffb59dbc752949af8a9003e80c89ae584b8668d75bdfff240501669276160.

## 40-minute checkpoint · discovery only

81,800,640 proposals including repeats; 78,640,980 rejected during discovery; 6,818,281 ingredient deletion comparisons.

No veto or evaluation results used. Nominations are provisional.

Checkpoint SHA-256: dbeb5a2d3fa17f0c221799c96a2e7981d921580db45044b63ad863cc3580b574.

## 80-minute checkpoint · discovery only

160,292,160 proposals including repeats; 153,129,343 rejected during discovery; 22,234,820 ingredient deletion comparisons.

No veto or evaluation results used. Nominations are provisional.

Checkpoint SHA-256: 5c595cd130f97276807f1343a726527968b2be0f95713f328be0d7944132bb6e.

## Verified evolutionary comparison

242,923,200 proposals including repeats; 233,134,448 rejected during discovery; 39,944,403 ingredient deletion comparisons.

The fifth fold was held out per rotation. Same matches in both rounds; these development results are not a new blind test.

### R4: 443 development matches

Challenger passed 1/5 rotations. Vetoes keep frozen Conductor. Advisers agreed on 98 matches. At least one adviser hit on 75 in hindsight. All matches count.

| Pick | Hits ≥80% IoU | Rate | Mean IoU |
|---|---:|---:|---:|
| Navigator | 47 | 10.61% | 36.09% |
| Specialist | 52 | 11.74% | 38.22% |
| Straight | 26 | 5.87% | 32.72% |
| Frozen Conductor | 47 | 10.61% | 36.09% |
| Raw challenger | 46 | 10.38% | 35.89% |
| Guarded challenger | 48 | 10.84% | 36.59% |

| vs frozen | Switches | Gained / lost | Net | Rate (pp) | Mean IoU (pp) |
|---|---:|---:|---:|---:|---:|
| Guarded (primary) | 42 | 3 / 2 | +1 | +0.23 [-0.68, +1.13] | +0.51 [-0.36, +1.37] |
| Raw | 153 | 13 / 14 | -1 | -0.23 [-2.48, +2.03] | -0.19 [-1.88, +1.57] |

Paired 95% intervals: 4,096 whole-match draws of fixed picks. Switches are heading changes vs frozen. Reversals are included in wide turns.

| Group | n | Frozen hits | Raw hits | Guarded hits | Guarded switches | Net |
|---|---:|---:|---:|---:|---:|---:|
| WE | 164 | 15 | 9 | 14 | 19 | -1 |
| SP | 146 | 17 | 19 | 17 | 14 | +0 |
| ED | 133 | 15 | 18 | 17 | 9 | +2 |
| Forward | 86 | 14 | 21 | 15 | 3 | +1 |
| Adjacent | 138 | 15 | 11 | 16 | 11 | +1 |
| Wide | 219 | 18 | 14 | 17 | 28 | -1 |
| Reverse | 35 | 2 | 4 | 2 | 4 | +0 |

More hits without losing mean IoU vs frozen Conductor: **yes**. Nominees: 5/5; vetoed: 4. Ingredients in accepted rules (counts, either sign): ED (1), more viable children (1), separated 135 (1), specialist bends more (1). Discovery-only random swaps matched or beat the trained hit gain 78/1275 times. This is not a significance test.

### R5: 443 development matches

Challenger passed 1/5 rotations. Vetoes keep frozen Conductor. Advisers agreed on 53 matches. At least one adviser hit on 49 in hindsight. All matches count.

| Pick | Hits ≥80% IoU | Rate | Mean IoU |
|---|---:|---:|---:|
| Navigator | 34 | 7.67% | 33.31% |
| Specialist | 24 | 5.42% | 33.27% |
| Straight | 34 | 7.67% | 36.08% |
| Frozen Conductor | 34 | 7.67% | 33.31% |
| Raw challenger | 26 | 5.87% | 32.05% |
| Guarded challenger | 34 | 7.67% | 33.76% |

| vs frozen | Switches | Gained / lost | Net | Rate (pp) | Mean IoU (pp) |
|---|---:|---:|---:|---:|---:|
| Guarded (primary) | 45 | 1 / 1 | +0 | +0.00 [-0.68, +0.68] | +0.45 [-0.22, +1.09] |
| Raw | 215 | 8 / 16 | -8 | -1.81 [-4.06, +0.23] | -1.26 [-3.20, +0.65] |

Paired 95% intervals: 4,096 whole-match draws of fixed picks. Switches are heading changes vs frozen. Reversals are included in wide turns.

| Group | n | Frozen hits | Raw hits | Guarded hits | Guarded switches | Net |
|---|---:|---:|---:|---:|---:|---:|
| WE | 164 | 11 | 7 | 10 | 19 | -1 |
| SP | 146 | 12 | 10 | 12 | 17 | +0 |
| ED | 133 | 11 | 9 | 12 | 9 | +1 |
| Forward | 98 | 16 | 17 | 17 | 11 | +1 |
| Adjacent | 147 | 13 | 6 | 12 | 16 | -1 |
| Wide | 198 | 5 | 3 | 5 | 18 | +0 |
| Reverse | 31 | 0 | 0 | 0 | 4 | +0 |

More hits without losing mean IoU vs frozen Conductor: **no**. Nominees: 5/5; vetoed: 4. Ingredients in accepted rules (counts, either sign): nearer angular trend (1), pull increased (1), separated 90 (1), specialist nearer prior (1). Discovery-only random swaps matched or beat the trained hit gain 113/1275 times. This is not a significance test.

SHA-256: decision lock b1e6a10b11d4795162fc4ea22c468dd9a3719914c40a1000f6f798bd42b0ead5; report 359e7bd4d767ac7973eba6c8e0136375e0c44da0a27b688de9fcd41cd9cfce10. Sealed picks and scores reproduced. No model promoted.
