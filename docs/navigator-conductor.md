# Conductor: when to trust a Navigator specialist

December 27, 2026 · historical development test declared before the
[specialists](navigator-specialists.md) finished. Compare the frozen
[Navigator](navigator.md) direction pick with R4 Space on R4 and R5 Turns
on R5. Both use the same 64 headings and 87.5% of available travel.
Conductor must pick one of the two circles. No blended centers, extra
candidates, hindsight choice, adapted distance or model replacement.

## A fair decision for each match

- Require all three completed runs to pass their pinned replay verifiers.
  Use the sealed raw predictions from the same rotation, never the
  advisers' fallback decisions, training predictions or scores as inputs.
- Use five identical whole-match rotations. In each, the two advisers
  trained on three folds. Their fourth-fold check picks, made before
  the advisers were scored, supply Conductor's training examples.
  The fifth fold tests that specific pairing. Never pool examples across
  rotations for training. Learn R4 and R5 independently.
- R4 sees only the map and R1–R3; R5 sees the map and measured R1–R4.
  Compare the two forecasts using pre-reveal context, including relative
  angles, turn history, map and available space. True turns are used for
  evaluation breakdowns only.
- Try simple yes/no conditions and their inverses, including switching
  on every disagreement. Rank by extra first picks with intersection
  over union (IoU) ≥80%, then mean IoU gain, then fewer switches.
  Require at least six switches, two net hits, no mean decline and
  no training batch down more than one hit. Ties between identical
  forecasts always count as original, never as a rescue.
- Inside the fourth fold, train on two of three map-balanced batches
  and predict the third, rotating through all three. Require at least
  two net hits, two improved batches, none down by more than one, and
  no mean decline. If the guard or full-fold fit fails, stay with
  original Navigator. Show the unguarded candidate separately as a
  diagnostic; it cannot be substituted after seeing results.

## Scoring

Freeze and hash all ten sets of evaluation decisions before pooled scoring.
For each round count all 443 games, exactly once, including games neither
adviser could win. The primary comparison is Conductor vs original
Navigator: more 80% first picks without losing mean IoU. Compare with
the specialist alone and straight continuation, too. Report actual
switches, gains and losses, overlap, map and turn results, including
reversals as a subset of wide turns. The union of both advisers' hits
is a hindsight ceiling, not a forecast. Paired 95% intervals use 4,096
whole-match resamples of fixed picks, not refits.

The archive has informed the design before. These are held-out predictions
within a development archive, **not fresh blind evidence**. No live,
reserved challenge, tournament or final holdout data. No auto-promotion.
Only aggregate results and verification digests are published.

## Verified historical comparison

Predeclared plan: [GitHub commit](https://github.com/cody-raves/Ring-Console/commit/fead593fe6c01e29c61c52cca47e17981cd07a93). The same 443 matches contribute once per round, not 886 independent matches. Each R5 call starts from the observed R4, not a projected path.

### R4 Conductor: 443 development matches

Switching enabled in 0/5 rotations. Conductor kept Navigator on 443 matches (including 98 agreements) and switched to the specialist on 0. In hindsight, at least one adviser reached 80% IoU on 75 matches. All matches count.

| First pick | Hits at ≥80% IoU | Hit rate | Mean IoU |
|---|---:|---:|---:|
| Navigator direction | 47 | 10.61% | 36.09% |
| Specialist | 52 | 11.74% | 38.22% |
| Conductor | 47 | 10.61% | 36.09% |
| Straight | 26 | 5.87% | 32.72% |

| Conductor vs | Gained / lost | Net | Hit rate (pp) | Mean IoU (pp) |
|---|---:|---:|---:|---:|
| Navigator direction | 0 / 0 | +0 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Specialist | 23 / 28 | -5 | -1.13 [-4.29, +2.03] | -2.13 [-4.84, +0.63] |
| Straight | 46 / 25 | +21 | +4.74 [+0.90, +8.58] | +3.37 [+0.33, +6.48] |

Paired 95% intervals use 4,096 whole-match resamples of fixed picks. Net hits below are relative to Navigator direction. Reversals are included in wide turns.

| Group | Matches | Navigator hits | Specialist hits | Switches | Conductor hits | Net |
|---|---:|---:|---:|---:|---:|---:|
| WE | 164 | 15 | 13 | 0 | 15 | +0 |
| SP | 146 | 17 | 21 | 0 | 17 | +0 |
| ED | 133 | 15 | 18 | 0 | 15 | +0 |
| Forward | 86 | 14 | 22 | 0 | 14 | +0 |
| Adjacent | 138 | 15 | 11 | 0 | 15 | +0 |
| Wide | 219 | 18 | 19 | 0 | 18 | +0 |
| Reverse | 35 | 2 | 5 | 0 | 2 | +0 |

More hits without lower mean IoU: **no**. Rules enabled (rotations): none.

Diagnostic only, without the inner veto: 104 switches, 54 hits and 37.17% mean IoU.

### R5 Conductor: 443 development matches

Switching enabled in 0/5 rotations. Conductor kept Navigator on 443 matches (including 53 agreements) and switched to the specialist on 0. In hindsight, at least one adviser reached 80% IoU on 49 matches. All matches count.

| First pick | Hits at ≥80% IoU | Hit rate | Mean IoU |
|---|---:|---:|---:|
| Navigator direction | 34 | 7.67% | 33.31% |
| Specialist | 24 | 5.42% | 33.27% |
| Conductor | 34 | 7.67% | 33.31% |
| Straight | 34 | 7.67% | 36.08% |

| Conductor vs | Gained / lost | Net | Hit rate (pp) | Mean IoU (pp) |
|---|---:|---:|---:|---:|
| Navigator direction | 0 / 0 | +0 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Specialist | 25 / 15 | +10 | +2.26 [-0.45, +4.97] | +0.04 [-2.62, +2.70] |
| Straight | 23 / 23 | +0 | +0.00 [-2.93, +2.93] | -2.77 [-4.94, -0.57] |

Paired 95% intervals use 4,096 whole-match resamples of fixed picks. Net hits below are relative to Navigator direction. Reversals are included in wide turns.

| Group | Matches | Navigator hits | Specialist hits | Switches | Conductor hits | Net |
|---|---:|---:|---:|---:|---:|---:|
| WE | 164 | 11 | 4 | 0 | 11 | +0 |
| SP | 146 | 12 | 9 | 0 | 12 | +0 |
| ED | 133 | 11 | 11 | 0 | 11 | +0 |
| Forward | 98 | 16 | 15 | 0 | 16 | +0 |
| Adjacent | 147 | 13 | 9 | 0 | 13 | +0 |
| Wide | 198 | 5 | 0 | 0 | 5 | +0 |
| Reverse | 31 | 0 | 0 | 0 | 0 | +0 |

More hits without lower mean IoU: **no**. Rules enabled (rotations): none.

Diagnostic only, without the inner veto: 207 switches, 22 hits and 32.96% mean IoU.

All three adviser runs passed their pinned replays. Conductor replayed identically. SHA-256: setup b0d9e8a8ffff2aa19ef9e26f29bf48d32fb279a837e06e9ceabdbcf662458a7b, selection lock dc119156f3b7184d00367c1a9710d05fa3cdfbbe50b4d27424848d9545049e19, report a2491c80af1d42ca0c03b38b587db903ca20470df2db5730d0234d6b6fbaaa83.
