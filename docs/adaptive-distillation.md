# Adaptive Distillation V1 | Historical backtest

**Keep Hybrid V5.** Across the same 47 rounds in 23 games, V5 averaged 57.71% circle overlap, Adaptive V1 43.67% and their fixed midpoint 50.84%. V5 led in every round and map slice. No promotion or blind credit. [Research scoring core](adaptive_distillation.py) · [Fresh test protocol](#fresh-test-protocol)

## Same-prefix comparison

All three use the original measured prefixes. V5 was replayed on the original named calls, not trained or imputed. Four late or recursive-only reveals contribute measurements but no V5 pair. The midpoint averages both centers and radii; it was not learned. IoU is the intersection divided by the union of the two circles. Hits are counts at ≥80% / ≥90%.

| Slice | Rounds | V1 IoU | V5 IoU | Midpoint IoU | V1 hits | V5 hits | Midpoint hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 47 | 43.67% | 57.71% | 50.84% | 5 / 1 | 9 / 7 | 7 / 2 |
| R3 | 23 | 54.16% | 61.22% | 59.21% | 4 / 1 | 5 / 4 | 6 / 2 |
| R4 | 14 | 37.43% | 58.18% | 46.93% | 1 / 0 | 2 / 1 | 1 / 0 |
| R5 | 10 | 28.30% | 48.96% | 37.08% | 0 / 0 | 2 / 2 | 0 / 0 |
| WE | 18 | 43.97% | 62.87% | 54.33% | 3 / 1 | 5 / 4 | 4 / 1 |
| SP | 15 | 42.12% | 56.47% | 48.19% | 1 / 0 | 2 / 2 | 1 / 0 |
| ED | 14 | 44.96% | 52.41% | 49.22% | 1 / 0 | 2 / 1 | 2 / 1 |

WE = World’s Edge, SP = Storm Point, ED = E-District. Map and round slices overlap. Paired mean differences vs V5 in points (exploratory 95% intervals, 2,000 whole-match resamples):

- Adaptive: -14.03 [-20.67, -7.82].
- Blend: -6.87 [-10.72, -3.35].

## Generation vs selection

65 self-collected games: 41 earlier (40 usable) and 24 historical live-format (23 usable). Two had no R3 reveal. Across 63 usable games: 63 R3, 50 R4, 31 R5. No public or ALGS matches in this cohort. E-District terrain is provisional. These historical matches informed earlier research, not an untouched blind test. Here the model uses canonical earlier circles, not remeasured V5 prefixes.

A center plus 64 headings × 8 distances gives 513 proposals. Shortlists separate centers by at least 0.35 predicted radii. Only the first pick is a forecast. Best and shortlist hits show availability **after seeing the reveal**, not achievable prediction rates.

| Evaluation | Rounds | Best of 513 | Top 5 | Top 3 | First | First IoU |
|---|---:|---:|---:|---:|---:|---:|
| Nested development | 93 | 93 / 93 | 38 / 8 | 28 / 6 | 13 / 4 | 48.36% |
| Historical check | 51 | 51 / 51 | 13 / 4 | 9 / 2 | 5 / 1 | 42.02% |
| Pooled (mixed models) | 144 | 144 / 144 | 51 / 12 | 37 / 8 | 18 / 5 | 46.11% |

## What was learned

Separate direction and distance scores combine previous pulls and turns, map/round offsets, terrain and, for R3/R4, hypothetical future space, expert votes and confidence switching. V5 is not a training feature. Each round has equal total influence. Reweighting retains all proposals while emphasizing prediction errors and high overlaps.

Five-fold development means by pass: 48.45%, 48.49%, 48.78%. Pass 3 won on mean IoU, then the model was frozen before the historical check. Nested development uses its own inner selection in each outer fold. All splits keep whole matches together.

### Sensitivity on 51 check rounds

Change in mean overlap when directly masking a block without refitting. These are diagnostics, not isolated causal effects: other features and teacher votes can encode related information.

- noFuture: +0.13 points.
- noLocal: +1.86 points.
- noMotion: +0.36 points.
- noReversal: +1.89 points.
- noTerrain: +2.60 points.
- noVotes: -0.32 points.

## Fresh test protocol

The prospective V1 trial uses the frozen third pass, with no updating between games. Only new operator-verified full maps are eligible. Match identity starts at the opening capture and never depends on spectator identity. Use observed R1–R2 for R3, R1–R3 for R4 and R1–R4 for R5. No R6.

- Record one primary V1 pick and a diverse five-circle shortlist per round. Only the primary counts; top-five availability is a separate diagnostic. Do not promote the best pick after the reveal.
- Save validation separately. Verify frame, source, prediction and reveal hashes. Lock completion, including the checksum, must precede the first matching reveal's arrival. Local file timing is evidence of arrival, not proof of game-server timing.
- Exclude duplicate, unmeasurable, late, post-end and unrevealed calls. Retain valid earlier rounds from short games.
- Report mean overlap and counts at 80% and 90%, by round and map. Compare to frozen Hybrid V5 on mutually verified rounds only. Keep the separate R3/R4 confidence-switch experiment and all retrospective scores out of the V1 blind totals.

## Reproducibility

Run `python docs/adaptive_distillation.py` with NumPy for a synthetic scoring check. The public core includes the two-head objective, bounded reweighting and shortlist selection on supplied feature tensors. It omits private match records, feature inputs and fitted coefficients. The demo does not reproduce the private study. No browser predictor changes.

Historical run SHA-256: `92fb3dcb875c54b7bf15441491ce0e1fb8a750352a07711109fa41c852a8b717`

Policy manifest SHA-256: `ea65f3d62e28362365bfb9c269536adbbc85dad7d02ef4e89d63d6720ceddff0`

Fresh protocol manifest SHA-256: `80a6633ca9f9043e313aeef5bba400e2365575515a0e78d0ee166fd5d1ac0364`.
