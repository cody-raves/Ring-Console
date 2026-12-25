# Does simpler selection travel better across maps?

**Simplifying the [confidence selector](five-selection.md) gained 2.02 percentage points on 193 archive matches but lost 3.26 on 16 hand checks.** It still trailed the frozen forecasts by 0.87 on the archive and essentially tied just taking the nearest path (35.77 vs 35.79%). Keep production unchanged.

- **Storm Point:** +3.97 vs combined. Neither rule fell back on the archive. R4 improved from 26.21 to 32.71%, almost matching frozen. World's Edge gained 1.19 points, but its simple selector kept frozen 58/93 times. Removing the gate there actually raised overlap from 35.70 to 36.91%.
- **E-District:** combined beat simple by 5.13 points, mainly at R4 (40.75 vs 26.88%). Simple won R3. Combined beat frozen on 8 openings, lost 4 and tied 1. Dropping any single opening left its mean advantage over frozen between +5.58 and +10.36 points. Combined also beat simple on five hand checks in aggregate, but the archive interval for simple versus combined includes zero.
- **Why ED looks different:** more room above a weaker frozen forecast (72.93% hindsight ceiling vs 31.25% frozen), a closer match to frozen among the 50, and less extreme opening travel on average. Even restricting WE and SP to later Public matches, simple still beat combined there, unlike ED. But all 13 ED archive cases are Public, none ALGS. ED also uses a different frozen model and lacks a separate invalid-zone mask. These data cannot isolate a map effect.
- **What changed ED picks?** In post-score checks, muting forward similarity terms reduced combined overlap in both samples. Muting triangles changed 9/13 archive choices and 4/5 hand choices, but the score changes had opposite signs. Removing the confidence gate raised archive overlap to 40.86%. The evidence favors testing forward guidance on fresh ED openings, not attributing the gain to fallback or a single terrain rule.

## Search and controls

Same [locked 50 complete paths](unified50.md) per opening, unchanged generator and R1–R2 inputs. Frozen = recursive Hybrid2 (WE/SP) or Terrain v4 (ED). Combined = the 31-feature confidence runner, **not** the best of five methods chosen after scoring. Reproduced its development weights and evaluation picks exactly. Nearest maximizes mean similarity to frozen without a gate.

All six concurrent tracks ran separately per map for 50 generations × 24 proposals = 21,600 development evaluations total, not necessarily unique. Same objective (mean R3–R5 disk IoU), six elites, 18 crossed and mutated plus six fresh proposals after generation one. Seeds 1175 + 500 × map index + track index (zero-based in finalist order). Checked all 900 generation logs, maxima and shortlist hashes. Locked the highest development score among the five simple tracks per map before evaluation; combined is a separate comparator. No switching after scoring.

Simple = weighted mean similarity, joint support rank and one extra feature. Similarity averages exp(−0.5 × squared center distance in candidate radii) over rings. Ranks are within the 50 divided by 50. Extra features in track order:

1. Diversity: mean Gaussian proximity to other R5 centers including self.
2. Mountain (legacy family name): fraction of centers outside **invalid zones**, not mountain area. Constant one on ED because that layer is absent; this runner effectively uses two signals there. Combined separately includes mountain-free areas.
3. Density: R5 historical density rank.
4. Reverse: reconstructed opening fit rank.
5. Triangle: R4→R5 travel divided by radius decrease.

Both selectors keep frozen if the top path falls below minimum similarity or its score lead over the best rival at least one R5 radius away falls below the margin. Ungated removes only that check.

Reference 379 S30 Public; development 177 S31S1 Public, also used for shortlist development and included in Terrain v4 training. Separate historical evaluation: 49 later Public (holdout) + 144 ALGS (transfer) = archive; 16 hand checks separate. Reused splits, not prospective confirmation. Overlap in %, differences in points before rounding. Paired 95% percentile intervals from 5,000 whole-match resamples (seed 615), omitted below six, no multiple-test correction. ED holdout equals ED archive; small interval differences are Monte Carlo noise.

Diagnostics: travel as % of available radius decrease; valid = mean center validity across all 50 paths, not terrain playability. Similarity = best mean similarity to frozen; ceiling = best whole-path mean IoU in hindsight. Keeps are counts. Muting sets weights to zero without retuning or changing the gate; descriptive only, not independent causal contributions.

SHA-256 rules: `64f4b7f0fb584cd86eb7b730c15b5efc5f6beb9aa5e1d8f8daf58d4ad26edbd6`; evaluation choices: `56c92bcc1b3de9a7c1cfc6f278b7f3d8c6a31f3f6ac4639a6bbe9a43bbe79b5b`.

## Overlap and paired differences

Group | n | Frozen | Combined | Simple | Nearest | Simple − combined | Simple − frozen
--- | --- | --- | --- | --- | --- | --- | ---
archive all | 193 | 36.65 | 33.76 | 35.77 | 35.79 | +2.02 [+0.22, +3.88] | -0.87 [-2.22, +0.51]
archive WE | 93 | 36.96 | 34.52 | 35.70 | 35.94 | +1.19 [-1.18, +3.60] | -1.26 [-2.75, +0.24]
archive SP | 87 | 37.11 | 32.01 | 35.98 | 36.01 | +3.97 [+1.37, +6.97] | -1.14 [-3.62, +1.27]
archive ED | 13 | 31.25 | 40.06 | 34.93 | 33.20 | -5.13 [-14.18, +1.97] | +3.67 [-1.05, +8.86]
holdout all | 49 | 34.60 | 34.64 | 35.64 | 34.90 | +1.00 [-3.12, +5.10] | +1.04 [-1.29, +3.36]
holdout WE | 20 | 36.95 | 32.92 | 35.96 | 34.66 | +3.04 [-3.48, +10.14] | -0.99 [-3.39, +0.88]
holdout SP | 16 | 34.37 | 32.39 | 35.83 | 36.58 | +3.44 [-2.55, +10.49] | +1.45 [-3.53, +6.97]
holdout ED | 13 | 31.25 | 40.06 | 34.93 | 33.20 | -5.13 [-14.10, +1.90] | +3.67 [-0.93, +8.75]
transfer all | 144 | 37.34 | 33.46 | 35.82 | 36.09 | +2.36 [+0.41, +4.41] | -1.52 [-3.24, +0.14]
transfer WE | 73 | 36.96 | 34.95 | 35.63 | 36.29 | +0.68 [-1.78, +3.27] | -1.33 [-3.13, +0.43]
transfer SP | 71 | 37.73 | 31.92 | 36.01 | 35.88 | +4.09 [+1.23, +7.31] | -1.72 [-4.56, +1.00]
hand all | 16 | 36.21 | 35.73 | 32.47 | 34.39 | -3.26 [-10.11, +2.94] | -3.74 [-8.92, +1.06]
hand WE | 9 | 29.36 | 28.04 | 27.84 | 26.52 | -0.20 [-6.84, +7.19] | -1.52 [-7.81, +3.26]
hand SP | 2 | 68.60 | 61.46 | 61.46 | 61.46 | +0.00 | -7.14
hand ED | 5 | 35.58 | 39.28 | 29.20 | 37.74 | -10.08 | -6.38

## Archive diagnostics

Group | n | R1→2 | R2→5 | Valid | Similarity | Ceiling | Combined keeps | Simple keeps | Combined ungated | Simple ungated
--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---
archive all | 193 | 97.20 | 58.33 | 77.68 | 91.57 | 64.56 | 3 | 61 | 34.02 | 36.09
archive WE | 93 | 97.55 | 51.28 | 71.36 | 91.94 | 64.48 | 2 | 58 | 34.94 | 36.91
archive SP | 87 | 97.73 | 67.36 | 81.10 | 90.60 | 63.39 | 0 | 0 | 32.01 | 35.98
archive ED | 13 | 91.17 | 48.35 | 100.00 | 95.45 | 72.93 | 1 | 3 | 40.86 | 30.97

## Archive overlap by ring: frozen / combined / simple

Group | n | R3 | R4 | R5
--- | --- | --- | --- | ---
archive all | 193 | 67.67 / 64.40 / 66.61 | 31.20 / 27.92 / 30.83 | 11.07 / 8.96 / 9.89
archive WE | 93 | 70.65 / 67.82 / 69.47 | 30.58 / 27.73 / 29.62 | 9.66 / 8.00 / 8.02
archive SP | 87 | 64.99 / 60.15 / 62.95 | 32.79 / 26.21 / 32.71 | 13.56 / 9.67 / 12.28
archive ED | 13 | 64.23 / 68.38 / 70.63 | 24.93 / 40.75 / 26.88 | 4.61 / 11.04 / 7.28

## All six archive finalists

Group | n | diversity | mountain | density | reverse | triangle | combined
--- | --- | --- | --- | --- | --- | --- | ---
archive WE | 93 | 36.01 | 35.97 | 35.00 | 36.01 | 35.70 | 34.52
archive SP | 87 | 36.87 | 35.98 | 37.11 | 36.80 | 36.84 | 32.01
archive ED | 13 | 36.21 | 37.32 | 34.93 | 31.17 | 34.31 | 40.06

## Development winner weights

Group | n | Track | Similarity | Joint | Extra | Minimum similarity | Margin | Dev simple | Dev combined
--- | --- | --- | --- | --- | --- | --- | --- | --- | ---
WE | 59 | triangle | 1.01284 | 1.37039 | 2.21172 | 0.06949 | 0.17593 | 38.59 | 41.77
SP | 64 | mountain | 2.00215 | 1.15281 | 1.01539 | 0.3 | 0.0 | 36.98 | 41.59
ED | 54 | density | 0.31623 | 0.43535 | 1.95593 | 0.07586 | 0.05017 | 40.68 | 45.38

## E-District: fixed combined weights, one feature group muted

Muted | Archive IoU | Changed / 13 | Hand IoU | Changed / 5
---|---|---|---|---
none | 40.06 | 0 | 39.28 | 0
forward terms incl. interactions | 35.48 | 7 | 37.59 | 2
joint and interactions | 39.13 | 7 | 40.23 | 1
reverse and interactions | 36.73 | 9 | 44.51 | 3
diversity | 38.95 | 2 | 39.82 | 1
mountain area | 38.95 | 2 | 39.28 | 0
validity | 40.06 | 0 | 39.28 | 0
density | 40.69 | 4 | 34.81 | 2
stage support | 37.41 | 5 | 44.37 | 2
triangles | 38.10 | 9 | 40.23 | 4
