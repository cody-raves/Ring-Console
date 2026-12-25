# Which ring should guide whole-path selection?

**The map-specific rule improved on equal selection by 2.90 points but tied the frozen forecasts** on 193 archive matches: 36.66% mean circle overlap vs 36.65% frozen (paired difference +0.02 points before rounding, 95% interval −1.88 to +1.90). It gained 3.47 points vs frozen on later Public, lost 1.16 on ALGS and lost 0.30 on 16 separate hand checks. No production change.

- **World's Edge (WE): R3 priority, mountain track.** All three rings improved vs equal selection. Compared with frozen, 17 vs 13 full-path hits and +0.74 points mean overlap, but the interval includes zero. The track changed too; the combined R3 finalist scored similarly (37.67% vs 37.70%).
- **Storm Point (SP): R5 priority, combined.** Up 3.03 points vs equal, still 2.07 below frozen. Gains vs frozen on Public did not repeat on ALGS.
- **E-District (ED): equal, combined.** R4 emphasis raised archive R3 by 7.65 points and R5 by 2.02, but **R4 fell from 40.75% to 29.85%**. Mean overlap fell 0.41 points. On five hand checks R4 also fell (37.15% to 24.45%). All 13 archive ED cases are Public. The R4 difference is uncertain; this is not evidence against every kind of R4 anchor.

## A search limitation, not just a validation loss

On ED, even development R4 was lower for the dedicated search (39.32% vs 43.96%). Rescoring the equal winner with the 20/60/20 objective gave 44.81% vs 40.53% for the R4 winner. In fact **all three R4 searches missed an existing better development rule**, as did three other priority searches. Independent evolutionary runs can miss good solutions even with identical seeds and budgets. The development audit below compares all finalists without changing locked picks. Next test: seed each search with the equal winner and retain it as a minimum on the weighted objective; repeat with multiple seeds before drawing conclusions about the weight itself.

## Design

- Same [frozen unified 50](unified50.md) from 8,192 proposals per opening. Only R1 and R2 observed. No regeneration, splicing, or use of an actual R4 anchor. Frozen forecasts roll Hybrid2 (WE/SP) or Terrain v4 (ED) forward recursively. Each [confidence selector](five-selection.md) chooses one entire path or falls back to frozen. Reproduced all six equal-weight rules and their evaluation choices on each map.
- Four independent objectives per map: equal thirds or 60% IoU on the named ring and 20% each on the others. Six concurrent tracks per objective, 50 generations × 24 proposals = **86,400 development evaluations** across 72 runs, not necessarily unique. Same starting seeds across objectives (1175 + 500 × map index + track index, zero-based in finalist order), six elites, 18 crossed and mutated plus six fresh after generation one. Verified 3,600 generation logs, maxima, candidate hashes and containment.
- Lock each objective's track by highest weighted development score. Then select the map policy among those four winners by highest **unweighted** development mean. All evaluation choices saved before scoring. Report unweighted R3–R5 mean disk IoU (%) unless noted. Hits require all three predicted centers in their corresponding observed disks. Kept frozen counts fallbacks (all matches in the frozen baseline).
- Reference: 379 S30 Public. Development: 177 S31S1 Public (59 WE, 64 SP, 54 ED); also used in shortlist development and in ED Terrain v4 training. Evaluation matches separate: 49 S31S2 Public (holdout) + 144 ALGS (transfer) = archive. Hand checks separate. These historical splits have been examined before; not fresh confirmation. Paired differences in points before rounding; percentile intervals from 5,000 whole-match bootstrap draws (seed 716), omitted below six, no multiple-test correction. Repeated comparisons can differ slightly from resampling.
- SHA-256 rules: `e855adb96e0a2751d38d02215a7c10c5eddf329ff7647e64397081b55265a15c`; evaluation choices: `2423d181fb40946eadd6141e9770b837ebdddebea008803fc76ed6881571766d`.

## Mean overlap (%)

Group | n | Frozen | equal | R3 | R4 | R5 | Policy | Policy − equal | Policy − frozen
--- | --- | --- | --- | --- | --- | --- | --- | --- | ---
archive all | 193 | 36.65 | 33.76 | 36.14 | 34.16 | 34.70 | 36.66 | +2.90 [+1.11, +4.78] | +0.02 [-1.88, +1.90]
archive WE | 93 | 36.96 | 34.52 | 37.70 | 34.16 | 34.01 | 37.70 | +3.18 [+0.47, +5.80] | +0.74 [-1.67, +3.27]
archive SP | 87 | 37.11 | 32.01 | 34.37 | 33.33 | 35.04 | 35.04 | +3.03 [+0.42, +6.09] | -2.07 [-5.04, +0.82]
archive ED | 13 | 31.25 | 40.06 | 36.82 | 39.65 | 37.37 | 40.06 | +0.00 [+0.00, +0.00] | +8.80 [+1.11, +18.11]
holdout all | 49 | 34.60 | 34.64 | 36.43 | 34.27 | 35.71 | 38.07 | +3.43 [+0.36, +6.83] | +3.47 [+0.03, +7.18]
holdout WE | 20 | 36.95 | 32.92 | 36.84 | 32.58 | 32.81 | 36.84 | +3.92 [-2.56, +10.69] | -0.12 [-4.57, +4.83]
holdout SP | 16 | 34.37 | 32.39 | 35.61 | 32.03 | 37.99 | 37.99 | +5.60 [+1.13, +11.38] | +3.62 [-1.63, +8.75]
holdout ED | 13 | 31.25 | 40.06 | 36.82 | 39.65 | 37.37 | 40.06 | +0.00 [+0.00, +0.00] | +8.80 [+0.89, +17.80]
transfer all | 144 | 37.34 | 33.46 | 36.04 | 34.11 | 34.36 | 36.18 | +2.72 [+0.61, +4.90] | -1.16 [-3.38, +1.04]
transfer WE | 73 | 36.96 | 34.95 | 37.94 | 34.60 | 34.34 | 37.94 | +2.98 [+0.16, +5.97] | +0.97 [-1.88, +3.98]
transfer SP | 71 | 37.73 | 31.92 | 34.09 | 33.62 | 34.38 | 34.38 | +2.46 [-0.47, +5.87] | -3.35 [-6.76, -0.01]
hand all | 16 | 36.21 | 35.73 | 34.34 | 32.61 | 38.28 | 35.91 | +0.18 [-4.23, +4.84] | -0.30 [-7.19, +7.37]
hand WE | 9 | 29.36 | 28.04 | 26.60 | 24.42 | 26.19 | 26.60 | -1.44 [-8.25, +5.80] | -2.76 [-9.53, +2.85]
hand SP | 2 | 68.60 | 61.46 | 68.60 | 69.37 | 69.37 | 69.37 | +7.91 | +0.77
hand ED | 5 | 35.58 | 39.28 | 34.58 | 32.66 | 47.59 | 39.28 | +0.00 | +3.70

## Ring breakdown

Group | Objective | R3 | R4 | R5 | Mean Δ vs equal | Hits | Kept frozen
--- | --- | --- | --- | --- | --- | --- | ---
archive all | Frozen | 67.67 | 31.20 | 11.07 | +2.89 [+0.84, +4.90] | 35 | 193
archive all | equal | 64.40 | 27.92 | 8.96 | +0.00 [+0.00, +0.00] | 30 | 3
archive all | R3 | 68.75 | 29.65 | 10.02 | +2.38 [+0.44, +4.45] | 35 | 56
archive all | R4 | 65.54 | 27.58 | 9.34 | +0.40 [-1.44, +2.23] | 32 | 19
archive all | R5 | 66.17 | 28.68 | 9.27 | +0.94 [-1.02, +3.06] | 30 | 5
archive WE | Frozen | 70.65 | 30.58 | 9.66 | +2.45 [-0.06, +5.06] | 13 | 93
archive WE | equal | 67.82 | 27.73 | 8.00 | +0.00 [+0.00, +0.00] | 10 | 2
archive WE | R3 | 72.23 | 30.05 | 10.82 | +3.18 [+0.54, +5.90] | 17 | 0
archive WE | R4 | 68.01 | 26.83 | 7.65 | -0.35 [-2.75, +2.25] | 12 | 0
archive WE | R5 | 69.54 | 25.95 | 6.55 | -0.50 [-3.27, +2.36] | 8 | 4
archive SP | Frozen | 64.99 | 32.79 | 13.56 | +5.10 [+2.08, +8.31] | 21 | 87
archive SP | equal | 60.15 | 26.21 | 9.67 | +0.00 [+0.00, +0.00] | 17 | 0
archive SP | R3 | 64.16 | 29.67 | 9.28 | +2.36 [-0.56, +5.36] | 16 | 55
archive SP | R4 | 61.34 | 28.04 | 10.60 | +1.32 [-1.19, +3.99] | 17 | 19
archive SP | R5 | 62.01 | 30.78 | 12.34 | +3.03 [+0.32, +6.09] | 19 | 1
archive ED | Frozen | 64.23 | 24.93 | 4.61 | -8.80 [-17.79, -0.93] | 1 | 13
archive ED | equal | 68.38 | 40.75 | 11.04 | +0.00 [+0.00, +0.00] | 3 | 1
archive ED | R3 | 74.56 | 26.61 | 9.30 | -3.24 [-13.74, +6.65] | 2 | 1
archive ED | R4 | 76.04 | 29.85 | 13.06 | -0.41 [-12.75, +10.09] | 3 | 0
archive ED | R5 | 69.88 | 34.13 | 8.11 | -2.68 [-12.31, +4.20] | 3 | 0
hand ED | Frozen | 74.67 | 24.62 | 7.43 | -3.70 | 1 | 5
hand ED | equal | 74.34 | 37.15 | 6.34 | +0.00 | 1 | 0
hand ED | R3 | 70.68 | 30.43 | 2.63 | -4.70 | 0 | 0
hand ED | R4 | 71.47 | 24.45 | 2.04 | -6.62 | 0 | 0
hand ED | R5 | 78.82 | 41.65 | 22.30 | +8.31 | 2 | 0

## R4 emphasis minus equal, by ring

Group | n | R3 | R4 | R5
--- | --- | --- | --- | ---
archive all | 193 | +1.14 [-0.80, +3.24] | -0.34 [-3.06, +2.47] | +0.39 [-1.63, +2.48]
archive WE | 93 | +0.19 [-2.37, +3.14] | -0.90 [-4.53, +2.83] | -0.35 [-3.45, +2.62]
archive SP | 87 | +1.19 [-1.83, +4.33] | +1.84 [-1.66, +5.49] | +0.93 [-1.55, +3.77]
archive ED | 13 | +7.65 [-0.83, +17.20] | -10.90 [-28.94, +5.51] | +2.02 [-12.53, +16.23]
hand ED | 5 | -2.87 | -12.70 | -4.30

## Finalists: archive mean overlap (%)

Group | Objective | Locked | Dev mean | diversity | mountain | density | reverse | triangle | combined
--- | --- | --- | --- | --- | --- | --- | --- | --- | ---
WE | equal | combined | 41.77 | 35.78 | 36.23 | 37.02 | 35.87 | 36.63 | 34.52
WE | R3 | mountain | 42.53 | 35.49 | 37.70 | 36.97 | 35.97 | 34.42 | 37.67
WE | R4 | combined | 40.43 | 35.48 | 37.40 | 36.06 | 36.03 | 36.15 | 34.16
WE | R5 | combined | 42.15 | 35.79 | 36.11 | 37.05 | 35.72 | 35.91 | 34.01
SP | equal | combined | 41.59 | 33.97 | 36.89 | 37.79 | 35.98 | 35.10 | 32.01
SP | R3 | diversity | 37.75 | 34.37 | 37.08 | 37.10 | 37.24 | 35.57 | 35.55
SP | R4 | combined | 41.22 | 36.01 | 36.28 | 35.89 | 37.10 | 32.60 | 33.33
SP | R5 | combined | 41.88 | 36.33 | 36.21 | 37.14 | 36.12 | 36.16 | 35.04
ED | equal | combined | 45.38 | 35.20 | 32.39 | 33.56 | 33.35 | 38.01 | 40.06
ED | R3 | combined | 42.94 | 34.19 | 32.04 | 31.11 | 32.94 | 31.37 | 36.82
ED | R4 | combined | 41.34 | 29.52 | 35.66 | 31.45 | 30.18 | 30.28 | 39.65
ED | R5 | combined | 43.67 | 40.34 | 33.03 | 33.50 | 33.83 | 32.43 | 37.37

## Development audit: could an existing rule beat the new search?

Map | Priority | Own weighted score | Equal rule rescored | Best of all 24 rescored | Source
---|---|---|---|---|---
WE | equal | 41.77 | 41.77 | 42.53 | R3 mountain
WE | R3 | 55.54 | 54.07 | 55.54 | R3 mountain
WE | R4 | 38.48 | 40.16 | 40.16 | equal combined
WE | R5 | 32.49 | 31.09 | 32.49 | R5 combined
SP | equal | 41.59 | 41.59 | 41.88 | R5 combined
SP | R3 | 49.64 | 50.48 | 50.88 | R5 combined
SP | R4 | 41.50 | 41.62 | 41.62 | equal combined
SP | R5 | 33.30 | 32.68 | 33.30 | R5 combined
ED | equal | 45.38 | 45.38 | 45.38 | equal combined
ED | R3 | 55.33 | 55.61 | 55.61 | equal combined
ED | R4 | 40.53 | 44.81 | 44.81 | equal combined
ED | R5 | 33.88 | 35.71 | 35.71 | equal combined
