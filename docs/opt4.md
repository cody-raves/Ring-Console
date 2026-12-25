# Do better searches produce better ring forecasts?

**No overall upgrade.** Across 193 archive matches the best five-seed campaign average was 35.97% (specialization), compared with 36.65% frozen and 36.66% for the [previous map policy](anchor6.md). Only one of 20 pooled campaign/seed results beat frozen. Its 37.98% was a fresh start, not a repeatable winner. No production change.

[All 360 finalists, seeds, development and evaluation scores (CSV)](opt4-runners.csv). Selected = 1 marks the development winner within each map/campaign/replicate. Public is later Public only; missing ALGS means no cases.

- **E-District:** all 20 development-selected runs beat frozen on the same 13 Public matches. Preservation averaged 41.43%, +10.18 points vs frozen but only +1.38 vs prior (interval −2.98 to +6.27). R4 rose from 24.93% frozen to 40.73%, nearly identical to prior. All four campaign means also beat frozen on five hand checks. This reproduces a map-specific signal across seeds, not independent confirmation or evidence that preservation beats the prior rule.
- **Storm Point:** none of 20 beat frozen on the archive. Adaptive mutation improved development vs fresh (43.07 vs 39.67) while archive overlap fell (33.00 vs 35.23). The pattern is consistent with overfitting. More search alone is not the answer here.
- **World's Edge:** specialization picked the mountain track five times and averaged 36.89%, close to frozen but below prior. Its pooled cross-map range narrowed to 35.69–36.53 vs 34.54–37.98 fresh. Stability alone did not buy higher accuracy.
- **Transfer matters:** all four beat frozen on later Public but lost on ALGS; ED has no ALGS cases here. Only fresh beat frozen on the pooled hand checks. Next: test the existing ED challenger prospectively and investigate SP selection with match-grouped development folds, not another round of archive winner picking.

## Design and safeguards

Same [hashed unified 50](unified50.md) per opening from the unchanged 8,192-proposal generator. Only R1 and R2 observed at inference. Select a complete R3–R5 path or keep frozen using the [confidence gate and six feature tracks](five-selection.md): diversity, mountain, density, reverse, triangle, combined. Frozen is recursive Hybrid2 (WE/SP) or Terrain v4 (ED). Prior is the locked R3/WE, R5/SP, equal/ED policy, not the best score seen on each evaluation map.

Four cumulative designs, each independently restarted for every map and replicate:

1. **Fresh** (multiple-seed control): random initialization, keep six elites, 18 crossover children plus six fresh proposals after the first generation. Gaussian mutation SD 0.36 − 0.006g for zero-based generation g.
2. **Preserve:** replace four initial proposals with the same track's earlier equal, R3, R4 and R5 finalists. Preserve best equal-mean development performance, not necessarily identical weights. Verified no seeded runner regressed vs its strongest starting rule.
3. **Adaptive:** preservation plus SD 0.55 × (0.03/0.55)^(g/49), multiplied by 1 + 0.15 per consecutive generation without improvement, multiplier capped at two.
4. **Specialize:** adaptive plus four elite slots per track for equal and each 60/20/20 priority, allowing repeated winners, then fill two by equal score. Each priority supplies four first parents. Map-specific feature tracks compete independently. This tests priority-guided search, not a fixed deployment weight.

Three maps × four campaigns × five independent replicate streams × six concurrent tracks × 50 generations × 24 proposals = **432,000 development evaluations**, not necessarily unique. Matched random seeds across campaigns: 91000 + 1000 × map index + 10 × replicate index + track index, zero-based in listed order (WE, SP, ED). Verified all 18,000 logs, maxima, previous locks, pool hashes, nesting and saved picks. Each replicate uses its highest unweighted development mean across tracks. Rules and evaluation choices locked before outcome scoring. No best-seed selection.

Reference 379 S30 Public. Development 177 S31S1 Public (59 WE, 64 SP, 54 ED), also used for shortlist development and in ED Terrain v4 training. Separate archive = 49 S31S2 Public (holdout) + 144 ALGS (transfer); 16 hand matches separate. Previously studied splits, not new blind data. Overlap = disk IoU in percent, equal mean across rings, matches and five replicate scores, not averaged coordinates. Min/max and win counts use paired replicate numbers across maps. Intervals: 5,000 paired whole-match bootstrap resamples of seed-averaged differences, seed 826, 95% percentile, points before rounding. They do not capture new-seed uncertainty or adjust for repeated tests.

SHA-256 rules: `eb18e0dd52ffc6b1e9ba2ead768dd90c540cd508a9c84fdc1e2274ce03781a79`; evaluation choices: `77a6d1ee7326d10163ce77d25b76b3f1e0014d92a4dc98334a5ab5c4393376e0`.

## Mean overlap (%)

Group | n | Frozen | Prior | fresh | preserve | adaptive | specialize
--- | --- | --- | --- | --- | --- | --- | ---
archive all | 193 | 36.65 | 36.66 | 35.95 | 35.26 | 35.22 | 35.97
archive WE | 93 | 36.96 | 37.70 | 35.99 | 36.57 | 36.77 | 36.89
archive SP | 87 | 37.11 | 35.04 | 35.23 | 32.93 | 33.00 | 34.25
archive ED | 13 | 31.25 | 40.06 | 40.50 | 41.43 | 38.93 | 40.89
holdout all | 49 | 34.60 | 38.07 | 36.72 | 36.71 | 36.25 | 37.68
holdout WE | 20 | 36.95 | 36.84 | 35.61 | 35.63 | 35.51 | 36.78
holdout SP | 16 | 34.37 | 37.99 | 35.04 | 34.22 | 34.99 | 36.21
holdout ED | 13 | 31.25 | 40.06 | 40.50 | 41.43 | 38.93 | 40.89
transfer all | 144 | 37.34 | 36.18 | 35.69 | 34.76 | 34.87 | 35.39
transfer WE | 73 | 36.96 | 37.94 | 36.10 | 36.83 | 37.12 | 36.92
transfer SP | 71 | 37.73 | 34.38 | 35.27 | 32.64 | 32.55 | 33.81
hand all | 16 | 36.21 | 35.91 | 37.13 | 36.04 | 35.58 | 35.39
hand WE | 9 | 29.36 | 26.60 | 26.48 | 26.80 | 26.85 | 26.53
hand SP | 2 | 68.60 | 69.37 | 65.65 | 67.79 | 62.59 | 62.19
hand ED | 5 | 35.58 | 39.28 | 44.90 | 39.97 | 40.50 | 40.63

## Archive reproducibility

Group | Campaign | Min | Max | Beat frozen / 5 | Beat prior / 5 | Δ frozen | Δ prior | Δ fresh
--- | --- | --- | --- | --- | --- | --- | --- | ---
archive all | fresh | 34.54 | 37.98 | 1 | 1 | -0.69 [-1.96, +0.56] | -0.71 [-2.12, +0.66] | +0.00 [+0.00, +0.00]
archive all | preserve | 34.47 | 36.44 | 0 | 0 | -1.39 [-3.29, +0.50] | -1.40 [-2.50, -0.33] | -0.69 [-2.00, +0.58]
archive all | adaptive | 34.72 | 35.64 | 0 | 0 | -1.43 [-3.37, +0.46] | -1.44 [-2.59, -0.41] | -0.73 [-2.13, +0.59]
archive all | specialize | 35.69 | 36.53 | 0 | 0 | -0.67 [-2.62, +1.23] | -0.69 [-1.52, -0.00] | +0.02 [-1.36, +1.43]
archive WE | fresh | 34.35 | 38.05 | 1 | 1 | -0.97 [-2.60, +0.68] | -1.71 [-3.61, -0.02] | +0.00 [+0.00, +0.00]
archive WE | preserve | 35.73 | 37.11 | 1 | 0 | -0.39 [-2.36, +1.53] | -1.13 [-2.55, +0.16] | +0.58 [-0.71, +1.87]
archive WE | adaptive | 35.75 | 37.70 | 2 | 0 | -0.19 [-2.32, +2.06] | -0.93 [-1.85, -0.12] | +0.78 [-0.66, +2.26]
archive WE | specialize | 36.27 | 37.44 | 3 | 0 | -0.07 [-2.48, +2.35] | -0.81 [-1.54, -0.21] | +0.90 [-0.83, +2.68]
archive SP | fresh | 34.18 | 36.77 | 0 | 2 | -1.88 [-3.67, -0.26] | +0.19 [-1.94, +2.26] | +0.00 [+0.00, +0.00]
archive SP | preserve | 31.60 | 35.53 | 0 | 1 | -4.18 [-7.28, -1.14] | -2.11 [-4.05, -0.49] | -2.30 [-4.44, -0.16]
archive SP | adaptive | 32.40 | 34.50 | 0 | 0 | -4.12 [-7.55, -1.00] | -2.05 [-4.41, -0.12] | -2.23 [-4.75, +0.15]
archive SP | specialize | 33.11 | 35.07 | 0 | 1 | -2.86 [-5.88, +0.14] | -0.79 [-2.55, +0.48] | -0.97 [-3.12, +1.17]
archive ED | fresh | 36.97 | 45.65 | 5 | 2 | +9.25 [+3.54, +17.02] | +0.45 [-8.77, +7.26] | +0.00 [+0.00, +0.00]
archive ED | preserve | 39.06 | 43.29 | 5 | 4 | +10.18 [+1.55, +19.06] | +1.38 [-2.98, +6.27] | +0.93 [-6.42, +9.50]
archive ED | adaptive | 35.07 | 42.43 | 5 | 2 | +7.67 [+2.33, +13.51] | -1.13 [-6.62, +3.11] | -1.57 [-5.81, +2.60]
archive ED | specialize | 39.60 | 43.41 | 5 | 3 | +9.63 [+1.46, +18.41] | +0.83 [-1.24, +2.91] | +0.38 [-6.62, +8.84]

## Archive by ring (%)

Group | Method | R3 | R4 | R5
--- | --- | --- | --- | ---
archive all | Frozen | 67.67 | 31.20 | 11.07
archive all | Prior | 67.36 | 31.10 | 11.52
archive all | fresh | 67.14 | 30.58 | 10.13
archive all | preserve | 66.48 | 29.23 | 10.06
archive all | adaptive | 66.65 | 29.10 | 9.90
archive all | specialize | 66.97 | 30.05 | 10.90
archive WE | Frozen | 70.65 | 30.58 | 9.66
archive WE | Prior | 72.23 | 30.05 | 10.82
archive WE | fresh | 69.80 | 29.33 | 8.84
archive WE | preserve | 71.18 | 28.93 | 9.60
archive WE | adaptive | 71.32 | 28.97 | 10.03
archive WE | specialize | 71.33 | 29.10 | 10.25
archive SP | Frozen | 64.99 | 32.79 | 13.56
archive SP | Prior | 62.01 | 30.78 | 12.34
archive SP | fresh | 63.56 | 30.89 | 11.24
archive SP | preserve | 60.44 | 27.82 | 10.53
archive SP | adaptive | 60.95 | 27.99 | 10.06
archive SP | specialize | 61.64 | 29.50 | 11.62
archive ED | Frozen | 64.23 | 24.93 | 4.61
archive ED | Prior | 68.38 | 40.75 | 11.04
archive ED | fresh | 72.13 | 37.44 | 11.94
archive ED | preserve | 73.36 | 40.73 | 10.21
archive ED | adaptive | 71.35 | 37.49 | 7.95
archive ED | specialize | 71.39 | 40.61 | 10.65

## Development winners and archive scores by seed

Group | Campaign | Winning tracks (seeds 1–5) | Dev avg | 1 | 2 | 3 | 4 | 5
--- | --- | --- | --- | --- | --- | --- | --- | ---
WE | fresh | combined, triangle, combined, combined, combined | 41.22 | 36.85 | 34.54 | 36.17 | 34.35 | 38.05
WE | preserve | mountain, combined, combined, mountain, mountain | 43.07 | 36.90 | 35.73 | 37.11 | 36.53 | 36.57
WE | adaptive | mountain, combined, mountain, mountain, mountain | 42.92 | 37.70 | 35.75 | 36.38 | 36.78 | 37.26
WE | specialize | mountain, mountain, mountain, mountain, mountain | 42.58 | 37.02 | 36.97 | 36.27 | 37.44 | 36.75
SP | fresh | triangle, combined, triangle, combined, combined | 39.67 | 35.96 | 34.95 | 34.28 | 34.18 | 36.77
SP | preserve | combined, combined, combined, combined, combined | 42.44 | 31.72 | 31.81 | 31.60 | 33.99 | 35.53
SP | adaptive | combined, combined, combined, combined, combined | 43.07 | 32.40 | 32.65 | 32.69 | 34.50 | 32.74
SP | specialize | combined, combined, combined, combined, combined | 42.55 | 33.11 | 34.12 | 34.69 | 35.07 | 34.28
ED | fresh | combined, combined, combined, combined, combined | 44.71 | 36.97 | 43.43 | 38.14 | 38.32 | 45.65
ED | preserve | combined, combined, combined, combined, combined | 46.59 | 42.20 | 43.29 | 39.06 | 41.08 | 41.55
ED | adaptive | combined, combined, combined, combined, combined | 46.71 | 39.52 | 41.20 | 42.43 | 35.07 | 36.42
ED | specialize | combined, combined, combined, combined, combined | 46.00 | 43.41 | 40.81 | 39.60 | 39.85 | 40.75
