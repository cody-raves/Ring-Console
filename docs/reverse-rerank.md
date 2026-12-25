# Can reverse generation choose among frozen forecasts?

**Keep the frozen pick.** On 579 archive calls, raw reverse ranking reduced mean circle overlap by 5.58 percentage points. Requiring a 50% score advantage still cost 2.03 points. Both later Public and ALGS declined. On 81 hand captures the changes were +1.51 and +0.17 points, with intervals spanning zero. No production changes.

There was room to improve: 350/579 archive and 54/81 hand calls had a better candidate. On the archive, reverse ranking helped 169 times, hurt 242 and left 168 unchanged. A circle that can reproduce the history is not necessarily the most likely next circle: this score does not include a candidate prior or calibrate each forward model's reliability.

The largest hand gains (WE R5, nine calls; SP R3, six) ran opposite to the larger archive results. On ED the guard never switched. No map/stage showed a reliable replicated gain. Avoid choosing switches from these evaluation tables.

## Protocol

- Same historical splits as [reverse challenger v1](reverse-challenger.md). Reference paths only from earlier Public: S30 for ALGS, through S31S1 for later Public and hand. Evaluation: 49 later Public and 144 ALGS matches, separately 36 hand matches. No evaluation openings in the corresponding reference banks. These splits have been studied before; this is retrospective, not untouched prospective validation.
- WE (World's Edge) and SP (Storm Point): frozen Hybrid2 first, then Hybrid1, Local and App; add Hybrid3 at R5 and Hybrid4 at WE R5. ED (E-District): Terrain v4 first, then v2 and v1. Use common coverage across cohorts; no models available only on particular evaluation splits. Near-duplicate coordinates collapsed. Rank only existing calls, never blend or move circles.
- For each candidate R3, R4 or R5, simulate 512 paths back to R1 using the v1 expansion weights (16 proposals per step, radial distance, map boundary and mountain-free area at R4 and R3). Start at the candidate, use only previously visible radii for outer stages, never reset simulated centers. Same random draws across alternatives, derived from map, stage, reference seasons and seed 718.
- Per path, sum squared distances to all already revealed centers, each divided by the square of 0.55 times that step's radius gap. Score = mean of exp(−sum/2) over paths. This is a similarity, not a calibrated probability. Reverse takes the maximum; Guard keeps the frozen first option unless the maximum exceeds 1.5 times its score. Ties favor earlier options.
- Ranking consumed only candidate circles from the cached forecasts, reference paths, masks and revealed history. Both rules and choices saved before scoring; all candidate IoUs recomputed and checked against cached scores (maximum difference zero). Lock SHA-256: `4e7fcd8d941bab31d62eb8d551eabd6cf874b237b2463c033d0bfd3d10305cc4`.

## Reading the tables

Mean intersection over union (%) per call, higher better. Choice counts calls with multiple distinct options. Ceiling picks the best **after** reveal, for diagnosis only. Deltas vs frozen in percentage points before rounding. Paired 95% percentile intervals resample matches within row (5,000 draws, seed 817), omitted below six matches. No multiple-comparison adjustment or simulation-seed uncertainty. W/L counts improved/worsened calls; remaining calls tied.

## Archive

Group | Calls | Choice | Frozen | Reverse | Guard | Ceiling | Reverse Δ | Guard Δ | Reverse W/L | Guard W/L
--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---
All | 579 | 579 | 54.27 | 48.70 | 52.25 | 62.08 | -5.58 [-7.31, -3.89] | -2.03 [-3.02, -1.06] | 169/242 | 14/41
Public | 147 | 147 | 52.59 | 48.18 | 50.76 | 60.62 | -4.41 [-7.59, -1.40] | -1.83 [-3.74, -0.04] | 38/52 | 5/8
ALGS | 432 | 432 | 54.85 | 48.87 | 52.75 | 62.58 | -5.98 [-8.05, -3.92] | -2.10 [-3.23, -1.00] | 131/190 | 9/33
WE R3 | 93 | 93 | 70.65 | 58.04 | 64.36 | 75.54 | -12.61 [-17.34, -7.94] | -6.29 [-10.34, -2.38] | 17/55 | 3/17
WE R4 | 93 | 93 | 40.82 | 38.81 | 40.93 | 50.82 | -2.01 [-6.44, +2.43] | +0.11 [-1.86, +2.06] | 36/29 | 2/2
WE R5 | 93 | 93 | 44.26 | 42.09 | 42.83 | 55.34 | -2.18 [-5.59, +1.18] | -1.43 [-3.54, +0.35] | 41/33 | 2/5
SP R3 | 87 | 87 | 64.99 | 59.46 | 63.00 | 70.07 | -5.53 [-9.05, -2.43] | -1.99 [-4.60, +0.00] | 20/38 | 0/3
SP R4 | 87 | 87 | 56.88 | 46.92 | 55.17 | 62.97 | -9.96 [-15.32, -4.78] | -1.70 [-4.32, +0.93] | 17/51 | 2/8
SP R5 | 87 | 87 | 50.16 | 46.72 | 48.49 | 60.80 | -3.44 [-8.18, +1.12] | -1.67 [-4.47, +0.98] | 34/31 | 5/6
ED R3 | 13 | 13 | 64.23 | 64.26 | 64.23 | 72.27 | +0.04 [-1.91, +2.02] | +0.00 [+0.00, +0.00] | 1/1 | 0/0
ED R4 | 13 | 13 | 37.19 | 37.29 | 37.19 | 41.30 | +0.10 [-1.77, +1.79] | +0.00 [+0.00, +0.00] | 2/1 | 0/0
ED R5 | 13 | 13 | 50.47 | 48.75 | 50.47 | 54.44 | -1.73 [-6.98, +3.62] | +0.00 [+0.00, +0.00] | 1/3 | 0/0

## Hand captures

Group | Calls | Choice | Frozen | Reverse | Guard | Ceiling | Reverse Δ | Guard Δ | Reverse W/L | Guard W/L
--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---
All | 81 | 81 | 52.94 | 54.46 | 53.12 | 66.17 | +1.51 [-2.44, +5.49] | +0.17 [-2.04, +2.25] | 24/20 | 4/2
WE R3 | 15 | 15 | 58.97 | 55.93 | 56.21 | 72.42 | -3.05 [-18.61, +12.41] | -2.76 [-13.11, +6.83] | 6/7 | 1/2
WE R4 | 11 | 11 | 55.47 | 52.63 | 55.47 | 65.00 | -2.84 [-7.91, +0.82] | +0.00 [+0.00, +0.00] | 3/5 | 0/0
WE R5 | 9 | 9 | 40.31 | 58.81 | 40.33 | 73.36 | +18.50 [+6.95, +30.91] | +0.03 [+0.00, +0.08] | 7/1 | 1/0
SP R3 | 6 | 6 | 59.16 | 71.42 | 68.37 | 73.04 | +12.26 [+1.31, +23.97] | +9.22 [+0.00, +20.92] | 3/1 | 2/0
SP R4 | 6 | 6 | 44.68 | 39.78 | 44.68 | 56.13 | -4.90 [-19.29, +4.36] | +0.00 [+0.00, +0.00] | 2/2 | 0/0
SP R5 | 2 | 2 | 73.29 | 72.92 | 73.29 | 73.41 | -0.37 | +0.00 | 0/1 | 0/0
ED R3 | 15 | 15 | 63.72 | 63.72 | 63.72 | 73.82 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0/0 | 0/0
ED R4 | 12 | 12 | 39.30 | 40.25 | 39.30 | 50.05 | +0.94 [-1.04, +3.48] | +0.00 [+0.00, +0.00] | 2/2 | 0/0
ED R5 | 5 | 5 | 46.73 | 42.39 | 46.73 | 53.76 | -4.35 | +0.00 | 1/1 | 0/0
