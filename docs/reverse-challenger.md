# Reverse-generation challenger v1

**Keep the stronger frozen control.** Starting at R5, the challenger cut average center error from 61.82 to 48.14 map pixels (22.1%) versus the [earlier inward-relative simulator](reverse-r5.md), with lower error in all 12 map/target comparisons. This is a comparison to the previous unbounded simulation, not to every possible reverse estimator.

In forward replay the challenger beat the original on eight of nine archive averages, but the stronger control had higher averages in all nine. Archive overlap went from 41.62% (original) to 45.48% (challenger), versus 54.27% (control). On hand captures the gain over original was only 0.07 percentage points, indistinguishable from noise. E-District R5 looked promising against the control on five hand captures but not on the archive. No production change.

The most transferable finding was the mountain-area weighting. With identical candidate draws and random seeds, turning it on improved mean forward overlap by 0.99 points on the archive and 1.15 on hand captures. This is a comparison within the simulator, not evidence that adding the same weight to the control would improve it. Test that separately on fresh matches.

## Separation and interpretation

- WE = World's Edge; SP = Storm Point; ED = E-District. Same complete archive as the [five reverse tests](reverse-r5.md). Reference pool 556 earlier Public paths. Public S31S2 and hand cases use earlier Public through S31S1 (211 WE, 194 SP, 151 ED); ALGS uses Public S30 only (152 WE, 130 SP). No hand or evaluation paths in the challenger reference pool.
- Evaluation: 49 later Public and 144 ALGS matches, 772 reverse targets and 579 forward targets. Separately, 36 hand-recorded matches with 81 available forward targets. ED has 13 archive evaluation matches, none ALGS. All 660 forward histories and targets checked against the cached baseline replay. No imputed missing targets.
- These are reused historical splits, not unseen prospective validation. Earlier results motivated the design. Fixed calls saved before this run's scoring; no selection or tuning on these scores. Reconstruction uses a known R5; forward inference never uses that match's future rings. Results cannot establish game generation order.
- All means weight calls equally. Brackets show paired 95% percentile intervals, resampling whole matches within each row 5,000 times (seed 994); omitted below six matches. Not adjusted for multiple comparisons or retraining variability. Deltas are challenger minus named comparator, calculated before rounding. Δ terrain is challenger minus the otherwise identical no-terrain variant.

## Method

**Generator.** On a 1355-pixel square, expand from R5 to R1 using map/stage median reference radii. At each step sample 16 historical pairs of travel fraction (clipped to 0–1 of the radius gap) and signed heading relative to map center. Rotate into the simulated center's inward frame. Score by −0.5 × squared difference in radial distance from the historical starting point in units of 110 px. Penalize crossing the map square by 20 plus overflow pixels. For R4 and R3 only, add eight times the candidate disk's mountain-free fraction. Draw via softmax (Gumbel maximum). This is a soft boundary preference, not guaranteed legality. No hard invalid-zone or 50% cutoff.

**Reverse test.** Generate 256 paths from each actual R5, never substituting measured intermediate centers. Score each stage's ensemble mean position by Euclidean error (lower better). Radial is the prior unbounded empirical simulator using 256 paths. The no-terrain generator retains boundary and location weighting.

**Forward test.** Generate 32,768 independent synthetic paths per map/reference bank and variant, seeded from historical reference R5 centers with 12 px Gaussian jitter per axis. For each revealed pair, weight simulated paths by Gaussian similarity of current location (width max of 35 px and next reference radius gap) and incoming displacement normalized by available travel (width 0.55). Apply the weighted mean normalized next offset to the observed parent using the reference median target radius. Each call starts from actual revealed history; no future center, radius or reverse reconstruction enters. Score disk intersection over union (IoU, higher better), not hit rate. Original is the frozen pair forecast; control is Hybrid2 on WE/SP and Terrain v4 on ED.

Run seed 413. Private prediction lock SHA-256: `2acc54f10502a85e120bfa80dd92557d255f5d9b17e9ade4f3243d243445684e`. Only aggregate findings are published.

## Reverse center error (px)

Group | Calls | Radial | No terrain | Challenger | Δ radial | Δ terrain
--- | --- | --- | --- | --- | --- | ---
All | 772 | 61.82 | 51.48 | 48.14 | -13.69 [-15.51, -11.88] | -3.34 [-4.10, -2.57]
Public | 196 | 59.87 | 51.75 | 48.26 | -11.61 [-14.98, -8.33] | -3.49 [-4.79, -2.17]
ALGS | 576 | 62.49 | 51.38 | 48.10 | -14.39 [-16.64, -12.25] | -3.29 [-4.23, -2.35]
WE R4 | 93 | 23.56 | 22.90 | 20.37 | -3.19 [-4.36, -2.02] | -2.53 [-3.43, -1.71]
WE R3 | 93 | 54.95 | 48.03 | 38.74 | -16.21 [-19.18, -13.17] | -9.30 [-11.12, -7.52]
WE R2 | 93 | 78.85 | 64.79 | 59.39 | -19.46 [-24.42, -14.40] | -5.41 [-7.38, -3.48]
WE R1 | 93 | 97.84 | 81.96 | 79.89 | -17.95 [-22.54, -13.43] | -2.08 [-3.02, -1.13]
SP R4 | 87 | 21.12 | 19.78 | 17.61 | -3.50 [-4.31, -2.73] | -2.16 [-2.84, -1.53]
SP R3 | 87 | 49.15 | 42.10 | 37.51 | -11.64 [-14.06, -9.01] | -4.59 [-6.62, -2.41]
SP R2 | 87 | 75.46 | 55.31 | 55.19 | -20.27 [-25.21, -15.38] | -0.12 [-1.80, +1.64]
SP R1 | 87 | 97.21 | 77.44 | 77.63 | -19.58 [-25.24, -14.01] | +0.18 [-0.89, +1.31]
ED R4 | 13 | 20.17 | 19.44 | 14.26 | -5.91 [-7.47, -4.45] | -5.18 [-7.23, -3.16]
ED R3 | 13 | 51.61 | 50.57 | 43.42 | -8.18 [-11.14, -5.26] | -7.14 [-10.63, -3.68]
ED R2 | 13 | 63.24 | 54.35 | 50.52 | -12.72 [-18.18, -7.08] | -3.84 [-8.07, +0.34]
ED R1 | 13 | 84.97 | 72.73 | 73.54 | -11.43 [-21.04, -1.62] | +0.81 [-1.16, +2.86]

## Forward IoU (%) — archive

Group | Calls | Original | Control | No terrain | Challenger | Δ original | Δ control | Δ terrain
--- | --- | --- | --- | --- | --- | --- | --- | ---
All | 579 | 41.62 | 54.27 | 44.48 | 45.48 | +3.86 [+2.17, +5.49] | -8.80 [-10.95, -6.80] | +0.99 [+0.65, +1.33]
Public | 147 | 40.37 | 52.59 | 45.97 | 47.07 | +6.70 [+3.13, +10.05] | -5.53 [-8.95, -2.06] | +1.10 [+0.49, +1.70]
ALGS | 432 | 42.04 | 54.85 | 43.97 | 44.93 | +2.89 [+1.13, +4.71] | -9.91 [-12.42, -7.49] | +0.96 [+0.57, +1.36]
WE R3 | 93 | 53.39 | 70.65 | 56.98 | 57.81 | +4.42 [+0.57, +8.19] | -12.84 [-16.73, -9.02] | +0.83 [+0.56, +1.10]
WE R4 | 93 | 35.77 | 40.82 | 38.85 | 40.62 | +4.85 [+1.19, +8.64] | -0.20 [-5.30, +5.04] | +1.77 [+0.60, +2.93]
WE R5 | 93 | 34.49 | 44.26 | 36.56 | 37.21 | +2.72 [-0.45, +5.95] | -7.06 [-11.92, -2.17] | +0.65 [-0.15, +1.45]
SP R3 | 87 | 52.19 | 64.99 | 55.22 | 55.86 | +3.67 [+0.60, +6.66] | -9.13 [-12.98, -5.23] | +0.64 [+0.45, +0.84]
SP R4 | 87 | 38.18 | 56.88 | 41.63 | 42.60 | +4.42 [+0.12, +8.44] | -14.28 [-19.46, -9.12] | +0.97 [-0.03, +1.93]
SP R5 | 87 | 38.38 | 50.16 | 36.96 | 37.62 | -0.76 [-4.99, +3.44] | -12.54 [-17.99, -7.05] | +0.66 [-0.22, +1.57]
ED R3 | 13 | 47.78 | 64.23 | 61.43 | 62.12 | +14.33 [+2.07, +24.97] | -2.11 [-8.54, +4.53] | +0.69 [+0.37, +0.97]
ED R4 | 13 | 24.99 | 37.19 | 35.41 | 36.74 | +11.75 [-1.16, +22.61] | -0.45 [-4.97, +3.46] | +1.33 [-0.27, +2.83]
ED R5 | 13 | 34.51 | 50.47 | 41.60 | 45.53 | +11.02 [+1.27, +21.02] | -4.94 [-10.38, +0.63] | +3.93 [+1.16, +6.72]

## Forward IoU (%) — hand captures

Group | Calls | Original | Control | No terrain | Challenger | Δ original | Δ control | Δ terrain
--- | --- | --- | --- | --- | --- | --- | --- | ---
All | 81 | 46.94 | 52.94 | 45.87 | 47.01 | +0.07 [-6.60, +6.61] | -5.93 [-11.99, -0.53] | +1.15 [+0.47, +1.86]
WE R3 | 15 | 55.91 | 58.97 | 54.93 | 55.43 | -0.47 [-9.17, +8.07] | -3.54 [-16.98, +9.14] | +0.50 [-0.05, +1.11]
WE R4 | 11 | 41.01 | 55.47 | 37.24 | 40.51 | -0.49 [-10.84, +10.78] | -14.96 [-29.06, +0.85] | +3.28 [+0.21, +6.34]
WE R5 | 9 | 45.00 | 40.31 | 36.79 | 38.68 | -6.31 [-19.28, +5.63] | -1.63 [-18.86, +16.46] | +1.89 [+0.10, +4.47]
SP R3 | 6 | 58.76 | 59.16 | 60.05 | 60.01 | +1.25 [-8.54, +11.19] | +0.85 [-12.60, +13.28] | -0.04 [-0.54, +0.44]
SP R4 | 6 | 50.31 | 44.68 | 31.52 | 30.77 | -19.54 [-37.62, -3.37] | -13.91 [-32.93, +1.42] | -0.75 [-2.89, +0.85]
SP R5 | 2 | 62.44 | 73.29 | 32.42 | 29.31 | -33.13 | -43.98 | -3.11
ED R3 | 15 | 44.38 | 63.72 | 56.98 | 57.49 | +13.11 [+2.47, +23.33] | -6.23 [-12.28, +0.08] | +0.51 [-0.04, +1.08]
ED R4 | 12 | 36.89 | 39.30 | 36.31 | 37.32 | +0.42 [-17.84, +16.68] | -1.99 [-13.65, +8.41] | +1.00 [-0.01, +2.04]
ED R5 | 5 | 44.00 | 46.73 | 49.19 | 53.88 | +9.88 | +7.14 | +4.69
