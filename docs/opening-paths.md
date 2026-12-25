# From R1 and R2 to three center distributions

**Keep the frozen forecasts.** The sequence mean lost 8.16 percentage points of archive circle overlap (28.48% vs 36.65%). ED R4 and R5 favored sequences numerically, but both intervals cross zero. Across the 193 archive openings the R5 80%-mass region captured 149 of 193 centers in 30.2% of the nominal possible area on average. This concentrates uncertainty but did not beat an equal-area region around the frozen forecast.

## Opening-only protocol

All forecasts stop reading the match at R2. R5 is the last recorded circle, not a proven final closure. Reference paths: 379 earlier S30 Public matches (152 World's Edge, 130 Storm Point, 97 E-District). No fitting on S31S1, later Public S31S2, ALGS or hand matches. The [reverse study](reverse50.md) split checks exclude shared IDs and rounded openings across roles. Evaluation uses the same previously studied 193 archive matches (49 Public, 144 ALGS) and 16 separate complete hand matches. Not prospective validation. No production change.

1. Per opening, propose 8,192 possible R5 centers inside R2, half uniform by area and half from nearby reference endings with 18 px Gaussian jitter (fall back to uniform if unavailable or outside). Use reference median radii, seed 9851 + opening index.
2. Expand each R5 through R4, R3, R2 and R1 using the [terrain-weighted reverse generator](reverse-challenger.md). Keep simulations whose R3 fits the actual R2, so R3–R5 are nested within it. Weight by exp(−½[(R1 center error / 70)² + (R2 center error / 32)²]) in 1355-square pixels. Normalize within opening. These are heuristic weights, not known game probabilities.
3. Forecast each center by its weighted mean, not the brightest pixel. Form a separate 64×64 grid relative to R2 for each future stage. Scale by R2 radius minus target radius. Smooth with a two-cell Gaussian, clip outside the disk with a cell-edge allowance, normalize to unit mass. The predicted disk and the high-mass region answer different questions.
4. Compare to the [frozen controls](reverse-rerank.md): Hybrid2 (WE/SP), Terrain v4 (ED), recursively feeding their own calls back, never actual later rings. All 193 archive R3 controls match the earlier cache. For 11 of 16 hand captures, complete-path R2 measurements differ from opening-frame measurements (center shift up to 0.65 px); both methods used the same complete-path opening and those controls were rechecked on that input. Hand results are retrospective only. Both forecast sequences and grids locked before scoring. No hand-picked best-of-8,192 scoring.

![Opening forecasts averaged by stage and map](opening-pooled.png)

These are aggregate forecasts, not observed endings or one universal prediction per map. Each archive match contributes equally on a 256-square grid, smoothed by 1.5 cells for display. Each panel uses square-root intensity relative to its own peak. ED has only 13 archive matches.

![First public holdout per map with actual and predicted centers](opening-examples.png)

The nine examples show the first public holdout per map, not selected by score. Each view is centered on R2 and zoomed to the nominal center range of the target. Markers are added after scoring.

## How to read the tables

Frozen and Sequence = mean disk intersection over union (%) per call; higher is better. Δ is sequence minus frozen in percentage points, with paired 95% percentile intervals from 5,000 whole-match bootstrap resamples (seed 812, suppressed below six matches). Error = mean center distance in map pixels, frozen / sequence. No multiple-testing or simulation-seed adjustment.

For each mass level, take the highest-weight cells until their sum reaches the requested level. Hit = percent of observed centers inside those cells; area = average selected area as a percent of the nominal feasible center disk. For example, 80% mass does not mean 80% of the whole map. Cells outside the grid cannot score a hit. Raw coverage is not a guarantee of calibration for a particular match.

209 × 8,192 = 1,712,128 proposed paths. Median 2,619 per opening passed containment (range 1,013–4,564); median effective weighted count 603 (1 / sum of squared normalized weights). All 627 distributions sum to one within numerical precision. Prediction lock SHA-256: `7ad23e978de845be482e1ae1b851b329009361508adaaffd48bd2d132d6d358f`.

## Equal-area check (archive)

Additional diagnostic after scoring: select exactly as many feasible grid cells as the 80% region, nearest to the frozen predicted center. This is not a native frozen probability model. Paired match bootstrap as below, seed 918. None of the differences clearly excludes zero.

Group | Heatmap hit % | Frozen area hit % | Δ pp
--- | --- | --- | ---
All | 82.2 | 81.7 | +0.5 [-4.5, +5.5]
R3 | 86.5 | 82.9 | +3.6 [-2.1, +9.3]
R4 | 82.9 | 81.9 | +1.0 [-5.2, +7.3]
R5 | 77.2 | 80.3 | -3.1 [-10.4, +4.1]

## Archive

Group | Calls | Frozen | Sequence | Δ pp | Error px F/S | 50% hit / area | 80% hit / area
--- | --- | --- | --- | --- | --- | --- | ---
All | 579 | 36.65 | 28.48 | -8.16 [-10.90, -5.37] | 56.9 / 63.2 | 50.1 / 16.0 | 82.2 / 37.2
Public | 147 | 34.60 | 30.23 | -4.37 [-10.09, +1.54] | 57.9 / 60.7 | 50.3 / 16.3 | 85.0 / 37.7
ALGS | 432 | 37.34 | 27.89 | -9.46 [-12.64, -6.52] | 56.5 / 64.1 | 50.0 / 15.9 | 81.2 / 37.1
All R3 | 193 | 67.67 | 56.45 | -11.21 [-13.84, -8.57] | 38.9 / 51.4 | 52.8 / 20.4 | 86.5 / 46.0
All R4 | 193 | 31.20 | 23.48 | -7.72 [-12.05, -3.40] | 61.5 / 65.9 | 50.8 / 15.1 | 82.9 / 35.5
All R5 | 193 | 11.07 | 5.51 | -5.56 [-8.96, -2.29] | 70.3 / 72.4 | 46.6 / 12.5 | 77.2 / 30.2
WE R3 | 93 | 70.65 | 58.70 | -11.95 [-15.82, -8.04] | 35.9 / 50.4 | 51.6 / 25.5 | 86.0 / 54.5
WE R4 | 93 | 30.58 | 24.97 | -5.61 [-11.70, +0.58] | 63.0 / 65.1 | 49.5 / 17.8 | 87.1 / 40.3
WE R5 | 93 | 9.66 | 5.09 | -4.56 [-9.01, -0.19] | 73.0 / 71.5 | 48.4 / 14.3 | 79.6 / 33.3
SP R3 | 87 | 64.99 | 53.23 | -11.76 [-15.76, -7.66] | 41.3 / 53.2 | 54.0 / 14.7 | 87.4 / 36.5
SP R4 | 87 | 32.79 | 20.10 | -12.70 [-18.51, -6.74] | 58.5 / 68.5 | 49.4 / 12.3 | 78.2 / 30.5
SP R5 | 87 | 13.56 | 5.04 | -8.52 [-14.32, -3.22] | 66.2 / 74.1 | 44.8 / 10.7 | 72.4 / 26.9
ED R3 | 13 | 64.23 | 61.95 | -2.28 [-9.55, +5.06] | 44.0 / 46.4 | 53.8 / 21.6 | 84.6 / 48.8
ED R4 | 13 | 24.93 | 35.46 | +10.54 [-8.70, +28.69] | 69.9 / 55.0 | 69.2 / 14.7 | 84.6 / 35.0
ED R5 | 13 | 4.61 | 11.70 | +7.09 [-5.03, +21.03] | 78.6 / 67.1 | 46.2 / 12.4 | 92.3 / 29.2

## Hand checks

Group | Calls | Frozen | Sequence | Δ pp | Error px F/S | 50% hit / area | 80% hit / area
--- | --- | --- | --- | --- | --- | --- | ---
All | 48 | 36.21 | 30.23 | -5.98 [-16.84, +5.02] | 66.7 / 62.8 | 43.8 / 18.3 | 75.0 / 40.5
All R3 | 16 | 64.87 | 59.71 | -5.15 [-16.70, +6.13] | 46.5 / 49.1 | 37.5 / 24.7 | 68.8 / 51.6
All R4 | 16 | 31.21 | 23.83 | -7.37 [-21.30, +7.22] | 72.0 / 66.1 | 50.0 / 16.9 | 81.2 / 38.8
All R5 | 16 | 12.55 | 7.14 | -5.40 [-17.40, +6.90] | 81.5 / 73.2 | 43.8 / 13.2 | 75.0 / 31.1
WE R3 | 9 | 53.77 | 57.56 | +3.78 [-12.80, +18.47] | 64.0 / 53.4 | 33.3 / 29.9 | 66.7 / 60.6
WE R4 | 9 | 25.37 | 23.63 | -1.73 [-19.53, +15.69] | 87.7 / 68.5 | 44.4 / 20.5 | 88.9 / 46.1
WE R5 | 9 | 8.94 | 5.75 | -3.19 [-6.74, -0.24] | 99.2 / 76.3 | 44.4 / 15.5 | 77.8 / 36.1
SP R3 | 2 | 90.28 | 58.04 | -32.24 | 8.8 / 44.4 | 0.0 / 10.9 | 50.0 / 24.7
SP R4 | 2 | 73.96 | 25.40 | -48.56 | 13.1 / 53.9 | 50.0 / 9.4 | 100.0 / 23.0
SP R5 | 2 | 41.56 | 0.59 | -40.96 | 21.1 / 64.8 | 50.0 / 8.1 | 100.0 / 20.2
ED R3 | 5 | 74.67 | 64.27 | -10.41 | 29.9 / 43.1 | 60.0 / 20.8 | 80.0 / 46.0
ED R4 | 5 | 24.62 | 23.57 | -1.05 | 67.3 / 66.5 | 60.0 / 13.5 | 60.0 / 32.0
ED R5 | 5 | 7.43 | 12.27 | +4.84 | 73.9 / 70.9 | 40.0 / 10.9 | 60.0 / 26.3
