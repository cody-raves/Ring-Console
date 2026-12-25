# One complete R3–R5 path from R1 and R2

**Choosing a single path fixed containment but did not establish an overlap advantage over independent hotspots.** All 193 archive paths nested, compared with 111 of 193 independent peak sequences. Mean overlap rose 0.36 percentage points vs peaks (95% interval −0.91 to +1.60) but fell 2.86 points vs the frozen forecasts, which also always nested. Keep the frozen models.

World's Edge gained 1.44 points over peaks; Storm Point lost 0.40 and E-District lost 2.35. Only E-District exceeded the frozen model on average, with just 13 archive openings and no clear gain. Its five hand openings did not repeat that result. No map-specific changes selected.

## Whole-sequence check

For a match to count, the predicted R3 center must be inside actual R3, the R4 center inside actual R4 and the R5 center inside actual R5. This descriptive check is different from the predicted circles fitting inside one another or having high overlap.

Group | Matches | Frozen | Peak | Path
--- | --- | --- | --- | ---
Archive | 193 | 35 | 22 | 29
World's Edge | 93 | 13 | 9 | 14
Storm Point | 87 | 21 | 12 | 14
E-District | 13 | 1 | 1 | 1
Hand captures | 16 | 3 | 2 | 2

## Method and safeguards

- Replayed the [opening-pair simulator](opening-paths.md) using the same 8,192 draws per match (1,712,128 total) and S30 Public reference bank of 379 matches. Only map, R1 and R2 supplied from each evaluation match. All 627 smoothed 64×64 grids reproduced exactly. The original grid weights already reflect similarity to the observed opening.
- Path: among simulated paths whose R3 fits the measured R2, maximize the product of the three grid masses at the proposed R3, R4 and R5 centers. Equal weight in log space, first draw breaks ties. Use exact simulated coordinates and reference median radii. This ranks support across three separate maps of probability mass; it is not a calibrated joint probability. Check containment from R2 through R5 to 0.000001 px.
- Peak: [strongest cell independently](opening-hotspot.md) per stage. Frozen: Hybrid2 on World's Edge (WE) and Storm Point (SP), Terrain v4 on E-District (ED), rolling their own forecasts forward. All baseline overlaps and center errors reproduced. No actual R3–R5 fed into any forecast.
- All 209 selections locked before scoring. No fitting, tuning or deployment. Separate archive comparison: 49 later Public and 144 ALGS matches. Separate hand check: 16 complete captures using the same opening measurements as the prior test. Historical splits reused, not fresh prospective validation. Path lock SHA-256: `d48f9e96f43a3a26ba76a0a00f5764e89dce5a961e5e2c73ed07033d4bc51d43`.
- Tables: mean disk intersection over union (%) per call, higher better. Deltas = path minus comparator in percentage points before rounding. Paired 95% percentile intervals resample whole matches within row 5,000 times (seed 714), omitted below six matches. No correction for multiple comparisons or variation across simulation seeds. Error F/P/S = mean center error in 1355-panel pixels, frozen / peak / single path.

## Archive

Group | Calls | Frozen | Peak | Path | Δ peak | Δ frozen | Error F/P/S
--- | --- | --- | --- | --- | --- | --- | ---
All | 579 | 36.65 | 33.43 | 33.79 | +0.36 [-0.91, +1.60] | -2.86 [-5.43, -0.27] | 56.9 / 64.3 / 63.7
Public | 147 | 34.60 | 34.37 | 34.32 | -0.05 [-3.23, +3.41] | -0.27 [-5.55, +5.31] | 57.9 / 62.7 / 64.2
ALGS | 432 | 37.34 | 33.11 | 33.61 | +0.50 [-0.74, +1.72] | -3.74 [-6.61, -0.77] | 56.5 / 64.8 / 63.6
WE | 279 | 36.96 | 32.27 | 33.71 | +1.44 [-0.50, +3.54] | -3.25 [-6.83, +0.28] | 57.3 / 66.1 / 65.0
SP | 261 | 37.11 | 33.86 | 33.46 | -0.40 [-1.86, +1.06] | -3.65 [-7.35, -0.03] | 55.3 / 62.9 / 62.0
ED | 39 | 31.25 | 38.88 | 36.53 | -2.35 [-7.95, +2.75] | +5.28 [-7.60, +18.60] | 64.1 / 60.6 / 66.4
R3 | 193 | 67.67 | 63.34 | 64.43 | +1.09 [-0.58, +2.97] | -3.24 [-6.19, -0.42] | 38.9 / 46.0 / 43.9
R4 | 193 | 31.20 | 27.97 | 27.46 | -0.51 [-2.49, +1.42] | -3.74 [-7.53, +0.30] | 61.5 / 68.4 / 69.0
R5 | 193 | 11.07 | 8.99 | 9.48 | +0.50 [-1.63, +2.69] | -1.59 [-4.99, +1.55] | 70.3 / 78.5 / 78.3
WE R3 | 93 | 70.65 | 62.23 | 65.30 | +3.07 [+0.23, +6.08] | -5.35 [-9.43, -1.33] | 35.9 / 49.1 / 43.8
WE R4 | 93 | 30.58 | 26.47 | 25.98 | -0.50 [-3.63, +2.46] | -4.60 [-10.50, +1.20] | 63.0 / 70.0 / 71.5
WE R5 | 93 | 9.66 | 8.10 | 9.85 | +1.76 [-1.35, +5.35] | +0.20 [-4.20, +4.95] | 73.0 / 79.3 / 79.6
SP R3 | 87 | 64.99 | 63.75 | 62.43 | -1.32 [-3.56, +0.80] | -2.56 [-6.98, +1.84] | 41.3 / 43.8 / 45.3
SP R4 | 87 | 32.79 | 28.88 | 28.89 | +0.01 [-2.45, +2.34] | -3.90 [-9.33, +1.25] | 58.5 / 67.0 / 65.5
SP R5 | 87 | 13.56 | 8.94 | 9.06 | +0.12 [-2.59, +2.91] | -4.50 [-9.73, +0.31] | 66.2 / 77.8 / 75.1
ED R3 | 13 | 64.23 | 68.46 | 71.48 | +3.02 [-1.91, +7.42] | +7.25 [-4.88, +18.39] | 44.0 / 38.8 / 35.5
ED R4 | 13 | 24.93 | 32.50 | 28.40 | -4.10 [-13.27, +3.90] | +3.48 [-17.21, +24.25] | 69.9 / 66.2 / 73.5
ED R5 | 13 | 4.61 | 15.68 | 9.70 | -5.98 [-18.65, +3.23] | +5.10 [-5.81, +18.25] | 78.6 / 76.9 / 90.1

Nesting failures (frozen / peak / path): 0 / 82 / 0 of 193

Diagnostic split by whether independent peaks already nested:

Group | Calls | Frozen | Peak | Path | Δ peak | Δ frozen | Error F/P/S
--- | --- | --- | --- | --- | --- | --- | ---
Peak nested | 333 | 36.88 | 33.49 | 33.26 | -0.23 [-1.23, +0.75] | -3.62 [-7.24, -0.14] | 57.1 / 65.7 / 65.8
Peak not nested | 246 | 36.33 | 33.35 | 34.51 | +1.16 [-1.40, +3.84] | -1.83 [-5.64, +1.99] | 56.6 / 62.4 / 61.0

## Hand captures

Group | Calls | Frozen | Peak | Path | Δ peak | Δ frozen | Error F/P/S
--- | --- | --- | --- | --- | --- | --- | ---
All | 48 | 36.21 | 31.42 | 31.98 | +0.56 [-1.34, +2.54] | -4.23 [-12.97, +4.40] | 66.7 / 66.8 / 65.1
WE | 27 | 29.36 | 25.33 | 26.59 | +1.26 [-0.73, +3.91] | -2.77 [-13.72, +8.14] | 83.7 / 79.9 / 77.8
SP | 6 | 68.60 | 48.50 | 52.04 | +3.54 | -16.56 | 14.3 / 32.1 / 27.7
ED | 15 | 35.58 | 35.55 | 33.66 | -1.90 | -1.92 | 57.0 / 57.0 / 57.2
R3 | 16 | 64.87 | 56.93 | 57.35 | +0.43 [-3.13, +4.34] | -7.51 [-18.43, +3.53] | 46.5 / 57.1 / 56.5
R4 | 16 | 31.21 | 28.91 | 30.35 | +1.44 [-2.13, +5.55] | -0.85 [-13.36, +11.00] | 72.0 / 65.8 / 63.7
R5 | 16 | 12.55 | 8.43 | 8.23 | -0.20 [-1.37, +1.07] | -4.32 [-11.77, +2.74] | 81.5 / 77.5 / 75.0
WE R3 | 9 | 53.77 | 49.81 | 48.68 | -1.13 [-2.69, -0.09] | -5.09 [-18.51, +8.97] | 64.0 / 69.5 / 71.2
WE R4 | 9 | 25.37 | 19.88 | 23.65 | +3.77 [-2.03, +10.38] | -1.71 [-19.90, +15.74] | 87.7 / 81.4 / 75.7
WE R5 | 9 | 8.94 | 6.30 | 7.43 | +1.13 [+0.00, +2.66] | -1.51 [-7.96, +6.44] | 99.2 / 88.9 / 86.3
SP R3 | 2 | 90.28 | 52.96 | 64.10 | +11.14 | -26.18 | 8.8 / 51.6 / 37.2
SP R4 | 2 | 73.96 | 67.39 | 68.51 | +1.12 | -5.45 | 13.1 / 16.7 / 16.2
SP R5 | 2 | 41.56 | 25.16 | 23.51 | -1.65 | -18.05 | 21.1 / 28.2 / 29.7
ED R3 | 5 | 74.67 | 71.33 | 70.26 | -1.06 | -4.41 | 29.9 / 37.0 / 37.7
ED R4 | 5 | 24.62 | 29.77 | 27.15 | -2.62 | +2.53 | 67.3 / 57.4 / 61.1
ED R5 | 5 | 7.43 | 5.57 | 3.56 | -2.01 | -3.88 | 73.9 / 76.6 / 72.8

Nesting failures (frozen / peak / path): 0 / 5 / 0 of 16
