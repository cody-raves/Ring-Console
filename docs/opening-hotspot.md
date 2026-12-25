# Opening-only forecasts: strongest hotspot versus weighted average

**Changing just the center selection improved archive overlap by 4.95 percentage points, but still trailed the frozen controls by 3.22 points.** Keep the frozen forecasts. Peak beat mean on eight of nine archive map/target averages. Storm Point R3 gained 10.53 points over averaging, yet remained 1.24 points below Hybrid2. Public and ALGS both improved over the mean. The separate hand sample was inconclusive.

E-District had higher peak IoU than Terrain v4 for all three archive targets, but only 13 matches and all three paired intervals included zero. ED R4 favored the mean over the peak. The R5 advantage over the frozen model did not repeat in the five ED hand matches. No map-specific switch selected.

Two costs matter:

- Archive mean center error rose from 63.2 to 64.3 pixels despite better overlap. R5 peak error rose from 72.4 to 78.5 px. A gain in disk overlap need not mean a closer center on average.
- In 82 of 193 archive openings, R4 did not fit inside predicted R3 or R5 did not fit inside predicted R4 (tolerance 0.000001 px). In 58 openings the worst overhang exceeded 10 pixels. These are independent marginal predictions, not one valid path. An untested follow-up is to choose a single nested simulated sequence with high density across all three stages.

## Protocol

- Reused the [R1/R2-only sequence forecasts and maps](opening-paths.md), not the pooled images. Same 8,192 proposals per opening, smoothing, weights and radii. Verified input manifest and grid digests. No new sampling, training, selection by outcome or model changes.
- **Peak:** take the center of the highest-mass cell in each match's smoothed 64 × 64 grid separately for R3, R4 and R5. Break ties in row-major order. Add ((column, row) − 31.5) / 32 times (R2 radius − target radius) to the R2 center. All peak disks fit inside R2. No snapping or nesting repair. **Mean:** original weighted center of the same simulated paths. **Frozen:** Hybrid2 on World's Edge (WE) and Storm Point (SP); Terrain v4 on E-District (ED). Controls roll their own predictions forward, never reading revealed R3 or R4.
- S30 Public reference only (379 paths); comparison on 49 later Public and 144 ALGS openings, then 16 complete hand matches separately. No shared reference IDs or rounded openings within map. Historical evaluation sets have been studied before, not prospective validation. Same complete-path hand measurements as the opening study. All 627 peak calls saved before scoring; all frozen and mean scores reproduced. Prediction lock SHA-256: `521c33f7b4dfcd16937013d7f8fab16ec8580bbd8dad61d5d26ce9533817e14a`.
- Tables give mean disk intersection over union (%) per call. Deltas = peak minus comparator in percentage points before rounding. Brackets: paired 95% percentile intervals, 5,000 whole-match bootstrap draws per row (seed 714), omitted below six matches. Not adjusted for repeated testing. Error F/M/P = mean center error in pixels on the 1355-square map, frozen / mean / peak.

## Archive

Group | Calls | Frozen | Mean | Peak | Δ mean | Δ frozen | Error F/M/P
--- | --- | --- | --- | --- | --- | --- | ---
All | 579 | 36.65 | 28.48 | 33.43 | +4.95 [+2.97, +6.92] | -3.22 [-5.74, -0.78] | 56.9 / 63.2 / 64.3
Public | 147 | 34.60 | 30.23 | 34.37 | +4.14 [+0.41, +8.01] | -0.23 [-5.25, +5.09] | 57.9 / 60.7 / 62.7
ALGS | 432 | 37.34 | 27.89 | 33.11 | +5.22 [+3.03, +7.55] | -4.23 [-6.97, -1.43] | 56.5 / 64.1 / 64.8
R3 | 193 | 67.67 | 56.45 | 63.34 | +6.89 [+4.12, +9.58] | -4.33 [-7.35, -1.40] | 38.9 / 51.4 / 46.0
R4 | 193 | 31.20 | 23.48 | 27.97 | +4.49 [+1.20, +7.86] | -3.23 [-6.94, +0.58] | 61.5 / 65.9 / 68.4
R5 | 193 | 11.07 | 5.51 | 8.99 | +3.47 [+0.81, +6.28] | -2.09 [-5.43, +1.17] | 70.3 / 72.4 / 78.5
WE R3 | 93 | 70.65 | 58.70 | 62.23 | +3.53 [-0.37, +7.36] | -8.42 [-13.08, -3.87] | 35.9 / 50.4 / 49.1
WE R4 | 93 | 30.58 | 24.97 | 26.47 | +1.51 [-3.34, +6.63] | -4.10 [-9.61, +1.49] | 63.0 / 65.1 / 70.0
WE R5 | 93 | 9.66 | 5.09 | 8.10 | +3.00 [-0.76, +6.92] | -1.56 [-5.47, +2.32] | 73.0 / 71.5 / 79.3
SP R3 | 87 | 64.99 | 53.23 | 63.75 | +10.53 [+6.27, +14.63] | -1.24 [-5.59, +2.95] | 41.3 / 53.2 / 43.8
SP R4 | 87 | 32.79 | 20.10 | 28.88 | +8.79 [+4.08, +13.69] | -3.91 [-8.87, +1.11] | 58.5 / 68.5 / 67.0
SP R5 | 87 | 13.56 | 5.04 | 8.94 | +3.90 [+0.06, +7.80] | -4.62 [-9.55, +0.28] | 66.2 / 74.1 / 77.8
ED R3 | 13 | 64.23 | 61.95 | 68.46 | +6.51 [-2.48, +15.23] | +4.23 [-5.27, +14.26] | 44.0 / 46.4 / 38.8
ED R4 | 13 | 24.93 | 35.46 | 32.50 | -2.96 [-16.18, +10.44] | +7.57 [-10.54, +27.06] | 69.9 / 55.0 / 66.2
ED R5 | 13 | 4.61 | 11.70 | 15.68 | +3.99 [-9.08, +18.60] | +11.08 [-4.40, +30.17] | 78.6 / 67.1 / 76.9

Openings with at least one nesting failure: 82 of 193

## Hand captures

Group | Calls | Frozen | Mean | Peak | Δ mean | Δ frozen | Error F/M/P
--- | --- | --- | --- | --- | --- | --- | ---
All | 48 | 36.21 | 30.23 | 31.42 | +1.19 [-5.22, +7.62] | -4.79 [-14.16, +4.81] | 66.7 / 62.8 / 66.8
R3 | 16 | 64.87 | 59.71 | 56.93 | -2.79 [-12.45, +6.93] | -7.94 [-19.93, +3.72] | 46.5 / 49.1 / 57.1
R4 | 16 | 31.21 | 23.83 | 28.91 | +5.08 [-5.08, +15.31] | -2.30 [-15.56, +11.04] | 72.0 / 66.1 / 65.8
R5 | 16 | 12.55 | 7.14 | 8.43 | +1.29 [-6.63, +9.28] | -4.12 [-11.55, +2.99] | 81.5 / 73.2 / 77.5
WE R3 | 9 | 53.77 | 57.56 | 49.81 | -7.75 [-20.68, +6.88] | -3.97 [-17.75, +10.80] | 64.0 / 53.4 / 69.5
WE R4 | 9 | 25.37 | 23.63 | 19.88 | -3.75 [-12.48, +5.07] | -5.48 [-24.60, +15.10] | 87.7 / 68.5 / 81.4
WE R5 | 9 | 8.94 | 5.75 | 6.30 | +0.55 [-4.58, +6.35] | -2.64 [-9.94, +4.69] | 99.2 / 76.3 / 88.9
SP R3 | 2 | 90.28 | 58.04 | 52.96 | -5.08 | -37.32 | 8.8 / 44.4 / 51.6
SP R4 | 2 | 73.96 | 25.40 | 67.39 | +41.98 | -6.58 | 13.1 / 53.9 / 16.7
SP R5 | 2 | 41.56 | 0.59 | 25.16 | +24.57 | -16.40 | 21.1 / 64.8 / 28.2
ED R3 | 5 | 74.67 | 64.27 | 71.33 | +7.06 | -3.35 | 29.9 / 43.1 / 37.0
ED R4 | 5 | 24.62 | 23.57 | 29.77 | +6.20 | +5.15 | 67.3 / 66.5 / 57.4
ED R5 | 5 | 7.43 | 12.27 | 5.57 | -6.71 | -1.87 | 73.9 / 70.9 / 76.6

Openings with at least one nesting failure: 5 of 16
