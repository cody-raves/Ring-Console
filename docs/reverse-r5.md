# Reconstructing earlier rings from R5

**The strongest pattern changes by stage.** In held-out matches the R4 and R3 disks contained 3.8–6.0 percentage points more mountain-free area than matched reflections across the three maps. By R2 that difference was under 0.3 points in either direction. Center exclusions were inconsistent. This favors investigating area over blanket center vetoes; it does not identify a playable threshold.

R2→R1 usually took nearly all available travel toward map center. The map boundary explains much of the advantage over random headings. After accounting for it, the inward-relative simulation still scored better at R1 on all three maps and at R2 and R3 on Storm Point. No map showed a clear advantage at R4. Adding the R5–R4–R3 triangle to the last leg for R2 gave mixed results; all three paired intervals crossed zero.

These are retrospective associations. R5 is the last recorded circle, not a verified final closure. The data cannot establish generation order, timing, rejection rules or live accuracy gains. No predictor changed.

## Data and comparisons

749 distinct complete Atlas paths across World's Edge (WE), Storm Point (SP) and E-District (ED). Earlier Public reference pool: 556. Evaluation: 49 Public S31S2 and 144 ALGS (PL and Playoffs), 193 matches × four steps = 772 observations. Public uses references through S31S1 (WE 211, SP 194, ED 151); ALGS uses S30 only (152 WE, 130 SP). No hand captures, validation fitting or model selection. These splits have been examined before, not a fresh blind sample. ED has only 13 evaluation paths and no ALGS comparison.

Each row is a separate map and expansion. Brackets: paired percentile 95% bootstrap intervals over matches within row (5,000 draws, seed 67), exploratory without multiple-testing correction or reference resampling. Dashes indicate unavailable comparisons.

- **Travel and angle:** observed displacement divided by outer minus inner radius, and absolute heading deviation from the line to the 1355-square map center. 100% means tangency; rounded measurements can exceed it.
- **Terrain:** reflect the observed outward step across that line, preserving distance and absolute angle. Require both disks inside the square. Compare nearest-pixel mask hits at the outer center and mean mountain-free disk area using rounded reference median outer radius. Invalid-zone overlay unavailable on ED. These are proxies, not exact game legality. A mirrored site is not necessarily a possible spawn.
- **Succession:** predict the next heading as a unit-vector target in the inward frame from measured inner history. Fixed Gaussian kernel ridge (penalty 2, standardized feature scale floor 0.15, exponent −½ mean squared standardized difference). Add normalized leg components and lengths, then signed turn sine/cosine, absolute sine and paired displacement relative to combined radius gap. Report mean squared vector error including magnitude uncertainty, lower better. Delta compares deepest available history with one fewer center. No incoming triangle exists for the first two steps.
- **Simulation:** start 256 paths per match per method with only the measured R5 and map. Independently sample earlier Public travel fraction and signed inward-relative deviation together at each stage, cap fraction at one and use median reference radii. Compare uniform random heading with identical travel. No resetting to actual centers. Rows name the final step of the cumulative simulation. Lower energy score is better: mean distance to truth minus half the mean distance between independent simulated pairs, in map pixels. Delta = inward-relative minus uniform. Center error is mean distance from the inward-relative ensemble centroid to truth. Separate cohort rows use this same unbounded run (seed 7241).
- **Boundary check:** repeat both methods (seed 7242), retry headings up to 64 times to keep each larger disk inside the square. Retries sample the respective marginal heading distribution. If unsuccessful move toward the nearest allowed center up to the travel budget, prioritizing nesting; some paths may still exceed map bounds. Fallback percentages are per step. This sensitivity check is approximate, especially for SP R1. Neither simulation uses terrain.

## 1–2. Travel and heading

Map | Step | n | Median travel % | ≥90% travel % | Median offset ° | Within 45° %
--- | --- | --- | --- | --- | --- | ---
WE | 5→4 | 93 | 86.2 | 36.6 | 72.7 | 32.3
WE | 4→3 | 93 | 87.6 | 44.1 | 86.6 | 31.2
WE | 3→2 | 93 | 91.0 | 50.5 | 49.6 | 46.2
WE | 2→1 | 93 | 99.6 | 92.5 | 15.9 | 93.5
SP | 5→4 | 87 | 89.0 | 47.1 | 58.7 | 41.4
SP | 4→3 | 87 | 92.5 | 55.2 | 37.8 | 52.9
SP | 3→2 | 87 | 98.9 | 73.6 | 21.9 | 79.3
SP | 2→1 | 87 | 100.0 | 94.3 | 16.2 | 95.4
ED | 5→4 | 13 | 74.4 | 15.4 | 30.9 | 53.8
ED | 4→3 | 13 | 86.2 | 38.5 | 40.1 | 53.8
ED | 3→2 | 13 | 87.2 | 46.2 | 42.6 | 61.5
ED | 2→1 | 13 | 99.6 | 76.9 | 15.4 | 92.3

## 3. Terrain: observed / reflected (%)

Map | Step | Pairs | Mountain center | Invalid center | Mountain-free area | Area Δ (pp)
--- | --- | --- | --- | --- | --- | ---
WE | 5→4 | 93 | 0.0 / 0.0 | 31.2 / 31.2 | 97.8 / 93.4 | +4.436 [+2.919, +6.124]
WE | 4→3 | 93 | 1.1 / 3.2 | 30.1 / 26.9 | 91.5 / 85.5 | +6.039 [+4.575, +7.550]
WE | 3→2 | 93 | 10.8 / 6.5 | 39.8 / 38.7 | 82.1 / 82.0 | +0.109 [-0.993, +1.261]
WE | 2→1 | 92 | 25.0 / 27.2 | 47.8 / 37.0 | 78.3 / 78.2 | +0.122 [-0.345, +0.579]
SP | 5→4 | 87 | 1.1 / 4.6 | 14.9 / 25.3 | 96.2 / 90.5 | +5.752 [+4.096, +7.441]
SP | 4→3 | 87 | 6.9 / 10.3 | 25.3 / 18.4 | 86.4 / 81.0 | +5.394 [+4.289, +6.536]
SP | 3→2 | 87 | 21.8 / 17.2 | 23.0 / 25.3 | 75.9 / 75.6 | +0.270 [-0.344, +0.892]
SP | 2→1 | 86 | 18.6 / 26.7 | 20.9 / 20.9 | 75.0 / 75.8 | -0.858 [-1.451, -0.278]
ED | 5→4 | 13 | 0.0 / 0.0 | — | 96.5 / 92.7 | +3.821 [+1.213, +7.213]
ED | 4→3 | 13 | 7.7 / 15.4 | — | 89.7 / 84.7 | +5.008 [+2.213, +7.983]
ED | 3→2 | 13 | 7.7 / 15.4 | — | 84.0 / 84.2 | -0.278 [-1.424, +0.904]
ED | 2→1 | 13 | 0.0 / 7.7 | — | 83.8 / 82.7 | +1.065 [-0.190, +2.781]

## 4. Does the previous triangle help?

Map | Step | Location | + last leg | Triangle | Full four | Last addition Δ
--- | --- | --- | --- | --- | --- | ---
WE | 5→4 | 0.930 | — | — | — | —
WE | 4→3 | 0.771 | 0.783 | — | — | +0.012 [-0.049, +0.072]
WE | 3→2 | 0.741 | 0.758 | 0.750 | — | -0.008 [-0.057, +0.040]
WE | 2→1 | 0.164 | 0.163 | 0.167 | 0.169 | +0.002 [-0.007, +0.012]
SP | 5→4 | 0.898 | — | — | — | —
SP | 4→3 | 0.659 | 0.650 | — | — | -0.009 [-0.062, +0.044]
SP | 3→2 | 0.400 | 0.426 | 0.445 | — | +0.019 [-0.004, +0.043]
SP | 2→1 | 0.161 | 0.164 | 0.174 | 0.166 | -0.008 [-0.019, +0.002]
ED | 5→4 | 0.754 | — | — | — | —
ED | 4→3 | 0.717 | 0.700 | — | — | -0.016 [-0.163, +0.131]
ED | 3→2 | 0.569 | 0.630 | 0.568 | — | -0.062 [-0.206, +0.093]
ED | 2→1 | 0.196 | 0.215 | 0.204 | 0.191 | -0.013 [-0.042, +0.012]

## 5. Simulate from R5 alone

Map | Step | Uniform / inward-relative | Δ | Mean path center error
--- | --- | --- | --- | ---
WE | 5→4 | 16.0 / 15.7 | -0.288 [-1.099, +0.517] | 23.6
WE | 4→3 | 38.4 / 38.0 | -0.335 [-2.690, +2.096] | 55.0
WE | 3→2 | 59.2 / 54.9 | -4.307 [-9.993, +1.428] | 78.8
WE | 2→1 | 158.4 / 69.2 | -89.211 [-102.208, -75.930] | 97.8
SP | 5→4 | 14.4 / 14.2 | -0.195 [-1.386, +1.029] | 21.1
SP | 4→3 | 38.0 / 33.4 | -4.625 [-8.165, -1.005] | 49.2
SP | 3→2 | 80.5 / 52.2 | -28.262 [-36.811, -19.457] | 75.5
SP | 2→1 | 197.5 / 64.9 | -132.585 [-146.756, -117.445] | 97.2
ED | 5→4 | 14.3 / 13.6 | -0.692 [-1.961, +0.598] | 20.2
ED | 4→3 | 42.8 / 35.0 | -7.792 [-15.863, +0.592] | 51.6
ED | 3→2 | 59.1 / 44.3 | -14.802 [-31.630, +1.665] | 63.2
ED | 2→1 | 159.3 / 61.0 | -98.346 [-129.929, -61.720] | 85.0

## Separate cohort checks

Map | Step | Public n | Public simulation Δ | ALGS n | ALGS simulation Δ
--- | --- | --- | --- | --- | ---
WE | 5→4 | 20 | -1.548 [-3.117, +0.073] | 73 | +0.057 [-0.844, +0.963]
WE | 4→3 | 20 | -0.834 [-6.114, +4.757] | 73 | -0.199 [-2.865, +2.455]
WE | 3→2 | 20 | -5.316 [-17.457, +6.763] | 73 | -4.030 [-10.241, +2.411]
WE | 2→1 | 20 | -96.388 [-121.378, -68.742] | 73 | -87.245 [-102.093, -72.018]
SP | 5→4 | 16 | +0.189 [-2.179, +2.631] | 71 | -0.281 [-1.649, +1.068]
SP | 4→3 | 16 | -3.785 [-9.932, +2.491] | 71 | -4.814 [-8.734, -0.625]
SP | 3→2 | 16 | -25.588 [-45.074, -3.190] | 71 | -28.865 [-38.147, -18.843]
SP | 2→1 | 16 | -120.527 [-152.645, -84.105] | 71 | -135.303 [-150.698, -119.014]
ED | 5→4 | 13 | -0.692 [-2.008, +0.558] | 0 | —
ED | 4→3 | 13 | -7.792 [-15.724, +0.269] | 0 | —
ED | 3→2 | 13 | -14.802 [-31.367, +1.449] | 0 | —
ED | 2→1 | 13 | -98.346 [-130.703, -62.206] | 0 | —

## Boundary sensitivity

Map | Step | Score difference | Fallback % (inward-relative / uniform)
--- | --- | --- | ---
WE | 5→4 | -0.105 [-0.862, +0.710] | 0.00 / 0.00
WE | 4→3 | +0.433 [-2.087, +2.980] | 0.00 / 0.00
WE | 3→2 | -1.595 [-6.985, +3.901] | 0.08 / 0.15
WE | 2→1 | -11.479 [-18.182, -4.186] | 0.90 / 3.75
SP | 5→4 | -0.266 [-1.516, +0.953] | 0.00 / 0.00
SP | 4→3 | -4.044 [-7.550, -0.460] | 0.00 / 0.00
SP | 3→2 | -18.431 [-25.531, -10.877] | 0.65 / 1.48
SP | 2→1 | -33.052 [-39.591, -26.209] | 3.05 / 9.93
ED | 5→4 | +0.480 [-0.867, +1.830] | 0.00 / 0.00
ED | 4→3 | -6.235 [-13.779, +1.709] | 0.00 / 0.00
ED | 3→2 | -11.031 [-25.659, +2.747] | 0.18 / 0.75
ED | 2→1 | -19.078 [-34.942, -2.797] | 1.20 / 4.00
