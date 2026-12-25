# R5Reloaded vs archived Apex: reconstructing ring geometry

**The clearest difference is the direction of early rings, not just distance.** Working backward from R2, the R1 center lies in the inward half-plane in 98.9% of WE, 97.7% of SP and 100% of ED archive matches. The literal community script expects 50.0%, 51.8% and 50.0%. Substituting the earlier ring radius in its angle helper gives 98.3%, 99.6% and 92.7%. This is a statistical alternative, not evidence of Respawn's exact implementation. It does not yield a forward prediction accuracy.

- **World's Edge:** travel near the gap limit at R5→4 and R4→3 is within six points of the literal expectation. Using radius for direction improves R3→2 and R2→1 substantially but slightly worsens R5→4 Brier error.
- **Storm Point:** literal travel is too often near maximum at every transition, especially R4→3 (70.6% expected vs 55.2% observed). Public and ALGS differ there (31.2% vs 60.6%). A single direction correction does not fit every step.
- **E-District:** radius-aware direction scores better on all four archive steps. The [previous distribution challenger](factors.md) beat frozen in both low- and high-mismatch groups on average. Its advantage was larger in the *closer* archive group (+15.12 vs +6.53 points), reversed on five hand checks. We cannot attribute the improvement to departures from legacy geometry. Only 13 archive cases, all Public.
- Next test: score generated sequences by reverse angular likelihood, especially R3→2. R2→1 is already known at opening and cannot by itself rank future paths. Use new matches before deployment.

## Reconstruction

[Independent simulator and smoke tests](r5_geometry.py) (NumPy/SciPy; run python r5_geometry.py). Source: [Flowstate playlist defaults](https://github.com/R5Reloaded-ReMap/r5r_scripts/blob/1922bf360bd4b92a78aae766ffe2d75c0645a247/defaults/platform/playlists_r5_patch.txt#L166-L189), [endpoint and expansion](https://github.com/R5Reloaded-ReMap/r5r_scripts/blob/1922bf360bd4b92a78aae766ffe2d75c0645a247/vscripts/sh_survival_deathfield.gnut#L925-L1350), [angle helper](https://github.com/R5Reloaded-ReMap/r5r_scripts/blob/1922bf360bd4b92a78aae766ffe2d75c0645a247/vscripts/sh_survival_deathfield.gnut#L1799-L1815), [endpoint sampling](https://github.com/R5Reloaded-ReMap/r5r_scripts/blob/1922bf360bd4b92a78aae766ffe2d75c0645a247/vscripts/sh_utility_all.gnut#L1862-L1872), [node lookup](https://github.com/R5Reloaded-ReMap/r5r_scripts/blob/1922bf360bd4b92a78aae766ffe2d75c0645a247/vscripts/sh_flightpath_utility.gnut#L1149-L1204). This is a mod with [stubbed checks](https://github.com/R5Reloaded-ReMap/r5r_scripts/blob/1922bf360bd4b92a78aae766ffe2d75c0645a247/vscripts/gamemodes/survival/_gamemode_survival.nut#L1965-L1968), not authenticated production code.

Default no-override path: sample by area in a disk around the loot-bin bounding-box midpoint, use an eligible drop node if available, then expand backward. Simulator approximates node lookup with nearest supplied point; exact engine assets, collision checks, RNG, playlist overrides and live endpoints unavailable. Optional center predicate at radii ≤10,000: up to three rounds of 36 attempts, relax the travel floor, then cap squared travel at 0.2, then reuse the center. No active center predicate assumed in the comparison; no 50% terrain rule imposed. Endpoint selection, retries against actual navigation geometry and R6→5 cannot be validated from R1–R5.

Ring | Legacy radius | WE client | SP client | ED client | Reverse multiplier into ring
---|---:|---:|---:|---:|---:
R1 | 20000 | 26500 | 31000 | 26500 | 1
R2 | 13000 | 13000 | 15000 | 13000 | 1
R3 | 8000 | 8000 | 8000 | 8000 | 1
R4 | 4000 | 4000 | 4000 | 4000 | 1
R5 | 2000 | 2000 | 2000 | 2000 | 0.2

Client comparison: [build 26772072](e-district.md), saved playlists_r5.txt named desertlands, tropics and district blocks, not known server settings. The 0.2 applies to R6→5, **not** R5→4. Compare motion separately from schedule by using observed radii.

## Test and limitations

- 379 S30 Public reference, 177 S31S1 Public development. Separate evaluation: 193 archive (49 later Public holdout + 144 ALGS transfer) and 16 hand matches. Same ID and opening-disjoint historical cohorts as [reverse study](reverse50.md), not fresh blind confirmation. No comparable Broken Moon paths. No production changes.
- One-step tests condition on the actual later center. Full chain starts only from observed R5 and uses observed radii without resetting centers. 2,048 draws per match per transition for both tests, seed 1281. Travel = center shift / radius difference. Near = travel ≥90%. Expected = exact first-attempt probability, min(1, 0.19/(1−edge)), with edge clipped to [0,1] from (distance + earlier radius − 30000)/10000. Full chain reports simulated near frequency. Measured shifts slightly over the gap are retained; rounding, registration and radius error can cause this. Too short = below first-attempt floor even allowing 3 pixels, not proof of rejection.
- Map midpoint (677.5,677.5) proxies both world origin and loot center. Old scale assumed R1=20,000. After checking the client schedules we reran at the shared R3=8,000 divided by S30 median R3 pixels (WE 66.44, SP 75.57, ED 64.80 units/px). Both passes used the same evaluation sample. 80/120% columns vary the revised scale. Results, particularly travel, are scale-sensitive.
- Inward = positive projection onto the vector from the later center to origin, not necessarily reduced radial distance. Literal half-angle narrows from 180° to 60° as distance plus **edge fraction** crosses 30,000–40,000. Alternative adds **radius** instead. Inward probability = min(1,90°/half-angle). Outside cone uses literal angles. Intervals: observed minus expected percentage points, 5,000 paired match bootstrap samples (seed 1831), 95% percentile, no multiplicity correction or geometry uncertainty.
- Exploratory diagnostics after the first score: choose angle variant per map and step by lower development Brier score (mean squared probability error, lower better); step 5 means 5→4. Split matches at each map's development median of mean travel or mismatch (mean over four steps of squared travel residual vs simulation plus squared inward residual vs literal probability). Report prior five-seed control minus frozen mean IoU in points. These retrospective categories use later rings and cannot be live inputs.

## Archive: travel and near-tangency (%)

Map | Step | n | Travel | Sim travel | Near | Expected | Δ near | Full chain | Old scale | 80% | 120%
--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---
WE | 5→4 | 93 | 80.1 | 74.2 | 36.6 | 31.5 | +5.0 [-4.1, +14.6] | 31.6 | 19.2 | 19.7 | 51.5
WE | 4→3 | 93 | 80.7 | 79.2 | 44.1 | 42.6 | +1.5 [-9.2, +12.3] | 44.2 | 19.8 | 21.3 | 63.0
WE | 3→2 | 93 | 81.7 | 85.1 | 50.5 | 58.4 | -7.9 [-15.7, -0.3] | 60.2 | 21.0 | 24.9 | 76.3
WE | 2→1 | 93 | 97.6 | 98.8 | 92.5 | 96.0 | -3.5 [-8.2, +0.8] | 93.0 | 58.2 | 72.6 | 100.0
SP | 5→4 | 87 | 82.4 | 85.0 | 47.1 | 59.4 | -12.3 [-19.9, -4.9] | 59.3 | 19.4 | 33.5 | 73.2
SP | 4→3 | 87 | 84.9 | 88.8 | 55.2 | 70.6 | -15.5 [-25.7, -5.0] | 69.9 | 20.1 | 40.8 | 81.2
SP | 3→2 | 87 | 90.5 | 93.8 | 73.6 | 83.3 | -9.7 [-17.0, -2.9] | 81.8 | 23.1 | 58.1 | 88.8
SP | 2→1 | 87 | 97.7 | 99.6 | 94.3 | 98.2 | -4.0 [-7.9, -0.9] | 98.5 | 55.6 | 89.9 | 100.0
ED | 5→4 | 13 | 67.1 | 71.8 | 15.4 | 23.6 | -8.2 [-24.8, +13.7] | 23.8 | 19.0 | 19.0 | 46.2
ED | 4→3 | 13 | 84.4 | 75.8 | 38.5 | 33.7 | +4.8 [-19.8, +30.1] | 39.0 | 19.0 | 19.2 | 58.9
ED | 3→2 | 13 | 80.9 | 83.0 | 46.2 | 51.9 | -5.7 [-27.7, +15.5] | 55.3 | 19.5 | 20.7 | 75.4
ED | 2→1 | 13 | 91.2 | 95.2 | 76.9 | 83.6 | -6.7 [-16.8, +1.1] | 87.2 | 44.9 | 55.0 | 99.6

## Archive: reverse direction and constraints (%)

Map | Step | Inward | Script | Radius angle | Δ inward | Outside cone | Too short | Over gap
--- | --- | --- | --- | --- | --- | --- | --- | ---
WE | 5→4 | 60.2 | 54.4 | 60.5 | +5.8 [-4.1, +15.6] | 0.0 | 3.2 | 7.5
WE | 4→3 | 51.6 | 53.6 | 68.0 | -2.0 [-11.6, +7.6] | 0.0 | 11.8 | 6.5
WE | 3→2 | 68.8 | 51.0 | 77.8 | +17.8 [+8.3, +27.2] | 0.0 | 20.4 | 5.4
WE | 2→1 | 98.9 | 50.0 | 98.3 | +48.9 [+46.8, +50.0] | 0.0 | 16.1 | 24.7
SP | 5→4 | 63.2 | 69.8 | 77.7 | -6.6 [-15.7, +2.3] | 5.7 | 8.0 | 9.2
SP | 4→3 | 70.1 | 68.9 | 83.0 | +1.3 [-7.3, +9.9] | 0.0 | 19.5 | 17.2
SP | 3→2 | 88.5 | 63.6 | 90.4 | +24.9 [+17.8, +31.6] | 0.0 | 13.8 | 26.4
SP | 2→1 | 97.7 | 51.8 | 99.6 | +45.9 [+42.3, +48.7] | 0.0 | 10.3 | 50.6
ED | 5→4 | 69.2 | 50.6 | 56.1 | +18.6 [-5.1, +41.7] | 0.0 | 15.4 | 0.0
ED | 4→3 | 76.9 | 50.3 | 63.2 | +26.7 [+3.6, +49.5] | 0.0 | 7.7 | 0.0
ED | 3→2 | 76.9 | 50.0 | 74.8 | +26.9 [+3.8, +50.0] | 0.0 | 23.1 | 0.0
ED | 2→1 | 100.0 | 50.0 | 92.7 | +50.0 [+50.0, +50.0] | 0.0 | 15.4 | 23.1

## Challenger gain vs frozen by travel

Map | Sample | Lower n | Δ lower | Higher n | Δ higher
--- | --- | --- | --- | --- | ---
WE | archive | 57 | -0.81 | 36 | -0.62
SP | archive | 45 | -2.86 | 42 | -1.30
ED | archive | 12 | +9.50 | 1 | +13.83
WE | hand | 6 | -2.57 | 3 | -2.62
SP | hand | 0 | — | 2 | -7.49
ED | hand | 3 | +7.53 | 2 | +3.83

## Split check (%)

Map | Sample | Step | n | Near | Expected | Inward | Script
--- | --- | --- | --- | --- | --- | --- | ---
WE | dev | 5→4 | 59 | 47.5 | 39.1 | 64.4 | 57.6
WE | dev | 4→3 | 59 | 54.2 | 55.1 | 78.0 | 55.9
WE | dev | 3→2 | 59 | 59.3 | 65.8 | 74.6 | 52.2
WE | dev | 2→1 | 59 | 93.2 | 97.2 | 100.0 | 50.2
SP | dev | 5→4 | 64 | 53.1 | 52.6 | 64.1 | 67.3
SP | dev | 4→3 | 64 | 56.2 | 64.3 | 62.5 | 65.8
SP | dev | 3→2 | 64 | 64.1 | 81.7 | 92.2 | 61.5
SP | dev | 2→1 | 64 | 89.1 | 96.4 | 95.3 | 51.5
ED | dev | 5→4 | 54 | 31.5 | 28.9 | 66.7 | 52.7
ED | dev | 4→3 | 54 | 57.4 | 40.0 | 75.9 | 51.6
ED | dev | 3→2 | 54 | 72.2 | 58.9 | 85.2 | 50.3
ED | dev | 2→1 | 54 | 94.4 | 90.0 | 98.1 | 50.0
WE | holdout | 5→4 | 20 | 30.0 | 29.8 | 70.0 | 54.0
WE | holdout | 4→3 | 20 | 40.0 | 44.0 | 55.0 | 53.8
WE | holdout | 3→2 | 20 | 55.0 | 59.7 | 70.0 | 50.8
WE | holdout | 2→1 | 20 | 95.0 | 92.8 | 95.0 | 50.0
SP | holdout | 5→4 | 16 | 37.5 | 58.6 | 56.2 | 67.0
SP | holdout | 4→3 | 16 | 31.2 | 75.6 | 75.0 | 67.0
SP | holdout | 3→2 | 16 | 75.0 | 79.8 | 87.5 | 65.4
SP | holdout | 2→1 | 16 | 87.5 | 95.0 | 93.8 | 52.1
ED | holdout | 5→4 | 13 | 15.4 | 23.6 | 69.2 | 50.6
ED | holdout | 4→3 | 13 | 38.5 | 33.7 | 76.9 | 50.3
ED | holdout | 3→2 | 13 | 46.2 | 51.9 | 76.9 | 50.0
ED | holdout | 2→1 | 13 | 76.9 | 83.6 | 100.0 | 50.0
WE | transfer | 5→4 | 73 | 38.4 | 32.0 | 57.5 | 54.5
WE | transfer | 4→3 | 73 | 45.2 | 42.2 | 50.7 | 53.5
WE | transfer | 3→2 | 73 | 49.3 | 58.1 | 68.5 | 51.0
WE | transfer | 2→1 | 73 | 91.8 | 96.8 | 100.0 | 50.0
SP | transfer | 5→4 | 71 | 49.3 | 59.6 | 64.8 | 70.5
SP | transfer | 4→3 | 71 | 60.6 | 69.5 | 69.0 | 69.3
SP | transfer | 3→2 | 71 | 73.2 | 84.1 | 88.7 | 63.2
SP | transfer | 2→1 | 71 | 95.8 | 98.9 | 98.6 | 51.7
WE | hand | 5→4 | 9 | 22.2 | 27.4 | 66.7 | 52.0
WE | hand | 4→3 | 9 | 33.3 | 29.2 | 66.7 | 51.2
WE | hand | 3→2 | 9 | 22.2 | 34.7 | 33.3 | 50.0
WE | hand | 2→1 | 9 | 88.9 | 100.0 | 100.0 | 50.0
SP | hand | 5→4 | 2 | 100.0 | 100.0 | 100.0 | 100.0
SP | hand | 4→3 | 2 | 100.0 | 100.0 | 100.0 | 100.0
SP | hand | 3→2 | 2 | 100.0 | 100.0 | 100.0 | 100.0
SP | hand | 2→1 | 2 | 100.0 | 100.0 | 100.0 | 76.9
ED | hand | 5→4 | 5 | 20.0 | 28.1 | 60.0 | 51.8
ED | hand | 4→3 | 5 | 80.0 | 48.7 | 80.0 | 51.5
ED | hand | 3→2 | 5 | 40.0 | 61.9 | 80.0 | 50.0
ED | hand | 2→1 | 5 | 100.0 | 88.0 | 80.0 | 50.0

## Development-selected direction check

Map | Step | Choice | Literal | Radius | Chosen | Δ Brier ×100
--- | --- | --- | --- | --- | --- | ---
WE | 5 | radius | 0.233 | 0.235 | 0.235 | +0.23
WE | 4 | radius | 0.226 | 0.201 | 0.201 | -2.53
WE | 3 | radius | 0.241 | 0.177 | 0.177 | -6.46
WE | 2 | radius | 0.250 | 0.009 | 0.009 | -24.14
SP | 5 | literal | 0.181 | 0.221 | 0.181 | +0.00
SP | 4 | literal | 0.168 | 0.160 | 0.168 | +0.00
SP | 3 | radius | 0.168 | 0.058 | 0.058 | -10.94
SP | 2 | radius | 0.235 | 0.020 | 0.020 | -21.50
ED | 5 | radius | 0.244 | 0.204 | 0.204 | -4.03
ED | 4 | radius | 0.248 | 0.200 | 0.200 | -4.74
ED | 3 | radius | 0.250 | 0.113 | 0.113 | -13.74
ED | 2 | radius | 0.250 | 0.027 | 0.027 | -22.30

## Mismatch vs challenger gain

Map | Split | Less n | Less gain | More n | More gain
--- | --- | --- | --- | --- | ---
WE | archive | 33 | -1.64 | 60 | -0.24
WE | hand | 2 | +4.05 | 7 | -4.48
SP | archive | 42 | -1.69 | 45 | -2.50
SP | hand | 2 | -7.49 | 0 | —
ED | archive | 5 | +15.12 | 8 | +6.53
ED | hand | 2 | +3.83 | 3 | +7.53
