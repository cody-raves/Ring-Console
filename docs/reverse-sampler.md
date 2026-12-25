# Changing the reverse generator under a fixed selector

**Keep the current generator.** On 193 archive matches the literal reconstruction scored 34.33% mean disk IoU vs 33.76% for current (+0.57 percentage points, paired interval −1.49 to +2.61). Neither beat the separate recursive forecast (36.65%). The strict opening filter put an all-ring hit in 185 shortlists vs 173, yet both picked only 30 hits. More coverage did not translate into better choices. Hindsight ceilings are not attainable forecasts.

World's Edge gained 1.80 points with literal, Storm Point gained 1.26 with strict rejection and E-District gained 1.73 with historical sampling plus rejection. These are descriptive maxima across variants, not a routing policy. The last gain reversed to −2.42 on five separate hand cases. No production changes.

## What makes E-District different?

The existing sequence selector's most consistent edge over the recursive control is **R4**, not a new generator win. All four replacements scored lower on archive ED R4 than current. Simply shrinking around R2 failed to match current, even though Public ED R4 traveled less on average. Removing any one Public ED match leaves at least a ten-point advantage over Terrain v4. One hand match can reverse the hand result. Other maps use a different control and ED has no ALGS comparison. Small samples, different forecasts and different opening distributions can all contribute.

Exploratory after scoring: travel is actual R2→4 distance divided by available radius gap. Center = R2 center with reference median R4 radius. Wins and leave-one-out mean differences compare current to recursive, R4 only. Next: compare against the same simple directional baseline across maps on matched opening geometry using new matches.

Map | Split | N | Travel | Center % | Recursive % | Current % | Wins | Leave-one-out Δ pp
---|---|---|---|---|---|---|---|---
WE | holdout | 20 | 0.59 | 18.31 | 29.60 | 24.84 | 7 | -7.44 to -2.17
WE | transfer | 73 | 0.58 | 19.65 | 30.85 | 28.52 | 29 | -3.13 to -1.53
WE | hand | 9 | 0.51 | 24.07 | 25.37 | 21.95 | 3 | -9.68 to 1.24
SP | holdout | 16 | 0.75 | 3.09 | 30.77 | 26.53 | 7 | -8.83 to -0.83
SP | transfer | 71 | 0.74 | 5.76 | 33.25 | 26.13 | 23 | -8.01 to -5.92
SP | hand | 2 | 0.94 | 0.00 | 73.96 | 70.17 | 1 | -11.13 to 3.54
ED | holdout | 13 | 0.53 | 21.86 | 24.93 | 40.75 | 8 | 10.13 to 18.92
ED | hand | 5 | 0.62 | 20.58 | 24.62 | 37.15 | 3 | -3.73 to 24.31

## Six checks and controls

1. **R5 sampling.** [Current](opening-paths.md) already attempts half historical endings inside R2 with 18 px Gaussian jitter and uniform disk fallback. Keep identical starts except history, which attempts all historical with the same fallback. Compare history to cut to isolate this change.
2. **Backward generation.** Current uses empirical motion with terrain bias. Replace that motion with [reconstructed geometry](r5-geometry.md) R5→4→3→2→1, literal edge fraction or parent radius for angles. First attempts only, no navigation mesh. [Sampler code](reverse_sampler.py) uses [geometry helpers](r5_geometry.py); private match inputs and replay harness not included. Not a claim about live internals.
3. **Opening reconstruction.** Require R3 inside observed R2. Weight by exp(−cost/2), cost = (R1 center error/70)² + (R2 error/32)² in 1355-grid pixels. Cut adds to radius a best-quarter filter by cost (minimum 64); history retains it.
4. **Probability maps.** Per opening and ring, weighted 64×64 histogram relative to R2 and available travel, Gaussian σ=2 cells, disk masked and normalized. Loss = mean negative natural log of observed cell probability + epsilon inside the log (1e−12), indices clipped. Lower is better. ESS = inverse sum of squared normalized weights.
5. **Candidate quality.** Best path maximizes mean R3–5 IoU for one sequence in hindsight. Ring ceilings can use different paths. Hit = all three predicted centers inside their respective observed circles for a single path. Count matches with a hit in the pool, shortlist and actual pick separately.
6. **Selection.** Replay the development-winning [unified top 50](unified50.md) rule then [confidence](five-selection.md) rule unchanged, recomputing ranks on each pool. Verified exact baseline top 50 and final indices. Fallback and independent recursive control use Hybrid2 on World's Edge (WE) and Storm Point (SP), Terrain v4 on E-District (ED). Only R1/R2 observed. No optimization.

Reference: 379 S30 Public for historical sampling and median radii. Prior development: 177 S31S1 Public, overlapping ED control training. Archive = 49 later S31S2 Public (holdout) + 144 ALGS (transfer); 16 hand captures separate. Reused historical evaluation, not prospective. 8,192 proposals × 209 openings per variant, one seeded draw per opening (9851 + original zero-based index, +500000 for new backward steps). Locked choices before outcome scoring; verified hashes, grids and selected paths. Selection manifest SHA-256: ba1fb2e4b4c57f430d00b107a6eefeca08962116f3388beb338a6128c388d0ff.

## Reading the results

Pick = selected mean IoU including fallback. Frozen = recursive control. Δ vs current from unrounded values, paired match bootstrap percentile intervals (5,000 draws, seed 931, omitted below six matches); no multiplicity correction or simulation-seed uncertainty. Triples in each second table are **R3 / R4 / R5** in percent except loss.


### archive

Map | Pool | N | Pick % | Δ pp [95%] | Frozen % | Best path % | Best of 50 % | Hits pool / 50 / pick | Fallback | Mean kept / ESS
---|---|---|---|---|---|---|---|---|---|---
All | current | 193 | 33.76 | — | 36.65 | 80.27 | 64.56 | 193 / 173 / 30 | 3 | 2692 / 645
All | literal | 193 | 34.33 | +0.57 [-1.49, +2.61] | 36.65 | 79.48 | 63.41 | 193 / 178 / 33 | 1 | 2308 / 134
All | radius | 193 | 32.55 | -1.21 [-3.02, +0.59] | 36.65 | 80.06 | 64.20 | 193 / 183 / 30 | 1 | 2792 / 502
All | cut | 193 | 33.72 | -0.03 [-2.05, +2.01] | 36.65 | 76.08 | 63.87 | 193 / 185 / 30 | 3 | 698 / 410
All | history | 193 | 33.94 | +0.18 [-1.35, +1.72] | 36.65 | 74.72 | 63.99 | 191 / 180 / 29 | 2 | 746 / 443
WE | current | 93 | 34.52 | — | 36.96 | 80.44 | 64.48 | 93 / 84 / 10 | 2 | 2432 / 641
WE | literal | 93 | 36.32 | +1.80 [-0.80, +4.32] | 36.96 | 79.80 | 64.12 | 93 / 90 / 16 | 0 | 1862 / 129
WE | radius | 93 | 32.95 | -1.57 [-3.87, +0.61] | 36.96 | 80.59 | 64.95 | 93 / 91 / 15 | 1 | 2262 / 494
WE | cut | 93 | 34.47 | -0.04 [-2.84, +2.68] | 36.96 | 76.32 | 64.28 | 93 / 92 / 13 | 1 | 565 / 382
WE | history | 93 | 33.94 | -0.57 [-2.42, +1.20] | 36.96 | 75.06 | 65.21 | 93 / 89 / 8 | 2 | 594 / 400
SP | current | 87 | 32.01 | — | 37.11 | 79.70 | 63.39 | 87 / 76 / 17 | 0 | 3053 / 662
SP | literal | 87 | 31.43 | -0.58 [-3.93, +2.80] | 37.11 | 79.27 | 62.08 | 87 / 75 / 14 | 0 | 2871 / 138
SP | radius | 87 | 31.95 | -0.06 [-3.01, +2.94] | 37.11 | 79.40 | 62.82 | 87 / 79 / 12 | 0 | 3491 / 527
SP | cut | 87 | 33.27 | +1.26 [-1.80, +4.40] | 37.11 | 76.06 | 63.23 | 87 / 80 / 16 | 0 | 872 / 455
SP | history | 87 | 32.76 | +0.75 [-1.81, +3.52] | 37.11 | 74.22 | 62.38 | 85 / 79 / 18 | 0 | 949 / 510
ED | current | 13 | 40.06 | — | 31.25 | 82.88 | 72.93 | 13 / 13 / 3 | 1 | 2142 / 553
ED | literal | 13 | 39.51 | -0.55 [-10.11, +7.02] | 31.25 | 78.61 | 67.27 | 13 / 13 / 3 | 1 | 1736 / 143
ED | radius | 13 | 33.68 | -6.37 [-15.80, +1.60] | 31.25 | 80.76 | 68.05 | 13 / 13 / 3 | 0 | 1905 / 393
ED | cut | 13 | 31.39 | -8.67 [-17.92, -0.25] | 31.25 | 74.57 | 65.22 | 13 / 13 / 1 | 2 | 476 / 312
ED | history | 13 | 41.78 | +1.73 [-5.72, +9.62] | 31.25 | 75.64 | 66.00 | 13 / 12 / 3 | 0 | 472 / 299

Map | Pool | Pick | Frozen | Pool ceiling | Top 50 ceiling | Heatmap loss
---|---|---|---|---|---|---
All | current | 64.40 / 27.92 / 8.96 | 67.67 / 31.20 / 11.07 | 98.42 / 94.93 / 88.09 | 91.98 / 75.69 / 53.21 | 7.55 / 7.48 / 7.41
All | literal | 64.58 / 27.75 / 10.65 | 67.67 / 31.20 / 11.07 | 98.16 / 93.90 / 87.80 | 91.29 / 75.04 / 53.62 | 8.25 / 8.13 / 7.82
All | radius | 63.06 / 25.50 / 9.09 | 67.67 / 31.20 / 11.07 | 98.25 / 94.14 / 89.56 | 91.31 / 75.71 / 55.35 | 7.82 / 7.61 / 7.31
All | cut | 63.36 / 28.18 / 9.63 | 67.67 / 31.20 / 11.07 | 97.05 / 90.99 / 83.12 | 90.92 / 75.95 / 56.06 | 7.80 / 7.61 / 7.31
All | history | 63.80 / 27.94 / 10.07 | 67.67 / 31.20 / 11.07 | 96.36 / 89.44 / 78.67 | 90.70 / 75.64 / 56.14 | 7.98 / 7.81 / 7.60
WE | current | 67.82 / 27.73 / 8.00 | 70.65 / 30.58 / 9.66 | 98.84 / 95.02 / 90.05 | 92.96 / 76.35 / 55.86 | 7.75 / 7.72 / 7.48
WE | literal | 68.32 / 30.53 / 10.10 | 70.65 / 30.58 / 9.66 | 98.40 / 94.26 / 88.58 | 92.36 / 76.84 / 56.20 | 8.36 / 8.23 / 7.75
WE | radius | 66.93 / 24.02 / 7.90 | 70.65 / 30.58 / 9.66 | 98.59 / 94.36 / 90.44 | 92.43 / 75.66 / 57.90 | 7.90 / 7.85 / 7.39
WE | cut | 66.76 / 27.83 / 8.84 | 70.65 / 30.58 / 9.66 | 97.23 / 90.77 / 83.41 | 91.43 / 76.26 / 57.77 | 7.89 / 7.86 / 7.40
WE | history | 66.94 / 26.17 / 8.72 | 70.65 / 30.58 / 9.66 | 96.98 / 90.70 / 80.60 | 91.46 / 77.05 / 59.98 | 7.84 / 7.87 / 7.55
SP | current | 60.15 / 26.21 / 9.67 | 64.99 / 32.79 / 13.56 | 97.93 / 94.72 / 85.61 | 90.91 / 73.86 / 48.76 | 7.34 / 7.27 / 7.38
SP | literal | 60.04 / 23.48 / 10.76 | 64.99 / 32.79 / 13.56 | 97.90 / 93.60 / 87.20 | 90.21 / 72.20 / 50.06 | 8.15 / 8.04 / 7.86
SP | radius | 59.39 / 26.76 / 9.70 | 64.99 / 32.79 / 13.56 | 97.92 / 93.84 / 88.78 | 90.48 / 75.02 / 51.55 | 7.68 / 7.38 / 7.23
SP | cut | 60.37 / 28.42 / 11.03 | 64.99 / 32.79 / 13.56 | 97.04 / 91.31 / 82.95 | 90.46 / 75.54 / 53.49 | 7.66 / 7.38 / 7.23
SP | history | 59.77 / 28.28 / 10.24 | 64.99 / 32.79 / 13.56 | 95.60 / 88.29 / 76.24 | 89.64 / 73.71 / 51.86 | 8.12 / 7.77 / 7.67
ED | current | 68.38 / 40.75 / 11.04 | 64.23 / 24.93 / 4.61 | 98.62 / 95.68 / 90.67 | 92.06 / 83.14 / 64.13 | 7.43 / 7.12 / 7.15
ED | literal | 68.25 / 36.46 / 13.81 | 64.23 / 24.93 / 4.61 | 98.16 / 93.32 / 86.31 | 90.93 / 81.21 / 59.05 | 8.18 / 8.03 / 7.94
ED | radius | 59.87 / 27.69 / 13.49 | 64.23 / 24.93 / 4.61 | 97.96 / 94.61 / 88.49 | 88.87 / 80.76 / 62.59 | 8.11 / 7.37 / 7.23
ED | cut | 59.08 / 29.08 / 6.00 | 64.23 / 24.93 / 4.61 | 95.83 / 90.42 / 82.17 | 90.38 / 76.51 / 61.04 | 8.14 / 7.37 / 7.24
ED | history | 68.39 / 38.33 / 18.63 | 64.23 / 24.93 / 4.61 | 97.08 / 88.18 / 81.08 | 92.40 / 78.49 / 57.37 | 8.04 / 7.62 / 7.49

### holdout

Map | Pool | N | Pick % | Δ pp [95%] | Frozen % | Best path % | Best of 50 % | Hits pool / 50 / pick | Fallback | Mean kept / ESS
---|---|---|---|---|---|---|---|---|---|---
All | current | 49 | 34.64 | — | 34.60 | 80.63 | 66.76 | 49 / 47 / 8 | 2 | 2611 / 628
All | literal | 49 | 34.87 | +0.23 [-4.20, +4.45] | 34.60 | 79.93 | 64.86 | 49 / 46 / 6 | 1 | 2210 / 137
All | radius | 49 | 33.77 | -0.87 [-4.79, +2.98] | 34.60 | 81.21 | 64.48 | 49 / 48 / 9 | 1 | 2642 / 485
All | cut | 49 | 31.03 | -3.61 [-7.14, -0.09] | 34.60 | 75.64 | 64.18 | 49 / 47 / 3 | 2 | 660 / 393
All | history | 49 | 34.19 | -0.45 [-3.87, +3.23] | 34.60 | 76.46 | 64.16 | 49 / 45 / 7 | 1 | 712 / 422
WE | current | 20 | 32.92 | — | 36.95 | 79.92 | 64.82 | 20 / 20 / 2 | 1 | 2437 / 661
WE | literal | 20 | 35.45 | +2.53 [-2.59, +8.05] | 36.95 | 79.90 | 64.97 | 20 / 19 / 1 | 0 | 1864 / 122
WE | radius | 20 | 34.08 | +1.16 [-3.59, +6.26] | 36.95 | 81.54 | 64.39 | 20 / 20 / 3 | 1 | 2338 / 513
WE | cut | 20 | 32.96 | +0.03 [-3.67, +4.37] | 36.95 | 75.92 | 64.75 | 20 / 20 / 1 | 0 | 584 / 394
WE | history | 20 | 32.77 | -0.15 [-4.13, +3.57] | 36.95 | 75.79 | 64.88 | 20 / 19 / 2 | 1 | 612 / 410
SP | current | 16 | 32.39 | — | 34.37 | 79.68 | 64.19 | 16 / 14 / 3 | 0 | 3209 / 649
SP | literal | 16 | 30.39 | -2.00 [-10.36, +6.61] | 34.37 | 81.03 | 62.75 | 16 / 14 / 2 | 0 | 3027 / 151
SP | radius | 16 | 33.46 | +1.07 [-5.10, +8.07] | 34.37 | 81.15 | 61.68 | 16 / 15 / 3 | 0 | 3621 / 526
SP | cut | 16 | 28.32 | -4.07 [-9.00, +1.34] | 34.37 | 76.15 | 62.63 | 16 / 14 / 1 | 0 | 905 / 457
SP | history | 16 | 29.80 | -2.59 [-9.51, +5.18] | 34.37 | 77.96 | 61.76 | 16 / 14 / 2 | 0 | 1031 / 537
ED | current | 13 | 40.06 | — | 31.25 | 82.88 | 72.93 | 13 / 13 / 3 | 1 | 2142 / 553
ED | literal | 13 | 39.51 | -0.55 [-10.11, +7.02] | 31.25 | 78.61 | 67.27 | 13 / 13 / 3 | 1 | 1736 / 143
ED | radius | 13 | 33.68 | -6.37 [-15.80, +1.60] | 31.25 | 80.76 | 68.05 | 13 / 13 / 3 | 0 | 1905 / 393
ED | cut | 13 | 31.39 | -8.67 [-17.92, -0.25] | 31.25 | 74.57 | 65.22 | 13 / 13 / 1 | 2 | 476 / 312
ED | history | 13 | 41.78 | +1.73 [-5.72, +9.62] | 31.25 | 75.64 | 66.00 | 13 / 12 / 3 | 0 | 472 / 299

Map | Pool | Pick | Frozen | Pool ceiling | Top 50 ceiling | Heatmap loss
---|---|---|---|---|---|---
All | current | 66.08 / 29.62 / 8.22 | 68.07 / 28.74 / 6.98 | 98.41 / 95.11 / 88.82 | 91.72 / 77.03 / 57.81 | 7.46 / 7.32 / 7.35
All | literal | 66.78 / 28.49 / 9.35 | 68.07 / 28.74 / 6.98 | 98.25 / 93.95 / 87.53 | 92.03 / 77.25 / 54.57 | 8.29 / 8.01 / 7.90
All | radius | 64.31 / 26.41 / 10.60 | 68.07 / 28.74 / 6.98 | 98.14 / 94.33 / 90.22 | 91.16 / 76.70 / 55.84 | 7.93 / 7.46 / 7.34
All | cut | 63.70 / 23.64 / 5.73 | 68.07 / 28.74 / 6.98 | 96.70 / 91.48 / 83.56 | 90.82 / 76.21 / 56.34 | 7.93 / 7.46 / 7.35
All | history | 64.05 / 28.88 / 9.63 | 68.07 / 28.74 / 6.98 | 96.54 / 91.43 / 81.54 | 91.58 / 75.04 / 56.47 | 7.98 / 7.48 / 7.51
WE | current | 68.22 / 24.84 / 5.70 | 73.32 / 29.60 / 7.94 | 98.76 / 94.70 / 89.97 | 92.63 / 75.75 / 59.37 | 7.74 / 7.69 / 7.63
WE | literal | 69.29 / 30.66 / 6.41 | 73.32 / 29.60 / 7.94 | 98.47 / 94.02 / 87.91 | 92.32 / 78.68 / 57.83 | 8.50 / 8.14 / 7.89
WE | radius | 67.02 / 26.01 / 9.20 | 73.32 / 29.60 / 7.94 | 98.57 / 93.60 / 90.90 | 91.98 / 75.78 / 57.38 | 7.93 / 7.71 / 7.49
WE | cut | 69.54 / 23.46 / 5.87 | 73.32 / 29.60 / 7.94 | 96.98 / 91.46 / 85.61 | 91.32 / 75.89 / 58.68 | 7.90 / 7.72 / 7.49
WE | history | 67.55 / 24.81 / 5.93 | 73.32 / 29.60 / 7.94 | 96.72 / 91.09 / 79.62 | 91.67 / 73.58 / 58.31 | 7.75 / 7.70 / 7.88
SP | current | 61.54 / 26.53 / 9.09 | 64.63 / 30.77 / 7.72 | 97.82 / 95.17 / 85.87 | 90.29 / 73.66 / 50.72 | 7.12 / 7.04 / 7.16
SP | literal | 62.46 / 19.30 / 9.41 | 64.63 / 30.77 / 7.72 | 98.05 / 94.38 / 88.04 | 92.55 / 72.25 / 46.86 | 8.11 / 7.83 / 7.89
SP | radius | 64.51 / 25.87 / 9.99 | 64.63 / 30.77 / 7.72 | 97.76 / 95.01 / 90.76 | 91.99 / 74.56 / 48.45 | 7.80 / 7.23 / 7.24
SP | cut | 60.17 / 19.45 / 5.34 | 64.63 / 30.77 / 7.72 | 97.05 / 92.36 / 82.14 | 90.56 / 76.35 / 49.59 | 7.79 / 7.21 / 7.25
SP | history | 56.16 / 26.30 / 6.94 | 64.63 / 30.77 / 7.72 | 95.89 / 94.49 / 84.31 | 90.80 / 74.07 / 53.45 | 8.21 / 7.09 / 7.06
ED | current | 68.38 / 40.75 / 11.04 | 64.23 / 24.93 / 4.61 | 98.62 / 95.68 / 90.67 | 92.06 / 83.14 / 64.13 | 7.43 / 7.12 / 7.15
ED | literal | 68.25 / 36.46 / 13.81 | 64.23 / 24.93 / 4.61 | 98.16 / 93.32 / 86.31 | 90.93 / 81.21 / 59.05 | 8.18 / 8.03 / 7.94
ED | radius | 59.87 / 27.69 / 13.49 | 64.23 / 24.93 / 4.61 | 97.96 / 94.61 / 88.49 | 88.87 / 80.76 / 62.59 | 8.11 / 7.37 / 7.23
ED | cut | 59.08 / 29.08 / 6.00 | 64.23 / 24.93 / 4.61 | 95.83 / 90.42 / 82.17 | 90.38 / 76.51 / 61.04 | 8.14 / 7.37 / 7.24
ED | history | 68.39 / 38.33 / 18.63 | 64.23 / 24.93 / 4.61 | 97.08 / 88.18 / 81.08 | 92.40 / 78.49 / 57.37 | 8.04 / 7.62 / 7.49

### transfer

Map | Pool | N | Pick % | Δ pp [95%] | Frozen % | Best path % | Best of 50 % | Hits pool / 50 / pick | Fallback | Mean kept / ESS
---|---|---|---|---|---|---|---|---|---|---
All | current | 144 | 33.46 | — | 37.34 | 80.15 | 63.81 | 144 / 126 / 22 | 1 | 2720 / 650
All | literal | 144 | 34.14 | +0.68 [-1.60, +3.05] | 37.34 | 79.33 | 62.92 | 144 / 132 / 27 | 0 | 2342 / 133
All | radius | 144 | 32.13 | -1.33 [-3.36, +0.78] | 37.34 | 79.67 | 64.10 | 144 / 135 / 21 | 0 | 2843 / 508
All | cut | 144 | 34.64 | +1.18 [-1.34, +3.70] | 37.34 | 76.23 | 63.76 | 144 / 138 / 27 | 1 | 710 / 416
All | history | 144 | 33.85 | +0.39 [-1.25, +2.06] | 37.34 | 74.13 | 63.93 | 142 / 135 / 22 | 1 | 758 / 450
WE | current | 73 | 34.95 | — | 36.96 | 80.59 | 64.38 | 73 / 64 / 8 | 1 | 2430 / 636
WE | literal | 73 | 36.56 | +1.60 [-1.29, +4.48] | 36.96 | 79.77 | 63.88 | 73 / 71 / 15 | 0 | 1861 / 131
WE | radius | 73 | 32.64 | -2.31 [-4.87, +0.23] | 36.96 | 80.33 | 65.10 | 73 / 71 / 12 | 0 | 2241 / 489
WE | cut | 73 | 34.89 | -0.06 [-3.42, +3.35] | 36.96 | 76.43 | 64.15 | 73 / 72 / 12 | 1 | 560 / 379
WE | history | 73 | 34.26 | -0.69 [-2.69, +1.22] | 36.96 | 74.86 | 65.31 | 73 / 70 / 6 | 1 | 589 / 398
SP | current | 71 | 31.92 | — | 37.73 | 79.71 | 63.21 | 71 / 62 / 14 | 0 | 3017 / 665
SP | literal | 71 | 31.66 | -0.26 [-3.93, +3.31] | 37.73 | 78.87 | 61.93 | 71 / 61 / 12 | 0 | 2836 / 135
SP | radius | 71 | 31.61 | -0.31 [-3.49, +3.04] | 37.73 | 79.00 | 63.07 | 71 / 64 / 9 | 0 | 3462 / 528
SP | cut | 71 | 34.39 | +2.46 [-1.01, +5.99] | 37.73 | 76.04 | 63.37 | 71 / 66 / 15 | 0 | 865 / 454
SP | history | 71 | 33.43 | +1.51 [-1.15, +4.35] | 37.73 | 73.38 | 62.52 | 69 / 65 / 16 | 0 | 930 / 505

Map | Pool | Pick | Frozen | Pool ceiling | Top 50 ceiling | Heatmap loss
---|---|---|---|---|---|---
All | current | 63.83 / 27.34 / 9.21 | 67.53 / 32.03 / 12.47 | 98.42 / 94.87 / 87.84 | 92.07 / 75.23 / 51.65 | 7.58 / 7.53 / 7.43
All | literal | 63.83 / 27.50 / 11.09 | 67.53 / 32.03 / 12.47 | 98.13 / 93.88 / 87.90 | 91.04 / 74.29 / 53.30 | 8.24 / 8.17 / 7.79
All | radius | 62.63 / 25.19 / 8.57 | 67.53 / 32.03 / 12.47 | 98.28 / 94.08 / 89.34 | 91.36 / 75.38 / 55.19 | 7.78 / 7.66 / 7.30
All | cut | 63.24 / 29.72 / 10.96 | 67.53 / 32.03 / 12.47 | 97.17 / 90.82 / 82.97 | 90.96 / 75.86 / 55.96 | 7.76 / 7.66 / 7.30
All | history | 63.72 / 27.62 / 10.22 | 67.53 / 32.03 / 12.47 | 96.30 / 88.77 / 77.69 | 90.41 / 75.84 / 56.03 | 7.98 / 7.92 / 7.63
WE | current | 67.71 / 28.52 / 8.63 | 69.92 / 30.85 / 10.13 | 98.86 / 95.11 / 90.07 | 93.05 / 76.52 / 54.89 | 7.75 / 7.73 / 7.44
WE | literal | 68.05 / 30.50 / 11.12 | 69.92 / 30.85 / 10.13 | 98.38 / 94.32 / 88.77 | 92.37 / 76.33 / 55.75 | 8.33 / 8.26 / 7.72
WE | radius | 66.90 / 23.47 / 7.54 | 69.92 / 30.85 / 10.13 | 98.60 / 94.57 / 90.31 | 92.55 / 75.62 / 58.04 | 7.90 / 7.89 / 7.37
WE | cut | 66.00 / 29.02 / 9.65 | 69.92 / 30.85 / 10.13 | 97.30 / 90.58 / 82.80 | 91.47 / 76.35 / 57.52 | 7.89 / 7.90 / 7.38
WE | history | 66.77 / 26.54 / 9.48 | 69.92 / 30.85 / 10.13 | 97.05 / 90.60 / 80.87 | 91.40 / 78.00 / 60.43 | 7.86 / 7.91 / 7.46
SP | current | 59.84 / 26.13 / 9.80 | 65.07 / 33.25 / 14.87 | 97.96 / 94.62 / 85.55 | 91.05 / 73.91 / 48.32 | 7.39 / 7.32 / 7.42
SP | literal | 59.50 / 24.42 / 11.06 | 65.07 / 33.25 / 14.87 | 97.87 / 93.42 / 87.01 | 89.68 / 72.19 / 50.78 | 8.15 / 8.09 / 7.86
SP | radius | 58.24 / 26.96 / 9.64 | 65.07 / 33.25 / 14.87 | 97.96 / 93.58 / 88.34 | 90.14 / 75.13 / 52.25 | 7.66 / 7.42 / 7.23
SP | cut | 60.41 / 30.44 / 12.31 | 65.07 / 33.25 / 14.87 | 97.04 / 91.07 / 83.13 | 90.44 / 75.36 / 54.37 | 7.63 / 7.41 / 7.23
SP | history | 60.58 / 28.73 / 10.98 | 65.07 / 33.25 / 14.87 | 95.53 / 86.89 / 74.42 | 89.38 / 73.63 / 51.50 | 8.11 / 7.92 / 7.81

### hand

Map | Pool | N | Pick % | Δ pp [95%] | Frozen % | Best path % | Best of 50 % | Hits pool / 50 / pick | Fallback | Mean kept / ESS
---|---|---|---|---|---|---|---|---|---|---
All | current | 16 | 35.73 | — | 36.21 | 82.45 | 67.55 | 16 / 16 / 3 | 0 | 2536 / 547
All | literal | 16 | 27.51 | -8.22 [-15.54, -2.19] | 36.21 | 79.28 | 62.68 | 15 / 15 / 1 | 1 | 2212 / 146
All | radius | 16 | 31.27 | -4.46 [-9.94, +1.13] | 36.21 | 79.60 | 63.95 | 15 / 15 / 2 | 1 | 2422 / 455
All | cut | 16 | 29.13 | -6.60 [-12.07, -1.09] | 36.21 | 74.75 | 65.75 | 15 / 15 / 2 | 1 | 605 / 371
All | history | 16 | 30.10 | -5.63 [-9.67, -1.66] | 36.21 | 72.83 | 62.92 | 15 / 15 / 3 | 0 | 666 / 391
WE | current | 9 | 28.04 | — | 29.36 | 84.14 | 63.03 | 9 / 9 / 1 | 0 | 2441 / 567
WE | literal | 9 | 16.81 | -11.23 [-22.50, -2.74] | 29.36 | 77.66 | 59.86 | 8 / 8 / 0 | 0 | 1928 / 137
WE | radius | 9 | 22.08 | -5.96 [-12.71, +0.80] | 29.36 | 78.97 | 62.52 | 8 / 8 / 1 | 0 | 2146 / 458
WE | cut | 9 | 22.03 | -6.01 [-11.93, +0.35] | 29.36 | 73.70 | 63.84 | 8 / 8 / 1 | 0 | 536 / 365
WE | history | 9 | 21.82 | -6.22 [-11.37, -1.62] | 29.36 | 71.59 | 59.00 | 8 / 8 / 1 | 0 | 574 / 377
SP | current | 2 | 61.46 | — | 68.60 | 75.02 | 69.37 | 2 / 2 / 1 | 0 | 3482 / 664
SP | literal | 2 | 46.33 | -15.13 | 68.60 | 83.03 | 63.09 | 2 / 2 / 0 | 0 | 3690 / 204
SP | radius | 2 | 45.22 | -16.25 | 68.60 | 83.03 | 63.09 | 2 / 2 / 0 | 0 | 3649 / 341
SP | cut | 2 | 40.56 | -20.90 | 68.60 | 79.00 | 63.09 | 2 / 2 / 0 | 0 | 912 / 326
SP | history | 2 | 50.45 | -11.01 | 68.60 | 77.89 | 70.85 | 2 / 2 / 1 | 0 | 1048 / 348
ED | current | 5 | 39.28 | — | 35.58 | 82.38 | 74.95 | 5 / 5 / 1 | 0 | 2331 / 464
ED | literal | 5 | 39.25 | -0.02 | 35.58 | 80.71 | 67.60 | 5 / 5 / 1 | 1 | 2131 / 138
ED | radius | 5 | 42.25 | +2.97 | 35.58 | 79.37 | 66.87 | 5 / 5 / 1 | 1 | 2428 / 496
ED | cut | 5 | 37.34 | -1.94 | 35.58 | 74.96 | 70.25 | 5 / 5 / 1 | 1 | 606 / 399
ED | history | 5 | 36.86 | -2.42 | 35.58 | 73.03 | 66.80 | 5 / 5 / 1 | 0 | 678 / 433

Map | Pool | Pick | Frozen | Pool ceiling | Top 50 ceiling | Heatmap loss
---|---|---|---|---|---|---
All | current | 59.89 / 32.73 / 14.58 | 64.87 / 31.21 / 12.55 | 97.36 / 95.27 / 87.89 | 92.60 / 79.18 / 60.78 | 7.91 / 7.50 / 7.45
All | literal | 58.59 / 19.52 / 4.43 | 64.87 / 31.21 / 12.55 | 97.36 / 93.44 / 83.70 | 91.39 / 77.58 / 49.74 | 7.95 / 8.24 / 8.46
All | radius | 60.44 / 25.05 / 8.33 | 64.87 / 31.21 / 12.55 | 97.36 / 93.30 / 84.81 | 91.23 / 74.57 / 54.99 | 8.08 / 7.76 / 7.96
All | cut | 56.82 / 23.72 / 6.85 | 64.87 / 31.21 / 12.55 | 95.51 / 90.42 / 75.68 | 90.58 / 77.72 / 54.86 | 8.09 / 7.76 / 7.96
All | history | 57.38 / 22.90 / 10.01 | 64.87 / 31.21 / 12.55 | 96.30 / 87.58 / 73.91 | 90.26 / 75.23 / 49.73 | 8.00 / 7.72 / 8.26
WE | current | 50.30 / 21.95 / 11.88 | 53.77 / 25.37 / 8.94 | 98.23 / 95.76 / 89.61 | 92.62 / 74.96 / 59.09 | 8.10 / 7.69 / 7.65
WE | literal | 46.24 / 4.06 / 0.13 | 53.77 / 25.37 / 8.94 | 98.11 / 94.02 / 81.90 | 92.20 / 74.85 / 49.94 | 8.10 / 8.39 / 8.67
WE | radius | 48.15 / 12.21 / 5.88 | 53.77 / 25.37 / 8.94 | 98.10 / 94.13 / 83.76 | 92.17 / 73.27 / 56.29 | 8.17 / 8.02 / 8.33
WE | cut | 45.95 / 15.31 / 4.83 | 53.77 / 25.37 / 8.94 | 95.37 / 89.98 / 73.84 | 91.27 / 76.48 / 53.96 | 8.17 / 8.04 / 8.34
WE | history | 44.44 / 12.85 / 8.17 | 53.77 / 25.37 / 8.94 | 97.24 / 89.70 / 73.31 | 91.81 / 71.17 / 43.86 | 8.19 / 7.81 / 8.92
SP | current | 66.92 / 70.17 / 47.30 | 90.28 / 73.96 / 41.56 | 94.82 / 94.56 / 84.36 | 89.12 / 92.21 / 56.23 | 7.49 / 6.54 / 7.03
SP | literal | 81.41 / 48.29 / 9.30 | 90.28 / 73.96 / 41.56 | 95.16 / 93.35 / 84.50 | 81.94 / 80.11 / 41.86 | 7.93 / 7.36 / 7.96
SP | radius | 74.44 / 50.27 / 10.94 | 90.28 / 73.96 / 41.56 | 95.16 / 93.35 / 84.50 | 83.57 / 80.11 / 41.86 | 7.60 / 6.81 / 7.31
SP | cut | 75.47 / 41.82 / 4.40 | 90.28 / 73.96 / 41.56 | 95.16 / 93.15 / 78.49 | 82.10 / 80.11 / 41.86 | 7.58 / 6.80 / 7.30
SP | history | 72.00 / 53.24 / 26.11 | 90.28 / 73.96 / 41.56 | 91.68 / 83.62 / 77.31 | 83.41 / 80.57 / 64.03 | 7.97 / 7.19 / 7.15
ED | current | 74.34 / 37.15 / 6.34 | 74.67 / 24.62 / 7.43 | 96.80 / 94.69 / 86.20 | 93.95 / 81.55 / 65.65 | 7.75 / 7.53 / 7.26
ED | literal | 71.71 / 35.82 / 10.23 | 74.67 / 24.62 / 7.43 | 96.90 / 92.43 / 86.63 | 93.72 / 81.49 / 52.52 | 7.69 / 8.32 / 8.28
ED | radius | 76.97 / 38.06 / 11.71 | 74.67 / 24.62 / 7.43 | 96.90 / 91.78 / 86.81 | 92.60 / 74.70 / 57.90 | 8.12 / 7.67 / 7.55
ED | cut | 68.93 / 31.61 / 11.47 | 74.67 / 24.62 / 7.43 | 95.90 / 90.13 / 77.88 | 92.73 / 78.99 / 61.69 | 8.14 / 7.66 / 7.54
ED | history | 74.82 / 28.86 / 6.90 | 74.67 / 24.62 / 7.43 | 96.46 / 85.33 / 73.63 | 90.20 / 80.40 / 54.57 | 7.68 / 7.76 / 7.52
