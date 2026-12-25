# Does reverse geometry improve opening-only forecasts?

**No overall improvement.** On 193 historical openings the radius-aware hybrid averaged 35.12% circle overlap vs 36.65% frozen, 35.17% without the new geometry and 35.36% with literal geometry. Its full-path hit rate was 14.20% vs 18.13% frozen. Better reconstruction of historical direction did not translate into better forward selection. No production changes.

[Reverse feature implementation](hybrid_reverse.py) · [All 1,080 runner results](hybrid-reverse-runners.csv) · [Legacy geometry study](r5-geometry.md)

- **World's Edge:** the R3 specialist gained 1.93 points vs frozen across five positive seeds, but only 0.09 vs the matched control. R4 and R5 lost. The R3 advantage was concentrated in ALGS, not later Public.
- **Storm Point:** all three specialists lost against frozen in every seed on the archive. The whole-path hybrid fell 2.50 points even though it retained frozen in 53.8% of decisions.
- **E-District:** the whole-path hybrid gained 5.94 points vs frozen across five positive seeds and averaged 43.46% vs 35.58% on five hand checks. But it gained just 1.14 points vs control on the 13 archive matches, trailed literal by 0.09, and did not reach the [earlier selector's](factors.md) 41.09%. The R3 specialist gained 3.59 points vs control, while R5 lost 3.45. The R3 specialist also lost to frozen on hand checks. Test on fresh openings before drawing conclusions.

## Experiment

Only R1 and R2 observed. Same [frozen 50 complete sequences](unified50.md), no regenerated or spliced circles. Frozen benchmarks roll Hybrid2 on WE/SP and Terrain v4 on ED recursively from the same opening. Mean search chooses one path for all three rings. R3, R4 and R5 searches optimize each target separately from the opening, not after intervening reveals; their outputs need not form one path. Whole-path hybrid in the individual table shows how the single mean-optimized choice scored on that ring.

For each candidate, score R5→4, R4→3 and R3→observed R2. R2→1 is constant across candidates. Use actual opening and candidate radii, midpoint as origin and R3 reference scales from the [reconstruction](r5-geometry.md). For each step measure support under the first-attempt uniform squared-travel and angular distributions in windows of ±0.08 squared gap fraction and ±10°. Take log of window mass divided by window width plus 0.01. Include all six terms and their summed score averaged across steps, scaled by 1/5. These are signed-weight ranking features, not calibrated probabilities. No live navmesh or retry simulation.

- Control (pad): seven zeros with identical search dimensions. Literal: [community angle helper](r5_geometry.py) using the edge fraction. Hybrid: pass the earlier circle radius instead. All three retain existing reverse opening fit, frozen similarity, joint heatmap support, reference R5 density, mountain-free disk ranks and invalid-zone center validity (constant on ED). These are soft signals, not hard exclusions.
- Six [feature tracks](five-selection.md) in order: diversity, mountain, density, reverse, triangle, combined. Shared features make mountain a common-feature baseline here. Same [fresh evolutionary search](opt4.md) with 24 proposals, retaining six elites and generating 18 mutated crossovers plus six fresh after generation one. Seeds 156000 + 1000 × map index + 10 × replicate index + track index (zero-based WE/SP/ED), matched across designs and objectives.
- Three maps × four targets × three designs × six concurrent tracks × five seeds × 50 generations = 54,000 generation logs and 1,296,000 proposal evaluations, not necessarily unique. Verified logs, maxima, prior hashes, containment, development scores and locked picks. One development winner per map/target/design/seed. Evaluation choices written before scoring. No best-seed selection.
- Reference 379 S30 Public; development 177 S31S1 Public, previously used for shortlist selection and included in ED Terrain v4 training. Separate historical archive: 49 later Public (holdout) + 144 ALGS (transfer); 16 hand checks separate. Same previously studied matches, not new blind validation. ED has no ALGS here, Broken Moon lacks comparable paths.
- Disk IoU (%) averaged over matches and five seed scores; mean objective weights rings equally. Hits require all three centers in the respective observed disks. Differences in points before rounding with paired 95% percentile intervals (5,000 whole-match resamples, seed 837). Intervals do not adjust for repeated tests or new seed variability. CSV selected = development winner; development target IoU is a fraction, evaluation overlaps percentages, center error in observed radii. Archive includes holdout and transfer.
- Rules SHA-256: `baa0238aadf600aad305a5ee47a94b4a7cf72e8f64f67addff3a1aca0caff175`; choices: `440fe2c5576c1064828151d1d09e02d2cda7bb3bb3146fc0fce5b0e3343a88d7`.

## Archive: whole-path search

Map | n | Frozen | Control | Literal | Hybrid | Δ frozen | Δ control | Δ literal | Seeds above frozen | Kept frozen %
--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---
archive all | 193 | 36.65 | 35.17 | 35.36 | 35.12 | -1.53 [-2.75, -0.34] | -0.05 [-1.07, +0.99] | -0.25 [-1.16, +0.67] | 0 | 27.0
archive WE | 93 | 36.96 | 36.30 | 35.64 | 35.30 | -1.66 [-3.50, +0.10] | -1.00 [-2.24, +0.20] | -0.34 [-1.61, +0.86] | 0 | 3.9
archive SP | 87 | 37.11 | 33.83 | 34.78 | 34.61 | -2.50 [-4.16, -1.03] | +0.78 [-0.83, +2.50] | -0.17 [-1.63, +1.34] | 0 | 53.8
archive ED | 13 | 31.25 | 36.05 | 37.28 | 37.19 | +5.94 [+1.76, +10.89] | +1.14 [-4.69, +6.81] | -0.09 [-3.31, +3.90] | 5 | 13.8

## Archive: individual targets

Map | Ring | Frozen | Control | Literal | Hybrid | Δ frozen | Δ control | Seeds above frozen | Whole-path hybrid
--- | --- | --- | --- | --- | --- | --- | --- | --- | ---
archive all | 3 | 67.67 | 67.55 | 67.32 | 67.48 | -0.19 [-1.86, +1.48] | -0.07 [-1.01, +0.88] | 3 | 66.87
archive all | 4 | 31.20 | 28.19 | 28.33 | 28.68 | -2.52 [-4.59, -0.43] | +0.48 [-0.87, +1.81] | 0 | 29.43
archive all | 5 | 11.07 | 9.38 | 9.94 | 8.39 | -2.68 [-4.73, -0.83] | -0.99 [-2.07, +0.02] | 0 | 9.06
archive WE | 3 | 70.65 | 72.49 | 71.56 | 72.59 | +1.93 [-0.81, +4.82] | +0.09 [-1.25, +1.50] | 5 | 70.44
archive WE | 4 | 30.58 | 28.76 | 28.86 | 28.92 | -1.66 [-4.17, +0.77] | +0.17 [-2.01, +2.21] | 0 | 27.69
archive WE | 5 | 9.66 | 8.76 | 9.27 | 8.13 | -1.52 [-3.75, +0.48] | -0.63 [-2.19, +0.84] | 0 | 7.78
archive SP | 3 | 64.99 | 62.68 | 62.78 | 61.89 | -3.10 [-4.90, -1.31] | -0.79 [-2.08, +0.57] | 0 | 62.67
archive SP | 4 | 32.79 | 27.88 | 27.58 | 28.59 | -4.21 [-7.86, -0.70] | +0.71 [-1.16, +2.78] | 0 | 30.51
archive SP | 5 | 13.56 | 9.86 | 11.03 | 8.86 | -4.70 [-8.27, -1.45] | -1.01 [-2.56, +0.51] | 0 | 10.66
archive ED | 3 | 64.23 | 64.77 | 67.45 | 68.36 | +4.13 [-2.69, +11.19] | +3.59 [+0.42, +7.36] | 5 | 69.40
archive ED | 4 | 24.93 | 26.27 | 29.57 | 27.53 | +2.61 [-4.19, +9.48] | +1.26 [-3.51, +5.91] | 4 | 34.63
archive ED | 5 | 4.61 | 10.60 | 7.39 | 7.15 | +2.54 [-0.43, +6.70] | -3.45 [-7.71, +0.15] | 5 | 7.54

## Whole-path overlap and all-three hit rates

Map | n | Frozen | Control | Literal | Hybrid | Hits frozen | Hits control | Hits literal | Hits hybrid
--- | --- | --- | --- | --- | --- | --- | --- | --- | ---
archive all | 193 | 36.65 | 35.17 | 35.36 | 35.12 | 18.13 | 15.13 | 15.23 | 14.20
archive WE | 93 | 36.96 | 36.30 | 35.64 | 35.30 | 13.98 | 13.98 | 11.61 | 11.40
archive SP | 87 | 37.11 | 33.83 | 34.78 | 34.61 | 24.14 | 16.32 | 19.31 | 17.24
archive ED | 13 | 31.25 | 36.05 | 37.28 | 37.19 | 7.69 | 15.38 | 13.85 | 13.85
holdout all | 49 | 34.60 | 35.86 | 35.42 | 34.88 | 16.33 | 13.06 | 12.24 | 12.65
holdout WE | 20 | 36.95 | 35.97 | 34.75 | 34.56 | 20.00 | 9.00 | 7.00 | 10.00
holdout SP | 16 | 34.37 | 35.58 | 34.76 | 33.41 | 18.75 | 16.25 | 17.50 | 15.00
holdout ED | 13 | 31.25 | 36.05 | 37.28 | 37.19 | 7.69 | 15.38 | 13.85 | 13.85
transfer all | 144 | 37.34 | 34.94 | 35.34 | 35.20 | 18.75 | 15.83 | 16.25 | 14.72
transfer WE | 73 | 36.96 | 36.40 | 35.89 | 35.51 | 12.33 | 15.34 | 12.88 | 11.78
transfer SP | 71 | 37.73 | 33.44 | 34.79 | 34.88 | 25.35 | 16.34 | 19.72 | 17.75
hand all | 16 | 36.21 | 34.35 | 33.67 | 35.28 | 18.75 | 20.00 | 16.25 | 21.25
hand WE | 9 | 29.36 | 26.37 | 26.78 | 25.37 | 11.11 | 11.11 | 11.11 | 8.89
hand SP | 2 | 68.60 | 54.46 | 53.37 | 59.44 | 50.00 | 50.00 | 40.00 | 50.00
hand ED | 5 | 35.58 | 40.68 | 38.20 | 43.46 | 20.00 | 24.00 | 16.00 | 32.00

## Per-target hybrid minus frozen by split

Map | n | R3 | R4 | R5
--- | --- | --- | --- | ---
archive all | 193 | -0.19 | -2.52 | -2.68
archive WE | 93 | 1.93 | -1.66 | -1.52
archive SP | 87 | -3.10 | -4.21 | -4.70
archive ED | 13 | 4.13 | 2.61 | 2.54
holdout all | 49 | 0.39 | 0.80 | 0.16
holdout WE | 20 | -0.36 | -1.62 | -0.56
holdout SP | 16 | -1.71 | 2.37 | -0.86
holdout ED | 13 | 4.13 | 2.61 | 2.54
transfer all | 144 | -0.39 | -3.65 | -3.65
transfer WE | 73 | 2.56 | -1.67 | -1.79
transfer SP | 71 | -3.42 | -5.69 | -5.57
hand all | 16 | -3.53 | -3.63 | -5.01
hand WE | 9 | -0.20 | -8.50 | -2.94
hand SP | 2 | -20.96 | -13.02 | -30.31
hand ED | 5 | -2.56 | 8.87 | 1.41
