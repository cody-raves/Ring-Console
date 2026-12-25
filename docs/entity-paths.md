# Do ending-zone entities track the entire ring sequence?

**No consistent pull toward exact entities.** Storm Point shows a whole-path association worth checking, but nearby substitute locations often do just as well. Do not snap candidates to markers or veto unmarked endings.

- Across 180 validation matches, none of the ten individual map/round nearest-zone gap intervals excluded zero after matching terrain and radial position. On WE the apparent R3 advantage over random bearings shrank from 6.42 to 1.22 map pixels. SP R2 shrank from 17.32 to 5.60.
- **Storm Point:** the best same-zone distance across all five rings was lower than matched rotations on development (−0.13) and validation (−0.17, nominal 95% interval −0.32 to −0.01). Later Public was stronger (−0.39, 16 matches) than ALGS (−0.12, 71 matches, interval includes zero). Yet R5 alone was 1.13 px farther than matched. This is an association across the path, not evidence for the order of generation.
- **World's Edge:** development advantage −0.08 shrank to −0.01 on validation. Later Public and ALGS went in opposite directions. A common zone intersected 67.74% of actual chains vs 63.09% matched; SP was 31.03% vs 25.65%. With nested disks this intersection is largely just R5 coverage, not five independent confirmations.
- **Specificity check:** keeping actual paths and moving the markers instead weakens the case for exact coordinates. Both maps may share broader geography with the markers. An incremental selection benefit remains untested. No production changes.

## Nearby substitute zones (exploratory after scoring)

Keep each radius but independently relocate each center uniformly among non-mountain grid pixels 50–100 px from its original location. Generate 500 layouts shared across matches per map (NumPy default RNG seed 913, WE then SP, sorted unique records). Compare mean whole-path cost. This preserves rough geography, not exact spacing, access or relative density. Not a formal randomization p-value.

Map | Split | Real | Substitute mean | Layouts as good or better / 500
---|---|---|---|---
WE | Development | 0.494 | 0.576 | 0
WE | Validation | 0.542 | 0.594 | 73
SP | Development | 1.190 | 1.272 | 75
SP | Validation | 1.148 | 1.230 | 109

## Scope and chance comparisons

[Entity audit](e-district.md) and [registration](invalid-zone-audit.md): 93 ending circles on World's Edge (WE), 28 on Storm Point (SP), not invalid circles. Source coordinates and radii scaled from 16,384 to 1,355. No verified ED layer; no comparable complete matched paths here for Broken Moon, Olympus or Kings Canyon. No final closure labels. Snapshot markers may not reflect all historic versions or playlists.

601 complete sequences accounted for. Development = 405 earlier Public; validation = 36 S31S2 Public (later) + 144 ALGS; 11 hand captures and five mixed-split aliases reported separately. No duplicate opening pairs per map at 0.001 px precision. Analysis code hash locked before validation, no tuning; these are reused data previously examined including pooled R5 counts, not fresh blind matches.

[Core calculation](entity_paths.py) takes an observed R1–5 path, marker circles and a mountain grid. For each match:

1. Rotate the observed displacement around the previous center through 360 integer degrees (including observed), preserving travel and radius. R1 rotates around the grid center (677.5, 677.5). Prior position fixed, so smaller gap implies more approach relative to chance. For chain rows rotate all five centers together around grid center, preserving lengths and turns.
2. Matched control averages the 36 nearest nonzero rotations plus ties by squared profile distance. Profile = distance to grid center / 100, blocked fraction / 0.1 over 36 bearings at half and full radius, and 3 × center blocked indicator. Off-grid counts blocked. Concatenate five profiles for chains. Matching is approximate; these are not simulated legal game draws.
3. Ring gap = nearest distance from ring center to any marked disk (0 inside), in px. Marker count = number of marked centers inside ring. Intersect = any overlap with a zone. Center inside = ring center within a zone. Chain cost = for each single entity average its gap divided by that round's radius over all five rounds, then take the minimum over entities. Chain intersect requires the same zone to touch all rings. Lower gap/cost means closer.
4. Triples are **observed / uniform / matched**. Δ = observed minus matched gap or cost, calculated before rounding. Paired match percentile intervals, 10,000 resamples seed 621, omitted below ten. No multiple-test correction; isolated intervals are exploratory. Validation includes later and ALGS, not additional matches.

### validation

Map | N | Stage | Gap or cost | Δ vs matched [95%] | Marker count | Intersect % | Center inside %
---|---|---|---|---|---|---|---
WE | 93 | R1 | 32.69 / 33.30 / 33.30 | -0.61 [-4.67, +3.44] | 42.61 / 43.72 / 43.56 | 100.00 / 100.00 / 100.00 | 16.13 / 10.85 / 10.46
WE | 93 | R2 | 37.20 / 35.84 / 35.80 | +1.40 [-2.32, +5.15] | 10.32 / 10.29 / 10.49 | 100.00 / 100.00 / 100.00 | 6.45 / 9.78 / 9.50
WE | 93 | R3 | 29.18 / 35.60 / 30.40 | -1.22 [-3.39, +0.87] | 4.59 / 4.13 / 4.58 | 100.00 / 99.94 / 100.00 | 8.60 / 8.70 / 9.53
WE | 93 | R4 | 27.02 / 31.35 / 27.36 | -0.34 [-2.43, +1.82] | 1.44 / 1.25 / 1.41 | 88.17 / 87.02 / 89.96 | 11.83 / 9.57 / 11.95
WE | 93 | R5 | 25.63 / 27.79 / 26.76 | -1.13 [-2.72, +0.45] | 0.41 / 0.42 / 0.45 | 67.74 / 63.97 / 67.26 | 11.83 / 13.06 / 14.64
WE | 93 | chain | 0.54 / 0.62 / 0.55 | -0.01 [-0.05, +0.05] | — | 67.74 / 48.26 / 63.09 | —
SP | 87 | R1 | 93.03 / 93.20 / 93.18 | -0.15 [-8.44, +7.93] | 10.38 / 9.81 / 9.95 | 100.00 / 100.00 / 100.00 | 3.45 / 4.32 / 5.15
SP | 87 | R2 | 54.07 / 71.39 / 59.67 | -5.60 [-12.61, +1.94] | 2.60 / 2.34 / 2.54 | 100.00 / 99.84 / 100.00 | 11.49 / 7.49 / 10.70
SP | 87 | R3 | 65.30 / 65.11 / 64.59 | +0.71 [-2.43, +3.66] | 0.97 / 0.74 / 0.92 | 80.46 / 83.61 / 80.08 | 6.90 / 6.56 / 6.70
SP | 87 | R4 | 68.87 / 64.36 / 69.05 | -0.19 [-2.31, +1.95] | 0.32 / 0.23 / 0.29 | 48.28 / 49.51 / 49.14 | 11.49 / 8.66 / 12.71
SP | 87 | R5 | 73.17 / 69.62 / 72.04 | +1.13 [-0.57, +2.83] | 0.08 / 0.07 / 0.07 | 31.03 / 30.45 / 31.48 | 9.20 / 12.35 / 11.05
SP | 87 | chain | 1.15 / 1.37 / 1.31 | -0.17 [-0.32, -0.01] | — | 31.03 / 20.31 / 25.65 | —

### later

Map | N | Stage | Gap or cost | Δ vs matched [95%] | Marker count | Intersect % | Center inside %
---|---|---|---|---|---|---|---
WE | 20 | R1 | 24.62 / 31.77 / 26.80 | -2.18 [-8.99, +5.16] | 42.05 / 43.92 / 43.74 | 100.00 / 100.00 / 100.00 | 25.00 / 11.72 / 14.68
WE | 20 | R2 | 43.76 / 36.15 / 41.60 | +2.17 [-4.74, +8.78] | 9.30 / 10.20 / 9.56 | 100.00 / 100.00 / 100.00 | 0.00 / 9.03 / 6.67
WE | 20 | R3 | 34.50 / 40.70 / 34.85 | -0.35 [-4.77, +4.10] | 4.20 / 3.55 / 4.12 | 100.00 / 99.90 / 100.00 | 10.00 / 6.19 / 8.47
WE | 20 | R4 | 39.26 / 37.36 / 35.83 | +3.43 [-0.36, +7.18] | 1.00 / 1.07 / 1.15 | 75.00 / 83.18 / 81.39 | 0.00 / 3.89 / 3.33
WE | 20 | R5 | 36.14 / 37.53 / 37.67 | -1.52 [-5.29, +2.33] | 0.15 / 0.28 / 0.23 | 45.00 / 44.25 / 44.86 | 5.00 / 5.89 / 4.17
WE | 20 | chain | 0.69 / 0.63 / 0.57 | +0.12 [+0.01, +0.24] | — | 45.00 / 47.15 / 60.56 | —
SP | 16 | R1 | 79.00 / 85.90 / 84.43 | -5.44 [-21.07, +10.50] | 10.62 / 9.81 / 10.07 | 100.00 / 100.00 / 100.00 | 0.00 / 6.30 / 4.94
SP | 16 | R2 | 56.95 / 71.25 / 58.83 | -1.89 [-14.99, +11.01] | 2.69 / 2.38 / 2.56 | 100.00 / 99.72 / 100.00 | 12.50 / 8.51 / 12.67
SP | 16 | R3 | 58.64 / 62.79 / 57.23 | +1.41 [-5.03, +8.71] | 1.06 / 0.83 / 1.05 | 81.25 / 85.89 / 84.38 | 6.25 / 6.11 / 7.99
SP | 16 | R4 | 62.17 / 62.35 / 61.90 | +0.26 [-3.41, +4.29] | 0.38 / 0.27 / 0.32 | 56.25 / 54.22 / 59.03 | 12.50 / 9.17 / 10.42
SP | 16 | R5 | 68.26 / 63.49 / 68.68 | -0.42 [-2.82, +2.30] | 0.00 / 0.06 / 0.03 | 37.50 / 30.09 / 30.73 | 0.00 / 10.95 / 2.60
SP | 16 | chain | 1.07 / 1.47 / 1.46 | -0.39 [-0.64, -0.12] | — | 37.50 / 15.16 / 15.94 | —

### ALGS

Map | N | Stage | Gap or cost | Δ vs matched [95%] | Marker count | Intersect % | Center inside %
---|---|---|---|---|---|---|---
WE | 73 | R1 | 34.90 / 33.72 / 35.08 | -0.18 [-4.81, +4.72] | 42.77 / 43.66 / 43.52 | 100.00 / 100.00 / 100.00 | 13.70 / 10.62 / 9.30
WE | 73 | R2 | 35.40 / 35.76 / 34.21 | +1.19 [-3.13, +5.66] | 10.60 / 10.32 / 10.75 | 100.00 / 100.00 / 100.00 | 8.22 / 9.98 / 10.27
WE | 73 | R3 | 27.73 / 34.20 / 29.18 | -1.46 [-4.03, +1.01] | 4.70 / 4.28 / 4.71 | 100.00 / 99.95 / 100.00 | 8.22 / 9.39 / 9.82
WE | 73 | R4 | 23.66 / 29.70 / 25.04 | -1.38 [-3.78, +1.11] | 1.56 / 1.30 / 1.48 | 91.78 / 88.07 / 92.31 | 15.07 / 11.12 / 14.31
WE | 73 | R5 | 22.75 / 25.12 / 23.77 | -1.02 [-2.79, +0.67] | 0.48 / 0.46 / 0.51 | 73.97 / 69.37 / 73.40 | 13.70 / 15.02 / 17.50
WE | 73 | chain | 0.50 / 0.62 / 0.54 | -0.04 [-0.09, +0.01] | — | 73.97 / 48.56 / 63.78 | —
SP | 71 | R1 | 96.19 / 94.85 / 95.16 | +1.04 [-8.34, +10.21] | 10.32 / 9.80 / 9.92 | 100.00 / 100.00 / 100.00 | 4.23 / 3.88 / 5.20
SP | 71 | R2 | 53.42 / 71.42 / 59.85 | -6.43 [-14.57, +2.10] | 2.58 / 2.33 / 2.53 | 100.00 / 99.87 / 100.00 | 11.27 / 7.26 / 10.25
SP | 71 | R3 | 66.80 / 65.63 / 66.25 | +0.55 [-2.89, +3.69] | 0.94 / 0.72 / 0.89 | 80.28 / 83.09 / 79.11 | 7.04 / 6.66 / 6.42
SP | 71 | R4 | 70.38 / 64.81 / 70.66 | -0.29 [-2.82, +2.19] | 0.31 / 0.23 / 0.29 | 46.48 / 48.45 / 46.91 | 11.27 / 8.54 / 13.22
SP | 71 | R5 | 74.27 / 71.00 / 72.80 | +1.47 [-0.46, +3.44] | 0.10 / 0.07 / 0.08 | 29.58 / 30.54 / 31.65 | 11.27 / 12.66 / 12.95
SP | 71 | chain | 1.17 / 1.35 / 1.28 | -0.12 [-0.30, +0.07] | — | 29.58 / 21.47 / 27.83 | —

### hand

Map | N | Stage | Gap or cost | Δ vs matched [95%] | Marker count | Intersect % | Center inside %
---|---|---|---|---|---|---|---
WE | 9 | R1 | 35.23 / 34.83 / 41.10 | — | 43.44 / 44.18 / 43.80 | 100.00 / 100.00 / 100.00 | 11.11 / 10.77 / 5.00
WE | 9 | R2 | 18.93 / 33.40 / 25.81 | — | 11.44 / 10.33 / 10.63 | 100.00 / 100.00 / 100.00 | 11.11 / 9.20 / 12.35
WE | 9 | R3 | 20.49 / 24.69 / 24.59 | — | 4.89 / 4.85 / 4.83 | 100.00 / 100.00 / 100.00 | 0.00 / 11.98 / 4.63
WE | 9 | R4 | 19.32 / 26.57 / 19.63 | — | 1.33 / 1.39 / 1.66 | 100.00 / 95.93 / 100.00 | 11.11 / 8.86 / 16.05
WE | 9 | R5 | 21.80 / 22.36 / 18.71 | — | 0.22 / 0.35 / 0.38 | 55.56 / 64.41 / 62.65 | 11.11 / 15.22 / 24.38
WE | 9 | chain | 0.42 / 0.57 / 0.47 | — | — | 55.56 / 52.19 / 68.84 | —
SP | 2 | R1 | 94.90 / 66.15 / 59.59 | — | 7.50 / 9.69 / 9.21 | 100.00 / 100.00 / 100.00 | 0.00 / 4.44 / 5.41
SP | 2 | R2 | 46.76 / 89.63 / 78.49 | — | 2.00 / 1.62 / 1.57 | 100.00 / 100.00 / 100.00 | 0.00 / 0.00 / 0.00
SP | 2 | R3 | 101.26 / 63.18 / 104.13 | — | 0.50 / 0.84 / 0.51 | 50.00 / 77.22 / 50.00 | 0.00 / 12.36 / 0.00
SP | 2 | R4 | 151.52 / 108.68 / 149.99 | — | 0.00 / 0.14 / 0.00 | 0.00 / 17.92 / 0.00 | 0.00 / 0.00 / 0.00
SP | 2 | R5 | 174.22 / 152.65 / 175.80 | — | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00
SP | 2 | chain | 2.23 / 2.29 / 2.36 | — | — | 0.00 / 12.36 / 8.33 | —

### dev

Map | N | Stage | Gap or cost | Δ vs matched [95%] | Marker count | Intersect % | Center inside %
---|---|---|---|---|---|---|---
WE | 211 | R1 | 32.00 / 35.21 / 35.87 | -3.86 [-6.34, -1.34] | 43.31 / 43.64 / 43.78 | 100.00 / 100.00 / 100.00 | 11.37 / 9.83 / 9.99
WE | 211 | R2 | 31.07 / 35.57 / 33.77 | -2.70 [-5.30, -0.08] | 11.21 / 10.52 / 10.92 | 100.00 / 100.00 / 100.00 | 9.48 / 9.37 / 10.11
WE | 211 | R3 | 25.09 / 32.38 / 25.92 | -0.82 [-2.45, +0.76] | 5.21 / 4.37 / 5.09 | 100.00 / 99.99 / 100.00 | 11.85 / 10.62 / 11.45
WE | 211 | R4 | 21.01 / 26.72 / 22.17 | -1.16 [-2.57, +0.24] | 1.61 / 1.40 / 1.55 | 95.26 / 90.77 / 94.71 | 19.43 / 12.76 / 18.44
WE | 211 | R5 | 21.22 / 21.95 / 21.89 | -0.67 [-1.84, +0.56] | 0.46 / 0.44 / 0.45 | 73.46 / 70.52 / 71.17 | 22.75 / 19.39 / 20.27
WE | 211 | chain | 0.49 / 0.69 / 0.57 | -0.08 [-0.11, -0.05] | — | 73.46 / 45.98 / 62.71 | —
SP | 194 | R1 | 88.03 / 92.37 / 92.26 | -4.23 [-9.86, +1.57] | 10.85 / 9.81 / 9.98 | 100.00 / 100.00 / 100.00 | 6.19 / 4.33 / 4.37
SP | 194 | R2 | 62.18 / 70.98 / 61.77 | +0.41 [-4.08, +5.23] | 2.48 / 2.42 / 2.60 | 100.00 / 99.79 / 99.71 | 8.76 / 6.84 / 9.32
SP | 194 | R3 | 67.95 / 66.98 / 66.82 | +1.13 [-1.19, +3.44] | 0.85 / 0.73 / 0.82 | 74.23 / 78.82 / 75.67 | 10.82 / 7.34 / 9.94
SP | 194 | R4 | 72.17 / 68.98 / 71.12 | +1.05 [-0.52, +2.62] | 0.30 / 0.23 / 0.32 | 46.39 / 47.39 / 45.89 | 13.92 / 9.48 / 15.44
SP | 194 | R5 | 76.69 / 73.34 / 75.23 | +1.45 [+0.11, +2.84] | 0.06 / 0.10 / 0.09 | 27.84 / 30.45 / 29.91 | 10.82 / 13.99 / 12.20
SP | 194 | chain | 1.19 / 1.41 / 1.32 | -0.13 [-0.22, -0.03] | — | 27.84 / 18.97 / 22.45 | —

### mixed

Map | N | Stage | Gap or cost | Δ vs matched [95%] | Marker count | Intersect % | Center inside %
---|---|---|---|---|---|---|---
WE | 2 | R1 | 65.73 / 45.46 / 52.47 | — | 42.50 / 43.91 / 43.28 | 100.00 / 100.00 / 100.00 | 0.00 / 6.81 / 0.00
WE | 2 | R2 | 26.84 / 32.16 / 16.21 | — | 7.50 / 10.50 / 8.49 | 100.00 / 100.00 / 100.00 | 0.00 / 7.22 / 26.39
WE | 2 | R3 | 45.37 / 38.45 / 47.86 | — | 3.50 / 3.98 / 4.03 | 100.00 / 100.00 / 100.00 | 0.00 / 9.44 / 0.00
WE | 2 | R4 | 39.69 / 39.99 / 32.39 | — | 1.50 / 0.92 / 1.40 | 50.00 / 75.14 / 70.83 | 0.00 / 8.47 / 30.56
WE | 2 | R5 | 45.19 / 41.27 / 47.71 | — | 0.50 / 0.51 / 0.25 | 50.00 / 50.00 / 50.00 | 0.00 / 11.11 / 0.00
WE | 2 | chain | 0.78 / 0.57 / 0.60 | — | — | 50.00 / 50.83 / 58.33 | —
SP | 3 | R1 | 62.13 / 106.49 / 86.50 | — | 10.33 / 9.65 / 9.96 | 100.00 / 100.00 / 100.00 | 0.00 / 2.69 / 11.52
SP | 3 | R2 | 77.82 / 79.36 / 59.65 | — | 3.00 / 2.49 / 3.23 | 100.00 / 99.72 / 100.00 | 0.00 / 7.96 / 11.11
SP | 3 | R3 | 65.99 / 76.10 / 64.82 | — | 0.67 / 0.58 / 0.72 | 66.67 / 70.37 / 66.67 | 0.00 / 6.11 / 8.33
SP | 3 | R4 | 87.81 / 72.47 / 91.94 | — | 0.33 / 0.19 / 0.17 | 33.33 / 45.00 / 33.33 | 0.00 / 7.13 / 0.00
SP | 3 | R5 | 98.42 / 88.20 / 96.15 | — | 0.00 / 0.09 / 0.00 | 33.33 / 24.07 / 12.96 | 0.00 / 8.89 / 0.00
SP | 3 | chain | 1.40 / 1.50 / 1.36 | — | — | 33.33 / 11.67 / 17.12 | —
