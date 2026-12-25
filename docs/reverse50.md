# Reverse one-step reconstruction: six tracks × 50 generations

**Does knowing R5 help reconstruct R2 when R4 and R3 are already known?** With the same estimator and reference matches, adding R5 changed mean center error by +0.14 px on World's Edge, +1.97 px on Storm Point and −1.08 px on E-District. Only Storm Point's interval excluded zero, and the change was worse. No clear benefit from the extra point here. The separate six-track search also failed to beat the R3-location baseline for R2 on any archive map.

**Where the search helped:** archive error fell from 41.37 to 37.82 px (8.6%) versus location alone. The selected rules improved every R4 and R3 row, not consistently R2 or R1. For R4 all three leaned most on mountain-free disk area; for R3 all three put at least 88% on the combined historical-density and mountain-free proposal. Track names describe available ingredients, not isolated effects. Hand results were encouraging overall but included just two complete Storm Point matches.

This is not [forward reranking](reverse-rerank.md) or a rollout from R5 alone. Every step starts over with measured centers and radii:

Target | Visible to the estimator
--- | ---
R4 | R5
R3 | R5, R4
R2 | R5, R4, R3
R1 | R5, R4, R3, R2

A rule may ignore available history. R5 is the last measured circle. No inference about actual generation order, unseen endings or live prediction gains follows from this test. No deployment.

## Split and scoring

- Reference: 379 S30 Public paths (WE 152, SP 130, ED 97). Development for search: 177 S31S1 Public (59/64/54). Locked comparison: 49 S31S2 Public plus 144 ALGS (93/87/13 combined by map); separate hand check on 16 complete paths (9/2/5). WE = World's Edge, SP = Storm Point, ED = E-District. No comparable Broken Moon set. No IDs or three-decimal opening pairs shared between roles within map. Historical splits have been examined before, not fresh blind validation.
- Mean Euclidean center error in pixels on the 1355-square map; **lower is better**. Each match contributes one observation per target. Location = fixed kernel ridge on latest center and radial distance. Full = same method with all available legs in the map-center frame, normalized travel, turn sine/cosine and path efficiency. Both use S30 only, target median reference radius, standardized feature scale floor 0.15, Gaussian kernel and ridge 2. The last table removes R5 only, keeping the same estimator. No incoming leg exists for R4.
- Deltas = selected minus baseline unless specified. Paired percentile 95% intervals from 5,000 whole-match resamples within row, seed 417; omitted below six matches. Exploratory, not adjusted for multiple comparisons or repeated development. Equal R4 baselines can have slightly different bootstrap endpoints due to separate draws.

## Search protocol

12 independent tasks × six concurrent workers × 50 generations × 100 proposed blends = **360,000 development evaluations**, including repeated or equivalent proposals, excluding elite rescoring. Per task, start each track with individual estimators; cross two random elites, add shrinking Gaussian noise, clip to nonnegative weights and normalize. Keep the 12 lowest mean-error blends. Select one track on development alone. Seed 417 + 100 × task index (table order starting at zero) + worker index. No validation swapping.

Tracks overlap: location (local historical offsets and inward headings), terrain (mountain-free area and center masks), boundary (square overflow), heat (historical outer-center density), motion (last leg and continuation/reversal), chain (longest available triangle history). Short histories truncate; unavailable direction defaults to inward. All can use location. Disk proposals average 72 headings × 35/70/90/100% travel with weights for typical travel and baseline direction plus track-specific terms. Strong area term = 24 × mountain-free fraction; combined term = 8 × fraction + 2 × log(0.1 + summed Gaussian density at 60 px scale). ED has no separate invalid-zone layer.

Verified all generation counts and log hashes, replayed development losses and checked that replacing withheld rings with missing values did not change validation proposals. Lock SHA-256: `a0b03e968ac86d1e294531d43cb10aa39aadc216a4cebece05ca794d13e19da7`.

## Archive

Group | n | Selected track | Location | Full | Selected | Δ location | Δ full
--- | --- | --- | --- | --- | --- | --- | ---
All | 772 | — | 41.37 | 42.56 | 37.82 | -3.55 [-4.34, -2.73] | -4.74 [-5.85, -3.66]
Public | 196 | — | 43.66 | 44.03 | 39.46 | -4.19 [-6.03, -2.46] | -4.57 [-6.79, -2.40]
ALGS | 576 | — | 40.59 | 42.06 | 37.26 | -3.33 [-4.19, -2.45] | -4.80 [-6.07, -3.54]
WE R4 | 93 | terrain | 22.49 | 22.49 | 17.98 | -4.51 [-6.23, -2.84] | -4.51 [-6.19, -2.88]
WE R3 | 93 | terrain | 40.01 | 40.49 | 25.56 | -14.45 [-17.21, -11.73] | -14.92 [-17.74, -12.06]
WE R2 | 93 | terrain | 46.39 | 47.32 | 46.59 | +0.20 [-1.66, +2.15] | -0.73 [-3.80, +2.31]
WE R1 | 93 | location | 63.06 | 65.48 | 62.97 | -0.08 [-0.78, +0.57] | -2.51 [-5.79, +0.89]
SP R4 | 87 | terrain | 19.15 | 19.15 | 15.85 | -3.30 [-4.74, -1.89] | -3.30 [-4.73, -1.94]
SP R3 | 87 | terrain | 33.19 | 32.70 | 24.12 | -9.07 [-12.19, -5.94] | -8.58 [-11.97, -5.27]
SP R2 | 87 | terrain | 40.56 | 44.60 | 41.62 | +1.06 [-0.92, +3.15] | -2.98 [-5.72, -0.20]
SP R1 | 87 | motion | 66.03 | 68.08 | 68.03 | +2.00 [-0.04, +4.07] | -0.04 [-4.86, +4.53]
ED R4 | 13 | heat | 18.45 | 18.45 | 10.52 | -7.92 [-11.02, -5.02] | -7.92 [-11.04, -5.03]
ED R3 | 13 | terrain | 40.96 | 41.19 | 27.54 | -13.41 [-22.67, -4.57] | -13.64 [-21.87, -3.81]
ED R2 | 13 | location | 41.63 | 42.48 | 46.35 | +4.73 [+0.64, +9.93] | +3.88 [-1.51, +8.84]
ED R1 | 13 | motion | 61.83 | 66.91 | 64.99 | +3.16 [-4.64, +10.18] | -1.93 [-12.36, +9.93]

## Hand checks

Group | n | Selected track | Location | Full | Selected | Δ location | Δ full
--- | --- | --- | --- | --- | --- | --- | ---
All | 64 | — | 46.11 | 46.51 | 40.87 | -5.24 [-8.18, -2.53] | -5.64 [-7.81, -3.34]
WE R4 | 9 | terrain | 20.96 | 20.96 | 15.36 | -5.60 [-11.22, -0.79] | -5.60 [-11.36, -0.95]
WE R3 | 9 | terrain | 42.24 | 40.37 | 29.22 | -13.03 [-22.66, -4.35] | -11.16 [-17.02, -4.85]
WE R2 | 9 | terrain | 50.84 | 52.77 | 45.93 | -4.92 [-12.31, +2.31] | -6.85 [-17.07, +3.17]
WE R1 | 9 | location | 70.90 | 71.54 | 71.30 | +0.40 [-2.22, +3.18] | -0.24 [-9.60, +10.58]
SP R4 | 2 | terrain | 15.35 | 15.35 | 15.64 | +0.29 | +0.29
SP R3 | 2 | terrain | 18.35 | 18.74 | 20.45 | +2.10 | +1.71
SP R2 | 2 | terrain | 22.86 | 24.27 | 24.75 | +1.89 | +0.48
SP R1 | 2 | motion | 69.73 | 60.82 | 65.25 | -4.48 | +4.43
ED R4 | 5 | heat | 21.29 | 21.29 | 14.13 | -7.17 | -7.17
ED R3 | 5 | terrain | 38.51 | 41.16 | 23.59 | -14.93 | -17.57
ED R2 | 5 | location | 35.74 | 40.66 | 32.47 | -3.27 | -8.19
ED R1 | 5 | motion | 111.22 | 110.33 | 111.25 | +0.03 | +0.92

## All locked track finalists on archive

Target | location | terrain | boundary | heat | motion | chain
--- | --- | --- | --- | --- | --- | ---
WE R4 | 20.70 | 17.98 | 19.58 | 17.98 | 22.23 | 17.98
WE R3 | 31.28 | 25.56 | 32.83 | 25.56 | 43.76 | 27.22
WE R2 | 46.12 | 46.59 | 46.69 | 46.56 | 47.47 | 47.29
WE R1 | 62.97 | 63.02 | 63.24 | 63.02 | 63.06 | 63.06
SP R4 | 17.20 | 15.85 | 17.11 | 15.85 | 18.98 | 16.07
SP R3 | 25.82 | 24.12 | 29.44 | 24.12 | 31.28 | 28.37
SP R2 | 41.24 | 41.62 | 41.03 | 41.59 | 42.52 | 41.18
SP R1 | 66.03 | 66.03 | 66.03 | 66.03 | 68.03 | 66.03
ED R4 | 14.94 | 10.52 | 12.93 | 10.52 | 17.93 | 10.79
ED R3 | 33.74 | 27.54 | 36.41 | 27.54 | 36.83 | 29.89
ED R2 | 46.35 | 46.36 | 41.75 | 46.36 | 45.55 | 42.97
ED R1 | 56.73 | 61.12 | 61.98 | 61.12 | 64.99 | 61.65

## Does an older center help? Fixed estimator, archive

Target | Short history | Full history | Δ adding oldest center
--- | --- | --- | ---
WE R3 | 40.01 | 40.49 | +0.48 [-1.26, +2.23]
WE R2 | 47.18 | 47.32 | +0.14 [-1.51, +1.72]
WE R1 | 65.58 | 65.48 | -0.10 [-1.94, +1.75]
SP R3 | 33.19 | 32.70 | -0.49 [-1.88, +0.89]
SP R2 | 42.63 | 44.60 | +1.97 [+0.69, +3.23]
SP R1 | 69.39 | 68.08 | -1.31 [-3.55, +0.85]
ED R3 | 40.96 | 41.19 | +0.23 [-4.40, +4.22]
ED R2 | 43.56 | 42.48 | -1.08 [-5.53, +3.78]
ED R1 | 68.21 | 66.91 | -1.29 [-5.89, +3.00]
