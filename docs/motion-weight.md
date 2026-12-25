# Weighting frozen paths by movement probabilities

**Keep the existing selectors.** All three development searches preferred zero extra weight. Forcing equal weights changed 73/193 archive picks, gained seven hits and lost seven. The most promising single-stage check, R4 alone, scored 33 complete hits vs 30 unweighted, but the entire net gain came from World's Edge and ALGS. It lost two hits on 16 hand checks. No promotion or change to generation.

- **World's Edge:** R4-only changed 22 picks, gained three hits and lost none. Mean IoU barely moved (+0.12 points). The prior hit-first selector had 16 hits against R4-only's 13. Weighting R5 alone lost two net hits.
- **Storm Point:** equal weighting gained one net hit (18) and +1.97 overlap points, still below recursive (21 hits). R4 alone swapped four wins for four losses.
- **E-District:** equal weighting reduced overlap by 9.31 points on only 13 matches. R3 alone changed no choices. R4 gained and lost one each.
- Across maps R4-only changed 52 picks (+8/−5), +0.61 overlap points vs raw [−0.90, +2.16]. Public stayed at 8/49, ALGS rose from 22 to 25/144, hand fell from 3 to 1/16. This was a diagnostic, not the development-selected rule. The independent recursive forecast had 35 archive hits.

## Protocol

[Scoring code](motion_weight.py) uses [opening-budget models](opening-budget.md). Same [ordered 50](unified50.md), original 8,192-proposal generation. Checked manifests, candidate hashes, locked baseline picks, candidate coordinates and disjoint opening keys. Only R1/R2 observed at prediction time. Later probabilities condition on each candidate's proposed earlier centers and radii, never subsequent actual rings. Each choice returns one entire existing sequence. This tests compatibility of proposed motion with historical movement patterns, not perfect knowledge of the preceding ring.

For each map and stage estimate B = backward-step probability and T = crossing probability conditional on stepping back from on/ahead of R2. Use the opening-axis projection throughout. T = 1 at R3; set T = 0 when already behind R2 or beyond estimated crossing reach plus 3 px. Three exhaustive classes:

- Continuation (1−B): nonnegative forward displacement, including a return from behind.
- Non-crossing backward step B(1−T): local correction when ahead; includes further retreat when already behind, not a new crossing.
- Reversal BT: newly crosses behind R2.

For each candidate add the sum of ring weights times log probability of its proposed class (floor 0.01) to the standardized raw confidence score within the 50. Soft weighting, no elimination. These are class probabilities, not calibrated probabilities of the exact path. No adjustment for proposal class frequency.

Train movement estimates on 379 S30 Public paths. Choose coefficients separately for each map on 177 S31S1 Public matches, maximizing complete hits, then mean IoU, then smaller weight sum. Grid {0, 0.125, 0.5, 1} per stage, 64 combinations per map. Existing shortlists and confidence rules were developed on this same split. Re-estimate only movement models on the combined 556 development paths for evaluation, keeping selected weights fixed. Evaluation picks and probabilities locked before scoring (manifest SHA-256 2d5cad8c0e6b316c4aadb31e2afa266ceb960aed9bafd4758483ee44668d20bb).

Development hits | N | Raw | R4 only | Equal | Selected R3 / R4 / R5 weights
---|---|---|---|---|---
WE | 59 | 16 | 15 | 13 | 0 / 0 / 0
SP | 64 | 19 | 17 | 15 | 0 / 0 / 0
ED | 54 | 19 | 16 | 12 | 0 / 0 / 0

## Results

Archive = 49 later Public (holdout) + 144 ALGS (transfer, no ED). Hand = 16 separate captures. Historical data previously studied, not fresh prospective evidence. Current includes its existing fallback; raw is the same ranker before fallback, the correct zero-weight comparison. Weighted = development choice. Equal = 0.5 on all three stages. R3/R4/R5 = 0.5 on that stage only. [Hit-first](hit-first.md), [winner and repair](shortsix.md) are locked comparison selectors. Recursive is independent of the list. Changed counts different indices vs raw. Complete = all three centers inside their respective actual rings. IoU measures disk overlap. Mean differences in percentage points from unrounded scores, paired match bootstrap 95% intervals (5,000 draws, seed 824, omitted below six), no multiplicity correction.

### archive

Map | N | Selector | Changed | Complete | R3 / R4 / R5 IoU % | Mean % | Gains / losses vs raw | Δ mean vs raw [95%]
---|---|---|---|---|---|---|---
All | 193 | current | 3 | 30 | 64.40 / 27.92 / 8.96 | 33.76 | 0 / 0 | -0.26 [-0.74, +0.01]
All | 193 | raw | 0 | 30 | 64.65 / 28.33 / 9.07 | 34.02 | 0 / 0 | +0.00 [+0.00, +0.00]
All | 193 | hitFirst | 166 | 32 | 68.93 / 31.01 / 9.89 | 36.61 | 15 / 13 | +2.59 [+0.70, +4.52]
All | 193 | winner | 170 | 32 | 69.22 / 29.59 / 10.05 | 36.28 | 17 / 15 | +2.27 [+0.21, +4.31]
All | 193 | repair | 136 | 30 | 69.37 / 31.24 / 10.26 | 36.95 | 10 / 10 | +2.94 [+1.35, +4.61]
All | 193 | recursive | 193 | 35 | 67.67 / 31.20 / 11.07 | 36.65 | 19 / 14 | +2.63 [+0.57, +4.77]
All | 193 | weighted | 0 | 30 | 64.65 / 28.33 / 9.07 | 34.02 | 0 / 0 | +0.00 [+0.00, +0.00]
All | 193 | equal | 73 | 30 | 63.63 / 28.56 / 9.06 | 33.75 | 7 / 7 | -0.27 [-2.00, +1.51]
All | 193 | R3 | 5 | 30 | 63.92 / 28.22 / 8.70 | 33.61 | 1 / 1 | -0.40 [-1.06, +0.14]
All | 193 | R4 | 52 | 33 | 64.71 / 29.17 / 9.99 | 34.62 | 8 / 5 | +0.61 [-0.90, +2.16]
All | 193 | R5 | 50 | 28 | 64.06 / 27.81 / 8.42 | 33.43 | 2 / 4 | -0.59 [-1.72, +0.56]
WE | 93 | current | 2 | 10 | 67.82 / 27.73 / 8.00 | 34.52 | 0 / 0 | -0.42 [-1.31, +0.04]
WE | 93 | raw | 0 | 10 | 68.13 / 28.44 / 8.25 | 34.94 | 0 / 0 | +0.00 [+0.00, +0.00]
WE | 93 | hitFirst | 74 | 16 | 72.80 / 30.68 / 9.70 | 37.73 | 9 / 3 | +2.79 [+0.21, +5.39]
WE | 93 | winner | 82 | 14 | 72.32 / 28.53 / 9.83 | 36.89 | 9 / 5 | +1.95 [-0.89, +4.90]
WE | 93 | repair | 57 | 14 | 73.06 / 32.57 / 10.32 | 38.65 | 6 / 2 | +3.71 [+1.67, +5.87]
WE | 93 | recursive | 93 | 13 | 70.65 / 30.58 / 9.66 | 36.96 | 9 / 6 | +2.02 [-0.66, +4.79]
WE | 93 | weighted | 0 | 10 | 68.13 / 28.44 / 8.25 | 34.94 | 0 / 0 | +0.00 [+0.00, +0.00]
WE | 93 | equal | 40 | 10 | 66.13 / 27.80 / 7.59 | 33.84 | 3 / 3 | -1.10 [-3.23, +0.91]
WE | 93 | R3 | 4 | 10 | 66.95 / 28.10 / 7.52 | 34.19 | 1 / 1 | -0.75 [-2.11, +0.38]
WE | 93 | R4 | 22 | 13 | 67.84 / 27.69 / 9.65 | 35.06 | 3 / 0 | +0.12 [-1.57, +1.93]
WE | 93 | R5 | 32 | 8 | 66.47 / 26.87 / 6.54 | 33.29 | 1 / 3 | -1.64 [-3.39, -0.14]
SP | 87 | current | 0 | 17 | 60.15 / 26.21 / 9.67 | 32.01 | 0 / 0 | +0.00 [+0.00, +0.00]
SP | 87 | raw | 0 | 17 | 60.15 / 26.21 / 9.67 | 32.01 | 0 / 0 | +0.00 [+0.00, +0.00]
SP | 87 | hitFirst | 79 | 15 | 63.68 / 30.53 / 10.41 | 34.87 | 5 / 7 | +2.86 [+0.28, +5.78]
SP | 87 | winner | 76 | 16 | 65.69 / 32.08 / 10.39 | 36.05 | 7 / 8 | +4.05 [+1.33, +6.95]
SP | 87 | repair | 67 | 15 | 64.55 / 29.43 / 10.18 | 34.72 | 4 / 6 | +2.71 [-0.10, +5.54]
SP | 87 | recursive | 87 | 21 | 64.99 / 32.79 / 13.56 | 37.11 | 10 / 6 | +5.10 [+2.12, +8.36]
SP | 87 | weighted | 0 | 17 | 60.15 / 26.21 / 9.67 | 32.01 | 0 / 0 | +0.00 [+0.00, +0.00]
SP | 87 | equal | 27 | 18 | 60.16 / 30.48 / 11.28 | 33.98 | 4 / 3 | +1.97 [-0.61, +4.84]
SP | 87 | R3 | 1 | 17 | 59.78 / 26.32 / 9.63 | 31.91 | 0 / 0 | -0.10 [-0.29, +0.00]
SP | 87 | R4 | 27 | 17 | 59.88 / 29.87 / 10.66 | 33.47 | 4 / 4 | +1.46 [-0.89, +4.04]
SP | 87 | R5 | 14 | 17 | 60.72 / 28.30 / 10.28 | 33.10 | 1 / 1 | +1.09 [-0.19, +2.74]
ED | 13 | current | 1 | 3 | 68.38 / 40.75 / 11.04 | 40.06 | 0 / 0 | -0.81 [-2.42, +0.00]
ED | 13 | raw | 0 | 3 | 69.96 / 41.68 / 10.95 | 40.86 | 0 / 0 | +0.00 [+0.00, +0.00]
ED | 13 | hitFirst | 13 | 1 | 76.43 / 36.56 / 7.77 | 40.26 | 1 / 3 | -0.61 [-12.47, +10.40]
ED | 13 | winner | 12 | 2 | 70.62 / 20.53 / 9.27 | 33.47 | 1 / 2 | -7.39 [-18.18, +2.28]
ED | 13 | repair | 12 | 1 | 75.18 / 33.78 / 10.30 | 39.76 | 0 / 2 | -1.11 [-6.67, +4.02]
ED | 13 | recursive | 13 | 1 | 64.23 / 24.93 / 4.61 | 31.25 | 0 / 2 | -9.61 [-18.78, -1.69]
ED | 13 | weighted | 0 | 3 | 69.96 / 41.68 / 10.95 | 40.86 | 0 / 0 | +0.00 [+0.00, +0.00]
ED | 13 | equal | 6 | 2 | 68.93 / 21.10 / 4.63 | 31.55 | 0 / 1 | -9.31 [-19.27, -1.55]
ED | 13 | R3 | 0 | 3 | 69.96 / 41.68 / 10.95 | 40.86 | 0 / 0 | +0.00 [+0.00, +0.00]
ED | 13 | R4 | 3 | 3 | 74.61 / 35.11 / 7.94 | 39.22 | 1 / 1 | -1.64 [-11.81, +6.50]
ED | 13 | R5 | 4 | 3 | 69.17 / 31.29 / 9.36 | 36.61 | 0 / 0 | -4.26 [-10.84, +0.47]

### holdout

Map | N | Selector | Changed | Complete | R3 / R4 / R5 IoU % | Mean % | Gains / losses vs raw | Δ mean vs raw [95%]
---|---|---|---|---|---|---|---
All | 49 | current | 2 | 8 | 66.08 / 29.62 / 8.22 | 34.64 | 0 / 0 | -1.04 [-2.91, +0.00]
All | 49 | raw | 0 | 8 | 66.89 / 31.49 / 8.66 | 35.68 | 0 / 0 | +0.00 [+0.00, +0.00]
All | 49 | hitFirst | 44 | 8 | 72.92 / 35.07 / 10.05 | 39.35 | 5 / 5 | +3.67 [-1.38, +8.74]
All | 49 | winner | 43 | 7 | 71.17 / 27.09 / 9.12 | 35.79 | 4 / 5 | +0.11 [-4.72, +5.12]
All | 49 | repair | 40 | 6 | 72.17 / 34.16 / 10.51 | 38.94 | 2 / 4 | +3.26 [-0.10, +6.80]
All | 49 | recursive | 49 | 8 | 68.07 / 28.74 / 6.98 | 34.60 | 4 / 4 | -1.08 [-5.79, +3.49]
All | 49 | weighted | 0 | 8 | 66.89 / 31.49 / 8.66 | 35.68 | 0 / 0 | +0.00 [+0.00, +0.00]
All | 49 | equal | 21 | 6 | 65.45 / 25.97 / 6.92 | 32.78 | 0 / 2 | -2.90 [-6.43, +0.18]
All | 49 | R3 | 0 | 8 | 66.89 / 31.49 / 8.66 | 35.68 | 0 / 0 | +0.00 [+0.00, +0.00]
All | 49 | R4 | 13 | 8 | 67.17 / 29.27 / 8.07 | 34.84 | 1 / 1 | -0.84 [-4.29, +2.17]
All | 49 | R5 | 19 | 7 | 65.63 / 29.00 / 8.24 | 34.29 | 0 / 1 | -1.39 [-4.00, +0.91]
WE | 20 | current | 1 | 2 | 68.22 / 24.84 / 5.70 | 32.92 | 0 / 0 | -2.02 [-6.07, +0.00]
WE | 20 | raw | 0 | 2 | 69.16 / 28.83 / 6.84 | 34.94 | 0 / 0 | +0.00 [+0.00, +0.00]
WE | 20 | hitFirst | 18 | 3 | 76.01 / 31.91 / 8.63 | 38.85 | 2 / 1 | +3.91 [-3.00, +12.42]
WE | 20 | winner | 19 | 1 | 76.53 / 24.93 / 5.81 | 35.76 | 1 / 2 | +0.81 [-6.23, +8.19]
WE | 20 | repair | 15 | 2 | 74.08 / 31.92 / 9.69 | 38.56 | 1 / 1 | +3.62 [-1.03, +9.36]
WE | 20 | recursive | 20 | 4 | 73.32 / 29.60 / 7.94 | 36.95 | 3 / 1 | +2.01 [-5.80, +9.90]
WE | 20 | weighted | 0 | 2 | 69.16 / 28.83 / 6.84 | 34.94 | 0 / 0 | +0.00 [+0.00, +0.00]
WE | 20 | equal | 11 | 1 | 67.53 / 26.03 / 6.14 | 33.23 | 0 / 1 | -1.71 [-6.64, +2.87]
WE | 20 | R3 | 0 | 2 | 69.16 / 28.83 / 6.84 | 34.94 | 0 / 0 | +0.00 [+0.00, +0.00]
WE | 20 | R4 | 6 | 2 | 67.27 / 24.37 / 6.81 | 32.82 | 0 / 0 | -2.13 [-6.68, +1.95]
WE | 20 | R5 | 12 | 1 | 67.08 / 26.23 / 5.64 | 32.99 | 0 / 1 | -1.96 [-6.33, +1.49]
SP | 16 | current | 0 | 3 | 61.54 / 26.53 / 9.09 | 32.39 | 0 / 0 | +0.00 [+0.00, +0.00]
SP | 16 | raw | 0 | 3 | 61.54 / 26.53 / 9.09 | 32.39 | 0 / 0 | +0.00 [+0.00, +0.00]
SP | 16 | hitFirst | 13 | 4 | 66.19 / 37.81 / 13.67 | 39.22 | 2 / 1 | +6.84 [+0.91, +14.35]
SP | 16 | winner | 12 | 4 | 64.91 / 35.11 / 13.13 | 37.72 | 2 / 1 | +5.33 [-1.69, +13.56]
SP | 16 | repair | 13 | 3 | 67.33 / 37.26 / 11.69 | 38.76 | 1 / 1 | +6.37 [+0.62, +13.18]
SP | 16 | recursive | 16 | 3 | 64.63 / 30.77 / 7.72 | 34.37 | 1 / 1 | +1.98 [-5.08, +9.39]
SP | 16 | weighted | 0 | 3 | 61.54 / 26.53 / 9.09 | 32.39 | 0 / 0 | +0.00 [+0.00, +0.00]
SP | 16 | equal | 4 | 3 | 60.01 / 29.85 / 9.77 | 33.21 | 0 / 0 | +0.82 [-2.17, +4.42]
SP | 16 | R3 | 0 | 3 | 61.54 / 26.53 / 9.09 | 32.39 | 0 / 0 | +0.00 [+0.00, +0.00]
SP | 16 | R4 | 4 | 3 | 61.00 / 30.64 / 9.77 | 33.80 | 0 / 0 | +1.41 [-1.66, +5.01]
SP | 16 | R5 | 3 | 3 | 60.94 / 30.61 / 10.57 | 34.04 | 0 / 0 | +1.65 [+0.00, +4.63]
ED | 13 | current | 1 | 3 | 68.38 / 40.75 / 11.04 | 40.06 | 0 / 0 | -0.81 [-2.42, +0.00]
ED | 13 | raw | 0 | 3 | 69.96 / 41.68 / 10.95 | 40.86 | 0 / 0 | +0.00 [+0.00, +0.00]
ED | 13 | hitFirst | 13 | 1 | 76.43 / 36.56 / 7.77 | 40.26 | 1 / 3 | -0.61 [-12.47, +10.40]
ED | 13 | winner | 12 | 2 | 70.62 / 20.53 / 9.27 | 33.47 | 1 / 2 | -7.39 [-18.18, +2.28]
ED | 13 | repair | 12 | 1 | 75.18 / 33.78 / 10.30 | 39.76 | 0 / 2 | -1.11 [-6.67, +4.02]
ED | 13 | recursive | 13 | 1 | 64.23 / 24.93 / 4.61 | 31.25 | 0 / 2 | -9.61 [-18.78, -1.69]
ED | 13 | weighted | 0 | 3 | 69.96 / 41.68 / 10.95 | 40.86 | 0 / 0 | +0.00 [+0.00, +0.00]
ED | 13 | equal | 6 | 2 | 68.93 / 21.10 / 4.63 | 31.55 | 0 / 1 | -9.31 [-19.27, -1.55]
ED | 13 | R3 | 0 | 3 | 69.96 / 41.68 / 10.95 | 40.86 | 0 / 0 | +0.00 [+0.00, +0.00]
ED | 13 | R4 | 3 | 3 | 74.61 / 35.11 / 7.94 | 39.22 | 1 / 1 | -1.64 [-11.81, +6.50]
ED | 13 | R5 | 4 | 3 | 69.17 / 31.29 / 9.36 | 36.61 | 0 / 0 | -4.26 [-10.84, +0.47]

### transfer

Map | N | Selector | Changed | Complete | R3 / R4 / R5 IoU % | Mean % | Gains / losses vs raw | Δ mean vs raw [95%]
---|---|---|---|---|---|---|---
All | 144 | current | 1 | 22 | 63.83 / 27.34 / 9.21 | 33.46 | 0 / 0 | +0.01 [+0.00, +0.03]
All | 144 | raw | 0 | 22 | 63.89 / 27.25 / 9.21 | 33.45 | 0 / 0 | +0.00 [+0.00, +0.00]
All | 144 | hitFirst | 122 | 24 | 67.58 / 29.62 / 9.83 | 35.68 | 10 / 8 | +2.23 [+0.32, +4.13]
All | 144 | winner | 127 | 25 | 68.55 / 30.44 / 10.36 | 36.45 | 13 / 10 | +3.00 [+0.87, +5.12]
All | 144 | repair | 96 | 24 | 68.41 / 30.24 / 10.17 | 36.28 | 8 / 6 | +2.82 [+0.94, +4.72]
All | 144 | recursive | 144 | 27 | 67.53 / 32.03 / 12.47 | 37.34 | 15 / 10 | +3.89 [+1.85, +6.11]
All | 144 | weighted | 0 | 22 | 63.89 / 27.25 / 9.21 | 33.45 | 0 / 0 | +0.00 [+0.00, +0.00]
All | 144 | equal | 52 | 24 | 63.01 / 29.44 / 9.78 | 34.08 | 7 / 5 | +0.63 [-1.33, +2.74]
All | 144 | R3 | 5 | 22 | 62.91 / 27.10 / 8.71 | 32.91 | 1 / 1 | -0.54 [-1.43, +0.17]
All | 144 | R4 | 39 | 25 | 63.87 / 29.14 / 10.64 | 34.55 | 7 / 4 | +1.10 [-0.53, +2.93]
All | 144 | R5 | 31 | 21 | 63.53 / 27.41 / 8.48 | 33.14 | 2 / 3 | -0.31 [-1.55, +0.94]
WE | 73 | current | 1 | 8 | 67.71 / 28.52 / 8.63 | 34.95 | 0 / 0 | +0.02 [+0.00, +0.05]
WE | 73 | raw | 0 | 8 | 67.84 / 28.33 / 8.63 | 34.94 | 0 / 0 | +0.00 [+0.00, +0.00]
WE | 73 | hitFirst | 56 | 13 | 71.92 / 30.34 / 9.99 | 37.42 | 7 / 2 | +2.48 [-0.07, +5.06]
WE | 73 | winner | 63 | 13 | 71.17 / 29.51 / 10.93 | 37.20 | 8 / 3 | +2.27 [-0.84, +5.45]
WE | 73 | repair | 42 | 12 | 72.78 / 32.75 / 10.50 | 38.68 | 5 / 1 | +3.74 [+1.67, +6.05]
WE | 73 | recursive | 73 | 9 | 69.92 / 30.85 / 10.13 | 36.96 | 6 / 5 | +2.03 [-0.80, +4.84]
WE | 73 | weighted | 0 | 8 | 67.84 / 28.33 / 8.63 | 34.94 | 0 / 0 | +0.00 [+0.00, +0.00]
WE | 73 | equal | 29 | 9 | 65.74 / 28.29 / 7.99 | 34.01 | 3 / 2 | -0.93 [-3.31, +1.31]
WE | 73 | R3 | 4 | 8 | 66.34 / 27.90 / 7.71 | 33.98 | 1 / 1 | -0.95 [-2.68, +0.37]
WE | 73 | R4 | 16 | 11 | 68.00 / 28.60 / 10.43 | 35.67 | 3 / 0 | +0.74 [-1.02, +2.86]
WE | 73 | R5 | 20 | 7 | 66.30 / 27.05 / 6.79 | 33.38 | 1 / 2 | -1.56 [-3.41, +0.08]
SP | 71 | current | 0 | 14 | 59.84 / 26.13 / 9.80 | 31.92 | 0 / 0 | +0.00 [+0.00, +0.00]
SP | 71 | raw | 0 | 14 | 59.84 / 26.13 / 9.80 | 31.92 | 0 / 0 | +0.00 [+0.00, +0.00]
SP | 71 | hitFirst | 66 | 11 | 63.12 / 28.89 / 9.67 | 33.89 | 3 / 6 | +1.97 [-1.07, +4.94]
SP | 71 | winner | 64 | 12 | 65.86 / 31.40 / 9.77 | 35.68 | 5 / 7 | +3.76 [+0.88, +6.76]
SP | 71 | repair | 54 | 12 | 63.92 / 27.66 / 9.83 | 33.81 | 3 / 5 | +1.88 [-1.31, +5.02]
SP | 71 | recursive | 71 | 18 | 65.07 / 33.25 / 14.87 | 37.73 | 9 / 5 | +5.81 [+2.52, +9.40]
SP | 71 | weighted | 0 | 14 | 59.84 / 26.13 / 9.80 | 31.92 | 0 / 0 | +0.00 [+0.00, +0.00]
SP | 71 | equal | 23 | 15 | 60.19 / 30.62 / 11.63 | 34.15 | 4 / 3 | +2.23 [-0.88, +5.69]
SP | 71 | R3 | 1 | 14 | 59.39 / 26.28 / 9.75 | 31.80 | 0 / 0 | -0.12 [-0.36, +0.00]
SP | 71 | R4 | 23 | 14 | 59.63 / 29.70 / 10.86 | 33.40 | 4 / 4 | +1.47 [-1.29, +4.54]
SP | 71 | R5 | 11 | 14 | 60.67 / 27.78 / 10.21 | 32.89 | 1 / 1 | +0.96 [-0.46, +2.92]

### hand

Map | N | Selector | Changed | Complete | R3 / R4 / R5 IoU % | Mean % | Gains / losses vs raw | Δ mean vs raw [95%]
---|---|---|---|---|---|---|---
All | 16 | current | 0 | 3 | 59.89 / 32.73 / 14.58 | 35.73 | 0 / 0 | +0.00 [+0.00, +0.00]
All | 16 | raw | 0 | 3 | 59.89 / 32.73 / 14.58 | 35.73 | 0 / 0 | +0.00 [+0.00, +0.00]
All | 16 | hitFirst | 13 | 4 | 63.87 / 29.58 / 15.83 | 36.43 | 1 / 0 | +0.70 [-5.14, +6.46]
All | 16 | winner | 15 | 2 | 57.22 / 20.71 / 9.05 | 28.99 | 0 / 1 | -6.74 [-13.47, -0.26]
All | 16 | repair | 11 | 4 | 61.98 / 31.83 / 15.28 | 36.36 | 1 / 0 | +0.63 [-4.26, +5.75]
All | 16 | recursive | 16 | 3 | 64.87 / 31.21 / 12.55 | 36.21 | 1 / 1 | +0.48 [-7.16, +7.18]
All | 16 | weighted | 0 | 3 | 59.89 / 32.73 / 14.58 | 35.73 | 0 / 0 | +0.00 [+0.00, +0.00]
All | 16 | equal | 8 | 2 | 59.57 / 33.21 / 10.93 | 34.57 | 1 / 2 | -1.16 [-7.74, +3.70]
All | 16 | R3 | 1 | 4 | 59.97 / 35.13 / 16.44 | 37.18 | 1 / 0 | +1.45 [+0.00, +4.35]
All | 16 | R4 | 5 | 1 | 60.05 / 30.89 / 9.82 | 33.58 | 0 / 2 | -2.15 [-8.39, +2.01]
All | 16 | R5 | 7 | 2 | 57.52 / 30.24 / 10.12 | 32.63 | 1 / 2 | -3.10 [-9.41, +1.76]
WE | 9 | current | 0 | 1 | 50.30 / 21.95 / 11.88 | 28.04 | 0 / 0 | +0.00 [+0.00, +0.00]
WE | 9 | raw | 0 | 1 | 50.30 / 21.95 / 11.88 | 28.04 | 0 / 0 | +0.00 [+0.00, +0.00]
WE | 9 | hitFirst | 8 | 1 | 53.66 / 19.02 / 12.05 | 28.24 | 0 / 0 | +0.20 [-6.95, +7.82]
WE | 9 | winner | 9 | 1 | 48.66 / 14.57 / 9.57 | 24.27 | 0 / 0 | -3.77 [-10.58, +4.33]
WE | 9 | repair | 7 | 1 | 52.48 / 16.10 / 9.57 | 26.05 | 0 / 0 | -1.99 [-8.63, +5.43]
WE | 9 | recursive | 9 | 1 | 53.77 / 25.37 / 8.94 | 29.36 | 0 / 0 | +1.32 [-6.08, +8.38]
WE | 9 | weighted | 0 | 1 | 50.30 / 21.95 / 11.88 | 28.04 | 0 / 0 | +0.00 [+0.00, +0.00]
WE | 9 | equal | 5 | 0 | 49.92 / 20.18 / 4.65 | 24.92 | 0 / 1 | -3.12 [-14.10, +4.45]
WE | 9 | R3 | 0 | 1 | 50.30 / 21.95 / 11.88 | 28.04 | 0 / 0 | +0.00 [+0.00, +0.00]
WE | 9 | R4 | 4 | 0 | 50.29 / 20.24 / 4.65 | 25.06 | 0 / 1 | -2.98 [-13.96, +4.46]
WE | 9 | R5 | 5 | 0 | 47.41 / 14.19 / 3.21 | 21.60 | 0 / 1 | -6.44 [-16.30, +0.47]
SP | 2 | current | 0 | 1 | 66.92 / 70.17 / 47.30 | 61.46 | 0 / 0 | +0.00
SP | 2 | raw | 0 | 1 | 66.92 / 70.17 / 47.30 | 61.46 | 0 / 0 | +0.00
SP | 2 | hitFirst | 1 | 1 | 71.58 / 54.17 / 28.08 | 51.28 | 0 / 0 | -10.18
SP | 2 | winner | 1 | 1 | 71.58 / 54.17 / 28.08 | 51.28 | 0 / 0 | -10.18
SP | 2 | repair | 0 | 1 | 66.92 / 70.17 / 47.30 | 61.46 | 0 / 0 | +0.00
SP | 2 | recursive | 2 | 1 | 90.28 / 73.96 / 41.56 | 68.60 | 0 / 0 | +7.14
SP | 2 | weighted | 0 | 1 | 66.92 / 70.17 / 47.30 | 61.46 | 0 / 0 | +0.00
SP | 2 | equal | 1 | 2 | 59.67 / 92.21 / 56.23 | 69.37 | 1 / 0 | +7.91
SP | 2 | R3 | 0 | 1 | 66.92 / 70.17 / 47.30 | 61.46 | 0 / 0 | +0.00
SP | 2 | R4 | 0 | 1 | 66.92 / 70.17 / 47.30 | 61.46 | 0 / 0 | +0.00
SP | 2 | R5 | 1 | 2 | 59.67 / 92.21 / 56.23 | 69.37 | 1 / 0 | +7.91
ED | 5 | current | 0 | 1 | 74.34 / 37.15 / 6.34 | 39.28 | 0 / 0 | +0.00
ED | 5 | raw | 0 | 1 | 74.34 / 37.15 / 6.34 | 39.28 | 0 / 0 | +0.00
ED | 5 | hitFirst | 4 | 2 | 79.18 / 38.74 / 17.73 | 45.21 | 1 / 0 | +5.93
ED | 5 | winner | 5 | 0 | 66.87 / 18.39 / 0.49 | 28.58 | 0 / 1 | -10.70
ED | 5 | repair | 4 | 2 | 77.09 / 44.81 / 12.74 | 44.88 | 1 / 0 | +5.60
ED | 5 | recursive | 5 | 1 | 74.67 / 24.62 / 7.43 | 35.58 | 1 / 1 | -3.70
ED | 5 | weighted | 0 | 1 | 74.34 / 37.15 / 6.34 | 39.28 | 0 / 0 | +0.00
ED | 5 | equal | 2 | 0 | 76.91 / 33.08 / 4.12 | 38.03 | 0 / 1 | -1.24
ED | 5 | R3 | 1 | 2 | 74.61 / 44.84 / 12.30 | 43.92 | 1 / 0 | +4.64
ED | 5 | R4 | 1 | 0 | 74.86 / 34.34 / 4.12 | 37.77 | 0 / 1 | -1.51
ED | 5 | R5 | 1 | 0 | 74.86 / 34.34 / 4.12 | 37.77 | 0 / 1 | -1.51
