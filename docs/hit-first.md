# Complete hits first, overlap second

**No evidence that changing the objective alone improved complete hits.** The new primary selector scored 32/193 vs 30 current (15 gains, 13 losses; +1.04 percentage points, paired 95% interval −4.1 to +6.2). The same search prioritizing overlap also scored 32, with slightly better mean IoU (36.70% vs 36.61%). The separate recursive forecast still scored 35. No deployment change.

- World's Edge: 10 → 16 hits, +1 Public and +5 ALGS. Both objectives chose the same rule. No change on nine hand matches.
- Storm Point: 17 → 15, +1 Public but −3 ALGS. Both objectives chose the same rule.
- E-District: 3 → 1 on 13 Public; 1 → 2 on five separate hand matches. This was the only map where the objectives chose different rules, and both achieved the same validation counts. The hit-first R3 gain masked lower R4 and R5 overlap vs current on archive.
- Only 32 of 173 archive openings with a complete hit available were solved by primary. Investigate the 15 gains and 13 losses on fresh matched cases before routing by map.

## Training and locks

Same [shortsix features and comparators](shortsix.md), [ordered 50](unified50.md), cached 8,192-proposal generation. Verified shortlist manifests, pool hashes, distinct indices, current picks and previous forecast coordinates. No changes to paths, order, controls or production. One whole path per opening; no stitching or challenger fallback. Only R1/R2 observed at prediction time.

177 S31S1 Public development matches (59 WE, 64 SP, 54 ED). Prior shortlist and control development overlap this set, so internal folds only assess the new selection step. Distinct map/match keys across development and evaluation. Predictions and full-development coefficients locked before evaluation scoring; local manifest SHA-256 c5979bba3b8386da24ca0f12ee426c5939094b823b2042cb214b4e5bb8554935.

For each map, five match folds (seed 716, permuted indices modulo five). Ridge on opening-centered labels, mean or concatenated R3–5 ranked features, penalty per candidate 0.01, 0.1, 1 or 10. Score complete-hit estimate alone or mix with one of R3, R4, R5 hit estimates or path IoU at 25/50/75/100% auxiliary weight. 128 settings per map. Highest score wins, ties in list order. Maximize **out-of-fold whole hits**, then mean IoU only for equal counts, then grid order. Matched control reverses first two criteria. Refit coefficients on development only. No claim of global optimality.

Map | Primary features / penalty | Complete hit / IoU weights | Development hits | Mean IoU
---|---|---|---|---
WE | concatenated / 0.1 | 50/50 | 11/59 | 37.32%
SP | concatenated / 0.01 | 25/75 | 15/64 | 37.14%
ED | mean / 1 | 0/100 | 15/54 | 40.45%

On ED pure IoU scoring won the hit-first search. The overlap-first choice (mean, 0.01, 25% complete + 75% R4 hit) got 14/54 at 40.47%. These development results are for selection only.

## Evaluation

Archive combines holdout (49 later Public) and transfer (144 ALGS; no ED); 16 hand matches separate. Previously explored historical splits, not prospective. Available = matches with a complete hit in 50. Hit = each selected center inside its corresponding observed disk. Gains/losses = paired changes in hit status. Percentile intervals on hit-rate differences: 10,000 paired match resamples, seed 716; omitted below six. Small or degenerate samples can understate uncertainty. IoU percentages average rings equally. Current includes its existing fallback; recursive is not constrained to the 50. Winner and repair are previous frozen shortlist challengers.

### archive

Map | N | Available | Selector | Hits | Rate % | Gains/losses vs current | Hit Δ 95% (pp) | R3 / R4 / R5 IoU % | Mean %
---|---|---|---|---|---|---|---|---|---
All | 193 | 173 | current | 30 | 15.54 | 0 / 0 | — | 64.40 / 27.92 / 8.96 | 33.76
All | 193 | 173 | recursive | 35 | 18.13 | 19 / 14 | [-3.1, +8.3] | 67.67 / 31.20 / 11.07 | 36.65
All | 193 | 173 | winner | 32 | 16.58 | 17 / 15 | [-4.7, +6.7] | 69.22 / 29.59 / 10.05 | 36.28
All | 193 | 173 | repair | 30 | 15.54 | 10 / 10 | [-4.7, +4.7] | 69.37 / 31.24 / 10.26 | 36.95
All | 193 | 173 | primary | 32 | 16.58 | 15 / 13 | [-4.1, +6.2] | 68.93 / 31.01 / 9.89 | 36.61
All | 193 | 173 | overlap | 32 | 16.58 | 15 / 13 | [-4.1, +6.2] | 68.94 / 31.09 / 10.06 | 36.70
WE | 93 | 84 | current | 10 | 10.75 | 0 / 0 | — | 67.82 / 27.73 / 8.00 | 34.52
WE | 93 | 84 | recursive | 13 | 13.98 | 9 / 6 | [-4.3, +11.8] | 70.65 / 30.58 / 9.66 | 36.96
WE | 93 | 84 | winner | 14 | 15.05 | 9 / 5 | [-3.2, +11.8] | 72.32 / 28.53 / 9.83 | 36.89
WE | 93 | 84 | repair | 14 | 15.05 | 6 / 2 | [-1.1, +10.8] | 73.06 / 32.57 / 10.32 | 38.65
WE | 93 | 84 | primary | 16 | 17.20 | 9 / 3 | [+0.0, +14.0] | 72.80 / 30.68 / 9.70 | 37.73
WE | 93 | 84 | overlap | 16 | 17.20 | 9 / 3 | [+0.0, +14.0] | 72.80 / 30.68 / 9.70 | 37.73
SP | 87 | 76 | current | 17 | 19.54 | 0 / 0 | — | 60.15 / 26.21 / 9.67 | 32.01
SP | 87 | 76 | recursive | 21 | 24.14 | 10 / 6 | [-4.6, +13.8] | 64.99 / 32.79 / 13.56 | 37.11
SP | 87 | 76 | winner | 16 | 18.39 | 7 / 8 | [-9.2, +8.0] | 65.69 / 32.08 / 10.39 | 36.05
SP | 87 | 76 | repair | 15 | 17.24 | 4 / 6 | [-9.2, +4.6] | 64.55 / 29.43 / 10.18 | 34.72
SP | 87 | 76 | primary | 15 | 17.24 | 5 / 7 | [-10.3, +5.7] | 63.68 / 30.53 / 10.41 | 34.87
SP | 87 | 76 | overlap | 15 | 17.24 | 5 / 7 | [-10.3, +5.7] | 63.68 / 30.53 / 10.41 | 34.87
ED | 13 | 13 | current | 3 | 23.08 | 0 / 0 | — | 68.38 / 40.75 / 11.04 | 40.06
ED | 13 | 13 | recursive | 1 | 7.69 | 0 / 2 | [-38.5, +0.0] | 64.23 / 24.93 / 4.61 | 31.25
ED | 13 | 13 | winner | 2 | 15.38 | 1 / 2 | [-30.8, +15.4] | 70.62 / 20.53 / 9.27 | 33.47
ED | 13 | 13 | repair | 1 | 7.69 | 0 / 2 | [-38.5, +0.0] | 75.18 / 33.78 / 10.30 | 39.76
ED | 13 | 13 | primary | 1 | 7.69 | 1 / 3 | [-46.2, +15.4] | 76.43 / 36.56 / 7.77 | 40.26
ED | 13 | 13 | overlap | 1 | 7.69 | 1 / 3 | [-46.2, +15.4] | 76.50 / 37.83 / 10.37 | 41.57

### holdout

Map | N | Available | Selector | Hits | Rate % | Gains/losses vs current | Hit Δ 95% (pp) | R3 / R4 / R5 IoU % | Mean %
---|---|---|---|---|---|---|---|---|---
All | 49 | 47 | current | 8 | 16.33 | 0 / 0 | — | 66.08 / 29.62 / 8.22 | 34.64
All | 49 | 47 | recursive | 8 | 16.33 | 4 / 4 | [-12.2, +10.2] | 68.07 / 28.74 / 6.98 | 34.60
All | 49 | 47 | winner | 7 | 14.29 | 4 / 5 | [-14.3, +10.2] | 71.17 / 27.09 / 9.12 | 35.79
All | 49 | 47 | repair | 6 | 12.24 | 2 / 4 | [-14.3, +6.1] | 72.17 / 34.16 / 10.51 | 38.94
All | 49 | 47 | primary | 8 | 16.33 | 5 / 5 | [-12.2, +12.2] | 72.92 / 35.07 / 10.05 | 39.35
All | 49 | 47 | overlap | 8 | 16.33 | 5 / 5 | [-12.2, +12.2] | 72.93 / 35.41 / 10.74 | 39.69
WE | 20 | 20 | current | 2 | 10.00 | 0 / 0 | — | 68.22 / 24.84 / 5.70 | 32.92
WE | 20 | 20 | recursive | 4 | 20.00 | 3 / 1 | [-10.0, +30.0] | 73.32 / 29.60 / 7.94 | 36.95
WE | 20 | 20 | winner | 1 | 5.00 | 1 / 2 | [-20.0, +10.0] | 76.53 / 24.93 / 5.81 | 35.76
WE | 20 | 20 | repair | 2 | 10.00 | 1 / 1 | [-15.0, +15.0] | 74.08 / 31.92 / 9.69 | 38.56
WE | 20 | 20 | primary | 3 | 15.00 | 2 / 1 | [-10.0, +20.0] | 76.01 / 31.91 / 8.63 | 38.85
WE | 20 | 20 | overlap | 3 | 15.00 | 2 / 1 | [-10.0, +20.0] | 76.01 / 31.91 / 8.63 | 38.85
SP | 16 | 14 | current | 3 | 18.75 | 0 / 0 | — | 61.54 / 26.53 / 9.09 | 32.39
SP | 16 | 14 | recursive | 3 | 18.75 | 1 / 1 | [-18.8, +18.8] | 64.63 / 30.77 / 7.72 | 34.37
SP | 16 | 14 | winner | 4 | 25.00 | 2 / 1 | [-12.5, +25.0] | 64.91 / 35.11 / 13.13 | 37.72
SP | 16 | 14 | repair | 3 | 18.75 | 1 / 1 | [-18.8, +18.8] | 67.33 / 37.26 / 11.69 | 38.76
SP | 16 | 14 | primary | 4 | 25.00 | 2 / 1 | [-12.5, +25.0] | 66.19 / 37.81 / 13.67 | 39.22
SP | 16 | 14 | overlap | 4 | 25.00 | 2 / 1 | [-12.5, +25.0] | 66.19 / 37.81 / 13.67 | 39.22
ED | 13 | 13 | current | 3 | 23.08 | 0 / 0 | — | 68.38 / 40.75 / 11.04 | 40.06
ED | 13 | 13 | recursive | 1 | 7.69 | 0 / 2 | [-38.5, +0.0] | 64.23 / 24.93 / 4.61 | 31.25
ED | 13 | 13 | winner | 2 | 15.38 | 1 / 2 | [-30.8, +15.4] | 70.62 / 20.53 / 9.27 | 33.47
ED | 13 | 13 | repair | 1 | 7.69 | 0 / 2 | [-38.5, +0.0] | 75.18 / 33.78 / 10.30 | 39.76
ED | 13 | 13 | primary | 1 | 7.69 | 1 / 3 | [-46.2, +15.4] | 76.43 / 36.56 / 7.77 | 40.26
ED | 13 | 13 | overlap | 1 | 7.69 | 1 / 3 | [-46.2, +15.4] | 76.50 / 37.83 / 10.37 | 41.57

### transfer

Map | N | Available | Selector | Hits | Rate % | Gains/losses vs current | Hit Δ 95% (pp) | R3 / R4 / R5 IoU % | Mean %
---|---|---|---|---|---|---|---|---|---
All | 144 | 126 | current | 22 | 15.28 | 0 / 0 | — | 63.83 / 27.34 / 9.21 | 33.46
All | 144 | 126 | recursive | 27 | 18.75 | 15 / 10 | [-3.5, +10.4] | 67.53 / 32.03 / 12.47 | 37.34
All | 144 | 126 | winner | 25 | 17.36 | 13 / 10 | [-4.2, +8.3] | 68.55 / 30.44 / 10.36 | 36.45
All | 144 | 126 | repair | 24 | 16.67 | 8 / 6 | [-3.5, +6.2] | 68.41 / 30.24 / 10.17 | 36.28
All | 144 | 126 | primary | 24 | 16.67 | 10 / 8 | [-4.2, +6.9] | 67.58 / 29.62 / 9.83 | 35.68
All | 144 | 126 | overlap | 24 | 16.67 | 10 / 8 | [-4.2, +6.9] | 67.58 / 29.62 / 9.83 | 35.68
WE | 73 | 64 | current | 8 | 10.96 | 0 / 0 | — | 67.71 / 28.52 / 8.63 | 34.95
WE | 73 | 64 | recursive | 9 | 12.33 | 6 / 5 | [-6.8, +11.0] | 69.92 / 30.85 / 10.13 | 36.96
WE | 73 | 64 | winner | 13 | 17.81 | 8 / 3 | [-1.4, +16.4] | 71.17 / 29.51 / 10.93 | 37.20
WE | 73 | 64 | repair | 12 | 16.44 | 5 / 1 | [+0.0, +12.3] | 72.78 / 32.75 / 10.50 | 38.68
WE | 73 | 64 | primary | 13 | 17.81 | 7 / 2 | [-1.4, +15.1] | 71.92 / 30.34 / 9.99 | 37.42
WE | 73 | 64 | overlap | 13 | 17.81 | 7 / 2 | [-1.4, +15.1] | 71.92 / 30.34 / 9.99 | 37.42
SP | 71 | 62 | current | 14 | 19.72 | 0 / 0 | — | 59.84 / 26.13 / 9.80 | 31.92
SP | 71 | 62 | recursive | 18 | 25.35 | 9 / 5 | [-4.2, +15.5] | 65.07 / 33.25 / 14.87 | 37.73
SP | 71 | 62 | winner | 12 | 16.90 | 5 / 7 | [-12.7, +7.0] | 65.86 / 31.40 / 9.77 | 35.68
SP | 71 | 62 | repair | 12 | 16.90 | 3 / 5 | [-11.3, +4.2] | 63.92 / 27.66 / 9.83 | 33.81
SP | 71 | 62 | primary | 11 | 15.49 | 3 / 6 | [-12.7, +4.2] | 63.12 / 28.89 / 9.67 | 33.89
SP | 71 | 62 | overlap | 11 | 15.49 | 3 / 6 | [-12.7, +4.2] | 63.12 / 28.89 / 9.67 | 33.89

### hand

Map | N | Available | Selector | Hits | Rate % | Gains/losses vs current | Hit Δ 95% (pp) | R3 / R4 / R5 IoU % | Mean %
---|---|---|---|---|---|---|---|---|---
All | 16 | 16 | current | 3 | 18.75 | 0 / 0 | — | 59.89 / 32.73 / 14.58 | 35.73
All | 16 | 16 | recursive | 3 | 18.75 | 1 / 1 | [-18.8, +18.8] | 64.87 / 31.21 / 12.55 | 36.21
All | 16 | 16 | winner | 2 | 12.50 | 0 / 1 | [-18.8, +0.0] | 57.22 / 20.71 / 9.05 | 28.99
All | 16 | 16 | repair | 4 | 25.00 | 1 / 0 | [+0.0, +18.8] | 61.98 / 31.83 / 15.28 | 36.36
All | 16 | 16 | primary | 4 | 25.00 | 1 / 0 | [+0.0, +18.8] | 63.87 / 29.58 / 15.83 | 36.43
All | 16 | 16 | overlap | 4 | 25.00 | 1 / 0 | [+0.0, +18.8] | 61.85 / 30.58 / 15.17 | 35.87
WE | 9 | 9 | current | 1 | 11.11 | 0 / 0 | — | 50.30 / 21.95 / 11.88 | 28.04
WE | 9 | 9 | recursive | 1 | 11.11 | 0 / 0 | [+0.0, +0.0] | 53.77 / 25.37 / 8.94 | 29.36
WE | 9 | 9 | winner | 1 | 11.11 | 0 / 0 | [+0.0, +0.0] | 48.66 / 14.57 / 9.57 | 24.27
WE | 9 | 9 | repair | 1 | 11.11 | 0 / 0 | [+0.0, +0.0] | 52.48 / 16.10 / 9.57 | 26.05
WE | 9 | 9 | primary | 1 | 11.11 | 0 / 0 | [+0.0, +0.0] | 53.66 / 19.02 / 12.05 | 28.24
WE | 9 | 9 | overlap | 1 | 11.11 | 0 / 0 | [+0.0, +0.0] | 53.66 / 19.02 / 12.05 | 28.24
SP | 2 | 2 | current | 1 | 50.00 | 0 / 0 | — | 66.92 / 70.17 / 47.30 | 61.46
SP | 2 | 2 | recursive | 1 | 50.00 | 0 / 0 | — | 90.28 / 73.96 / 41.56 | 68.60
SP | 2 | 2 | winner | 1 | 50.00 | 0 / 0 | — | 71.58 / 54.17 / 28.08 | 51.28
SP | 2 | 2 | repair | 1 | 50.00 | 0 / 0 | — | 66.92 / 70.17 / 47.30 | 61.46
SP | 2 | 2 | primary | 1 | 50.00 | 0 / 0 | — | 71.58 / 54.17 / 28.08 | 51.28
SP | 2 | 2 | overlap | 1 | 50.00 | 0 / 0 | — | 71.58 / 54.17 / 28.08 | 51.28
ED | 5 | 5 | current | 1 | 20.00 | 0 / 0 | — | 74.34 / 37.15 / 6.34 | 39.28
ED | 5 | 5 | recursive | 1 | 20.00 | 1 / 1 | — | 74.67 / 24.62 / 7.43 | 35.58
ED | 5 | 5 | winner | 0 | 0.00 | 0 / 1 | — | 66.87 / 18.39 / 0.49 | 28.58
ED | 5 | 5 | repair | 2 | 40.00 | 1 / 0 | — | 77.09 / 44.81 / 12.74 | 44.88
ED | 5 | 5 | primary | 2 | 40.00 | 1 / 0 | — | 79.18 / 38.74 / 17.73 | 45.21
ED | 5 | 5 | overlap | 2 | 40.00 | 1 / 0 | — | 72.72 / 41.96 / 15.63 | 43.44
