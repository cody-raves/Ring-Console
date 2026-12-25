# Can we tell which selector to trust?

**Not reliably.** The map-specific gate chose correctly on 14 of the 28 archive cases where [current and hit-first](hit-first.md) differed in complete success. It retained 4 of 15 gains and avoided 10 of 13 losses. With 17 shared hits this gives 31/193, between current (30) and hit-first (32). A simple shortlist vote scored 28. Perfect hindsight switching could reach 45, not a prediction. No changes recommended.

## The deciding ring

Post-lock diagnostic: the losing path missed R5 on **all 28** decisive matches. In 18 the only miss was R5. Checking all 193 openings, current hit R5 in 31 and completed 30; hit-first hit R5 in 32 and completed all 32. Exactly one selector hit R5 in 29 openings; 28 were complete wins for that selector, and one yielded no complete hit. This is a retrospective relationship, not a rule that can see the future. Nested paths can make later success strongly associated with earlier success.

Map | Hit-first gains / losses | Loser missed R3 / R4 / R5 | R5 only | Current R5 / complete | Hit-first R5 / complete | Gate complete
---|---|---|---|---|---|---
World's Edge | 9 / 3 | 0 / 3 / 12 | 9 | 11 / 10 | 16 / 16 | 10
Storm Point | 5 / 7 | 1 / 5 / 12 | 7 | 17 / 17 | 15 / 15 | 18
E-District | 1 / 3 | 0 / 2 / 4 | 2 | 3 / 3 | 1 / 1 | 3

- WE: gate gained three but gave back three. Development favored current 8–3 on decisive examples, reversed in the archive. Joint heatmap rank favored hit-first on average even in its losses (+0.21 vs +0.14 in wins).
- SP: gate retained one gain and avoided all seven losses. In the seven losses hit-first still had 4.43 more shortlist votes on average, but substantially weaker opening fit (−0.57 rank units vs −0.10 in gains). One net gain is fragile.
- ED: no development hit-first wins. Gate never switched; three correct decisions out of four reflect that default. Vote switched ten times and missed the only gain. No ALGS sample.
- Proposed next test: rank the **two frozen R5 proposals** by estimated chance of landing inside R5 using only pre-reveal information. Retain the winning entire path. Evaluate on fresh matches; do not condition inference on realized R5 or on being decisive.

## Protocol

[Previous generation and ordered 50](unified50.md) unchanged. Verified hashes, indices, cached baseline, hit-first coefficients and picks, and prior scores. Current includes its original recursive fallback. Both rules choose one whole existing forecast, never splicing. No generation, pruning or base-selector updates. Key-disjoint development and evaluation. Previously studied historical splits, not fresh prospective validation.

Development: 177 S31S1 Public. Reconstructed five-fold out-of-fold hit-first calls with the fixed development-winning configuration; current, shortlist and winning hyperparameters already used development, so this is not fully nested. Fit only on different choices. Development counts (different / hit-first only / current only): WE 44/3/8, SP 57/4/8, ED 47/0/4. Limited evidence and a potential bias toward the in-sample current baseline.

Target = hit-first complete indicator minus current complete indicator, including zeros. Separate ridge regression per map, intercept target mean, summed squared loss with penalty equal to number of examples. Standardize on development disagreements (SD floor 0.05), clip to ±3. Switch only for positive score. Features:

- Hit-first minus current differences in fraction of shortlist centers within one predicted radius (each ring and all three), plus mean Gaussian similarity across paths.
- Per-ring separation in predicted radii; each selector's first vs second margin scaled by score SD.
- Differences in normalized ranks of joint support, opening fit, terrain openness, historical frequency and agreement with recursive forecast (zeroed for fallback).
- Vote comparator switches only if more shortlisted paths lie within one radius on all three rings of hit-first than current.

Decisions locked before scoring all evaluation rows (manifest SHA-256 dd6149e9d514f83a71d864d5cebfa7bcdf58165961be3a15c12670df7311fbb9). Archive = later Public holdout + ALGS transfer; hand captures separate. Different counts distinct selection indices, switches exclude identical choices. Hit = all three centers inside their respective true disks. Correct counts decisive cases only; 0/0 means none. Overlap = disk IoU. Paired percentile intervals on hit rate difference, 10,000 match resamples, seed 145, omitted under six; degenerate intervals reflect observed ties, not certainty.

Case key: C current, H hit-first. Anonymous labels in archive order per map. Separation in predicted radii; vote difference in paths and joint/fit differences in [shortsix](shortsix.md) rank units, H minus C. Gate score is not a probability.

### archive

Map | N | Different | Rule | Switches | Hits | Retain gains | Avoid losses | Correct / decisive | R3 / R4 / R5 IoU % | Mean % | Δ hits 95% pp vs current
---|---|---|---|---|---|---|---|---|---|---|---
All | 193 | 167 | current | 0 | 30 | 0/15 | 13/13 | 13/28 | 64.40 / 27.92 / 8.96 | 33.76 | —
All | 193 | 167 | hit-first | 167 | 32 | 15/15 | 0/13 | 15/28 | 68.93 / 31.01 / 9.89 | 36.61 | [-4.1, +6.2]
All | 193 | 167 | gate | 38 | 31 | 4/15 | 10/13 | 14/28 | 65.27 / 28.93 / 9.08 | 34.43 | [-2.1, +3.1]
All | 193 | 167 | vote | 84 | 28 | 7/15 | 4/13 | 11/28 | 66.97 / 29.40 / 9.25 | 35.20 | [-5.2, +3.1]
WE | 93 | 75 | current | 0 | 10 | 0/9 | 3/3 | 3/12 | 67.82 / 27.73 / 8.00 | 34.52 | —
WE | 93 | 75 | hit-first | 75 | 16 | 9/9 | 0/3 | 9/12 | 72.80 / 30.68 / 9.70 | 37.73 | [+0.0, +14.0]
WE | 93 | 75 | gate | 26 | 10 | 3/9 | 0/3 | 3/12 | 69.08 / 28.15 / 7.84 | 35.02 | [-5.4, +5.4]
WE | 93 | 75 | vote | 34 | 12 | 3/9 | 2/3 | 5/12 | 70.03 / 29.16 / 8.38 | 35.85 | [-2.2, +6.5]
SP | 87 | 79 | current | 0 | 17 | 0/5 | 7/7 | 7/12 | 60.15 / 26.21 / 9.67 | 32.01 | —
SP | 87 | 79 | hit-first | 79 | 15 | 5/5 | 0/7 | 5/12 | 63.68 / 30.53 / 10.41 | 34.87 | [-10.3, +5.7]
SP | 87 | 79 | gate | 12 | 18 | 1/5 | 7/7 | 8/12 | 60.73 / 27.99 / 10.12 | 32.95 | [+0.0, +3.4]
SP | 87 | 79 | vote | 40 | 15 | 4/5 | 1/7 | 5/12 | 62.64 / 28.11 / 10.25 | 33.66 | [-9.2, +4.6]
ED | 13 | 13 | current | 0 | 3 | 0/1 | 3/3 | 3/4 | 68.38 / 40.75 / 11.04 | 40.06 | —
ED | 13 | 13 | hit-first | 13 | 1 | 1/1 | 0/3 | 1/4 | 76.43 / 36.56 / 7.77 | 40.26 | [-46.2, +15.4]
ED | 13 | 13 | gate | 0 | 3 | 0/1 | 3/3 | 3/4 | 68.38 / 40.75 / 11.04 | 40.06 | [+0.0, +0.0]
ED | 13 | 13 | vote | 10 | 1 | 0/1 | 1/3 | 1/4 | 74.00 / 39.80 / 8.81 | 40.87 | [-38.5, +0.0]

### holdout

Map | N | Different | Rule | Switches | Hits | Retain gains | Avoid losses | Correct / decisive | R3 / R4 / R5 IoU % | Mean % | Δ hits 95% pp vs current
---|---|---|---|---|---|---|---|---|---|---|---
All | 49 | 44 | current | 0 | 8 | 0/5 | 5/5 | 5/10 | 66.08 / 29.62 / 8.22 | 34.64 | —
All | 49 | 44 | hit-first | 44 | 8 | 5/5 | 0/5 | 5/10 | 72.92 / 35.07 / 10.05 | 39.35 | [-12.2, +12.2]
All | 49 | 44 | gate | 6 | 7 | 0/5 | 4/5 | 4/10 | 66.28 / 29.94 / 7.46 | 34.56 | [-6.1, +0.0]
All | 49 | 44 | vote | 22 | 8 | 3/5 | 2/5 | 5/10 | 70.49 / 33.81 / 10.60 | 38.30 | [-10.2, +10.2]
WE | 20 | 18 | current | 0 | 2 | 0/2 | 1/1 | 1/3 | 68.22 / 24.84 / 5.70 | 32.92 | —
WE | 20 | 18 | hit-first | 18 | 3 | 2/2 | 0/1 | 2/3 | 76.01 / 31.91 / 8.63 | 38.85 | [-10.0, +20.0]
WE | 20 | 18 | gate | 5 | 1 | 0/2 | 0/1 | 0/3 | 68.77 / 23.32 / 3.82 | 31.97 | [-15.0, +0.0]
WE | 20 | 18 | vote | 6 | 3 | 1/2 | 1/1 | 2/3 | 71.29 / 28.95 / 9.01 | 36.41 | [+0.0, +15.0]
SP | 16 | 13 | current | 0 | 3 | 0/2 | 1/1 | 1/3 | 61.54 / 26.53 / 9.09 | 32.39 | —
SP | 16 | 13 | hit-first | 13 | 4 | 2/2 | 0/1 | 2/3 | 66.19 / 37.81 / 13.67 | 39.22 | [-12.5, +25.0]
SP | 16 | 13 | gate | 1 | 3 | 0/2 | 1/1 | 1/3 | 61.47 / 29.43 / 9.09 | 33.33 | [+0.0, +0.0]
SP | 16 | 13 | vote | 6 | 4 | 2/2 | 0/1 | 2/3 | 66.65 / 35.03 / 14.06 | 38.58 | [-12.5, +25.0]
ED | 13 | 13 | current | 0 | 3 | 0/1 | 3/3 | 3/4 | 68.38 / 40.75 / 11.04 | 40.06 | —
ED | 13 | 13 | hit-first | 13 | 1 | 1/1 | 0/3 | 1/4 | 76.43 / 36.56 / 7.77 | 40.26 | [-46.2, +15.4]
ED | 13 | 13 | gate | 0 | 3 | 0/1 | 3/3 | 3/4 | 68.38 / 40.75 / 11.04 | 40.06 | [+0.0, +0.0]
ED | 13 | 13 | vote | 10 | 1 | 0/1 | 1/3 | 1/4 | 74.00 / 39.80 / 8.81 | 40.87 | [-38.5, +0.0]

### transfer

Map | N | Different | Rule | Switches | Hits | Retain gains | Avoid losses | Correct / decisive | R3 / R4 / R5 IoU % | Mean % | Δ hits 95% pp vs current
---|---|---|---|---|---|---|---|---|---|---|---
All | 144 | 123 | current | 0 | 22 | 0/10 | 8/8 | 8/18 | 63.83 / 27.34 / 9.21 | 33.46 | —
All | 144 | 123 | hit-first | 123 | 24 | 10/10 | 0/8 | 10/18 | 67.58 / 29.62 / 9.83 | 35.68 | [-4.2, +6.9]
All | 144 | 123 | gate | 32 | 24 | 4/10 | 6/8 | 10/18 | 64.93 / 28.59 / 9.64 | 34.38 | [-2.1, +4.9]
All | 144 | 123 | vote | 62 | 20 | 4/10 | 2/8 | 6/18 | 65.77 / 27.90 / 8.79 | 34.15 | [-5.6, +2.8]
WE | 73 | 57 | current | 0 | 8 | 0/7 | 2/2 | 2/9 | 67.71 / 28.52 / 8.63 | 34.95 | —
WE | 73 | 57 | hit-first | 57 | 13 | 7/7 | 0/2 | 7/9 | 71.92 / 30.34 / 9.99 | 37.42 | [-1.4, +15.1]
WE | 73 | 57 | gate | 21 | 9 | 3/7 | 0/2 | 3/9 | 69.17 / 29.48 / 8.94 | 35.86 | [-4.1, +6.8]
WE | 73 | 57 | vote | 28 | 9 | 2/7 | 1/2 | 3/9 | 69.68 / 29.21 / 8.21 | 35.70 | [-2.7, +6.8]
SP | 71 | 66 | current | 0 | 14 | 0/3 | 6/6 | 6/9 | 59.84 / 26.13 / 9.80 | 31.92 | —
SP | 71 | 66 | hit-first | 66 | 11 | 3/3 | 0/6 | 3/9 | 63.12 / 28.89 / 9.67 | 33.89 | [-12.7, +4.2]
SP | 71 | 66 | gate | 11 | 15 | 1/3 | 6/6 | 7/9 | 60.57 / 27.67 / 10.36 | 32.86 | [+0.0, +4.2]
SP | 71 | 66 | vote | 34 | 11 | 2/3 | 1/6 | 3/9 | 61.74 / 26.55 / 9.39 | 32.56 | [-11.3, +2.8]

### hand

Map | N | Different | Rule | Switches | Hits | Retain gains | Avoid losses | Correct / decisive | R3 / R4 / R5 IoU % | Mean % | Δ hits 95% pp vs current
---|---|---|---|---|---|---|---|---|---|---|---
All | 16 | 13 | current | 0 | 3 | 0/1 | 0/0 | 0/1 | 59.89 / 32.73 / 14.58 | 35.73 | —
All | 16 | 13 | hit-first | 13 | 4 | 1/1 | 0/0 | 1/1 | 63.87 / 29.58 / 15.83 | 36.43 | [+0.0, +18.8]
All | 16 | 13 | gate | 2 | 3 | 0/1 | 0/0 | 0/1 | 59.11 / 32.16 / 14.58 | 35.28 | [+0.0, +0.0]
All | 16 | 13 | vote | 7 | 4 | 1/1 | 0/0 | 1/1 | 60.31 / 31.71 / 17.13 | 36.38 | [+0.0, +18.8]
WE | 9 | 8 | current | 0 | 1 | 0/0 | 0/0 | 0/0 | 50.30 / 21.95 / 11.88 | 28.04 | —
WE | 9 | 8 | hit-first | 8 | 1 | 0/0 | 0/0 | 0/0 | 53.66 / 19.02 / 12.05 | 28.24 | [+0.0, +0.0]
WE | 9 | 8 | gate | 2 | 1 | 0/0 | 0/0 | 0/0 | 48.92 / 20.94 / 11.88 | 27.25 | [+0.0, +0.0]
WE | 9 | 8 | vote | 3 | 1 | 0/0 | 0/0 | 0/0 | 48.68 / 22.44 / 14.36 | 28.49 | [+0.0, +0.0]
SP | 2 | 1 | current | 0 | 1 | 0/0 | 0/0 | 0/0 | 66.92 / 70.17 / 47.30 | 61.46 | —
SP | 2 | 1 | hit-first | 1 | 1 | 0/0 | 0/0 | 0/0 | 71.58 / 54.17 / 28.08 | 51.28 | —
SP | 2 | 1 | gate | 0 | 1 | 0/0 | 0/0 | 0/0 | 66.92 / 70.17 / 47.30 | 61.46 | —
SP | 2 | 1 | vote | 1 | 1 | 0/0 | 0/0 | 0/0 | 71.58 / 54.17 / 28.08 | 51.28 | —
ED | 5 | 4 | current | 0 | 1 | 0/1 | 0/0 | 0/1 | 74.34 / 37.15 / 6.34 | 39.28 | —
ED | 5 | 4 | hit-first | 4 | 2 | 1/1 | 0/0 | 1/1 | 79.18 / 38.74 / 17.73 | 45.21 | —
ED | 5 | 4 | gate | 0 | 1 | 0/1 | 0/0 | 0/1 | 74.34 / 37.15 / 6.34 | 39.28 | —
ED | 5 | 4 | vote | 3 | 2 | 1/1 | 0/0 | 1/1 | 76.75 / 39.43 / 17.73 | 44.63 | —

### Decisive archive cases

Case | Split | Winner | Losing path missed | Separation R3 / R4 / R5 | Vote Δ | Joint Δ | Fit Δ | Gate score | Gate | Vote
---|---|---|---|---|---|---|---|---|---|---
WE1 | holdout | H | R4,R5 | 0.17 / 1.17 / 2.05 | 3 | 0.40 | 0.36 | -0.1187 | C | H
WE2 | holdout | H | R4,R5 | 0.89 / 2.76 / 6.17 | -2 | 0.12 | -1.28 | -0.1927 | C | C
WE3 | holdout | C | R5 | 0.18 / 0.44 / 1.43 | -2 | 0.08 | 0.24 | 0.0108 | H | C
WE4 | transfer | H | R4,R5 | 0.08 / 0.97 / 2.88 | -1 | -0.08 | -0.04 | -0.1919 | C | C
WE5 | transfer | H | R5 | 0.05 / 0.31 / 1.92 | 0 | 0.80 | 0.76 | 0.1083 | H | C
WE6 | transfer | H | R5 | 0.50 / 0.45 / 1.61 | -3 | 0.16 | -0.56 | -0.0570 | C | C
WE7 | transfer | H | R5 | 0.16 / 0.68 / 1.18 | -1 | -0.08 | -0.68 | 0.0399 | H | C
WE8 | transfer | H | R5 | 0.20 / 0.42 / 0.40 | 2 | -0.12 | -1.16 | -0.0520 | C | H
WE9 | transfer | C | R5 | 0.07 / 0.33 / 1.62 | -1 | -0.04 | -0.76 | 0.0060 | H | C
WE10 | transfer | H | R5 | 0.51 / 0.52 / 2.02 | 3 | -0.04 | -0.08 | 0.0219 | H | H
WE11 | transfer | H | R5 | 0.25 / 0.46 / 1.53 | -1 | 0.08 | 0.04 | -0.2191 | C | C
WE12 | transfer | C | R5 | 0.13 / 0.87 / 1.40 | 1 | 0.60 | 0.28 | 0.2010 | H | H
SP1 | holdout | H | R4,R5 | 0.28 / 1.84 / 3.35 | 4 | 0.64 | -0.28 | -0.1254 | C | H
SP2 | holdout | H | R4,R5 | 0.24 / 1.68 / 3.32 | 2 | 0.56 | -0.72 | -0.1135 | C | H
SP3 | holdout | C | R5 | 0.15 / 0.51 / 0.68 | 3 | 0.36 | -0.36 | -0.0828 | C | H
SP4 | transfer | H | R4,R5 | 0.08 / 1.31 / 1.56 | 9 | 0.48 | 0.60 | -0.1667 | C | H
SP5 | transfer | H | R4,R5 | 0.32 / 2.18 / 3.51 | -4 | -0.24 | -0.28 | 0.2037 | H | C
SP6 | transfer | C | R5 | 0.19 / 1.37 / 1.66 | 11 | 0.72 | -0.16 | -0.2244 | C | H
SP7 | transfer | C | R5 | 0.62 / 0.05 / 0.79 | 3 | 0.12 | -0.52 | -0.1865 | C | H
SP8 | transfer | H | R5 | 0.07 / 0.14 / 1.37 | 2 | 0.04 | 0.16 | -0.0839 | C | H
SP9 | transfer | C | R3,R4,R5 | 0.86 / 1.00 / 2.09 | 6 | -0.08 | -0.60 | -0.3115 | C | H
SP10 | transfer | C | R5 | 0.20 / 0.10 / 0.30 | -1 | -0.08 | -0.40 | -0.0812 | C | C
SP11 | transfer | C | R5 | 0.07 / 0.20 / 0.70 | 8 | 0.24 | -1.00 | -0.2081 | C | H
SP12 | transfer | C | R5 | 0.15 / 0.16 / 0.99 | 1 | 0.04 | -0.96 | -0.1297 | C | H
ED1 | holdout | C | R4,R5 | 0.11 / 0.40 / 1.00 | 7 | 0.60 | 0.36 | -0.0384 | C | H
ED2 | holdout | C | R4,R5 | 0.21 / 1.99 / 4.07 | -2 | -0.68 | -0.16 | -0.2227 | C | C
ED3 | holdout | H | R5 | 0.10 / 0.57 / 2.45 | 0 | 0.52 | 0.88 | -0.1204 | C | C
ED4 | holdout | C | R5 | 0.04 / 0.87 / 1.18 | 4 | -0.24 | 1.76 | -0.1506 | C | H
