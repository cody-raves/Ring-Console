# Six selection tests on unchanged lists of 50

**Overlap improved; reliable full-path recognition remains unsolved.** Repair lifted mean disk IoU from 33.76% to 36.95% but hit all three rings only 30 times, unchanged. The independent recursive forecast reached 36.65% and 35 hits. No challenger demonstrated a clear advantage over that forecast. Keep production unchanged.

## Archive: 193 complete matches

Rule | Mean IoU % | Whole hits | 95% Δ vs current (pp) | 95% Δ vs recursive (pp)
---|---|---|---|---
current | 33.76 | 30 | [0.00, 0.00] | [-4.94, -0.95]
recursive | 36.65 | 35 | [0.95, 4.94] | [0.00, 0.00]
raw | 34.02 | 30 | [-0.01, 0.74] | [-4.75, -0.64]
winner | 36.28 | 32 | [0.51, 4.59] | [-2.41, 1.72]
veto | 34.15 | 30 | [-0.18, 1.08] | [-4.62, -0.49]
neighbors | 33.64 | 24 | [-2.56, 2.35] | [-5.86, -0.20]
sequence | 36.51 | 31 | [1.00, 4.50] | [-2.22, 1.88]
repair | 36.95 | 30 | [1.56, 4.96] | [-1.80, 2.36]

- **World's Edge:** repair improved all three path rings, especially R3 and R4 (+4.14 points overall; 14 vs 10 hits). Positive on Public and ALGS, negative on nine hand captures (−1.99). Local proximity alone made 15 hits but barely moved mean overlap.
- **Storm Point:** winner improved overlap by 4.05 points on archive, including gains on both Public and ALGS, but hits fell from 17 to 16. The nearest R3 typically traveled farther and had less uniform travel across steps than its peers. Neighborhood ranks were near chance. Two hand matches are insufficient for confirmation.
- **E-District:** local sequence improved mean overlap in both archive (+1.10) and hand (+1.78), but archive R3 rose from 68.38 to 76.70 while R4 fell from 40.75 to 38.04 and R5 from 11.04 to 8.73. Whole hits fell from three to one. The nearest R5 leaned toward earlier shortlist positions; the raw selector preferred strong heatmap support. Only 13 archive matches.
- **Ranking failure:** WE and SP raw picks tend toward extreme agreement with the recursive forecast, more so than nearest candidates. This association does not establish causality. Disabling fallback alone gained only 0.26 pooled points. Veto removed the closest R3 in 18 archive matches and barely beat raw overall. Nearest ranks can improve without better overlap at rank one.
- **Transfer:** all six directed transfers of sequence weights scored below destination-trained sequence on archive. ED weights scored 35.33 WE and 32.79 SP vs local sequence 37.04 and 35.26. These are new rules, distinct from the [previous transfer](dist6.md).
- Next: test a full-hit objective against overlap on fresh openings. Do not combine validation winners into a claimed policy.

## Locked design

Reused [unified](unified50.md) 8,192-proposal pools and ordered 50. Checked manifest and pool hashes, distinct indices, containment, disjoint development/evaluation match keys and exact [current](reverse-sampler.md) picks including fallback. No regeneration or changes to lists. Reference 379 S30 Public; development 177 S31S1 Public (59 WE, 64 SP, 54 ED), reused for shortlist tuning and overlapping ED Terrain v4 training. Archive = 49 later Public (holdout) + 144 ALGS (transfer); ED has no ALGS. Hand = 16 separate captures. Historical reuse, not prospective validation. Only observed R1/R2 at prediction. Locked scores and weights before evaluation scoring (manifest SHA-256 9242f7bad6e7ad72fd8b1927e9ee1d0ca029273f534b1e203828be6a49f7897b).

Separate linear ridge scores per map and target ring, centered labels within each opening, features (midrank − 25.5)/25 within 50, penalty 0.1 × candidate count on summed squared loss. Separate columns take highest score per ring, diagnostic only; path columns choose **one** saved sequence by mean of three scores, first in saved order on ties. Current = confidence with original fallback; raw = same ranking without fallback. Recursive = Hybrid2 WE/SP or Terrain v4 ED rolled forward, not limited to the list.

1. Winner: predict membership among five nearest centers using agreement with recursive, joint heatmap support, opening fit, terrain openness, historical frequency, travel fraction, inward and turn cosines, ring support and negative list index.
2. Veto: predict center hit with those ten plus four neighbor features; subtract three from normalized raw rank of bottom ten per ring, leaving entries intact. Path choice penalizes repeated vetoes.
3. Neighbors: predict IoU using mean Gaussian proximity, fifth neighbor distance, fraction within one radius and mean distance, measured in candidate radii.
4. Sequence: all fourteen plus mean agreement, negative mean absolute change in travel fraction, minimum agreement, minimum stage support rank and Gaussian path proximity. Target half ring IoU, half path mean IoU, plus 0.1 for all three centers inside observed disks.
5. Repair: include raw score rank as feature 20. Predict ring IoU minus 0.15 × normalized raw rank, then restore that offset.
6. Transfer: apply each other map's sequence coefficients without adjusting them; destination pools, features and local controls unchanged.

Nearest rank = average position of closest center by ring score (1 best; chance 25.5). Archive profiles show three largest absolute mean normalized feature ranks; agree = ring agreement, weakAgree/weakSupport = minima, slackMatch = travel consistency, local = proximity, companions = nearby share, order = earlier preferred, score = raw rank (high by construction). Hits count whole paths. Paired whole-match percentile intervals: 5,000 draws, seed 613, omitted below six matches; no multiplicity correction or training uncertainty. Deltas use unrounded scores. Split results overlap archive; do not sum them.

### WE archive 93

Rule | Separate R3 / R4 / R5 | Path R3 / R4 / R5 | Mean | Δ vs current [95%] | Hits | Nearest rank R3 / R4 / R5
---|---|---|---|---|---|---
current | 67.82 / 27.73 / 8.00 | 67.82 / 27.73 / 8.00 | 34.52 | +0.00 [0.00, 0.00] | 10 | —
raw | 68.13 / 28.44 / 8.25 | 68.13 / 28.44 / 8.25 | 34.94 | +0.42 [-0.04, 1.31] | 10 | 19.9 / 19.1 / 16.4
winner | 70.24 / 32.29 / 9.21 | 72.32 / 28.53 / 9.83 | 36.89 | +2.38 [-0.45, 5.28] | 14 | 15.5 / 15.4 / 13.5
veto | 68.54 / 28.44 / 8.25 | 68.54 / 28.41 / 8.25 | 35.07 | +0.55 [0.00, 1.58] | 10 | 19.6 / 18.6 / 15.7
neighbors | 68.75 / 25.07 / 7.58 | 68.77 / 27.35 / 8.42 | 34.85 | +0.33 [-3.49, 4.25] | 15 | 23.2 / 20.6 / 21.8
sequence | 74.78 / 30.13 / 9.73 | 71.44 / 29.87 / 9.80 | 37.04 | +2.52 [-0.18, 5.23] | 15 | 18.1 / 16.8 / 13.5
repair | 73.64 / 31.31 / 8.61 | 73.06 / 32.57 / 10.32 | 38.65 | +4.14 [1.96, 6.53] | 14 | 18.4 / 17.2 / 17.2
fromSP | 72.84 / 27.64 / 7.30 | 70.73 / 26.85 / 8.71 | 35.43 | +0.92 [-1.46, 3.35] | 12 | 18.2 / 17.8 / 15.3
fromED | 70.88 / 27.00 / 8.61 | 69.14 / 28.93 / 7.91 | 35.33 | +0.81 [-2.58, 4.26] | 13 | 20.8 / 18.8 / 16.9

Veto removed nearest (counts): 9 4 2

R3 nearest: agree +0.34, terrain +0.32, meanAgree +0.31 ; raw: score +0.98, weakAgree +0.76, meanAgree +0.75 .

R4 nearest: agree +0.40, meanAgree +0.39, weakAgree +0.38 ; raw: score +0.98, weakAgree +0.76, meanAgree +0.75 .

R5 nearest: agree +0.45, weakAgree +0.44, joint +0.44 ; raw: score +0.98, weakAgree +0.76, agree +0.76 .

### WE holdout 20

Rule | Separate R3 / R4 / R5 | Path R3 / R4 / R5 | Mean | Δ vs current [95%] | Hits | Nearest rank R3 / R4 / R5
---|---|---|---|---|---|---
current | 68.22 / 24.84 / 5.70 | 68.22 / 24.84 / 5.70 | 32.92 | +0.00 [0.00, 0.00] | 2 | —
raw | 69.16 / 28.83 / 6.84 | 69.16 / 28.83 / 6.84 | 34.94 | +2.02 [0.00, 6.07] | 2 | 21.4 / 18.6 / 16.9
winner | 70.82 / 30.19 / 6.67 | 76.53 / 24.93 / 5.81 | 35.76 | +2.84 [-4.15, 10.01] | 1 | 18.4 / 15.6 / 12.2
veto | 69.48 / 28.83 / 6.84 | 69.48 / 28.83 / 6.84 | 35.05 | +2.13 [0.00, 6.28] | 2 | 19.9 / 18.3 / 15.8
neighbors | 71.29 / 26.71 / 8.13 | 70.36 / 32.71 / 14.64 | 39.23 | +6.31 [-4.49, 16.95] | 5 | 21.8 / 19.1 / 20.4
sequence | 73.98 / 28.57 / 7.68 | 72.92 / 29.46 / 9.02 | 37.14 | +4.22 [-3.03, 12.10] | 2 | 18.4 / 16.2 / 11.4
repair | 75.00 / 34.27 / 7.49 | 74.08 / 31.92 / 9.69 | 38.56 | +5.64 [-0.03, 12.61] | 2 | 18.2 / 16.3 / 17.9
fromSP | 73.53 / 31.33 / 5.98 | 70.73 / 27.27 / 2.28 | 33.43 | +0.51 [-5.60, 6.78] | 1 | 18.1 / 17.6 / 14.6
fromED | 71.58 / 28.69 / 9.12 | 69.02 / 31.89 / 7.11 | 36.01 | +3.09 [-5.34, 12.10] | 3 | 20.4 / 17.9 / 16.7

Veto removed nearest (counts): 0 1 0

### WE transfer 73

Rule | Separate R3 / R4 / R5 | Path R3 / R4 / R5 | Mean | Δ vs current [95%] | Hits | Nearest rank R3 / R4 / R5
---|---|---|---|---|---|---
current | 67.71 / 28.52 / 8.63 | 67.71 / 28.52 / 8.63 | 34.95 | +0.00 [0.00, 0.00] | 8 | —
raw | 67.84 / 28.33 / 8.63 | 67.84 / 28.33 / 8.63 | 34.94 | -0.02 [-0.05, 0.00] | 8 | 19.5 / 19.2 / 16.3
winner | 70.08 / 32.86 / 9.90 | 71.17 / 29.51 / 10.93 | 37.20 | +2.25 [-0.94, 5.37] | 13 | 14.7 / 15.3 / 13.8
veto | 68.28 / 28.33 / 8.63 | 68.28 / 28.30 / 8.63 | 35.07 | +0.12 [-0.03, 0.37] | 8 | 19.6 / 18.7 / 15.6
neighbors | 68.05 / 24.63 / 7.43 | 68.33 / 25.89 / 6.72 | 33.65 | -1.31 [-5.18, 2.46] | 10 | 23.6 / 21.0 / 22.2
sequence | 74.99 / 30.56 / 10.29 | 71.04 / 29.98 / 10.02 | 37.01 | +2.06 [-0.62, 4.88] | 13 | 18.0 / 16.9 / 14.1
repair | 73.26 / 30.51 / 8.92 | 72.78 / 32.75 / 10.50 | 38.68 | +3.72 [1.54, 6.02] | 12 | 18.4 / 17.4 / 17.0
fromSP | 72.65 / 26.64 / 7.66 | 70.73 / 26.74 / 10.47 | 35.98 | +1.03 [-1.53, 3.59] | 11 | 18.3 / 17.9 / 15.6
fromED | 70.69 / 26.54 / 8.47 | 69.18 / 28.12 / 8.13 | 35.14 | +0.19 [-3.33, 3.78] | 10 | 20.9 / 19.0 / 16.9

Veto removed nearest (counts): 9 3 2

### WE hand 9

Rule | Separate R3 / R4 / R5 | Path R3 / R4 / R5 | Mean | Δ vs current [95%] | Hits | Nearest rank R3 / R4 / R5
---|---|---|---|---|---|---
current | 50.30 / 21.95 / 11.88 | 50.30 / 21.95 / 11.88 | 28.04 | +0.00 [0.00, 0.00] | 1 | —
raw | 50.30 / 21.95 / 11.88 | 50.30 / 21.95 / 11.88 | 28.04 | +0.00 [0.00, 0.00] | 1 | 34.2 / 27.7 / 22.9
winner | 49.01 / 18.73 / 11.55 | 48.66 / 14.57 / 9.57 | 24.27 | -3.77 [-10.63, 4.19] | 1 | 31.8 / 25.0 / 21.8
veto | 50.30 / 21.95 / 11.88 | 50.30 / 21.95 / 11.88 | 28.04 | +0.00 [0.00, 0.00] | 1 | 33.9 / 26.2 / 22.8
neighbors | 51.36 / 30.00 / 12.71 | 52.57 / 25.77 / 12.30 | 30.22 | +2.18 [-2.70, 7.48] | 2 | 31.3 / 24.7 / 20.7
sequence | 53.91 / 19.21 / 12.39 | 52.22 / 19.23 / 12.05 | 27.83 | -0.21 [-7.02, 7.15] | 1 | 30.9 / 21.9 / 23.0
repair | 52.43 / 17.02 / 13.32 | 52.48 / 16.10 / 9.57 | 26.05 | -1.99 [-8.88, 5.42] | 1 | 32.7 / 25.2 / 26.3
fromSP | 53.49 / 28.82 / 11.88 | 50.15 / 21.68 / 10.47 | 27.43 | -0.61 [-4.39, 3.28] | 1 | 31.9 / 22.3 / 18.7
fromED | 57.20 / 32.00 / 11.88 | 57.58 / 27.77 / 8.23 | 31.19 | +3.15 [-1.36, 8.45] | 1 | 33.2 / 22.4 / 20.3

Veto removed nearest (counts): 3 1 1

### SP archive 87

Rule | Separate R3 / R4 / R5 | Path R3 / R4 / R5 | Mean | Δ vs current [95%] | Hits | Nearest rank R3 / R4 / R5
---|---|---|---|---|---|---
current | 60.15 / 26.21 / 9.67 | 60.15 / 26.21 / 9.67 | 32.01 | +0.00 [0.00, 0.00] | 17 | —
raw | 60.15 / 26.21 / 9.67 | 60.15 / 26.21 / 9.67 | 32.01 | +0.00 [0.00, 0.00] | 17 | 16.9 / 18.9 / 19.5
winner | 66.53 / 32.05 / 8.48 | 65.69 / 32.08 / 10.39 | 36.05 | +4.05 [1.39, 6.86] | 16 | 13.4 / 17.4 / 17.7
veto | 60.15 / 26.13 / 9.99 | 60.37 / 26.96 / 9.99 | 32.44 | +0.43 [0.00, 1.30] | 18 | 16.8 / 19.0 / 18.7
neighbors | 63.10 / 26.63 / 9.10 | 62.99 / 26.83 / 6.86 | 32.23 | +0.22 [-3.02, 3.37] | 9 | 24.7 / 26.6 / 26.3
sequence | 66.00 / 30.01 / 8.84 | 64.84 / 30.58 / 10.35 | 35.26 | +3.25 [0.94, 5.71] | 15 | 16.6 / 19.9 / 18.5
repair | 65.09 / 28.92 / 8.82 | 64.55 / 29.43 / 10.18 | 34.72 | +2.71 [0.00, 5.61] | 15 | 16.0 / 21.0 / 20.6
fromWE | 65.32 / 28.08 / 9.22 | 64.94 / 28.80 / 9.90 | 34.54 | +2.54 [-0.04, 5.25] | 14 | 17.8 / 18.6 / 17.9
fromED | 63.67 / 26.54 / 8.26 | 63.66 / 26.95 / 7.77 | 32.79 | +0.79 [-2.18, 3.78] | 12 | 19.0 / 22.5 / 21.9

Veto removed nearest (counts): 5 10 6

R3 nearest: slackMatch -0.44, travel +0.42, agree +0.42 ; raw: score +0.98, weakAgree +0.75, meanAgree +0.72 .

R4 nearest: meanAgree +0.40, agree +0.39, slackMatch -0.35 ; raw: score +0.98, weakAgree +0.75, meanAgree +0.72 .

R5 nearest: agree +0.41, weakAgree +0.41, meanAgree +0.39 ; raw: score +0.98, agree +0.75, weakAgree +0.75 .

### SP holdout 16

Rule | Separate R3 / R4 / R5 | Path R3 / R4 / R5 | Mean | Δ vs current [95%] | Hits | Nearest rank R3 / R4 / R5
---|---|---|---|---|---|---
current | 61.54 / 26.53 / 9.09 | 61.54 / 26.53 / 9.09 | 32.39 | +0.00 [0.00, 0.00] | 3 | —
raw | 61.54 / 26.53 / 9.09 | 61.54 / 26.53 / 9.09 | 32.39 | +0.00 [0.00, 0.00] | 3 | 16.5 / 17.5 / 22.6
winner | 67.75 / 33.58 / 7.55 | 64.91 / 35.11 / 13.13 | 37.72 | +5.33 [-1.71, 13.92] | 4 | 13.9 / 16.7 / 17.4
veto | 61.54 / 26.10 / 10.84 | 62.75 / 30.66 / 10.84 | 34.75 | +2.36 [0.00, 7.08] | 4 | 16.9 / 16.7 / 22.4
neighbors | 60.11 / 34.55 / 11.34 | 63.28 / 33.61 / 10.44 | 35.78 | +3.39 [-2.94, 11.12] | 2 | 21.8 / 22.7 / 28.2
sequence | 69.90 / 31.32 / 7.61 | 67.17 / 35.26 / 8.89 | 37.11 | +4.72 [0.08, 10.37] | 2 | 16.0 / 19.2 / 19.4
repair | 68.68 / 37.74 / 9.22 | 67.33 / 37.26 / 11.69 | 38.76 | +6.37 [0.82, 13.20] | 3 | 15.4 / 18.5 / 23.4
fromWE | 69.57 / 35.87 / 9.80 | 68.82 / 35.96 / 8.92 | 37.90 | +5.51 [-0.38, 11.95] | 2 | 15.9 / 17.3 / 20.6
fromED | 65.45 / 34.56 / 9.94 | 66.90 / 32.95 / 9.50 | 36.45 | +4.06 [-1.25, 10.18] | 2 | 17.9 / 19.7 / 24.2

Veto removed nearest (counts): 1 1 2

### SP transfer 71

Rule | Separate R3 / R4 / R5 | Path R3 / R4 / R5 | Mean | Δ vs current [95%] | Hits | Nearest rank R3 / R4 / R5
---|---|---|---|---|---|---
current | 59.84 / 26.13 / 9.80 | 59.84 / 26.13 / 9.80 | 31.92 | +0.00 [0.00, 0.00] | 14 | —
raw | 59.84 / 26.13 / 9.80 | 59.84 / 26.13 / 9.80 | 31.92 | +0.00 [0.00, 0.00] | 14 | 17.0 / 19.3 / 18.8
winner | 66.26 / 31.71 / 8.69 | 65.86 / 31.40 / 9.77 | 35.68 | +3.76 [0.94, 6.85] | 12 | 13.3 / 17.5 / 17.8
veto | 59.84 / 26.13 / 9.80 | 59.84 / 26.13 / 9.80 | 31.92 | +0.00 [0.00, 0.00] | 14 | 16.7 / 19.5 / 17.8
neighbors | 63.77 / 24.85 / 8.60 | 62.92 / 25.30 / 6.06 | 31.42 | -0.50 [-4.00, 3.05] | 7 | 25.4 / 27.4 / 25.9
sequence | 65.12 / 29.71 / 9.12 | 64.32 / 29.52 / 10.68 | 34.84 | +2.92 [0.37, 5.61] | 13 | 16.8 / 20.0 / 18.4
repair | 64.29 / 26.94 / 8.73 | 63.92 / 27.66 / 9.83 | 33.81 | +1.88 [-1.17, 5.00] | 12 | 16.2 / 21.6 / 20.0
fromWE | 64.37 / 26.33 / 9.09 | 64.06 / 27.19 / 10.12 | 33.79 | +1.87 [-1.04, 4.89] | 12 | 18.3 / 18.9 / 17.3
fromED | 63.27 / 24.73 / 7.88 | 62.93 / 25.59 / 7.38 | 31.97 | +0.05 [-3.33, 3.27] | 10 | 19.3 / 23.1 / 21.4

Veto removed nearest (counts): 4 9 4

### SP hand 2

Rule | Separate R3 / R4 / R5 | Path R3 / R4 / R5 | Mean | Δ vs current [95%] | Hits | Nearest rank R3 / R4 / R5
---|---|---|---|---|---|---
current | 66.92 / 70.17 / 47.30 | 66.92 / 70.17 / 47.30 | 61.46 | +0.00 — | 1 | —
raw | 66.92 / 70.17 / 47.30 | 66.92 / 70.17 / 47.30 | 61.46 | +0.00 — | 1 | 14.0 / 1.5 / 1.5
winner | 77.90 / 64.91 / 28.08 | 71.58 / 54.17 / 28.08 | 51.28 | -10.18 — | 1 | 4.5 / 7.5 / 9.0
veto | 66.92 / 70.17 / 47.30 | 66.92 / 70.17 / 47.30 | 61.46 | +0.00 — | 1 | 14.0 / 1.5 / 1.5
neighbors | 61.36 / 48.21 / 14.88 | 61.36 / 54.09 / 19.98 | 45.14 | -16.32 — | 1 | 30.0 / 18.5 / 15.5
sequence | 66.92 / 64.91 / 28.08 | 66.76 / 64.91 / 28.38 | 53.35 | -8.11 — | 1 | 10.0 / 8.0 / 7.0
repair | 66.92 / 68.88 / 25.13 | 66.92 / 70.17 / 47.30 | 61.46 | +0.00 — | 1 | 11.5 / 6.5 / 7.0
fromWE | 66.92 / 64.91 / 28.38 | 66.92 / 70.17 / 47.30 | 61.46 | +0.00 — | 1 | 13.5 / 8.0 / 4.5
fromED | 65.59 / 57.64 / 20.67 | 64.80 / 58.36 / 21.86 | 48.34 | -13.13 — | 1 | 15.5 / 11.5 / 8.5

Veto removed nearest (counts): 0 0 0

### ED archive 13

Rule | Separate R3 / R4 / R5 | Path R3 / R4 / R5 | Mean | Δ vs current [95%] | Hits | Nearest rank R3 / R4 / R5
---|---|---|---|---|---|---
current | 68.38 / 40.75 / 11.04 | 68.38 / 40.75 / 11.04 | 40.06 | +0.00 [0.00, 0.00] | 3 | —
raw | 69.96 / 41.68 / 10.95 | 69.96 / 41.68 / 10.95 | 40.86 | +0.81 [0.00, 2.42] | 3 | 23.3 / 19.4 / 24.9
winner | 65.06 / 28.58 / 9.29 | 70.62 / 20.53 / 9.27 | 33.47 | -6.58 [-17.44, 3.55] | 2 | 22.5 / 18.5 / 23.3
veto | 69.64 / 41.68 / 10.95 | 69.64 / 38.57 / 8.65 | 38.95 | -1.10 [-5.74, 2.42] | 2 | 25.2 / 18.2 / 22.6
neighbors | 73.30 / 35.88 / 9.98 | 72.38 / 27.25 / 3.99 | 34.54 | -5.52 [-16.12, 3.72] | 0 | 30.4 / 22.3 / 28.0
sequence | 75.81 / 35.39 / 9.38 | 76.70 / 38.04 / 8.73 | 41.15 | +1.10 [-7.67, 9.34] | 1 | 28.8 / 21.2 / 26.6
repair | 75.38 / 39.48 / 7.72 | 75.18 / 33.78 / 10.30 | 39.76 | -0.30 [-5.95, 4.86] | 1 | 26.8 / 19.7 / 26.0
fromWE | 75.08 / 35.93 / 11.66 | 76.35 / 27.59 / 6.62 | 36.86 | -3.20 [-14.11, 6.90] | 1 | 27.8 / 20.8 / 24.7
fromSP | 74.16 / 32.56 / 12.12 | 71.80 / 30.71 / 11.22 | 37.91 | -2.15 [-13.15, 8.09] | 1 | 27.4 / 22.2 / 27.5

Veto removed nearest (counts): 4 1 0

R3 nearest: slackMatch -0.25, local -0.21, companions -0.20 ; raw: score +0.98, joint +0.72, weakSupport +0.65 .

R4 nearest: score +0.24, terrain +0.24, support +0.24 ; raw: score +0.98, joint +0.72, weakSupport +0.65 .

R5 nearest: order +0.29, frequency -0.20, terrain +0.18 ; raw: score +0.98, support +0.76, joint +0.72 .

### ED holdout 13

Rule | Separate R3 / R4 / R5 | Path R3 / R4 / R5 | Mean | Δ vs current [95%] | Hits | Nearest rank R3 / R4 / R5
---|---|---|---|---|---|---
current | 68.38 / 40.75 / 11.04 | 68.38 / 40.75 / 11.04 | 40.06 | +0.00 [0.00, 0.00] | 3 | —
raw | 69.96 / 41.68 / 10.95 | 69.96 / 41.68 / 10.95 | 40.86 | +0.81 [0.00, 2.42] | 3 | 23.3 / 19.4 / 24.9
winner | 65.06 / 28.58 / 9.29 | 70.62 / 20.53 / 9.27 | 33.47 | -6.58 [-17.44, 3.55] | 2 | 22.5 / 18.5 / 23.3
veto | 69.64 / 41.68 / 10.95 | 69.64 / 38.57 / 8.65 | 38.95 | -1.10 [-5.74, 2.42] | 2 | 25.2 / 18.2 / 22.6
neighbors | 73.30 / 35.88 / 9.98 | 72.38 / 27.25 / 3.99 | 34.54 | -5.52 [-16.12, 3.72] | 0 | 30.4 / 22.3 / 28.0
sequence | 75.81 / 35.39 / 9.38 | 76.70 / 38.04 / 8.73 | 41.15 | +1.10 [-7.67, 9.34] | 1 | 28.8 / 21.2 / 26.6
repair | 75.38 / 39.48 / 7.72 | 75.18 / 33.78 / 10.30 | 39.76 | -0.30 [-5.95, 4.86] | 1 | 26.8 / 19.7 / 26.0
fromWE | 75.08 / 35.93 / 11.66 | 76.35 / 27.59 / 6.62 | 36.86 | -3.20 [-14.11, 6.90] | 1 | 27.8 / 20.8 / 24.7
fromSP | 74.16 / 32.56 / 12.12 | 71.80 / 30.71 / 11.22 | 37.91 | -2.15 [-13.15, 8.09] | 1 | 27.4 / 22.2 / 27.5

Veto removed nearest (counts): 4 1 0

### ED hand 5

Rule | Separate R3 / R4 / R5 | Path R3 / R4 / R5 | Mean | Δ vs current [95%] | Hits | Nearest rank R3 / R4 / R5
---|---|---|---|---|---|---
current | 74.34 / 37.15 / 6.34 | 74.34 / 37.15 / 6.34 | 39.28 | +0.00 — | 1 | —
raw | 74.34 / 37.15 / 6.34 | 74.34 / 37.15 / 6.34 | 39.28 | +0.00 — | 1 | 22.4 / 26.0 / 18.6
winner | 58.63 / 36.64 / 7.43 | 66.87 / 18.39 / 0.49 | 28.58 | -10.70 — | 0 | 27.4 / 17.6 / 13.6
veto | 74.34 / 37.15 / 6.34 | 74.34 / 37.15 / 6.34 | 39.28 | +0.00 — | 1 | 20.8 / 22.8 / 17.6
neighbors | 78.77 / 30.80 / 19.61 | 77.17 / 34.48 / 10.27 | 40.64 | +1.36 — | 1 | 23.4 / 18.0 / 21.6
sequence | 76.88 / 40.93 / 11.07 | 76.14 / 39.41 / 7.61 | 41.06 | +1.78 — | 1 | 27.2 / 19.2 / 22.4
repair | 76.78 / 46.14 / 12.20 | 77.09 / 44.81 / 12.74 | 44.88 | +5.60 — | 2 | 26.4 / 20.4 / 19.0
fromWE | 78.29 / 41.58 / 12.53 | 77.62 / 41.91 / 11.54 | 43.69 | +4.41 — | 2 | 25.0 / 18.6 / 25.0
fromSP | 79.01 / 37.34 / 17.93 | 78.40 / 34.16 / 16.74 | 43.10 | +3.82 — | 2 | 25.6 / 18.0 / 23.8

Veto removed nearest (counts): 0 0 0
