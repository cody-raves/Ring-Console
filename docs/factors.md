# Five checks on whole-path selection

**Keep mean overlap as the default search objective.** Across 193 archive matches, optimizing hits directly reduced full-path hit rate from 16.89% to 14.30%. Minimizing center error did not improve pooled error. The overlap control led all tested selectors on pooled overlap, hits and center error, but still trailed frozen on all three. No production change.

[All 720 finalists by map, seed, track and split (CSV)](factors-runners.csv). Selected marks the development winner. Archive includes holdout and transfer; do not sum those rows. ED has no transfer rows.

## What differed between maps?

- **World's Edge (WE):** frozen guidance mattered most among removals (−4.16 overlap points), then terrain (−1.72). Neither removal beat control on any seed. Removing invalid-zone validity gained 0.27 points, with an interval spanning zero. Center optimization reduced error by 0.06 radii but slightly reduced overlap.
- **Storm Point (SP):** frozen alone scored 37.11%, above every selector mean. The control kept frozen 51.5% of the time yet lost 2.11 points. The blend gained just 0.02 overlap points and 0.46 hit points vs control. No single removal explains the gap. Removing guidance helped on Public but hurt on ALGS. Investigate which openings warrant overriding frozen, especially on ALGS.
- **E-District (ED):** control scored 41.09% vs 31.25% frozen. Removing candidate distribution features cost 6.88 points across 13 Public matches (losses on all five seeds) and 5.26 on five hand checks. Removing terrain cost 2.62 archive points, less conclusive. Without frozen guidance, archive overlap still reached 38.94%, and hand overlap rose to 43.51%. Direct hit optimization cut archive hits from 23.08% to 6.15%. Next isolate joint support, individual heatmaps and local spacing on fresh openings. This small sample, different control model and lack of ALGS cases prevent a causal map explanation.

## What changed

Matched fresh searches using the [six confidence tracks](five-selection.md). Control uses all features allowed for each track and maximizes equal mean R3–R5 disk IoU. Each variant changes one family or objective and reoptimizes. This measures the resulting selection system, including changes in winning track, not a fixed-rule causal effect. Earlier generation, [ordered top 50](unified50.md) and frozen models are unchanged, so upstream influences remain.

1. **noTerrain:** zero the three mountain-free disk ranks. Retain separate invalid-zone validity.
2. **noInvalid:** zero mean center validity on WE and SP. ED has no independent invalid-zone layer; leave its constant one intact as a negative control. All ED indices matched exactly. Only mountain and combined tracks use these mask features; verified identical unaffected tracks.
3. **noDistribution:** remove joint support rank and its interaction, stage heatmap ranks, local R5 proximity and mean separation rank. Keep historical reference density, radial position and the confidence margin against geographically separated alternatives. This does not redistribute the candidates.
4. **noGuide:** remove frozen similarity and interactions, neutralize the similarity threshold and rival margin, and forbid fallback. Only the 50 paths remain. This tests the guidance and fallback package, not a swap between base models. Frozen = recursive Hybrid2 on WE/SP and Terrain v4 on ED, starting with only observed R1–R2.
5. **Objective:** center maximizes negative mean center distance in observed ring radii; hit maximizes the fraction with all three predicted centers inside their observed disks on the same path; blend gives hit and mean IoU equal weight. CSV development scores are raw objectives (IoU and hit in fractions). Error is lower-is-better; no guessing from overlap alone.

## Protocol

Eight conditions × three maps × five seeds × six concurrent tracks × 50 generations × 24 proposals = **864,000 evaluations** (not necessarily unique). Same [fresh search](opt4.md) with six elites, 18 mutated crossover children and six new proposals after generation one. Seed 131000 + 1000 × map index + 10 × replicate index + track index, zero-based WE/SP/ED and diversity/mountain/density/reverse/triangle/combined. Streams paired across conditions. Verified previous hashes, 36,000 generation logs, maxima, finalist scores and evaluation picks. Selected one track per map, condition and replicate using only its development objective, then locked all evaluation choices before scoring.

Reference 379 S30 Public; development 177 S31S1 Public (59 WE, 64 SP, 54 ED), also used for shortlist development and included in ED Terrain v4 training. Evaluation separate: archive = 49 S31S2 Public (holdout) + 144 ALGS (transfer); 16 hand matches separately. Historical splits reused, not fresh prospective validation. Results average five scores per match, not coordinates. Seeds above control counts strictly better matched IoU scores out of five. Intervals resample whole matches after seed averaging (5,000 paired draws, seed 837, 95% percentile); no multiplicity adjustment or new-seed uncertainty. Deltas before rounding.

Rules SHA-256: `09b1ce9d3458f42dc76c405707f99dae1f1503d0f1189a353f91d03fdd9dc56d`; evaluation choices: `febc15a4c8e53df80bfb13867b3556ab9a6a5a2a1ecfc135c2931e549723fc3f`.

## Archive: by map

Map | Test | IoU % | Δ IoU vs control | Seeds above control | Hit % | Error | Kept frozen %
--- | --- | --- | --- | --- | --- | --- | ---
archive all | Frozen | 36.65 | +0.64 [-0.57, +1.86] | 4 | 18.13 | 1.294 | 100.0
archive all | control | 36.00 | +0.00 [+0.00, +0.00] | 0 | 16.89 | 1.341 | 27.9
archive all | noTerrain | 35.07 | -0.93 [-1.66, -0.18] | 0 | 15.54 | 1.378 | 32.0
archive all | noInvalid | 35.81 | -0.19 [-0.77, +0.36] | 2 | 16.06 | 1.339 | 29.0
archive all | noDistribution | 35.25 | -0.76 [-1.71, +0.15] | 2 | 15.03 | 1.374 | 23.8
archive all | noGuide | 33.44 | -2.57 [-4.79, -0.35] | 0 | 11.09 | 1.553 | 0.0
archive all | center | 34.28 | -1.72 [-2.93, -0.53] | 1 | 13.47 | 1.353 | 11.2
archive all | hit | 34.68 | -1.32 [-2.40, -0.27] | 0 | 14.30 | 1.384 | 21.3
archive all | blend | 35.36 | -0.65 [-1.64, +0.28] | 2 | 15.34 | 1.353 | 23.3
archive WE | Frozen | 36.96 | +0.73 [-0.86, +2.33] | 4 | 13.98 | 1.254 | 100.0
archive WE | control | 36.23 | +0.00 [+0.00, +0.00] | 0 | 14.62 | 1.316 | 8.8
archive WE | noTerrain | 34.51 | -1.72 [-2.75, -0.73] | 0 | 10.75 | 1.377 | 18.1
archive WE | noInvalid | 36.50 | +0.27 [-0.74, +1.17] | 3 | 13.76 | 1.295 | 14.0
archive WE | noDistribution | 35.88 | -0.35 [-1.46, +0.76] | 2 | 13.98 | 1.324 | 7.5
archive WE | noGuide | 32.07 | -4.16 [-7.24, -1.23] | 0 | 9.25 | 1.644 | 0.0
archive WE | center | 36.07 | -0.16 [-1.70, +1.39] | 2 | 13.76 | 1.257 | 16.6
archive WE | hit | 34.92 | -1.31 [-2.79, +0.13] | 2 | 11.18 | 1.377 | 9.5
archive WE | blend | 35.64 | -0.59 [-2.08, +0.79] | 2 | 12.90 | 1.332 | 1.3
archive SP | Frozen | 37.11 | +2.11 [+0.66, +3.79] | 5 | 24.14 | 1.327 | 100.0
archive SP | control | 35.00 | +0.00 [+0.00, +0.00] | 0 | 18.39 | 1.404 | 51.5
archive SP | noTerrain | 35.17 | +0.16 [-0.81, +1.17] | 2 | 20.23 | 1.401 | 49.2
archive SP | noInvalid | 34.29 | -0.72 [-1.49, +0.00] | 1 | 17.47 | 1.422 | 48.5
archive SP | noDistribution | 34.72 | -0.28 [-1.68, +1.08] | 3 | 16.09 | 1.421 | 42.1
archive SP | noGuide | 34.08 | -0.93 [-4.71, +2.66] | 2 | 12.41 | 1.514 | 0.0
archive SP | center | 32.10 | -2.90 [-4.89, -1.02] | 1 | 13.10 | 1.469 | 6.2
archive SP | hit | 34.89 | -0.11 [-1.48, +1.29] | 2 | 18.85 | 1.394 | 32.6
archive SP | blend | 35.02 | +0.02 [-1.17, +1.22] | 4 | 18.85 | 1.387 | 48.0
archive ED | Frozen | 31.25 | -9.83 [-16.05, -3.55] | 0 | 7.69 | 1.351 | 100.0
archive ED | control | 41.09 | +0.00 [+0.00, +0.00] | 0 | 23.08 | 1.091 | 6.2
archive ED | noTerrain | 38.47 | -2.62 [-7.64, +2.01] | 0 | 18.46 | 1.238 | 16.9
archive ED | noInvalid | 41.09 | +0.00 [+0.00, +0.00] | 0 | 23.08 | 1.091 | 6.2
archive ED | noDistribution | 34.21 | -6.88 [-11.90, -2.06] | 0 | 15.38 | 1.422 | 18.5
archive ED | noGuide | 38.94 | -2.14 [-6.98, +2.53] | 2 | 15.38 | 1.162 | 0.0
archive ED | center | 36.03 | -5.06 [-8.91, -1.45] | 2 | 13.85 | 1.266 | 6.2
archive ED | hit | 31.58 | -9.50 [-16.10, -3.45] | 0 | 6.15 | 1.368 | 30.8
archive ED | blend | 35.57 | -5.52 [-9.66, -1.83] | 1 | 9.23 | 1.272 | 15.4

## Objective trade-offs vs control

Map | Test | Δ full hit (points) | Δ error (radii)
--- | --- | --- | ---
archive all | center | -3.42 [-6.63, -0.21] | +0.01 [-0.04, +0.06]
archive all | hit | -2.59 [-5.39, +0.21] | +0.04 [+0.00, +0.08]
archive all | blend | -1.55 [-4.15, +0.83] | +0.01 [-0.03, +0.05]
archive WE | center | -0.86 [-4.73, +2.59] | -0.06 [-0.13, +0.01]
archive WE | hit | -3.44 [-7.53, +0.65] | +0.06 [+0.00, +0.12]
archive WE | blend | -1.72 [-5.59, +1.94] | +0.02 [-0.04, +0.08]
archive SP | center | -5.29 [-10.80, +0.23] | +0.06 [-0.01, +0.14]
archive SP | hit | +0.46 [-3.22, +4.37] | -0.01 [-0.05, +0.03]
archive SP | blend | +0.46 [-2.76, +3.45] | -0.02 [-0.07, +0.03]
archive ED | center | -9.23 [-20.00, +0.00] | +0.17 [+0.05, +0.31]
archive ED | hit | -16.92 [-29.23, -6.15] | +0.28 [+0.04, +0.54]
archive ED | blend | -13.85 [-24.62, -4.62] | +0.18 [+0.06, +0.31]

## Mean overlap by split (%)

Map | n | Frozen | control | noTerrain | noInvalid | noDistribution | noGuide | center | hit | blend
--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---
archive all | 193 | 36.65 | 36.00 | 35.07 | 35.81 | 35.25 | 33.44 | 34.28 | 34.68 | 35.36
archive WE | 93 | 36.96 | 36.23 | 34.51 | 36.50 | 35.88 | 32.07 | 36.07 | 34.92 | 35.64
archive SP | 87 | 37.11 | 35.00 | 35.17 | 34.29 | 34.72 | 34.08 | 32.10 | 34.89 | 35.02
archive ED | 13 | 31.25 | 41.09 | 38.47 | 41.09 | 34.21 | 38.94 | 36.03 | 31.58 | 35.57
holdout all | 49 | 34.60 | 36.00 | 35.06 | 36.24 | 33.73 | 34.50 | 35.70 | 33.67 | 34.75
holdout WE | 20 | 36.95 | 35.05 | 34.45 | 35.70 | 34.28 | 30.55 | 37.72 | 34.93 | 35.35
holdout SP | 16 | 34.37 | 33.04 | 33.05 | 32.99 | 32.65 | 35.83 | 32.91 | 33.79 | 33.34
holdout ED | 13 | 31.25 | 41.09 | 38.47 | 41.09 | 34.21 | 38.94 | 36.03 | 31.58 | 35.57
transfer all | 144 | 37.34 | 36.01 | 35.08 | 35.66 | 35.76 | 33.07 | 33.80 | 35.03 | 35.56
transfer WE | 73 | 36.96 | 36.55 | 34.53 | 36.72 | 36.32 | 32.48 | 35.62 | 34.92 | 35.71
transfer SP | 71 | 37.73 | 35.45 | 35.65 | 34.58 | 35.19 | 33.68 | 31.92 | 35.14 | 35.40
hand all | 16 | 36.21 | 35.71 | 33.94 | 34.64 | 33.24 | 33.18 | 32.66 | 32.10 | 34.51
hand WE | 9 | 29.36 | 26.78 | 24.01 | 25.34 | 23.61 | 22.93 | 24.39 | 23.53 | 27.15
hand SP | 2 | 68.60 | 61.11 | 63.09 | 59.04 | 68.75 | 53.46 | 47.23 | 61.98 | 60.82
hand ED | 5 | 35.58 | 41.62 | 40.15 | 41.62 | 36.36 | 43.51 | 41.71 | 35.56 | 37.25
