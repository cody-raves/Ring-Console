# Five ways to choose from the frozen 50

**Keep the frozen forecast for now.** Across 193 archive matches the closest new first choice was regions at 36.25% mean overlap, up from the [previous unified selector](unified50.md) at 31.46%, but still 0.40 points behind frozen (paired interval −2.15 to +1.29). Its R3 gain disappeared by R4. All five lost on ALGS, World's Edge and Storm Point in mean overlap. No production changes.

- **E-District is worth retesting.** All five improved archive overlap there. Confidence gained 8.80 points on 13 archive matches and 3.70 on five separate hand checks. It kept frozen just once in those 18 cases. This tests the entire selector, not the benefit of fallback alone. Small samples and repeated comparisons make this a lead, not a deployment decision.
- **More spread did not restore coverage.** Regions returned well-separated options in 189/193 cases. Its three paths covered 56 matches vs 50 for the first three in the frozen list and 61 for the previous three-path cut. The 50 contained a hit in 173. The main loss remains selection.
- **Different metrics give different answers.** Direct challenge hit all three rings 36 times vs 35 for frozen but lost 1.40 overlap points. It kept frozen in 68/87 Storm Point matches, while confidence kept it in none there. The combined track won 13/15 development searches, but several simpler tracks scored higher on later matches. We did not switch to them after scoring.

## Protocol

Verified the [unified locks](unified50.md) and candidate hashes, 50 distinct indices per opening and containment through R5. Same 8,192-proposal generator and ordered 50 complete paths, bypassing the old downstream cuts. No new generation or mixing rings. Only R1 and R2 observed at inference. Frozen = Hybrid2 on World's Edge (WE) and Storm Point (SP), Terrain v4 on E-District (ED), fed its own predictions through R5.

Reference: 379 S30 Public. Development: 177 S31S1 Public (59 WE, 64 SP, 54 ED), also used to develop the shortlist. Terrain v4 training included S31S1, so ED development is in-sample for that control. Separate evaluation: archive = 49 S31S2 Public (holdout) + 144 ALGS (transfer); 16 complete hand matches reported separately. These historical splits have been studied before, not fresh blind data.

Three maps × five ideas × six concurrent tracks × 50 generations × 24 proposals = **108,000 development evaluations**, not necessarily unique. After generation one, retain six elites, cross and perturb 18 proposals and sample six fresh. Seed 975 + 100 × (5 × map index + idea index) + track index, zero-based in finalist table order. Verified all 4,500 generation logs and objective maxima. Locked rules and evaluation choices before scoring; track winners selected on development only.

Each scorer uses signed weights on per-ring and mean similarity to frozen: exp(−0.5 × squared center distance in candidate radii). Tracks add R5 spacing and position (diversity), mountain-free fractions and center validity (mountain), historical frequency (density), opening fit and stage support (reverse), travel and directional cosines (triangle), or all features (combined). These are overlapping feature sets, not isolated effects. All except forward also include joint support and reverse fit ranks and their products with mean similarity.

1. **Forward:** rerank by similarity plus track features. Maximize mean IoU.
2. **Agreement:** require positive weights on the four added rank and interaction terms. Maximize mean IoU.
3. **Confidence:** use frozen unless similarity and the score margin over the best rival at least one R5 radius away clear learned thresholds. Maximize mean IoU.
4. **Regions:** greedily select three distinct paths with a bonus for minimum R5 separation capped at three radii. Maximize any-path hit rate + 0.15 × mean capped pairwise distance divided by three + 0.10 × first-choice IoU. Spaced counts triples with all R5 pairs at least one radius apart; not a hard constraint.
5. **Challenge:** use frozen unless the top score clears a learned threshold. Maximize mean IoU gain with an extra 25% penalty on losses.

Overlap = disk intersection over union (%) averaged equally across R3–R5 and then matches. Regions uses its first choice unless explicitly counting triples. A hit requires one path with all three centers inside their respective observed disks. Differences computed before rounding; 95% paired percentile intervals resample whole matches 5,000 times (seed 518), omitted below six matches, not corrected for multiple tests.

SHA-256 manifests: rules `f102c0b8e56df23cccd5e36b68222a3c5e91eab095596bda9fc677f8edbb0afe`; choices `05942e573f9ef169385a32d27e4d167a9bf78b55cb443b0a74c9f59ec794618d`.

## Mean overlap (%)

Group | n | Frozen | forward | agreement | confidence | regions | challenge
--- | --- | --- | --- | --- | --- | --- | ---
archive | 193 | 36.65 | 34.94 | 33.62 | 33.76 | 36.25 | 35.25
archive WE | 93 | 36.96 | 35.27 | 35.71 | 34.52 | 35.95 | 36.30
archive SP | 87 | 37.11 | 34.34 | 31.36 | 32.01 | 36.74 | 34.02
archive ED | 13 | 31.25 | 36.65 | 33.88 | 40.06 | 35.09 | 35.92
hand | 16 | 36.21 | 33.13 | 35.46 | 35.73 | 30.96 | 36.52
hand WE | 9 | 29.36 | 25.48 | 32.07 | 28.04 | 23.55 | 26.12
hand SP | 2 | 68.60 | 61.46 | 51.28 | 61.46 | 53.35 | 68.60
hand ED | 5 | 35.58 | 35.56 | 35.21 | 39.28 | 35.36 | 42.41
holdout | 49 | 34.60 | 36.19 | 32.90 | 34.64 | 34.88 | 34.80
transfer | 144 | 37.34 | 34.52 | 33.87 | 33.46 | 36.72 | 35.40

## Paired differences vs frozen (points)

Group | forward | agreement | confidence | regions | challenge
--- | --- | --- | --- | --- | ---
archive | -1.70 [-3.93, +0.58] | -3.02 [-5.27, -0.78] | -2.89 [-4.94, -0.91] | -0.40 [-2.15, +1.29] | -1.40 [-3.25, +0.33]
archive WE | -1.70 [-5.43, +1.80] | -1.26 [-4.50, +1.92] | -2.45 [-5.10, +0.14] | -1.01 [-3.29, +1.28] | -0.66 [-3.43, +2.06]
archive SP | -2.77 [-5.84, +0.16] | -5.75 [-9.42, -2.59] | -5.10 [-8.23, -2.21] | -0.37 [-3.21, +2.30] | -3.09 [-5.26, -1.20]
archive ED | +5.39 [-1.76, +15.08] | +2.63 [-2.62, +8.49] | +8.80 [+1.05, +17.88] | +3.83 [-2.94, +12.83] | +4.67 [-5.74, +14.63]
hand | -3.08 [-8.13, +1.29] | -0.75 [-7.25, +5.86] | -0.48 [-7.17, +7.08] | -5.24 [-11.92, +0.85] | +0.31 [-4.98, +6.12]
hand WE | -3.88 [-12.17, +3.44] | +2.71 [-5.92, +12.66] | -1.32 [-8.48, +5.80] | -5.81 [-15.62, +3.92] | -3.24 [-10.08, +3.59]
hand SP | -7.14 | -17.32 | -7.14 | -15.25 | +0.00
hand ED | -0.01 | -0.36 | +3.70 | -0.22 | +6.84
holdout | +1.59 [-2.89, +5.92] | -1.70 [-5.66, +2.24] | +0.04 [-4.43, +4.46] | +0.28 [-3.22, +4.06] | +0.20 [-4.38, +4.64]
transfer | -2.83 [-5.42, -0.26] | -3.47 [-6.17, -0.87] | -3.88 [-6.16, -1.72] | -0.63 [-2.63, +1.35] | -1.94 [-3.92, -0.10]

## Three-path hits and fallback counts

Group | Initial 3 | Previous 3 | Regions 3 | Spaced | Kept frozen: confidence | Kept frozen: challenge
--- | --- | --- | --- | --- | --- | ---
archive | 50 | 61 | 56 | 189 | 3 | 76
archive WE | 27 | 30 | 25 | 90 | 2 | 8
archive SP | 19 | 27 | 27 | 86 | 0 | 68
archive ED | 4 | 4 | 4 | 13 | 1 | 0
hand | 7 | 6 | 5 | 15 | 0 | 3
hand WE | 4 | 3 | 0 | 9 | 0 | 1
hand SP | 1 | 0 | 1 | 1 | 0 | 2
hand ED | 2 | 3 | 4 | 5 | 0 | 0
holdout | 13 | 18 | 14 | 48 | 2 | 14
transfer | 37 | 43 | 42 | 141 | 1 | 62

## Single-path hits

Group | Frozen | forward | agreement | confidence | regions | challenge
--- | --- | --- | --- | --- | --- | ---
archive | 35 | 24 | 29 | 30 | 30 | 36
archive WE | 13 | 11 | 13 | 10 | 12 | 18
archive SP | 21 | 11 | 14 | 17 | 16 | 16
archive ED | 1 | 2 | 2 | 3 | 2 | 2
hand | 3 | 3 | 3 | 3 | 2 | 3
hand WE | 1 | 1 | 1 | 1 | 0 | 1
hand SP | 1 | 1 | 1 | 1 | 1 | 1
hand ED | 1 | 1 | 1 | 1 | 1 | 1
holdout | 8 | 7 | 5 | 8 | 6 | 9
transfer | 27 | 17 | 24 | 22 | 24 | 27

## Archive finalists: first-choice overlap (%)

Map | Idea | Locked | diversity | mountain | density | reverse | triangle | combined
--- | --- | --- | --- | --- | --- | --- | --- | ---
WE | forward | combined | 36.46 | 38.01 | 35.94 | 35.48 | 34.18 | 35.27
WE | agreement | mountain | 34.45 | 35.71 | 36.63 | 36.19 | 35.74 | 35.62
WE | confidence | combined | 35.78 | 36.23 | 37.02 | 35.87 | 36.63 | 34.52
WE | regions | combined | 32.67 | 34.12 | 35.92 | 35.05 | 35.53 | 35.95
WE | challenge | density | 35.92 | 37.06 | 36.30 | 36.19 | 33.08 | 35.63
SP | forward | combined | 35.99 | 34.64 | 36.56 | 36.00 | 31.07 | 34.34
SP | agreement | combined | 36.86 | 33.20 | 34.73 | 35.47 | 33.76 | 31.36
SP | confidence | combined | 33.97 | 36.89 | 37.79 | 35.98 | 35.10 | 32.01
SP | regions | combined | 36.74 | 35.58 | 37.31 | 36.32 | 36.07 | 36.74
SP | challenge | combined | 37.07 | 36.66 | 37.06 | 36.61 | 35.63 | 34.02
ED | forward | combined | 32.90 | 34.10 | 31.14 | 31.30 | 33.44 | 36.65
ED | agreement | combined | 40.42 | 33.92 | 40.42 | 44.18 | 38.35 | 33.88
ED | confidence | combined | 35.20 | 32.39 | 33.56 | 33.35 | 38.01 | 40.06
ED | regions | combined | 31.03 | 32.85 | 32.72 | 31.46 | 31.57 | 35.09
ED | challenge | combined | 30.45 | 32.04 | 34.00 | 31.42 | 33.82 | 35.92

## Archive by ring (%)

Ring | Frozen | forward | agreement | confidence | regions | challenge
--- | --- | --- | --- | --- | --- | ---
3 | 67.67 | 67.24 | 66.40 | 64.40 | 68.42 | 66.90
4 | 31.20 | 28.08 | 25.29 | 27.92 | 30.56 | 29.17
5 | 11.07 | 9.51 | 9.18 | 8.96 | 9.77 | 9.68
