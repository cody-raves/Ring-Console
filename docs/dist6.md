# What drives E-District selection, and does it transfer?

**The E-District selector did not beat frozen on either destination archive.** Its most interesting result was Storm Point Public: all five ED control winners beat both matched local rules and frozen, averaging 36.51% vs 33.04% local and 34.37% frozen. But the 16-match interval includes zero. On 71 Storm Point ALGS matches it lost 4.00 points to frozen. On World's Edge it lost 2.45 points across 93 matches. Keep the existing forecasts. Test this Public/ALGS difference on independent matches before considering a switch.

[All local finalists](dist6-runners.csv) · [All E-District transfers by seed and ring](dist6-transfer.csv) · [Earlier distribution test](factors.md)

## Which signals mattered?

- **ED:** removing whole-path support alone cost 6.21 points vs 6.88 for the original distribution bundle. All five seeds lost with whole-path support removed. Full-path hit rate fell from 23.08% to 10.77%. On five hand checks the overlap loss was smaller (41.62% to 39.51%). This is the strongest lead inside the bundle. The features overlap and every variant was reoptimized, so these losses cannot be added or interpreted as a causal decomposition.
- **Historical density** was outside that bundle. Removing it cost 4.95 points on ED but slightly improved WE and SP. Removing local clustering cost 2.35 points on ED. Among individual stage removals, ED R5 showed the largest loss (2.68), but the five hand checks went the other way.
- **SP:** removing average spacing lost 1.09 points across all five seeds. Adding a competing-peak signal gained 0.79 vs the matched padded control. **WE:** triangle alignment gained 0.84 vs padded control. Both intervals include zero. None of the new peak features reliably improved on the original selector. No local variant exceeded frozen on the WE or SP archive.

## Matched experiments

One experiment per map, test and seed with six concurrent tracks (diversity, mountain, density, reverse, triangle, combined). Same fresh search, mean R3–R5 disk IoU, confidence fallback and [feature groups](five-selection.md). One track per test/seed selected by development only. Frozen = recursive Hybrid2 on WE and SP, Terrain v4 on ED. Local and ED both use the destination map's frozen forecast, masks, reference data and unchanged [top 50](unified50.md) complete paths. **ED transfer** copies the ED winner's track, weights and thresholds unchanged to each destination. No destination tuning. Control is the main transfer comparison; the remaining transferred variants are diagnostics. ED validity was constant during development; the destination's actual validity feature is used at evaluation.

- **control / noBundle:** reproduced the previous full selector and grouped removal exactly, including development logs and evaluation picks. noBundle removes clustering, spacing, the three stage ranks and joint terms together.
- **noHistory / noCluster:** separately remove historical center density ranks at all stages or the local R5 Gaussian neighbor score among the 50.
- **noR3 / noR4 / noR5 / noStages:** remove individual or all standalone heatmap support ranks. Joint support remains. **noJoint** removes the rank of the product of the three heatmap cell masses plus its interaction with frozen similarity. This is a support proxy, not calibrated joint probability.
- **noSpacing:** remove mean R5 separation rank. **peaks:** rank locations by local R5 Gaussian density. Take strongest A and strongest B at least one R5 radius away (B=A if absent). With distances in R5 radii and affinity K = exp(−distance²/2), add K(A) × min(distance AB,6)/6 and K(A) − K(B).
- **align:** add K(A) × cosine between R1→R2 and R2→A, measuring continuation vs reversal of the opening triangle's last leg, not the full triangle shape. **both:** peaks plus alignment. These three variants add columns to all tracks. Compare to **pad**, three zero columns, because extra dimensions change the random search stream. On ED even pad dropped from 41.09 to 36.62; this highlights seed sensitivity. All other deltas use control.

## Validation

14 conditions × 3 maps × 5 seeds × 6 tracks × 50 generations × 24 proposals = **1,512,000 evaluations** in the completed campaign, not necessarily unique. Six elites, 18 crossed/mutated plus six fresh proposals after generation one. Matched seed 131000 + 1000 × map index + 10 × replicate index + track index, zero-based WE/SP/ED. An initial development replay caught missing extra columns; discarded that incomplete run and restarted before evaluation. Verified all 63,000 generation logs, pool and shortlist hashes, maxima, development scores and local and transfer replays. Locked evaluation choices before scoring.

Only R1–R2 observed at inference. Same 379 S30 Public reference, 177 S31S1 Public development (59 WE, 64 SP, 54 ED; also used for the shortlist and included in ED Terrain v4 training). Separate archive: 49 later Public (holdout) + 144 ALGS (transfer). Hand checks separate. No ED ALGS. Previously studied matches, not fresh prospective validation. In tables, **transfer** as a row label means ALGS, distinct from copying ED settings. CSV split rows overlap archive totals. Scores average five seed results per match, not coordinates. Hits require all three predicted centers inside corresponding observed rings. Differences in points before rounding; paired 95% percentile intervals from 5,000 whole-match bootstrap draws (seed 837), omitted below six, no multiplicity correction. Seed counts are out of five, not additional matches.

Rules SHA-256: `b3f67258d9b97d9226b30f1729631e13d654066f90c5e1b482fb7203262beec1`; evaluation picks: `27f002c1b09861089bfa08daba9e09852d23df9e0134a59dff9a9fec135e06aa`.

## E-District control transferred unchanged

Map | n | Frozen | Local | ED | Δ local | Δ frozen | Seeds beating local | Seeds beating frozen
--- | --- | --- | --- | --- | --- | --- | --- | ---
archive WE | 93 | 36.96 | 36.23 | 34.52 | -1.71 [-3.69, +0.30] | -2.45 [-4.81, -0.11] | 0 | 0
archive SP | 87 | 37.11 | 35.00 | 34.24 | -0.76 [-3.32, +1.83] | -2.87 [-5.86, -0.03] | 2 | 1
holdout WE | 20 | 36.95 | 35.05 | 33.69 | -1.36 [-6.19, +3.52] | -3.26 [-8.92, +2.34] | 1 | 0
holdout SP | 16 | 34.37 | 33.04 | 36.51 | +3.47 [-1.72, +9.30] | +2.13 [-3.29, +7.48] | 5 | 5
transfer WE | 73 | 36.96 | 36.55 | 34.74 | -1.81 [-3.99, +0.27] | -2.22 [-4.89, +0.29] | 0 | 0
transfer SP | 71 | 37.73 | 35.45 | 33.73 | -1.72 [-4.67, +1.14] | -4.00 [-7.43, -0.75] | 2 | 0
hand WE | 9 | 29.36 | 26.78 | 28.12 | +1.35 [-7.03, +9.57] | -1.24 [-11.11, +9.07] | 3 | 2
hand SP | 2 | 68.60 | 61.11 | 44.54 | -16.57 | -24.06 | 1 | 0

## Archive diagnostics

Map | Test | IoU | Δ matched | Seeds up | Hit % | ED settings IoU
--- | --- | --- | --- | --- | --- | ---
archive WE | control | 36.23 | +0.00 [+0.00, +0.00] | 0 | 14.62 | 34.52
archive WE | noBundle | 35.88 | -0.35 [-1.48, +0.77] | 2 | 13.98 | 33.23
archive WE | noHistory | 36.33 | +0.10 [-0.75, +0.96] | 2 | 15.05 | 33.02
archive WE | noCluster | 36.30 | +0.07 [-0.42, +0.57] | 2 | 15.27 | 35.73
archive WE | noR3 | 35.57 | -0.66 [-1.47, +0.08] | 1 | 14.19 | 35.03
archive WE | noR4 | 35.52 | -0.71 [-1.65, +0.18] | 1 | 13.55 | 34.14
archive WE | noR5 | 36.08 | -0.15 [-0.97, +0.63] | 1 | 14.84 | 33.15
archive WE | noStages | 36.17 | -0.06 [-0.79, +0.63] | 2 | 15.05 | 33.89
archive WE | noJoint | 35.31 | -0.92 [-2.41, +0.51] | 1 | 11.83 | 36.80
archive WE | noSpacing | 36.06 | -0.17 [-1.22, +0.83] | 1 | 15.05 | 36.02
archive WE | pad | 35.33 | +0.00 [+0.00, +0.00] | 0 | 12.47 | 36.63
archive WE | peaks | 35.17 | -0.16 [-1.07, +0.82] | 2 | 12.90 | 34.44
archive WE | align | 36.17 | +0.84 [-0.15, +1.86] | 3 | 15.48 | 33.33
archive WE | both | 35.96 | +0.62 [-0.40, +1.66] | 3 | 15.91 | 33.29
archive SP | control | 35.00 | +0.00 [+0.00, +0.00] | 0 | 18.39 | 34.24
archive SP | noBundle | 34.72 | -0.28 [-1.75, +1.08] | 3 | 16.09 | 35.99
archive SP | noHistory | 35.43 | +0.43 [-0.77, +1.62] | 4 | 20.69 | 33.46
archive SP | noCluster | 35.37 | +0.37 [-0.48, +1.25] | 3 | 19.31 | 34.71
archive SP | noR3 | 34.23 | -0.78 [-2.11, +0.54] | 1 | 17.47 | 33.95
archive SP | noR4 | 35.38 | +0.37 [-0.72, +1.42] | 2 | 18.85 | 34.26
archive SP | noR5 | 34.10 | -0.90 [-2.65, +0.69] | 1 | 16.55 | 34.39
archive SP | noStages | 34.70 | -0.30 [-1.25, +0.58] | 1 | 18.16 | 34.47
archive SP | noJoint | 34.74 | -0.26 [-1.87, +1.20] | 3 | 17.93 | 34.26
archive SP | noSpacing | 33.91 | -1.09 [-2.62, +0.35] | 0 | 15.63 | 35.04
archive SP | pad | 34.26 | +0.00 [+0.00, +0.00] | 0 | 17.24 | 35.90
archive SP | peaks | 35.05 | +0.79 [-0.47, +2.08] | 4 | 19.77 | 35.52
archive SP | align | 34.53 | +0.28 [-1.28, +1.75] | 3 | 18.85 | 33.76
archive SP | both | 33.47 | -0.79 [-2.69, +1.03] | 3 | 16.32 | 34.80
archive ED | control | 41.09 | +0.00 [+0.00, +0.00] | 0 | 23.08 | 41.09
archive ED | noBundle | 34.21 | -6.88 [-11.62, -2.28] | 0 | 15.38 | 34.21
archive ED | noHistory | 36.14 | -4.95 [-8.77, -1.19] | 1 | 13.85 | 36.14
archive ED | noCluster | 38.74 | -2.35 [-5.84, +0.78] | 1 | 18.46 | 38.74
archive ED | noR3 | 38.75 | -2.33 [-7.32, +2.68] | 1 | 18.46 | 38.75
archive ED | noR4 | 39.10 | -1.98 [-5.06, +1.09] | 1 | 21.54 | 39.10
archive ED | noR5 | 38.41 | -2.68 [-8.68, +2.81] | 0 | 20.00 | 38.41
archive ED | noStages | 39.01 | -2.07 [-4.76, +0.33] | 1 | 18.46 | 39.01
archive ED | noJoint | 34.88 | -6.21 [-11.46, -1.61] | 0 | 10.77 | 34.88
archive ED | noSpacing | 38.16 | -2.92 [-8.09, +1.95] | 0 | 18.46 | 38.16
archive ED | pad | 36.62 | +0.00 [+0.00, +0.00] | 0 | 16.92 | 36.62
archive ED | peaks | 37.16 | +0.54 [-3.49, +5.07] | 3 | 13.85 | 37.16
archive ED | align | 37.07 | +0.45 [-2.81, +3.84] | 2 | 15.38 | 37.07
archive ED | both | 35.44 | -1.18 [-7.49, +4.71] | 2 | 12.31 | 35.44

## Mean overlap by split (%)

Map | n | Frozen | control | noBundle | noHistory | noCluster | noR3 | noR4 | noR5 | noStages | noJoint | noSpacing | pad | peaks | align | both
--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---
archive all | 193 | 36.65 | 36.00 | 35.25 | 35.91 | 36.05 | 35.18 | 35.70 | 35.35 | 35.70 | 35.03 | 35.23 | 34.93 | 35.25 | 35.49 | 34.80
archive WE | 93 | 36.96 | 36.23 | 35.88 | 36.33 | 36.30 | 35.57 | 35.52 | 36.08 | 36.17 | 35.31 | 36.06 | 35.33 | 35.17 | 36.17 | 35.96
archive SP | 87 | 37.11 | 35.00 | 34.72 | 35.43 | 35.37 | 34.23 | 35.38 | 34.10 | 34.70 | 34.74 | 33.91 | 34.26 | 35.05 | 34.53 | 33.47
archive ED | 13 | 31.25 | 41.09 | 34.21 | 36.14 | 38.74 | 38.75 | 39.10 | 38.41 | 39.01 | 34.88 | 38.16 | 36.62 | 37.16 | 37.07 | 35.44
holdout all | 49 | 34.60 | 36.00 | 33.73 | 34.74 | 35.88 | 35.10 | 35.72 | 36.16 | 35.69 | 33.97 | 35.48 | 34.34 | 35.06 | 35.01 | 35.25
holdout WE | 20 | 36.95 | 35.05 | 34.28 | 35.53 | 35.05 | 34.58 | 34.88 | 35.71 | 35.19 | 33.35 | 35.70 | 34.07 | 35.14 | 35.86 | 34.59
holdout SP | 16 | 34.37 | 33.04 | 32.65 | 32.63 | 34.60 | 32.79 | 34.01 | 34.89 | 33.62 | 34.02 | 33.02 | 32.82 | 33.26 | 32.29 | 35.91
holdout ED | 13 | 31.25 | 41.09 | 34.21 | 36.14 | 38.74 | 38.75 | 39.10 | 38.41 | 39.01 | 34.88 | 38.16 | 36.62 | 37.16 | 37.07 | 35.44
transfer all | 144 | 37.34 | 36.01 | 35.76 | 36.31 | 36.10 | 35.20 | 35.69 | 35.07 | 35.70 | 35.38 | 35.15 | 35.14 | 35.31 | 35.66 | 34.65
transfer WE | 73 | 36.96 | 36.55 | 36.32 | 36.55 | 36.65 | 35.84 | 35.70 | 36.18 | 36.44 | 35.85 | 36.16 | 35.68 | 35.18 | 36.26 | 36.33
transfer SP | 71 | 37.73 | 35.45 | 35.19 | 36.06 | 35.55 | 34.55 | 35.69 | 33.93 | 34.95 | 34.91 | 34.11 | 34.58 | 35.45 | 35.04 | 32.92
hand all | 16 | 36.21 | 35.71 | 33.24 | 35.20 | 35.50 | 35.11 | 35.23 | 35.29 | 34.50 | 34.78 | 34.26 | 34.74 | 34.24 | 36.16 | 35.18
hand WE | 9 | 29.36 | 26.78 | 23.61 | 25.57 | 26.03 | 25.68 | 25.31 | 24.70 | 24.89 | 25.49 | 25.39 | 27.72 | 25.03 | 26.32 | 26.21
hand SP | 2 | 68.60 | 61.11 | 68.75 | 66.12 | 63.50 | 59.89 | 65.37 | 60.86 | 64.31 | 64.79 | 57.49 | 59.42 | 67.72 | 63.09 | 68.00
hand ED | 5 | 35.58 | 41.62 | 36.36 | 40.17 | 41.33 | 42.18 | 41.01 | 44.12 | 39.87 | 39.51 | 40.93 | 37.52 | 37.43 | 43.09 | 38.19
