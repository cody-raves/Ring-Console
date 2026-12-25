# Six selection experiments on fixed opening-only candidate pools

**The shortlist improved. The first pick did not improve reliably overall.** On 579 archive calls, top-50 center coverage increased 22.28 percentage points (95% paired interval +18.13 to +26.60). First-pick circle overlap rose from 33.79% to 35.10% (+1.31 points, interval −0.38 to +3.07), still below the [frozen forward controls](opening-joint.md) at 36.65%. First-pick center hits slipped from 52.3% to 52.0%. On 48 separate hand calls top-50 coverage rose from 77.1% to 97.9%, but the first-pick overlap gain was also uncertain.

## What changed by ring?

Archive, old path ranking → development-selected ranking. Hit means at least one predicted center in the actual ring, not exact circle overlap. Random 50 is the [previous exact expected coverage](path-audit.md) from uniformly sampling 50 retained paths without replacement.

Ring | First IoU % | Hit@5 % | Hit@50 % | Random 50 % | Best IoU in 50, hindsight %
--- | --- | --- | --- | --- | ---
R3 | 64.43 → 68.76 | 96.9 → 99.5 | 97.9 → 100 | 100.0 | 84.0 → 88.9
R4 | 27.46 → 27.26 | 58.0 → 83.4 | 75.6 → 98.4 | 99.2 | 53.0 → 71.5
R5 | 9.48 → 9.28 | 22.8 → 37.8 | 47.2 → 89.1 | 82.7 | 30.8 → 49.9

R5 improved from 91 to 172 of 193 openings with a center hit in 50, while only 30 had a first-pick center hit. The proposed shortlist beat random coverage numerically for R5, not R4. R3 overlap improved on all three archive maps; the small ED comparison remains uncertain. On WE R5, where top-50 coverage improved by 41.94 points, first-pick overlap actually **fell** 2.81 points. A hindsight best is not a forecast.

**Not a deployable chain.** Each candidate is a nested path, but the three target-specific winners can come from different paths. Taking those first choices together failed containment in 142/193 archive openings (74 WE, 60 SP, 8 ED) and 11/16 hand openings. No repair, substitution or deployment. A useful next test is to select diverse *whole paths* while keeping a separate first-choice objective.

## Protocol

- [Same generator and ranking baseline](path-audit.md): 8,192 proposals per match using only R1 and R2; retain the same feasible candidates. Original rank = product of three stage heatmap masses. All validation grids and previous winning indices reproduced; all 627 baseline IoUs, hits at 1/5/50 and best-in-50 IoUs rechecked. Each lane scores the full retained pool.
- Reference: 379 S30 Public matches. Development: 177 S31S1 Public (59 WE, 64 SP, 54 ED). Validation after search lock: 49 later Public (holdout), 144 ALGS (transfer), 16 complete hand openings separately. No shared IDs or rounded openings between roles within map. WE = World's Edge, SP = Storm Point, ED = E-District. Same previously studied splits, not a new blind sample; ED has only 13 archive validation matches and no independent invalid-zone layer.
- Nine independent targets × six concurrent tracks × 50 generations × 24 proposals = **64,800 rule evaluations**. Includes potentially equivalent proposals. Retain six elites, cross and perturb with shrinking noise, inject six fresh proposals per later generation. Seed 417 + 100 × zero-based target index in table order + track index. Maximize development mean first IoU + 0.20 × Hit@5 + 0.10 × Hit@50, all on 0–1 scales. Keep the highest development score across six finalists, without validation switching or baseline fallback. Verified counts and maxima for all 2,700 track generations.
- All tracks can weight the original joint score. Diversity also uses stage mass and displacement from R2. Mountain uses disk clearance for target and path plus center validity. Density uses same-stage, path-average and R5 historical density. Reverse uses opening reconstruction fit and interaction with stage support. Triangle uses travel, continuation, inward heading, turning and direct versus broken-path distance. Combined has all inputs. Scores use signed linear weights with within-opening ranks for most inputs. Track comparisons are not causal ablations.
- Diversity and combined search grid sizes 4, 6, 9, 13, 20 or 32 cells per side over the target's possible center square. Take one highest scorer per occupied cell in descending order up to a learned quota of 1–50, then fill remaining slots by score. Other tracks simply rank by score. No synthetic new centers.
- First table in each split: baseline / selected, percentages. Deltas are selected minus baseline in percentage points before rounding. Paired percentile 95% intervals from 5,000 match-level bootstrap draws per row (seed 867); omitted below six matches. No adjustment for multiple testing. Finalist tables instead show first IoU / Hit@50 for each lane. These are diagnostics, not newly selected winners.
- Rule lock SHA-256: `3c71f720588efd44de437fef8fe13410b9939b59d3c405a2f8033295eea14487`. Shortlist manifest SHA-256: `562b3a9de15823fd74d35939063ca0e3895c50312ec4b0eae48631f68575f41f`.

## Archive results

Group | Calls | Selected | IoU | Δ IoU | Hit@1 | Hit@5 | Hit@50 | Δ Hit@50
--- | --- | --- | --- | --- | --- | --- | --- | ---
All | 579 | — | 33.8 / 35.1 | +1.31 [-0.38, +3.07] | 52.3 / 52.0 | 59.2 / 73.6 | 73.6 / 95.9 | +22.28 [+18.13, +26.60]
holdout | 147 | — | 34.3 / 34.3 | -0.02 [-3.18, +3.11] | 53.1 / 51.0 | 59.2 / 72.1 | 72.1 / 96.6 | +24.49 [+15.65, +33.33]
transfer | 432 | — | 33.6 / 35.4 | +1.77 [-0.39, +3.80] | 52.1 / 52.3 | 59.3 / 74.1 | 74.1 / 95.6 | +21.53 [+16.90, +26.39]
WE3 | 93 | density | 65.3 / 70.5 | +5.17 [+1.00, +9.30] | 98.9 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | +0.00 [+0.00, +0.00]
WE4 | 93 | combined | 26.0 / 25.5 | -0.45 [-5.48, +4.55] | 44.1 / 43.0 | 58.1 / 84.9 | 78.5 / 97.8 | +19.35 [+10.75, +29.03]
WE5 | 93 | combined | 9.9 / 7.0 | -2.81 [-5.88, +0.25] | 15.1 / 9.7 | 22.6 / 30.1 | 45.2 / 87.1 | +41.94 [+31.18, +52.69]
SP3 | 87 | combined | 62.4 / 66.0 | +3.58 [+1.15, +6.22] | 88.5 / 89.7 | 93.1 / 98.9 | 95.4 / 100.0 | +4.60 [+1.15, +9.20]
SP4 | 87 | combined | 28.9 / 29.8 | +0.91 [-3.39, +5.25] | 51.7 / 47.1 | 57.5 / 82.8 | 72.4 / 98.9 | +26.44 [+17.24, +35.63]
SP5 | 87 | combined | 9.1 / 11.5 | +2.39 [-0.87, +5.60] | 16.1 / 21.8 | 24.1 / 46.0 | 49.4 / 92.0 | +42.53 [+31.03, +54.02]
ED3 | 13 | combined | 71.5 / 74.9 | +3.42 [-4.37, +13.32] | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | +0.00 [+0.00, +0.00]
ED4 | 13 | combined | 28.4 / 22.6 | -5.80 [-16.28, +3.14] | 46.2 / 46.2 | 61.5 / 76.9 | 76.9 / 100.0 | +23.08 [+0.00, +46.15]
ED5 | 13 | combined | 9.7 / 10.8 | +1.10 [-14.80, +19.09] | 7.7 / 15.4 | 15.4 / 38.5 | 46.2 / 84.6 | +38.46 [+0.00, +69.23]

## Archive finalists: IoU / Hit@50

Target | Original rank | diversity | mountain | density | reverse | triangle | combined
--- | --- | --- | --- | --- | --- | --- | ---
All | 33.8 / 73.6 | 32.6 / 92.9 | 34.5 / 78.1 | 34.5 / 74.4 | 33.8 / 94.1 | 32.6 / 82.4 | 35.3 / 95.9
WE3 | 65.3 / 100.0 | 64.6 / 100.0 | 67.3 / 100.0 | 70.5 / 100.0 | 66.0 / 100.0 | 65.4 / 100.0 | 71.5 / 100.0
WE4 | 26.0 / 78.5 | 22.2 / 98.9 | 27.5 / 87.1 | 26.7 / 84.9 | 27.5 / 100.0 | 25.8 / 90.3 | 25.5 / 97.8
WE5 | 9.9 / 45.2 | 10.3 / 79.6 | 9.5 / 63.4 | 8.3 / 46.2 | 7.6 / 90.3 | 5.5 / 61.3 | 7.0 / 87.1
SP3 | 62.4 / 95.4 | 63.4 / 100.0 | 64.4 / 95.4 | 63.1 / 97.7 | 61.6 / 96.6 | 63.2 / 95.4 | 66.0 / 100.0
SP4 | 28.9 / 72.4 | 26.6 / 100.0 | 28.0 / 74.7 | 27.3 / 67.8 | 30.2 / 90.8 | 27.8 / 90.8 | 29.8 / 98.9
SP5 | 9.1 / 49.4 | 7.9 / 82.8 | 7.9 / 46.0 | 9.4 / 48.3 | 8.6 / 83.9 | 9.2 / 57.5 | 11.5 / 92.0
ED3 | 71.5 / 100.0 | 67.7 / 100.0 | 75.3 / 100.0 | 69.7 / 100.0 | 70.4 / 100.0 | 63.5 / 100.0 | 74.9 / 100.0
ED4 | 28.4 / 76.9 | 26.0 / 100.0 | 32.4 / 84.6 | 31.9 / 61.5 | 32.9 / 100.0 | 17.7 / 61.5 | 22.6 / 100.0
ED5 | 9.7 / 46.2 | 7.6 / 53.8 | 12.0 / 53.8 | 14.1 / 69.2 | 7.3 / 100.0 | 9.3 / 76.9 | 10.8 / 84.6

## Hand results

Group | Calls | Selected | IoU | Δ IoU | Hit@1 | Hit@5 | Hit@50 | Δ Hit@50
--- | --- | --- | --- | --- | --- | --- | --- | ---
All | 48 | — | 32.0 / 33.5 | +1.54 [-2.52, +5.65] | 54.2 / 56.2 | 60.4 / 77.1 | 77.1 / 97.9 | +20.83 [+10.42, +33.33]
WE3 | 9 | density | 48.7 / 52.7 | +3.99 [-2.88, +11.66] | 88.9 / 100.0 | 88.9 / 100.0 | 100.0 / 100.0 | +0.00 [+0.00, +0.00]
WE4 | 9 | combined | 23.7 / 18.1 | -5.52 [-17.66, +5.35] | 44.4 / 33.3 | 44.4 / 88.9 | 66.7 / 100.0 | +33.33 [+0.00, +66.67]
WE5 | 9 | combined | 7.4 / 9.2 | +1.73 [-11.94, +14.86] | 11.1 / 22.2 | 22.2 / 44.4 | 33.3 / 88.9 | +55.56 [+22.22, +88.89]
SP3 | 2 | combined | 64.1 / 66.8 | +2.66 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | +0.00
SP4 | 2 | combined | 68.5 / 78.3 | +9.75 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | +0.00
SP5 | 2 | combined | 23.5 / 17.8 | -5.66 | 50.0 / 50.0 | 50.0 / 50.0 | 50.0 / 100.0 | +50.00
ED3 | 5 | combined | 70.3 / 77.2 | +6.90 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | +0.00
ED4 | 5 | combined | 27.2 / 31.1 | +3.98 | 60.0 / 60.0 | 80.0 / 100.0 | 100.0 / 100.0 | +0.00
ED5 | 5 | combined | 3.6 / 4.4 | +0.87 | 0.0 / 0.0 | 20.0 / 20.0 | 80.0 / 100.0 | +20.00

## Hand finalists: IoU / Hit@50

Target | Original rank | diversity | mountain | density | reverse | triangle | combined
--- | --- | --- | --- | --- | --- | --- | ---
All | 32.0 / 77.1 | 28.6 / 95.8 | 33.1 / 77.1 | 32.8 / 83.3 | 30.0 / 93.8 | 30.1 / 83.3 | 33.4 / 97.9
WE3 | 48.7 / 100.0 | 48.7 / 100.0 | 48.4 / 100.0 | 52.7 / 100.0 | 46.9 / 100.0 | 49.7 / 100.0 | 52.0 / 100.0
WE4 | 23.7 / 66.7 | 9.1 / 100.0 | 21.2 / 66.7 | 20.7 / 66.7 | 18.3 / 100.0 | 20.2 / 88.9 | 18.1 / 100.0
WE5 | 7.4 / 33.3 | 7.4 / 88.9 | 7.9 / 33.3 | 8.5 / 55.6 | 7.0 / 88.9 | 0.3 / 33.3 | 9.2 / 88.9
SP3 | 64.1 / 100.0 | 64.1 / 100.0 | 66.8 / 100.0 | 72.5 / 100.0 | 71.6 / 100.0 | 72.5 / 100.0 | 66.8 / 100.0
SP4 | 68.5 / 100.0 | 62.5 / 100.0 | 64.9 / 100.0 | 68.5 / 100.0 | 45.9 / 100.0 | 49.9 / 100.0 | 78.3 / 100.0
SP5 | 23.5 / 50.0 | 20.7 / 100.0 | 21.0 / 50.0 | 25.9 / 100.0 | 15.7 / 100.0 | 20.7 / 50.0 | 17.8 / 100.0
ED3 | 70.3 / 100.0 | 68.3 / 100.0 | 77.5 / 100.0 | 68.8 / 100.0 | 69.5 / 100.0 | 72.0 / 100.0 | 77.2 / 100.0
ED4 | 27.2 / 100.0 | 26.1 / 100.0 | 33.4 / 100.0 | 27.8 / 100.0 | 26.8 / 100.0 | 30.0 / 100.0 | 31.1 / 100.0
ED5 | 3.6 / 80.0 | 4.4 / 80.0 | 6.0 / 80.0 | 4.5 / 80.0 | 8.8 / 60.0 | 3.3 / 100.0 | 4.4 / 100.0
