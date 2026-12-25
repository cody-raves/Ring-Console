# Which features distinguish the closest candidate from the other 49?

**E-District’s shortlist already has more good R4 options.** Across 13 Public matches, 44.2% of the 50 centers were inside the observed R4 vs 25.7% on World's Edge and 27.8% on Storm Point across their archives. Even a uniform draw scores 24.53% overlap on ED, close to the [recursive Terrain v4 forecast](reverse-sampler.md) at 24.93%. This is not evidence that the map itself causes the difference: selection rules, radii, openings and match populations differ.

- **R4 clustering separates hits from misses better than it identifies the closest answer.** On ED a hit outranked a miss 74.9% of the time by R4 density (73.0% on five hand checks). But the closest candidate outranked only 54.5% of its alternatives. Picking the densest gave 35.67% IoU vs 40.75% current; hand checks reversed that ordering, 40.89% vs 37.15%.
- **Room to expand is informative but maximizing it hurts.** On ED R4 the nearest candidate beat 64.6% of peers on this feature (63.5% hand), yet the maximum scored only 16.93% overlap. Clearance and open terrain show similar tradeoffs. ED R5 expansion scored 9.14% vs 11.04% current.
- **Edge similarity is misleading on Storm Point R3:** 72.3% nearest rank but 38.82% pick vs 60.15% current. On World's Edge R5, R4 clustering scored 9.18% vs 8.00%, with a paired interval spanning zero. No single rule shows a clear improvement over current across the 45 archive comparisons. No replacements or model changes.

## Exploratory R4 check

After scoring, inspect the densest half without changing any stored list. Purity = share of R4 centers inside R4. Nearest kept counts matches. Ceiling lost = mean reduction in best available R4 IoU in percentage points. Last two columns count matches with at least one sequence hitting all three rings. The loss argues against hard pruning; test a mild ranking preference on new openings instead.

Map | Split | Purity 50 % | Purity 25 % | Nearest kept | Ceiling lost | Whole hits 50 | Whole hits 25
---|---|---|---|---|---|---|---
WE | archive | 25.7 | 37.4 | 62 | 9.82 | 84 | 68
WE | hand | 25.6 | 36.4 | 4 | 21.34 | 9 | 6
SP | archive | 27.8 | 39.4 | 47 | 22.36 | 76 | 48
SP | hand | 34.0 | 66.0 | 2 | 0.0 | 2 | 2
ED | archive | 44.2 | 63.1 | 7 | 11.48 | 13 | 10
ED | hand | 43.2 | 60.8 | 3 | 14.74 | 5 | 3

## Protocol

Verified [unified](unified50.md) manifests, pool hashes and 50 distinct stored indices per opening. Same 8,192-proposal generation, same ordered shortlist, no resampling. Only observed R1/R2 and proposed paths as inputs. For each map, ring and feature, choose high (+) or low (−) by whether mean nearest rank reached 50% on 177 development matches (59 WE, 64 SP, 54 ED). Saved directions, scores and picks before scoring evaluation outcomes. No tuning on validation. Each ring scored independently, not a stitched forecast.

Archive = 49 later Public (holdout) + 144 ALGS (transfer), no ED ALGS. Separate 16 hand captures. Previously studied data, not fresh blind validation. [Previous transfer](dist6.md) moved ED selector settings to destination shortlists, not ED terrain or generation.

1. Boundary: signed pixel clearance to nearest terrain obstruction or grid border, positive in open space. Terrain proxy, not a verified playable polygon. No independent invalid mask on ED; omit invalid layers everywhere for these features.
2. Expansion: fraction of 72 equally spaced potential parent centers at full radius gap on open terrain with parent disk inside grid. Geometric diagnostic, not a navigation check or a reconstruction of the known parent.
3. Edge: negative absolute change in fractional slack between successive steps (slack = 1 − center travel / radius gap), starting with R1→2 vs R2→3.
4. Anchor: average Gaussian similarity to all 50 R4 centers, bandwidth one R4 radius, used for every ring.
5. Layout: open share around candidate at quarter, half, three-quarter and full radius, 72 bearings each weighted by radial distance. Tests local room, not a causal map effect.

Nearest = mean percentage of the other 49 outranked by the closest center, half ties. Hit AUC = within-match hit vs miss ordering percentage, half ties, averaged only over matches containing both (n). Hits = mean count of 50 inside actual disk. Pick = highest oriented score, ties resolved by saved order. Random = exact uniform mean, First = saved first entry, Current = [confidence selector including fallback](five-selection.md), Best = hindsight maximum. All overlap values are disk IoU %. Intervals: 5,000 paired whole-match bootstrap samples, seed 497, omitted below six, not adjusted for multiple tests. Δ compares rule pick to current in percentage points.

### archive

Map | Split | N | Ring | Rule | Nearest | 95% | Hit AUC (n) | Hits | Pick | Random | First | Current | Best | Δ vs current 95%
--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---
WE | archive | 93 | R3 | boundary+ | 59.4 | [53.9, 64.7] | 65.8 (70) | 45.9 | 58.94 | 56.68 | 67.1 | 67.82 | 92.96 | [-14.2, -3.9]
WE | archive | 93 | R3 | expansion+ | 61.0 | [56.9, 65.1] | 65.9 (70) | 45.9 | 66.76 | 56.68 | 67.1 | 67.82 | 92.96 | [-5.3, 3.2]
WE | archive | 93 | R3 | edge+ | 65.4 | [60.1, 70.5] | 20.9 (70) | 45.9 | 47.36 | 56.68 | 67.1 | 67.82 | 92.96 | [-26.6, -14.3]
WE | archive | 93 | R3 | anchor- | 48.0 | [42.5, 53.3] | 13.0 (70) | 45.9 | 31.69 | 56.68 | 67.1 | 67.82 | 92.96 | [-42.6, -29.6]
WE | archive | 93 | R3 | layout+ | 58.1 | [52.2, 63.8] | 63.3 (70) | 45.9 | 64.09 | 56.68 | 67.1 | 67.82 | 92.96 | [-8.9, 1.2]
WE | archive | 93 | R4 | boundary+ | 61.5 | [55.9, 66.9] | 58.7 (93) | 12.9 | 18.11 | 15.72 | 24.78 | 27.73 | 76.35 | [-15.8, -3.4]
WE | archive | 93 | R4 | expansion+ | 57.8 | [52.8, 62.8] | 59.2 (93) | 12.9 | 24.91 | 15.72 | 24.78 | 27.73 | 76.35 | [-8.7, 3.0]
WE | archive | 93 | R4 | edge+ | 47.9 | [42.2, 53.6] | 46.7 (93) | 12.9 | 12.03 | 15.72 | 24.78 | 27.73 | 76.35 | [-21.0, -10.4]
WE | archive | 93 | R4 | anchor+ | 61.0 | [55.9, 65.9] | 67.2 (93) | 12.9 | 27.27 | 15.72 | 24.78 | 27.73 | 76.35 | [-6.0, 5.0]
WE | archive | 93 | R4 | layout+ | 61.5 | [56.9, 66.2] | 61.4 (93) | 12.9 | 24.47 | 15.72 | 24.78 | 27.73 | 76.35 | [-9.1, 2.4]
WE | archive | 93 | R5 | boundary- | 39.1 | [34.1, 44.3] | 39.8 (86) | 2.8 | 0.83 | 3.71 | 7.75 | 8.0 | 55.86 | [-10.7, -4.1]
WE | archive | 93 | R5 | expansion+ | 61.9 | [59.2, 64.6] | 61.6 (86) | 2.8 | 8.09 | 3.71 | 7.75 | 8.0 | 55.86 | [-4.9, 5.1]
WE | archive | 93 | R5 | edge+ | 53.9 | [47.5, 60.2] | 49.2 (86) | 2.8 | 5.22 | 3.71 | 7.75 | 8.0 | 55.86 | [-7.1, 1.7]
WE | archive | 93 | R5 | anchor+ | 64.0 | [59.0, 68.8] | 63.8 (86) | 2.8 | 9.18 | 3.71 | 7.75 | 8.0 | 55.86 | [-3.7, 6.1]
WE | archive | 93 | R5 | layout+ | 62.1 | [59.4, 64.7] | 61.8 (86) | 2.8 | 8.09 | 3.71 | 7.75 | 8.0 | 55.86 | [-4.9, 5.1]
SP | archive | 87 | R3 | boundary+ | 62.1 | [56.0, 67.7] | 62.5 (85) | 36.6 | 49.23 | 45.91 | 63.42 | 60.15 | 90.91 | [-18.6, -3.0]
SP | archive | 87 | R3 | expansion- | 56.6 | [50.0, 62.8] | 46.1 (85) | 36.6 | 40.66 | 45.91 | 63.42 | 60.15 | 90.91 | [-26.4, -12.5]
SP | archive | 87 | R3 | edge+ | 72.3 | [66.8, 77.5] | 47.8 (85) | 36.6 | 38.82 | 45.91 | 63.42 | 60.15 | 90.91 | [-28.8, -13.8]
SP | archive | 87 | R3 | anchor+ | 50.6 | [44.5, 56.6] | 71.5 (85) | 36.6 | 57.51 | 45.91 | 63.42 | 60.15 | 90.91 | [-7.5, 2.1]
SP | archive | 87 | R3 | layout+ | 58.7 | [52.3, 64.9] | 73.5 (85) | 36.6 | 56.59 | 45.91 | 63.42 | 60.15 | 90.91 | [-9.5, 2.4]
SP | archive | 87 | R4 | boundary+ | 48.9 | [42.9, 54.8] | 53.7 (87) | 13.9 | 15.61 | 15.94 | 27.64 | 26.21 | 73.86 | [-17.6, -3.6]
SP | archive | 87 | R4 | expansion- | 51.3 | [46.1, 56.6] | 47.6 (87) | 13.9 | 9.93 | 15.94 | 27.64 | 26.21 | 73.86 | [-22.3, -9.9]
SP | archive | 87 | R4 | edge+ | 55.1 | [49.3, 60.8] | 52.1 (87) | 13.9 | 16.44 | 15.94 | 27.64 | 26.21 | 73.86 | [-16.4, -2.7]
SP | archive | 87 | R4 | anchor+ | 49.9 | [44.2, 55.4] | 61.7 (87) | 13.9 | 24.79 | 15.94 | 27.64 | 26.21 | 73.86 | [-6.4, 3.7]
SP | archive | 87 | R4 | layout+ | 48.8 | [43.7, 53.7] | 52.7 (87) | 13.9 | 23.86 | 15.94 | 27.64 | 26.21 | 73.86 | [-8.5, 3.4]
SP | archive | 87 | R5 | boundary- | 48.7 | [42.9, 54.8] | 49.0 (77) | 3.2 | 3.22 | 3.96 | 9.05 | 9.67 | 48.76 | [-10.1, -3.0]
SP | archive | 87 | R5 | expansion+ | 48.5 | [44.9, 51.7] | 50.1 (77) | 3.2 | 9.17 | 3.96 | 9.05 | 9.67 | 48.76 | [-3.6, 2.7]
SP | archive | 87 | R5 | edge+ | 56.3 | [49.9, 62.6] | 54.6 (77) | 3.2 | 5.36 | 3.96 | 9.05 | 9.67 | 48.76 | [-8.5, -0.0]
SP | archive | 87 | R5 | anchor+ | 52.5 | [46.5, 58.2] | 54.2 (77) | 3.2 | 7.47 | 3.96 | 9.05 | 9.67 | 48.76 | [-6.1, 1.6]
SP | archive | 87 | R5 | layout+ | 48.4 | [44.7, 51.6] | 50.1 (77) | 3.2 | 9.17 | 3.96 | 9.05 | 9.67 | 48.76 | [-3.6, 2.7]
ED | archive | 13 | R3 | boundary+ | 53.4 | [35.4, 70.6] | 72.0 (9) | 47.1 | 60.11 | 63.42 | 67.94 | 68.38 | 92.06 | [-21.6, 3.3]
ED | archive | 13 | R3 | expansion- | 53.8 | [37.6, 69.7] | 48.3 (9) | 47.1 | 43.68 | 63.42 | 67.94 | 68.38 | 92.06 | [-40.5, -9.4]
ED | archive | 13 | R3 | edge+ | 59.0 | [44.0, 73.2] | 34.2 (9) | 47.1 | 53.05 | 63.42 | 67.94 | 68.38 | 92.06 | [-28.8, -2.9]
ED | archive | 13 | R3 | anchor- | 52.1 | [40.7, 65.0] | 15.5 (9) | 47.1 | 38.32 | 63.42 | 67.94 | 68.38 | 92.06 | [-43.9, -14.3]
ED | archive | 13 | R3 | layout+ | 39.0 | [22.2, 55.7] | 65.8 (9) | 47.1 | 57.89 | 63.42 | 67.94 | 68.38 | 92.06 | [-25.6, 5.3]
ED | archive | 13 | R4 | boundary+ | 62.7 | [53.5, 71.6] | 65.5 (13) | 22.1 | 19.81 | 24.53 | 36.13 | 40.75 | 83.14 | [-40.0, -2.0]
ED | archive | 13 | R4 | expansion+ | 64.6 | [54.3, 73.6] | 62.1 (13) | 22.1 | 16.93 | 24.53 | 36.13 | 40.75 | 83.14 | [-41.9, -6.8]
ED | archive | 13 | R4 | edge- | 53.4 | [38.8, 68.1] | 54.9 (13) | 22.1 | 32.09 | 24.53 | 36.13 | 40.75 | 83.14 | [-32.5, 13.1]
ED | archive | 13 | R4 | anchor+ | 54.5 | [43.8, 65.8] | 74.9 (13) | 22.1 | 35.67 | 24.53 | 36.13 | 40.75 | 83.14 | [-22.2, 12.0]
ED | archive | 13 | R4 | layout+ | 63.8 | [52.2, 74.3] | 66.8 (13) | 22.1 | 22.75 | 24.53 | 36.13 | 40.75 | 83.14 | [-36.8, 0.2]
ED | archive | 13 | R5 | boundary+ | 58.5 | [47.0, 69.5] | 57.3 (13) | 5.2 | 8.54 | 6.28 | 13.32 | 11.04 | 64.13 | [-15.8, 9.0]
ED | archive | 13 | R5 | expansion+ | 60.9 | [52.1, 67.9] | 58.5 (13) | 5.2 | 9.14 | 6.28 | 13.32 | 11.04 | 64.13 | [-16.3, 11.0]
ED | archive | 13 | R5 | edge- | 50.5 | [32.5, 69.1] | 49.8 (13) | 5.2 | 4.98 | 6.28 | 13.32 | 11.04 | 64.13 | [-19.4, 8.1]
ED | archive | 13 | R5 | anchor- | 53.4 | [40.7, 64.4] | 46.7 (13) | 5.2 | 0.0 | 6.28 | 13.32 | 11.04 | 64.13 | [-22.1, -2.4]
ED | archive | 13 | R5 | layout+ | 59.0 | [50.2, 66.2] | 61.0 (13) | 5.2 | 9.14 | 6.28 | 13.32 | 11.04 | 64.13 | [-16.3, 11.0]

### holdout

Map | Split | N | Ring | Rule | Nearest | 95% | Hit AUC (n) | Hits | Pick | Random | First | Current | Best | Δ vs current 95%
--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---
WE | holdout | 20 | R3 | boundary+ | 58.6 | [47.3, 69.6] | 64.7 (15) | 46.9 | 60.79 | 57.44 | 68.1 | 68.22 | 92.63 | [-18.1, 3.0]
WE | holdout | 20 | R3 | expansion+ | 62.8 | [54.3, 70.1] | 72.2 (15) | 46.9 | 72.19 | 57.44 | 68.1 | 68.22 | 92.63 | [-3.6, 11.8]
WE | holdout | 20 | R3 | edge+ | 67.3 | [54.5, 79.3] | 22.5 (15) | 46.9 | 59.88 | 57.44 | 68.1 | 68.22 | 92.63 | [-19.9, 2.7]
WE | holdout | 20 | R3 | anchor- | 44.6 | [33.8, 55.2] | 14.1 (15) | 46.9 | 32.08 | 57.44 | 68.1 | 68.22 | 92.63 | [-47.8, -23.5]
WE | holdout | 20 | R3 | layout+ | 61.0 | [49.3, 71.8] | 62.7 (15) | 46.9 | 70.55 | 57.44 | 68.1 | 68.22 | 92.63 | [-6.0, 9.9]
WE | holdout | 20 | R4 | boundary+ | 62.4 | [49.3, 73.8] | 57.8 (20) | 12.4 | 15.27 | 15.36 | 21.76 | 24.84 | 75.75 | [-24.2, 4.7]
WE | holdout | 20 | R4 | expansion+ | 61.7 | [51.7, 70.3] | 59.9 (20) | 12.4 | 20.54 | 15.36 | 21.76 | 24.84 | 75.75 | [-20.7, 11.3]
WE | holdout | 20 | R4 | edge+ | 57.8 | [46.6, 69.1] | 46.1 (20) | 12.4 | 10.55 | 15.36 | 21.76 | 24.84 | 75.75 | [-28.3, -1.0]
WE | holdout | 20 | R4 | anchor+ | 61.7 | [48.9, 73.7] | 66.7 (20) | 12.4 | 24.17 | 15.36 | 21.76 | 24.84 | 75.75 | [-15.7, 13.5]
WE | holdout | 20 | R4 | layout+ | 63.7 | [54.0, 71.8] | 62.1 (20) | 12.4 | 20.78 | 15.36 | 21.76 | 24.84 | 75.75 | [-20.5, 11.5]
WE | holdout | 20 | R5 | boundary- | 38.1 | [26.3, 50.5] | 37.7 (20) | 2.8 | 0.0 | 3.75 | 10.05 | 5.7 | 59.37 | [-12.5, -1.1]
WE | holdout | 20 | R5 | expansion+ | 60.0 | [53.8, 65.4] | 60.3 (20) | 2.8 | 11.43 | 3.75 | 10.05 | 5.7 | 59.37 | [-6.4, 19.9]
WE | holdout | 20 | R5 | edge+ | 49.2 | [37.0, 61.0] | 52.6 (20) | 2.8 | 2.56 | 3.75 | 10.05 | 5.7 | 59.37 | [-10.7, 3.2]
WE | holdout | 20 | R5 | anchor+ | 57.7 | [47.6, 67.1] | 60.6 (20) | 2.8 | 6.39 | 3.75 | 10.05 | 5.7 | 59.37 | [-8.0, 8.5]
WE | holdout | 20 | R5 | layout+ | 60.1 | [54.1, 65.4] | 60.4 (20) | 2.8 | 11.43 | 3.75 | 10.05 | 5.7 | 59.37 | [-6.4, 19.9]
SP | holdout | 16 | R3 | boundary+ | 65.1 | [53.2, 76.8] | 69.5 (15) | 37.4 | 52.81 | 47.54 | 64.13 | 61.54 | 90.29 | [-26.2, 9.4]
SP | holdout | 16 | R3 | expansion- | 62.0 | [47.7, 76.0] | 56.9 (15) | 37.4 | 47.01 | 47.54 | 64.13 | 61.54 | 90.29 | [-29.3, 1.8]
SP | holdout | 16 | R3 | edge+ | 63.5 | [50.0, 75.4] | 43.3 (15) | 37.4 | 37.37 | 47.54 | 64.13 | 61.54 | 90.29 | [-37.9, -10.0]
SP | holdout | 16 | R3 | anchor+ | 49.5 | [38.0, 61.7] | 74.3 (15) | 37.4 | 57.58 | 47.54 | 64.13 | 61.54 | 90.29 | [-13.3, 6.1]
SP | holdout | 16 | R3 | layout+ | 61.3 | [46.2, 75.5] | 69.7 (15) | 37.4 | 58.87 | 47.54 | 64.13 | 61.54 | 90.29 | [-18.1, 11.3]
SP | holdout | 16 | R4 | boundary+ | 59.2 | [45.5, 71.7] | 65.3 (16) | 15.4 | 21.89 | 18.05 | 32.96 | 26.53 | 73.66 | [-24.0, 13.5]
SP | holdout | 16 | R4 | expansion- | 43.8 | [32.9, 54.9] | 40.1 (16) | 15.4 | 9.9 | 18.05 | 32.96 | 26.53 | 73.66 | [-28.4, -5.9]
SP | holdout | 16 | R4 | edge+ | 48.2 | [37.0, 58.8] | 50.3 (16) | 15.4 | 5.54 | 18.05 | 32.96 | 26.53 | 73.66 | [-35.0, -8.6]
SP | holdout | 16 | R4 | anchor+ | 56.0 | [46.0, 66.3] | 65.1 (16) | 15.4 | 26.66 | 18.05 | 32.96 | 26.53 | 73.66 | [-14.2, 12.6]
SP | holdout | 16 | R4 | layout+ | 56.8 | [46.3, 67.7] | 62.9 (16) | 15.4 | 34.74 | 18.05 | 32.96 | 26.53 | 73.66 | [-9.4, 25.1]
SP | holdout | 16 | R5 | boundary- | 41.6 | [27.2, 56.5] | 39.0 (14) | 3.7 | 3.24 | 4.57 | 9.85 | 9.09 | 50.72 | [-16.6, 4.7]
SP | holdout | 16 | R5 | expansion+ | 50.3 | [44.3, 53.8] | 52.5 (14) | 3.7 | 9.85 | 4.57 | 9.85 | 9.09 | 50.72 | [-2.5, 4.7]
SP | holdout | 16 | R5 | edge+ | 64.3 | [52.7, 76.1] | 54.4 (14) | 3.7 | 9.97 | 4.57 | 9.85 | 9.09 | 50.72 | [-9.1, 12.5]
SP | holdout | 16 | R5 | anchor+ | 59.2 | [48.2, 70.5] | 63.2 (14) | 3.7 | 11.97 | 4.57 | 9.85 | 9.09 | 50.72 | [-8.4, 12.9]
SP | holdout | 16 | R5 | layout+ | 49.7 | [42.6, 53.8] | 52.3 (14) | 3.7 | 9.85 | 4.57 | 9.85 | 9.09 | 50.72 | [-2.5, 4.7]
ED | holdout | 13 | R3 | boundary+ | 53.4 | [35.4, 70.6] | 72.0 (9) | 47.1 | 60.11 | 63.42 | 67.94 | 68.38 | 92.06 | [-21.6, 3.3]
ED | holdout | 13 | R3 | expansion- | 53.8 | [37.6, 69.7] | 48.3 (9) | 47.1 | 43.68 | 63.42 | 67.94 | 68.38 | 92.06 | [-40.5, -9.4]
ED | holdout | 13 | R3 | edge+ | 59.0 | [44.0, 73.2] | 34.2 (9) | 47.1 | 53.05 | 63.42 | 67.94 | 68.38 | 92.06 | [-28.8, -2.9]
ED | holdout | 13 | R3 | anchor- | 52.1 | [40.7, 65.0] | 15.5 (9) | 47.1 | 38.32 | 63.42 | 67.94 | 68.38 | 92.06 | [-43.9, -14.3]
ED | holdout | 13 | R3 | layout+ | 39.0 | [22.2, 55.7] | 65.8 (9) | 47.1 | 57.89 | 63.42 | 67.94 | 68.38 | 92.06 | [-25.6, 5.3]
ED | holdout | 13 | R4 | boundary+ | 62.7 | [53.5, 71.6] | 65.5 (13) | 22.1 | 19.81 | 24.53 | 36.13 | 40.75 | 83.14 | [-40.0, -2.0]
ED | holdout | 13 | R4 | expansion+ | 64.6 | [54.3, 73.6] | 62.1 (13) | 22.1 | 16.93 | 24.53 | 36.13 | 40.75 | 83.14 | [-41.9, -6.8]
ED | holdout | 13 | R4 | edge- | 53.4 | [38.8, 68.1] | 54.9 (13) | 22.1 | 32.09 | 24.53 | 36.13 | 40.75 | 83.14 | [-32.5, 13.1]
ED | holdout | 13 | R4 | anchor+ | 54.5 | [43.8, 65.8] | 74.9 (13) | 22.1 | 35.67 | 24.53 | 36.13 | 40.75 | 83.14 | [-22.2, 12.0]
ED | holdout | 13 | R4 | layout+ | 63.8 | [52.2, 74.3] | 66.8 (13) | 22.1 | 22.75 | 24.53 | 36.13 | 40.75 | 83.14 | [-36.8, 0.2]
ED | holdout | 13 | R5 | boundary+ | 58.5 | [47.0, 69.5] | 57.3 (13) | 5.2 | 8.54 | 6.28 | 13.32 | 11.04 | 64.13 | [-15.8, 9.0]
ED | holdout | 13 | R5 | expansion+ | 60.9 | [52.1, 67.9] | 58.5 (13) | 5.2 | 9.14 | 6.28 | 13.32 | 11.04 | 64.13 | [-16.3, 11.0]
ED | holdout | 13 | R5 | edge- | 50.5 | [32.5, 69.1] | 49.8 (13) | 5.2 | 4.98 | 6.28 | 13.32 | 11.04 | 64.13 | [-19.4, 8.1]
ED | holdout | 13 | R5 | anchor- | 53.4 | [40.7, 64.4] | 46.7 (13) | 5.2 | 0.0 | 6.28 | 13.32 | 11.04 | 64.13 | [-22.1, -2.4]
ED | holdout | 13 | R5 | layout+ | 59.0 | [50.2, 66.2] | 61.0 (13) | 5.2 | 9.14 | 6.28 | 13.32 | 11.04 | 64.13 | [-16.3, 11.0]

### transfer

Map | Split | N | Ring | Rule | Nearest | 95% | Hit AUC (n) | Hits | Pick | Random | First | Current | Best | Δ vs current 95%
--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---
WE | transfer | 73 | R3 | boundary+ | 59.7 | [53.5, 65.8] | 66.0 (55) | 45.7 | 58.44 | 56.47 | 66.83 | 67.71 | 93.05 | [-15.1, -3.7]
WE | transfer | 73 | R3 | expansion+ | 60.6 | [55.7, 65.2] | 64.2 (55) | 45.7 | 65.27 | 56.47 | 66.83 | 67.71 | 93.05 | [-7.5, 2.5]
WE | transfer | 73 | R3 | edge+ | 64.8 | [59.1, 70.5] | 20.5 (55) | 45.7 | 43.93 | 56.47 | 66.83 | 67.71 | 93.05 | [-30.7, -16.9]
WE | transfer | 73 | R3 | anchor- | 48.9 | [42.9, 54.9] | 12.7 (55) | 45.7 | 31.58 | 56.47 | 66.83 | 67.71 | 93.05 | [-43.9, -28.1]
WE | transfer | 73 | R3 | layout+ | 57.2 | [50.8, 64.1] | 63.4 (55) | 45.7 | 62.32 | 56.47 | 66.83 | 67.71 | 93.05 | [-11.4, 0.5]
WE | transfer | 73 | R4 | boundary+ | 61.2 | [54.9, 67.6] | 59.0 (73) | 13.0 | 18.89 | 15.82 | 25.61 | 28.52 | 76.52 | [-16.3, -2.6]
WE | transfer | 73 | R4 | expansion+ | 56.7 | [51.0, 62.5] | 59.0 (73) | 13.0 | 26.11 | 15.82 | 25.61 | 28.52 | 76.52 | [-8.6, 3.8]
WE | transfer | 73 | R4 | edge+ | 45.1 | [38.8, 51.5] | 46.9 (73) | 13.0 | 12.44 | 15.82 | 25.61 | 28.52 | 76.52 | [-21.9, -10.4]
WE | transfer | 73 | R4 | anchor+ | 60.8 | [55.5, 66.1] | 67.3 (73) | 13.0 | 28.12 | 15.82 | 25.61 | 28.52 | 76.52 | [-5.9, 5.2]
WE | transfer | 73 | R4 | layout+ | 60.9 | [55.6, 66.3] | 61.2 (73) | 13.0 | 25.48 | 15.82 | 25.61 | 28.52 | 76.52 | [-9.0, 3.1]
WE | transfer | 73 | R5 | boundary- | 39.4 | [33.8, 45.0] | 40.4 (66) | 2.9 | 1.06 | 3.69 | 7.12 | 8.63 | 54.89 | [-11.6, -3.9]
WE | transfer | 73 | R5 | expansion+ | 62.5 | [59.3, 65.4] | 62.0 (66) | 2.9 | 7.17 | 3.69 | 7.12 | 8.63 | 54.89 | [-6.7, 3.6]
WE | transfer | 73 | R5 | edge+ | 55.1 | [47.7, 62.5] | 48.2 (66) | 2.9 | 5.95 | 3.69 | 7.12 | 8.63 | 54.89 | [-7.9, 2.4]
WE | transfer | 73 | R5 | anchor+ | 65.8 | [60.2, 71.4] | 64.8 (66) | 2.9 | 9.94 | 3.69 | 7.12 | 8.63 | 54.89 | [-4.5, 7.2]
WE | transfer | 73 | R5 | layout+ | 62.6 | [59.5, 65.5] | 62.3 (66) | 2.9 | 7.17 | 3.69 | 7.12 | 8.63 | 54.89 | [-6.7, 3.6]
SP | transfer | 71 | R3 | boundary+ | 61.4 | [54.8, 68.1] | 60.9 (70) | 36.4 | 48.42 | 45.54 | 63.26 | 59.84 | 91.05 | [-19.9, -2.7]
SP | transfer | 71 | R3 | expansion- | 55.3 | [48.4, 62.5] | 43.7 (70) | 36.4 | 39.23 | 45.54 | 63.26 | 59.84 | 91.05 | [-28.2, -12.7]
SP | transfer | 71 | R3 | edge+ | 74.3 | [68.3, 79.6] | 48.8 (70) | 36.4 | 39.15 | 45.54 | 63.26 | 59.84 | 91.05 | [-29.0, -12.0]
SP | transfer | 71 | R3 | anchor+ | 50.9 | [44.0, 58.0] | 71.0 (70) | 36.4 | 57.5 | 45.54 | 63.26 | 59.84 | 91.05 | [-7.6, 3.0]
SP | transfer | 71 | R3 | layout+ | 58.1 | [51.3, 65.0] | 74.3 (70) | 36.4 | 56.07 | 45.54 | 63.26 | 59.84 | 91.05 | [-10.3, 2.8]
SP | transfer | 71 | R4 | boundary+ | 46.6 | [40.1, 52.9] | 51.1 (71) | 13.5 | 14.2 | 15.46 | 26.44 | 26.13 | 73.91 | [-19.1, -4.5]
SP | transfer | 71 | R4 | expansion- | 53.0 | [47.3, 59.0] | 49.3 (71) | 13.5 | 9.94 | 15.46 | 26.44 | 26.13 | 73.91 | [-23.2, -8.8]
SP | transfer | 71 | R4 | edge+ | 56.7 | [50.1, 63.2] | 52.5 (71) | 13.5 | 18.9 | 15.46 | 26.44 | 26.13 | 73.91 | [-15.0, 0.8]
SP | transfer | 71 | R4 | anchor+ | 48.5 | [41.8, 55.1] | 60.9 (71) | 13.5 | 24.37 | 15.46 | 26.44 | 26.13 | 73.91 | [-6.9, 3.7]
SP | transfer | 71 | R4 | layout+ | 47.0 | [41.4, 52.3] | 50.4 (71) | 13.5 | 21.41 | 15.46 | 26.44 | 26.13 | 73.91 | [-10.5, 1.3]
SP | transfer | 71 | R5 | boundary- | 50.3 | [43.7, 56.9] | 51.3 (63) | 3.1 | 3.21 | 3.82 | 8.86 | 9.8 | 48.32 | [-10.3, -3.0]
SP | transfer | 71 | R5 | expansion+ | 48.1 | [44.1, 51.7] | 49.6 (63) | 3.1 | 9.01 | 3.82 | 8.86 | 9.8 | 48.32 | [-4.3, 3.0]
SP | transfer | 71 | R5 | edge+ | 54.4 | [47.2, 61.6] | 54.6 (63) | 3.1 | 4.32 | 3.82 | 8.86 | 9.8 | 48.32 | [-9.7, -0.7]
SP | transfer | 71 | R5 | anchor+ | 51.0 | [44.2, 57.7] | 52.1 (63) | 3.1 | 6.46 | 3.82 | 8.86 | 9.8 | 48.32 | [-7.2, 0.8]
SP | transfer | 71 | R5 | layout+ | 48.1 | [44.1, 51.7] | 49.6 (63) | 3.1 | 9.01 | 3.82 | 8.86 | 9.8 | 48.32 | [-4.3, 3.0]

### hand

Map | Split | N | Ring | Rule | Nearest | 95% | Hit AUC (n) | Hits | Pick | Random | First | Current | Best | Δ vs current 95%
--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---
WE | hand | 9 | R3 | boundary+ | 61.5 | [46.0, 76.4] | 50.2 (6) | 46.4 | 42.47 | 51.54 | 59.74 | 50.3 | 92.62 | [-19.8, 6.5]
WE | hand | 9 | R3 | expansion+ | 47.6 | [29.3, 64.5] | 70.6 (6) | 46.4 | 62.3 | 51.54 | 59.74 | 50.3 | 92.62 | [-4.8, 29.5]
WE | hand | 9 | R3 | edge+ | 61.0 | [37.2, 82.3] | 27.4 (6) | 46.4 | 43.46 | 51.54 | 59.74 | 50.3 | 92.62 | [-29.5, 15.1]
WE | hand | 9 | R3 | anchor- | 56.7 | [34.9, 76.9] | 19.3 (6) | 46.4 | 34.05 | 51.54 | 59.74 | 50.3 | 92.62 | [-34.6, -1.2]
WE | hand | 9 | R3 | layout+ | 33.8 | [15.2, 54.7] | 61.8 (6) | 46.4 | 54.49 | 51.54 | 59.74 | 50.3 | 92.62 | [-5.3, 15.5]
WE | hand | 9 | R4 | boundary+ | 53.2 | [37.9, 67.9] | 53.7 (9) | 12.8 | 3.81 | 14.97 | 25.37 | 21.95 | 74.96 | [-30.1, -6.4]
WE | hand | 9 | R4 | expansion+ | 52.8 | [35.5, 67.9] | 49.8 (9) | 12.8 | 22.09 | 14.97 | 25.37 | 21.95 | 74.96 | [-17.3, 20.1]
WE | hand | 9 | R4 | edge+ | 41.5 | [19.3, 64.9] | 36.4 (9) | 12.8 | 7.11 | 14.97 | 25.37 | 21.95 | 74.96 | [-32.3, 2.2]
WE | hand | 9 | R4 | anchor+ | 51.9 | [31.7, 71.9] | 61.2 (9) | 12.8 | 25.31 | 14.97 | 25.37 | 21.95 | 74.96 | [-2.6, 10.6]
WE | hand | 9 | R4 | layout+ | 59.5 | [40.8, 76.4] | 55.4 (9) | 12.8 | 22.09 | 14.97 | 25.37 | 21.95 | 74.96 | [-17.3, 20.1]
WE | hand | 9 | R5 | boundary- | 48.5 | [33.1, 64.2] | 47.8 (9) | 3.7 | 0.0 | 4.65 | 8.77 | 11.88 | 59.09 | [-29.2, 0.0]
WE | hand | 9 | R5 | expansion+ | 51.1 | [36.8, 63.3] | 51.9 (9) | 3.7 | 5.95 | 4.65 | 8.77 | 11.88 | 59.09 | [-26.7, 10.2]
WE | hand | 9 | R5 | edge+ | 39.5 | [17.9, 64.4] | 36.6 (9) | 3.7 | 15.76 | 4.65 | 8.77 | 11.88 | 59.09 | [-2.2, 13.4]
WE | hand | 9 | R5 | anchor+ | 46.9 | [28.6, 64.2] | 51.3 (9) | 3.7 | 8.33 | 4.65 | 8.77 | 11.88 | 59.09 | [-10.7, 1.7]
WE | hand | 9 | R5 | layout+ | 51.9 | [38.9, 63.6] | 52.5 (9) | 3.7 | 5.95 | 4.65 | 8.77 | 11.88 | 59.09 | [-26.7, 10.2]
SP | hand | 2 | R3 | boundary+ | 57.1 | — | 33.2 (2) | 40.5 | 13.75 | 44.98 | 66.76 | 66.92 | 89.12 | —
SP | hand | 2 | R3 | expansion- | 88.3 | — | 80.4 (2) | 40.5 | 62.69 | 44.98 | 66.76 | 66.92 | 89.12 | —
SP | hand | 2 | R3 | edge+ | 80.6 | — | 35.3 (2) | 40.5 | 36.5 | 44.98 | 66.76 | 66.92 | 89.12 | —
SP | hand | 2 | R3 | anchor+ | 71.4 | — | 86.9 (2) | 40.5 | 57.9 | 44.98 | 66.76 | 66.92 | 89.12 | —
SP | hand | 2 | R3 | layout+ | 54.1 | — | 68.7 (2) | 40.5 | 47.24 | 44.98 | 66.76 | 66.92 | 89.12 | —
SP | hand | 2 | R4 | boundary+ | 50.0 | — | 53.4 (2) | 17.0 | 0.0 | 20.77 | 64.91 | 70.17 | 92.21 | —
SP | hand | 2 | R4 | expansion- | 83.2 | — | 67.6 (2) | 17.0 | 20.38 | 20.77 | 64.91 | 70.17 | 92.21 | —
SP | hand | 2 | R4 | edge+ | 72.4 | — | 61.5 (2) | 17.0 | 3.46 | 20.77 | 64.91 | 70.17 | 92.21 | —
SP | hand | 2 | R4 | anchor+ | 67.3 | — | 95.8 (2) | 17.0 | 48.21 | 20.77 | 64.91 | 70.17 | 92.21 | —
SP | hand | 2 | R4 | layout+ | 46.9 | — | 59.3 (2) | 17.0 | 64.91 | 20.77 | 64.91 | 70.17 | 92.21 | —
SP | hand | 2 | R5 | boundary- | 28.6 | — | 25.7 (2) | 5.0 | 0.0 | 6.17 | 28.38 | 47.3 | 56.23 | —
SP | hand | 2 | R5 | expansion+ | 51.5 | — | 51.6 (2) | 5.0 | 28.38 | 6.17 | 28.38 | 47.3 | 56.23 | —
SP | hand | 2 | R5 | edge+ | 93.9 | — | 89.8 (2) | 5.0 | 21.54 | 6.17 | 28.38 | 47.3 | 56.23 | —
SP | hand | 2 | R5 | anchor+ | 67.3 | — | 74.5 (2) | 5.0 | 7.21 | 6.17 | 28.38 | 47.3 | 56.23 | —
SP | hand | 2 | R5 | layout+ | 51.5 | — | 51.6 (2) | 5.0 | 28.38 | 6.17 | 28.38 | 47.3 | 56.23 | —
ED | hand | 5 | R3 | boundary+ | 42.2 | — | 66.5 (3) | 48.0 | 53.57 | 67.24 | 76.86 | 74.34 | 93.95 | —
ED | hand | 5 | R3 | expansion- | 44.7 | — | 18.7 (3) | 48.0 | 40.95 | 67.24 | 76.86 | 74.34 | 93.95 | —
ED | hand | 5 | R3 | edge+ | 45.7 | — | 40.5 (3) | 48.0 | 60.78 | 67.24 | 76.86 | 74.34 | 93.95 | —
ED | hand | 5 | R3 | anchor- | 38.4 | — | 8.2 (3) | 48.0 | 41.84 | 67.24 | 76.86 | 74.34 | 93.95 | —
ED | hand | 5 | R3 | layout+ | 56.9 | — | 61.8 (3) | 48.0 | 62.39 | 67.24 | 76.86 | 74.34 | 93.95 | —
ED | hand | 5 | R4 | boundary+ | 60.4 | — | 52.9 (5) | 21.6 | 9.28 | 25.6 | 46.07 | 37.15 | 81.55 | —
ED | hand | 5 | R4 | expansion+ | 63.5 | — | 58.7 (5) | 21.6 | 17.15 | 25.6 | 46.07 | 37.15 | 81.55 | —
ED | hand | 5 | R4 | edge- | 71.4 | — | 57.9 (5) | 21.6 | 11.74 | 25.6 | 46.07 | 37.15 | 81.55 | —
ED | hand | 5 | R4 | anchor+ | 61.6 | — | 73.0 (5) | 21.6 | 40.89 | 25.6 | 46.07 | 37.15 | 81.55 | —
ED | hand | 5 | R4 | layout+ | 61.2 | — | 65.1 (5) | 21.6 | 22.44 | 25.6 | 46.07 | 37.15 | 81.55 | —
ED | hand | 5 | R5 | boundary+ | 72.9 | — | 65.0 (5) | 6.2 | 0.8 | 7.6 | 27.68 | 6.34 | 65.65 | —
ED | hand | 5 | R5 | expansion+ | 62.7 | — | 62.8 (5) | 6.2 | 29.32 | 7.6 | 27.68 | 6.34 | 65.65 | —
ED | hand | 5 | R5 | edge- | 61.6 | — | 54.4 (5) | 6.2 | 1.5 | 7.6 | 27.68 | 6.34 | 65.65 | —
ED | hand | 5 | R5 | anchor- | 42.4 | — | 38.0 (5) | 6.2 | 0.0 | 7.6 | 27.68 | 6.34 | 65.65 | —
ED | hand | 5 | R5 | layout+ | 65.1 | — | 68.1 (5) | 6.2 | 29.99 | 7.6 | 27.68 | 6.34 | 65.65 | —
