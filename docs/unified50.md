# One whole-sequence shortlist, four separate searches

**Better shortlists did not produce a better final forecast.** The unified 50 retained a three-ring hit in 173/193 archive openings (89.6%), versus 110/193 (57.0%) in the [prior experiment](second50.md). The gain persisted at 10 and 3. At one path the hit count fell to 24 vs 28 previously. Mean final circle overlap was 31.46%, below the frozen models at 36.65%. No production change.

## Where the gain disappeared

A hit means at least one surviving **single** path whose R3, R4 and R5 centers each land in their corresponding observed disk. Each cut only removes candidates. A hit is not a perfect reconstruction.

Stage | Prior archive hits | Unified archive hits | Unified hand hits
---|---:|---:|---:
50 | 110 | 173 | 16/16
10 | 71 | 104 | 7/16
3 | 43 | 61 | 6/16
1 | 28 | 24 | 3/16

The 50→10 cut lost the most openings (69); the last cut lost the greatest fraction of remaining hits (37/61). Average best available overlap at three was 44.28%, measured with hindsight. As a post-score diagnostic, taking the first path in the ordered three without final reranking gave 33.95% (WE 36.75%, SP 30.84%, ED 34.64%). The final reranker lost about 2.5 points against that simple choice. That comparison is exploratory, not a replacement chosen on validation.

ED improved numerically versus frozen forecasts in both samples, but the archive interval crosses zero and there are only five complete hand matches there. The selected 50 covered all 177 development openings; the lower archive rate illustrates why the split matters.

## Frozen generation and stage locks

- Same [opening-only simulator](opening-paths.md), fixed 8,192 proposals per opening from R1 and R2. Start from the hashed full candidate pools after the original R2 containment filter, not any earlier shortlist. Check nesting R2 through R5 for every candidate. No new coordinates, splicing, regeneration or use of later observed rings at inference.
- Reference: 379 S30 Public. Development: 177 S31S1 Public matches (59 WE, 64 SP, 54 ED). Comparison: 49 later Public and 144 ALGS, plus 16 hand openings separately. Same previously studied match-separated splits; not new prospective validation. No IDs or rounded opening pairs shared between roles within a map. Each downstream search used the previous locked winner on the same development set, not out-of-fold development predictions.
- Three maps × four stages × six concurrent tracks × 50 generations × 24 proposals = **86,400 development evaluations**, not necessarily unique. Retain six elites, cross and mutate 18 proposals and sample six fresh ones after the initial generation. Seed 811 + 100 × (4 × map index + stage index) + track index, zero-based in table order. Verified 3,600 track-generation logs, maxima, stage hashes, subset membership, counts and uniqueness. Chose winners by development objective only. Saved validation choices before scoring.
- Each track can use original joint and individual heatmap support. Diversity adds radial position and neighbor spacing; mountain adds mountain-free disk area and center validity; density adds reference center frequency; reverse adds opening fit; triangle adds normalized travel and directional cosines; combined includes all. No separate ED invalid-zone layer. Tracks search signed weights; track names are not isolated causal effects.
- **50:** maximize whole-path hit rate + 0.001 × best available mean IoU. Promote high scorers from distinct grid cells using R5, R4 or averaged normalized positions; fill with remaining high scores. **10:** maximize hit rate + 0.20 × average pairwise spread + 0.10 × best available mean IoU. **3:** maximize best available mean IoU + 0.05 × hit rate. **1:** maximize mean IoU. At 10 and 3, greedy selection rewards separation from already kept paths using mean distance across R3–R5, normalized by each target's center range inside R2. All objectives use development outcomes only.
- Rule manifest SHA-256: `47a4208cf21550df5ed526bb340746a96816deee664aec16f05e6fb06e4d96b3`. Evaluation pick manifest: `56492cd6fe57a0671d68f8f6cf3526e67b630a710df38ed78cf9eeeb5f253406`.

## Reading the tables

WE = World's Edge; SP = Storm Point; ED = E-District. Joint = original [joint hotspot](opening-joint.md). Frozen = Hybrid2 on WE/SP or Terrain v4 on ED rolling forward from the opening only. Prior = second-stage selection from separate lists. Scores are mean disk intersection over union (%) equally weighting R3–R5. Deltas in percentage points before rounding, paired 95% percentile intervals resampling matches 5,000 times (seed 550), suppressed below six matches. No adjustment for repeated testing. Hit counts are prior / unified. Ceilings are the best surviving single-path overlap in hindsight, not live accuracy.

## Archive

Group | n | Joint | Frozen | Prior | Unified | Δ prior | Δ frozen
--- | --- | --- | --- | --- | --- | --- | ---
All | 193 | 33.79 | 36.65 | 33.58 | 31.46 | -2.12 [-4.88, +0.56] | -5.18 [-7.90, -2.56]
WE | 93 | 33.71 | 36.96 | 34.15 | 32.00 | -2.15 [-6.71, +2.38] | -4.96 [-8.59, -1.61]
SP | 87 | 33.46 | 37.11 | 32.97 | 30.01 | -2.96 [-6.43, +0.60] | -7.10 [-11.50, -2.87]
ED | 13 | 36.53 | 31.25 | 33.62 | 37.33 | +3.71 [-6.34, +15.80] | +6.08 [-2.88, +15.76]
holdout | 49 | 34.32 | 34.60 | 33.80 | 33.33 | -0.47 [-6.23, +5.24] | -1.26 [-5.62, +3.18]
transfer | 144 | 33.61 | 37.34 | 33.51 | 30.83 | -2.68 [-5.83, +0.44] | -6.52 [-9.76, -3.22]

Group | Hits 50 | 10 | 3 | 1 | Ceiling 50 | 10 | 3 | 1
--- | --- | --- | --- | --- | --- | --- | --- | ---
All | 110 / 173 | 71 / 104 | 43 / 61 | 28 / 24 | 64.56 | 52.65 | 44.28 | 31.46
WE | 48 / 84 | 39 / 50 | 23 / 30 | 13 / 11 | 64.48 | 53.56 | 46.75 | 32.00
SP | 53 / 76 | 28 / 45 | 17 / 27 | 14 / 11 | 63.39 | 49.99 | 40.66 | 30.01
ED | 9 / 13 | 4 / 9 | 3 / 4 | 1 / 2 | 72.93 | 63.89 | 50.86 | 37.33

Group | R3 prior / unified | R4 prior / unified | R5 prior / unified
--- | --- | --- | ---
All | 64.62 / 62.89 | 27.05 / 24.15 | 9.07 / 7.34
WE | 65.83 / 66.45 | 26.91 / 22.51 | 9.72 / 7.06
SP | 62.66 / 57.96 | 27.79 / 24.88 | 8.46 / 7.19
ED | 69.13 / 70.47 | 23.17 / 31.10 | 8.57 / 10.42

### Archive finalists by cut

Coverage (%) at 50 and 10; hindsight best mean IoU at 3; final mean IoU at 1. Each finalist receives the locked preceding stage, not its own earlier cuts. No validation reselection.

Map | Keep | Locked | diversity | mountain | density | reverse | triangle | combined
--- | --- | --- | --- | --- | --- | --- | --- | ---
WE | 50 | combined | 94.62 | 97.85 | 91.40 | 88.17 | 94.62 | 90.32
WE | 10 | combined | 40.86 | 54.84 | 54.84 | 52.69 | 46.24 | 53.76
WE | 3 | mountain | 43.49 | 46.75 | 43.74 | 43.04 | 43.38 | 43.39
WE | 1 | mountain | 29.75 | 32.00 | 29.68 | 28.88 | 30.63 | 35.31
SP | 50 | mountain | 89.66 | 87.36 | 93.10 | 88.51 | 88.51 | 95.40
SP | 10 | combined | 52.87 | 47.13 | 41.38 | 51.72 | 58.62 | 51.72
SP | 3 | density | 38.06 | 39.97 | 40.66 | 40.45 | 39.57 | 39.67
SP | 1 | combined | 30.16 | 29.50 | 30.40 | 27.22 | 30.69 | 30.01
ED | 50 | combined | 92.31 | 100.00 | 92.31 | 100.00 | 100.00 | 100.00
ED | 10 | combined | 61.54 | 69.23 | 53.85 | 76.92 | 84.62 | 69.23
ED | 3 | mountain | 50.16 | 50.86 | 52.32 | 49.51 | 52.10 | 48.88
ED | 1 | combined | 38.41 | 36.49 | 45.02 | 34.19 | 34.31 | 37.33

## Hand checks

Group | n | Joint | Frozen | Prior | Unified | Δ prior | Δ frozen
--- | --- | --- | --- | --- | --- | --- | ---
All | 16 | 31.98 | 36.21 | 31.04 | 33.12 | +2.09 [-7.46, +13.03] | -3.09 [-17.43, +11.85]
WE | 9 | 26.59 | 29.36 | 25.44 | 27.28 | +1.84 [-7.33, +14.42] | -2.08 [-16.74, +17.24]
SP | 2 | 52.04 | 68.60 | 42.34 | 17.69 | -24.65 | -50.91
ED | 5 | 33.66 | 35.58 | 36.59 | 49.81 | +13.22 | +14.24

Group | Hits 50 | 10 | 3 | 1 | Ceiling 50 | 10 | 3 | 1
--- | --- | --- | --- | --- | --- | --- | --- | ---
All | 9 / 16 | 5 / 7 | 3 / 6 | 2 / 3 | 67.55 | 55.39 | 50.84 | 33.12
WE | 3 / 9 | 2 / 3 | 2 / 3 | 1 / 1 | 63.03 | 52.59 | 47.58 | 27.28
SP | 2 / 2 | 1 / 1 | 1 / 0 | 1 / 0 | 69.37 | 49.68 | 42.35 | 17.69
ED | 4 / 5 | 2 / 3 | 0 / 3 | 0 / 2 | 74.95 | 62.71 | 60.12 | 49.81

Group | R3 prior / unified | R4 prior / unified | R5 prior / unified
--- | --- | --- | ---
All | 60.76 / 58.60 | 26.47 / 27.94 | 5.87 / 12.82
WE | 54.87 / 52.24 | 18.58 / 19.25 | 2.86 / 10.33
SP | 58.93 / 52.01 | 45.79 / 1.06 | 22.30 / 0.00
ED | 72.11 / 72.67 | 32.96 / 54.34 | 4.71 / 22.43
