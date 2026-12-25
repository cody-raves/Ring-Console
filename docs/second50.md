# Second-stage selection: 50 → 10 → 3 → one nested path

**Keep the frozen forward models.** All 209 final sequences nested inside R2 and each successive parent, but the new selector averaged 33.58% overlap on 193 archive openings, versus 34.59% for the first path on the same shortlist and 36.65% for the frozen forecasts. No map showed a clear first-pick gain. Hand captures averaged 31.04% vs 36.21% frozen. No deployment.

## What survived?

A hit requires **one path** with all three predicted centers inside the corresponding actual rings. The prior [per-ring shortlist coverage](selection50.md) allowed different paths for each target, so those percentages are not whole-path rates.

Archive openings with a hit | 50 | 10 | 3 | 1
---|---:|---:|---:|---:
Same list, original order | 110 | 69 | 45 | 25
New selection | 110 | 71 | 43 | 28

83 of 193 openings had no such hit in the chosen 50. Among the 110 with a hit, the first cut lost 39, then 28 and 15. The 50→10 cut lost the most in absolute terms, not relative to how many candidates it removed. It lost only nine hits on World's Edge but 25 on Storm Point and five on E-District. Selecting a better initial list and preserving alternatives both merit testing. The new first choice got three more center hits than the same list's first path, yet worse average overlap; these are different measures.

## Design and locks

- No new generation or shortlist tuning. The [previous search](selection50.md) produced three top-50 lists per opening, one for each target. Each contains indices into the same complete path pool. Each proposed rule uses exactly one intact list, never a union, splice or refill. Replayed locked shortlist rules on development; verified original shortlist file hashes on validation. Only R1/R2 observed from the match.
- Three independent map searches × six concurrent tracks × 50 generations × 24 proposals = **21,600 development evaluations**, not necessarily unique. Each proposal chooses a list and three stage-specific linear scores. Greedily keep 10 then 3, adding a positive bonus for distance from already retained paths within that cut (minimum across retained alternatives of mean R3–R5 center displacement normalized by available radius gap to R2). Final cut uses score only. No hard minimum spacing. Checked all six finalists for subset sizes, distinct indices, and containment of final R3 through R5.
- All tracks use the original position, joint and stage support. Extras: diversity (dispersion, R5 distance, neighbor spacing), mountain (free area and validity), density (historical center concentration), reverse (opening fit), triangle (travel and directional cosines), combined (all). Keep six elites; cross and perturb 18 rules, inject six fresh ones. Seed 641 + 100 × map index (WE, SP, ED) + zero-based track index. Maximize development mean final disk IoU equally across three stages. No shortlist coverage reward.
- Development winners: World's Edge (WE) triangle, R3 list; Storm Point (SP) combined, R3 list; E-District (ED) combined, R4 list. No post-validation switching. 379 S30 Public reference paths, 177 S31S1 development openings reused from stage one. Separate 49 later Public (holdout), 144 ALGS (transfer), and 16 complete hand openings. Reused historical validation, not fresh blind data. ED has 13 archive matches and no independent invalid mask.
- Rule lock SHA-256: `37c808bde83f8a70ed65358d6c663fbfa0c70444f4e25b58fc69a77f3dc20b32`. Cut manifest: `9c2ec341d855370217e2fedf656c0edb02e88ba4253fa53a68ebdb0b8d66e973`. All 900 track-generation counts and development maxima checked.

## Reading the tables

First = first complete path in the selected source list. Previous = [joint hotspot path](opening-joint.md). Frozen = Hybrid2 on WE/SP and Terrain v4 on ED, recursively forecast from R1/R2. Selected = development winner. Scores are mean circle intersection over union (%); deltas are selected minus comparator in points. Paired percentile intervals resample whole matches 5,000 times (seed 515), omitted below six matches. Not adjusted for repeated testing. Hit columns count openings; ceilings use the best remaining path by mean overlap **after reveal**. Finalist tables are diagnostic and may use different source lists.

## Archive

Group | n | First | Previous | Frozen | Selected | Δ first | Δ previous | Δ frozen
--- | --- | --- | --- | --- | --- | --- | --- | ---
All | 193 | 34.59 | 33.79 | 36.65 | 33.58 | -1.01 [-2.79, +0.71] | -0.20 [-2.29, +1.83] | -3.06 [-5.74, -0.49]
WE | 93 | 35.36 | 33.71 | 36.96 | 34.15 | -1.21 [-4.13, +1.64] | +0.44 [-2.76, +3.57] | -2.81 [-6.48, +0.64]
SP | 87 | 34.21 | 33.46 | 37.11 | 32.97 | -1.24 [-3.42, +0.68] | -0.49 [-3.38, +2.11] | -4.14 [-8.36, +0.06]
ED | 13 | 31.57 | 36.53 | 31.25 | 33.62 | +2.05 [-3.15, +9.63] | -2.91 [-10.87, +5.14] | +2.37 [-5.78, +11.29]
holdout | 49 | 35.26 | 34.32 | 34.60 | 33.80 | -1.46 [-4.92, +1.93] | -0.52 [-5.31, +3.94] | -0.80 [-5.70, +4.14]
transfer | 144 | 34.36 | 33.61 | 37.34 | 33.51 | -0.85 [-2.81, +1.15] | -0.10 [-2.44, +2.19] | -3.83 [-7.03, -0.57]

Group | Hit 50 | 10 | 3 | 1 | Ceiling 50 | 10 | 3 | 1
--- | --- | --- | --- | --- | --- | --- | --- | ---
All | 110 | 71 | 43 | 28 | 54.88 | 46.77 | 41.18 | 33.58
WE | 48 | 39 | 23 | 13 | 53.25 | 47.44 | 42.09 | 34.15
SP | 53 | 28 | 17 | 14 | 55.28 | 45.85 | 39.77 | 32.97
ED | 9 | 4 | 3 | 1 | 63.80 | 48.16 | 44.18 | 33.62

Group | diversity | mountain | density | reverse | triangle | combined
--- | --- | --- | --- | --- | --- | ---
All | 33.57 | 32.83 | 32.93 | 33.07 | 33.60 | 34.03
WE | 33.52 | 33.93 | 32.88 | 34.55 | 34.15 | 35.09
SP | 33.99 | 31.09 | 32.41 | 31.22 | 33.15 | 32.97
ED | 31.07 | 36.68 | 36.78 | 34.90 | 32.62 | 33.62

Group | R3 previous / selected | R4 previous / selected | R5 previous / selected
--- | --- | --- | ---
All | 64.43 / 64.62 | 27.46 / 27.05 | 9.48 / 9.07
WE | 65.30 / 65.83 | 25.98 / 26.91 | 9.85 / 9.72
SP | 62.43 / 62.66 | 28.89 / 27.79 | 9.06 / 8.46
ED | 71.48 / 69.13 | 28.40 / 23.17 | 9.70 / 8.57

## Hand checks

Group | n | First | Previous | Frozen | Selected | Δ first | Δ previous | Δ frozen
--- | --- | --- | --- | --- | --- | --- | --- | ---
All | 16 | 34.41 | 31.98 | 36.21 | 31.04 | -3.38 [-7.62, +0.66] | -0.94 [-5.57, +3.24] | -5.17 [-13.76, +3.29]
WE | 9 | 29.03 | 26.59 | 29.36 | 25.44 | -3.60 [-9.73, +1.78] | -1.15 [-8.32, +4.57] | -3.92 [-11.60, +3.67]
SP | 2 | 53.35 | 52.04 | 68.60 | 42.34 | -11.01 | -9.70 | -26.26
ED | 5 | 36.53 | 33.66 | 35.58 | 36.59 | +0.07 | +2.94 | +1.02

Group | Hit 50 | 10 | 3 | 1 | Ceiling 50 | 10 | 3 | 1
--- | --- | --- | --- | --- | --- | --- | --- | ---
All | 9 | 5 | 3 | 2 | 49.83 | 42.15 | 37.65 | 31.04
WE | 3 | 2 | 2 | 1 | 40.01 | 32.70 | 30.81 | 25.44
SP | 2 | 1 | 1 | 1 | 65.32 | 59.42 | 48.23 | 42.34
ED | 4 | 2 | 0 | 0 | 61.31 | 52.25 | 45.72 | 36.59

Group | diversity | mountain | density | reverse | triangle | combined
--- | --- | --- | --- | --- | --- | ---
All | 32.52 | 32.62 | 28.99 | 30.44 | 30.98 | 31.38
WE | 28.98 | 24.77 | 23.66 | 27.03 | 25.44 | 26.04
SP | 52.04 | 51.63 | 32.26 | 26.83 | 42.11 | 42.34
ED | 31.08 | 39.15 | 37.26 | 38.02 | 36.50 | 36.59

Group | R3 previous / selected | R4 previous / selected | R5 previous / selected
--- | --- | --- | ---
All | 57.35 / 60.76 | 30.35 / 26.47 | 8.23 / 5.87
WE | 48.68 / 54.87 | 23.65 / 18.58 | 7.43 / 2.86
SP | 64.10 / 58.93 | 68.51 / 45.79 | 23.51 / 22.30
ED | 70.26 / 72.11 | 27.15 / 32.96 | 3.56 / 4.71
