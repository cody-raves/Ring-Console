# Precision, new reveals and the limits of frozen choices

**The apparent ceiling depends on what counts as a hit.** A previous-center call already hits the next disk 100%, 90.7%, 93.8% of the time for R3/4/5. It is markedly worse at locating the center. For accurate whole paths the shortlist itself loses much of what the generator provides. No fitting, optimization, new generation or changes to the predictor.

## 1. Precision sensitivity

[One-step stress test](precision-noise.csv) · [Propagation from R2](precision-chain.csv) · [Historical neighbors](precision-neighbors.csv)

On the 1355-pixel map, perturb each of the last two observed centers independently along seeded uniform directions, then repeat with both directions reversed. Same matches and labels. One direction pair per case, not worst-case bounds. Original pair forecast at each actual reveal:

| Target | Hit status changed at 0.5 / 1 / 3 px | Mean forecast movement at 1 px | Rounded centers flip |
|---|---:|---:|---:|
| R3 |1.0 / 2.6 / 3.1%|4.59 px|1.0%|
| R4 |0.3 / 0.8 / 7.0%|2.51 px|0.5%|
| R5 |2.8 / 4.7 / 13.7%|2.20 px|2.6%|

One-step seeds 7281 + case index; radius stress separately adds 1 px to older and subtracts 1 from newer radius. Label-fragile = original prediction within 1 px of the hit boundary. Replayed 1,191 unperturbed calls to <0.001 px using bounding-box disk counts. For the frozen recursive model perturb only R1–2 by 1 px (seed 1072 + case index). Mean shifts 1.41/3.16/4.22 px; 6.5% of R5 outputs moved >10 px. Complete hit status flipped 1.04%, with zero net gain. Chain displacement is maximum across targets. This tests model sensitivity, not whether extra server coordinate precision encodes future pulls.

Nearest S30 same-map reference by joint center distance over all revealed rings: no archive opening had both centers within 10 px of that neighbor. At 25 px there were 28 pairs; none had disjoint R3 disks but [22 had disjoint R5 disks](selector.md). Only two R1–4 histories matched within 25 px. Neighbor CSV reports maximum per-center distance, and disjoint25 as fraction of all rows. Too little support to infer a deterministic limit from near duplicates.

## 2. Information from the next reveal

[R2-only versus refreshed](precision-reveal.csv) · [Intermediate R5 replay](precision-bridge.csv)

| R5 hit counts | R2 known | R3 known | R4 known |
|---|---:|---:|---:|
| World's Edge /93 |15|25|72|
| Storm Point /87 |21|35|69|
| E-District /13 |1|1|13|
| Public S31 split 2 /49 |8|14|43|
| ALGS S30 /144 |29|47|111|
| Archive /193 |37|61|154|

Same frozen hybrid2 (WE/SP) or terrain_v4 (ED), feeding earlier forecasts back until an actual reveal replaces them. R5 mean error 70.3→45.9→18.5 px; IoU 11.1→20.9→47.3%. R3 adds 12.4 percentage points of R5 hits [5.2,19.2], R4 adds 48.2 [39.9,56.5]. R4 hits rise 110→149 when R3 is revealed. Intermediate replay reproduced saved opening-only R5 calls. Gains reflect shorter extrapolation too, not a direct measurement of entropy.

## 3. Ambiguous ending regions

[Region counts](precision-regions.csv). In the same 50 candidates keep paths whose earlier proposed centers fall in the corresponding already revealed disks. Count occupied map-centered square cells one predicted target diameter wide. Mean R5 cells 18.49→15.86→5.19; paths 50→41.80→13.73; uniform survivor hit probability 6.32→7.72→22.61%. Cells depend on grid origin. These are sampled alternatives, not all feasible server outputs.

## 4. Disagreement

[Cluster vs recursive](precision-duel.csv). From R2 each hit 35 complete chains: 20 shared, 15 unique each, 143 neither. Perfect retrospective switching covers 50/193 (25.9%). When any pair of predicted centers differed by more than one recursive radius, cluster won 13 vs 10 hits in 85 games; otherwise 22 vs 25 in 108. Neither difference excludes zero. No switch trained.

## 5. Unobserved placement proxies

[Zero-tag diagnostics](precision-signals.csv). Compare hit vs miss within mixed lists, half for ties, equal match weight. At R5 shorter mean distance to eight zero-tag points wins 69.8% WE, 55.3% SP, 62.1% ED. Higher nearest sample elevation wins only 39.7%, 58.0%, 41.1%; flatter local samples 57.2%, 51.2%, 49.2%. No consistent height rule. [Tag meaning, projection and terrain confounds](spl-fixed.md) remain unresolved. These are associations, not selection accuracy.

## 6. Empirical coverage, not a universal ceiling

[Full pool vs top 50](precision-limits.csv) · [One-step calls](precision-step.csv) · [Stricter center tests](precision-strict.csv)

| One intact R3–5 path from R2, all three must pass | Eligible pool | Frozen 50 | Current pick | Recursive |
|---|---:|---:|---:|---:|
| Inside actual disks |193|173|30|35|
| Within half of each actual radius |188|67|2|8|
| Within quarter |95|6|0|4|
| ≥50% intersection over union on each |189|82|4|11|
| ≥80% intersection over union on each |33|1|0|0|

The pool and shortlist counts are hindsight coverage with a different possible winner per metric. Current can fall back outside the list; recursive is separate. At half radius the pool→shortlist change is WE 92→32, SP 83→28, ED 13→7. Public 49→23; ALGS 139→44. Development 172→100/177. Even perfect top-50 selection cannot recover discarded paths. The stricter measures are exploratory checks added after seeing the previous-center control.

| Next ring using actual prior | Stay hit | Frozen hit | Any of five | Stay → frozen within half radius | Stay → frozen mean IoU |
|---|---:|---:|---:|---:|---:|
| R3 |100%|96.9%|99.0%|22.8→78.2%|44.3→67.7%|
| R4 |90.7%|77.2%|93.3%|7.8→45.6%|33.5→47.8%|
| R5 |93.8%|79.8%|98.4%|9.8→40.9%|34.6→47.3%|

If child radius ≥ half parent radius and nesting holds, the parent center is necessarily inside the child: center travel ≤ parent radius minus child radius. Staying still uses predicted radius ratios 105/198 SP or 400/650 elsewhere for R3, then half. Any of five = retrospective union of original pair, frozen, triangle, GeoV1 and terrainFirst, excluding stay. Not a deployable accuracy. A full-disk hit measures safe-point coverage, not center precision. Report both and track retention at the shortlist stage.

## Protocol

[Diagnostic functions](precision_audit.py). Same [previously frozen data and model locks](selector.md). S30 Public reference 379; S31 split 1 development 177; reused validation archive 193 = 49 Public S31 split 2 + 144 ALGS S30 Y6 split 2 (112 PL, 32 Playoffs). No ED ALGS. Overlapping rows must not be summed. Hand separate: 36/29/16 one-step cases, 16 full R5 histories and 14 paired intermediate replays; per-frame measurements may differ. No missing forecasts imputed. Development has original replay and pool diagnostics only where appropriate, not validation-only challenger calls. Results are historical, not fresh confirmation; mode and season confounded.

Limits CSV uses counts; other rates are fractions. Low/high = unadjusted paired match bootstrap percentiles (95%, 3,000 draws seed 729, NA below ten); deltas perturbed minus base, revealed minus opening, after minus before, cluster minus recursive. Else first numeric outcome after n (exact, nonempty, pair, hit). Degenerate intervals do not imply certainty. Private match caches and map assets not included.
