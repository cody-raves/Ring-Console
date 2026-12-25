# Frozen shortlist: why the winner wins

**No promotion.** Clustering picked 35/193 complete sequences vs current 30, tying the separate recursive forecast. Its net five came from Pro League (+6), Playoffs (0) and Public (−1). The paired hit-rate difference of +2.59 percentage points has a 95% interval of −2.07 to +7.25. Mean overlap improved 2.53 points [0.88, 4.27] vs current but did not beat repair. The separate hand series regressed.

[Scores by ring, source and map](selector-scores.csv) · [Forensic slices](selector-audit.csv) · [Attribution](selector-factors.csv) · [Run and seed scores](selector-seeds.csv) · [Weights and progress](selector-weights.csv) · [Locks](selector-lock.csv) · [Audit code](selector_audit.py) · [Campaign](selector_campaign.py)

## Baseline and six forensic questions

The [8,192-draw generator](fingerprint-audit.md), eligible pools and 50 intact paths were not regenerated. Checked pool hashes, prior decision files, candidate equality and replay of the current selector. The independent recursive forecast at index 50 is not a candidate. Current uses a confidence fallback to it (3 archive games); raw is the same linear score without fallback. A hit puts a predicted center inside its observed disk. Chain requires all three on one path. Oracle picks prioritize that condition, then mean IoU, even if a miss would have higher IoU. This is hindsight only.

1. **Wins.** All 30 current archive wins were also first under raw. Their mean IoU was 58.5% WE, 57.4% SP and 61.1% ED. Compare with 31.7%, 25.2%, 33.7% on misses with a hit available. This descriptive split is conditioned on the result.
2. **Misses.** Of 163 failures, 20 had no complete hit (9 WE, 11 SP). For the other 143 the first hit ranked 13.34 on average for WE, 18.56 SP, 15.40 ED. Only 26 of these 143 had a hit at raw ranks 2–3. Even ten choices covered only 96/193 including the wins.
3. **Attribution.** On each match we decomposed raw winner score minus oracle score into 12 additive groups, verifying the sum. Direct agreement with the recursive forecast favored the raw winner over the oracle by 1.15, 0.88 and 0.59 score units on recoverable misses (different map scales). Deleting that group without refitting won 6 and lost 23 archive chains; development +3/−35. The joint and reconstruction groups retain their agreement interactions. A large contribution on mistakes is not a reason to remove the term.
4. **Geometry.** Tested midpoint bearing, R1→R2 continuation, perpendicular deviation, movement budget, turns and inward travel as proxies for shared coaching ideas, not claimed reproductions. The factors table compares each proxy used alone to raw; all other rows remove the named group. Positive gap means the raw choice scored higher on that quantity. Region means R2 quadrant. Scores include zero-tag nearest distance, sample height/relief (not verified ground), historical neighbors, mountain and validity proxies. A constant input cannot discriminate; ED lacks a comparable invalid-zone layer.
5. **Consistency.** Development, Public S31 split 2, ALGS S30 Y6 split 2 (PL and Playoffs), and hand results remain separate. Removing turn terms helped WE (+3/−0) but hurt SP (+0/−3) on archive. Public and ALGS seasons differ, so mode effects cannot be isolated. No ED ALGS.
6. **Ambiguity.** Match each opening to the same-map Public S30 reference minimizing joint Euclidean R1/R2 center distance. In 28 archive games both centers were within 25 map pixels of their neighbor (17 WE, 11 SP, 0 ED); 22 had disjoint R5 disks, so a single point could not hit both. In development it was 22/30. This is sensitivity to near matches, not identical input collisions, proof of randomness, or a numerical information ceiling. 173/193 is only the oracle limit of these lists.

## Locked results

| Archive | Complete hits | Top 3 / 5 / 10 | Mean IoU | Mean error, px |
|---|---:|---:|---:|---:|
| Current |30|—|33.76%|62.2|
| Raw |30|56 / 67 / 96|34.02%|61.8|
| Explainable |32|59 / 69 / 100|34.47%|59.9|
| Pair contrast |28|55 / 69 / 105|32.32%|68.9|
| Cluster |35|55 / 62 / 90|36.29%|56.6|
| Reverse |23|50 / 67 / 100|34.15%|61.9|
| Regional |27|55 / 72 / 100|34.83%|59.1|
| Hybrid |32|51 / 71 / 100|35.53%|58.7|
| Frozen hit-first |32|—|36.61%|57.7|
| Frozen repair |30|—|36.95%|57.5|
| Separate recursive |35|—|36.65%|56.9|

| Current → cluster | R3 | R4 | R5 | Chain |
|---|---|---|---|---|
| WE (93) |90→92|48→48|11→15|10→14|
| SP (87) |79→81|42→50|17→19|17→19|
| ED (13) |13→13|10→7|3→2|3→2|
| Archive |182→186|100→105|31→36|30→35|

Cluster gained 13 and lost 8. Public 8→7/49; ALGS 22→28/144 (PL 15→21/112, Playoffs 7→7/32); hand 3→2/16 and IoU 35.73→30.96%. Across five same-index seed ensembles, archive hits were 36, 35, 36, 31, 35. Seeds share data, not independent replications. The six new families did not reach 20% as full ensembles. Next test: prospective comparison of cluster vs recursive, especially on disagreements, without modifying either.

## Protocol and replay

Public S30 reference 379 (splits 1/2, no ED split 1); disjoint S31 split 1 development 177 (59/64/54 WE/SP/ED); locked evaluation 193 archive plus 16 hand. Reference supplies historical features; only development outcomes used for fitting. Development forensic checks preceded the campaign. Evaluation outcomes were joined for scores and historical consistency after ranking lock; this archive has informed prior research and is not a new blind sample. Intervals are paired match bootstrap, 3,000 resamples seed 497, fractions vs current, no multiple-comparison adjustment, NA below ten. Overlapping summaries are not additive.

Run evidence(h,p,F,w,xy,z,bank) on 1355-pixel coordinates, N×2 opening circles, N×50×3 proposed circles, zero-tag XY and Z, reference five-ring histories and frozen raw coefficients. F columns: three Gaussian recursive similarities (distance in proposed radii), mean, ranked joint and opening fit, their products with mean, R5 Gaussian density and mean distance, normalized R2 reach rank, three free ranks, validity mean, three history ranks, exponential fit, three stage support ranks, then three each travel, inward and continuation. Ranks here are within-list percentiles. D is pairwise R5 center distance in R5 radii. Private caches are required for exact replay.

Call features on development and evaluation separately, then campaign with development chain booleans, mean IoU and map index WE=1, SP=2, ED=3. Each family uses a different column set. Pair contrast maximizes games where average hit utility beats average miss utility (mean pair margin positive); others maximize hit count then mean IoU. Cluster uses R2-relative grid cells one R5 diameter across and ranks by cell mean with member utility for ties. Regional uses continuous R2 coordinates interacting with evidence. Reverse uses frozen opening fit and movement terms. Hybrid is exploratory; no term is assumed causal.

Six concurrent runner styles × five seeds × six families × three maps, 50 generations of 12 proposals, three retained elites. Equal average within-list ranks over 30 runs per family and map; stable ties by frozen order. No evaluation-based seed choice. Run suffixes are zero-based runner and seed indices; seed rows average six runners. Weights include exact seeds and objective checkpoints. Replayed all individual and family rankings from weights. Top-k means at least one hit in k; mean first rank excludes unavailable lists. Single-pick comparators have no rank curve. Only aggregate metrics, experimental coefficients and independent analysis code published. No production changes.
