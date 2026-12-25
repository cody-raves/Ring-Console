# Raven-inspired ending elimination: a useful tendency is not a veto

**Keep existing selectors.** The frozen 50 contained a complete hit in 173/193 archive matches. After sector + gap filtering and empty-list fallback, only 123 retained one. The final choice hit 27 instead of 30. This tests our numerical interpretation of [Raven’s direction](https://youtu.be/CtKU9Zeb2VA?t=47) and [gap](https://youtu.be/CtKU9Zeb2VA?t=178) discussion, not his personal predictions. Thresholds are ours.

[All 1,044 score rows](raven-scores.csv) · [Observed exceptions](raven-exceptions.csv) · [Selection code](raven_rules.py) · [Frozen decision hashes](raven-lock.csv)

## Six tests

One path chosen using only R1–2 and the frozen candidates, before scoring. A hit means predicted center inside observed disk. Chain = all three hits on the same path. Counts below are chain hits, not overlap.

| Rule | WE /93 | SP /87 | ED /13 | Total /193 |
|---|---:|---:|---:|---:|
| Current |10|17|3|30|
| Raw top-50 rank |10|17|3|30|
| 1. Direction sector |12|16|3|31|
| 2. Gap distance |1|2|1|4|
| 3. Reverse terrain |4|5|2|11|
| 4. Zero-tag cluster |7|12|1|20|
| 5. Eliminate by sector and gap |11|13|3|27|
| 6. Combined after elimination |3|5|2|10|
| Same combined ranking without elimination |6|5|3|14|
| Range gate alone |10|15|3|28|
| Separate frozen recursive comparison |13|21|1|35|

Archive hits by ring, current → sector → elimination:

| Map | R3 | R4 | R5 | Chain mean IoU, current → elimination |
|---|---|---|---|---|
| World's Edge |90→91→91|48→46→43|11→13→12|34.52→34.93%|
| Storm Point |79→79→78|42→40→39|17→16→13|32.01→30.71%|
| E-District |13→13→12|10→9→9|3→3→3|40.06→39.55%|

## How much does elimination cost?

| Map | Mean passing /50 | Empty lists | Chains available before → after | Losses vs random expected |
|---|---:|---:|---:|---:|
| WE |33.45|2|84→52|32 vs 15.76|
| SP |36.16|9|76→62|14 vs 8.23|
| ED |28.85|1|13→9|4 vs 3.52|

Only 126/193 actual R5 centers passed both tests. Before fallback 62 lists lost every complete hit; restoring all 50 on empty lists rescued 12. Of 50 losses left, the observed center failed angle alone 29 times, range alone 14, both 6, and neither once. This post-score check uses actual endpoints only for diagnosis. A proposed center can hit without coinciding with the observed center.

Elimination changed 46 raw picks, gaining one chain and losing four. The other lost opportunities were not raw winners. Random expectation sums the chance of zero hits when drawing the same number of survivors uniformly without replacement per game (50 on fallback), restricted to lists that had a hit. This measures opportunity loss, not random top-one accuracy; simultaneous removal of nearby paths can wipe out an entire cluster.

## Replication by population

| Cohort | n | Current | Sector | Eliminate | Combined | Opportunities lost / available |
|---|---:|---:|---:|---:|---:|---:|
| Public S31 split 1 development |177|54|46|41|19|49/177|
| Public S31 split 2 |49|8|9|8|3|14/47|
| ALGS S30 Y6 split 2 |144|22|22|19|7|36/126|
| ↳ Pro League |112|15|17|15|4|27/95|
| ↳ Playoffs |32|7|5|4|3|9/31|
| Separate hand captures |16|3|3|2|0|8/16|

Sector gained three and lost two archive chains, but did not hold up on development. Public and ALGS are from different seasons. No ED ALGS. Archive = Public S31 split 2 plus ALGS; do not sum overlapping rows. Hand samples have no inferred season. Historical validation has been examined previously; this isn't prospective confirmation.

## Fixed definitions and audit

1. Keep R5 centers within ±45° of map midpoint→R1 bearing. Pick highest frozen raw score among survivors.
2. Opening gap = one minus center travel divided by radius difference. On each map only, use Public S30 splits 1/2 (WE 152, SP 130, ED 97 split 2 only) as reference, not scored shortlists. Group by reference gap quartiles. Pick R5 nearest the bin median radial distance from midpoint.
3. For each reverse step R5→4→3→2 compare mountain/off-map fraction in proposed parent vs same parent radius concentric on child, using 192 equal-area samples. Maximize average reduction. Mask proxy, not actual legal space.
4. Minimize mean distance to eight nearest zero-tag samples at R5. [Projection and tag caveats](spl-edge.md). This measures local density, not verified spawn eligibility.
5. Apply sector and require radius from map center within reference bin's 10th–90th percentiles. Rank survivors by raw score. Range-only control drops sector.
6. Same filter, minimizing equal rank sum across raw score, angular error, median distance error, terrain and cluster. Soft control uses that ranking without filtering. Average tied ranks; first minimum wins. Empty filters restore all paths.

Verified [prior pools](spl-fixed-lock.csv), match order, original evaluation candidates and raw winners. No regeneration, tuning or retraining. Current may use an external recursive fallback; experimental choices never use index 50. CSV also includes earlier zero, hitFirst, repair and tuned references where available. Mean IoU averages intersection over union across rings. Intervals: paired match bootstrap vs current, 3,000 draws seed 154, fractions, NA under 10, no multiple-test correction. Pass and hit-candidate counts precede fallback; lost_after_fallback includes rescue. Only aggregate data and rule code published.
