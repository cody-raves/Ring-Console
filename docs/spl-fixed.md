# Can zero-tag SPL points select a complete ending?

**Keep the selectors unchanged.** Across 193 separate archive games, the current selector hit all three rings 30 times, the zero-tag path rule 26, reverse alone 11, equal combination 14 and endpoint plus reverse 20. A strong World's Edge result reversed in development. No new candidates, optimization or training.

[Ring and chain scores](spl-fixed-score.csv) · [Matched controls](spl-fixed-control.csv) · [Point profiles](spl-fixed-profile.csv) · [Rank bands](spl-fixed-bins.csv) · [Raven diagnostics](spl-fixed-coach.csv) · [Rules](spl_select.py) · [Local lock hashes](spl-fixed-lock.csv)

## 1. What distinguishes tag zero?

Same [build, assumed SPL decoding, projections and map controls](spl-edge.md) as before. Median local vertical range (world units, point and eight closest XY neighbors), number of points within 10 map pixels including self, and fraction touching the mountain mask at the point, zero vs nonzero:

| Map | Relief | Density | Blocked |
|---|---:|---:|---:|
| World's Edge |126 / 151|69 / 82|0.054% / 5.44%|
| Storm Point |134 / 165|74 / 86|0% / 4.33%|
| E-District |130 / 194|46 / 68|0.14% / 2.80%|

Zero points generally occupy less rugged, less densely sampled locations. These are sample heights, not verified ground heights. The tag's purpose is unknown.

## 2. Does that explain the signal?

Shuffle the zero label 99 times per map/split pool (seed 487), preserving its count within joint map-wide quartiles of altitude, relief, density and radial position plus binary blockage. Each shuffle uses a single map for all matches in that pool. For lists containing hits and misses, take the fraction of hit–miss pairs in which the hit is nearer, half for ties, then average by match. Archive R5:

| Map | Mixed lists | Real | Shuffled mean [central 95% of shuffles] | Actual center distance to real / shuffled zero (px, all matches) |
|---|---:|---:|---:|---:|
| WE |86/93|68.85%|53.99% [50.46,57.98]|2.49 / 4.45|
| SP |77/87|55.91%|50.79% [47.01,54.34]|7.53 / 4.67|
| ED |13/13|62.31%|50.67% [45.16,57.07]|4.03 / 4.37|

Measured terrain alone did not reproduce WE's signal under this control. Shuffling also breaks local clustering, so this is not causal evidence or a match confidence interval.

## 3. Can proximity select one path?

Archive hits, one intact path per match from R1–2. A hit puts the proposed center inside the observed disk. Chain requires all three. IoU is intersection over union averaged across rings and matches.

| Map | Current → zero path R3 / R4 / R5 | Chain | Mean IoU |
|---|---|---|---|
| WE |90→89 / 48→39 / 11→20|10→20|34.52→34.06%|
| SP |79→69 / 42→29 / 17→5|17→5|32.01→24.62%|
| ED |13→11 / 10→3 / 3→1|3→1|40.06→28.30%|

WE gained 19 chains and lost 9 (paired 95% bootstrap net 0 to +21.5 percentage points). Public S31 split 2: 2→4/20. ALGS S30: 8→16/73 (PL 5→11/60, Playoffs 3→5/13). **Public S31 split 1 development: 16→3/59.** Hand: 1→1/9. The archived hit-first selector achieved 16/93 and 37.73% IoU; repair achieved 14 and 38.65%.

R5 proximity alone hit R5 just 2/93 on WE. Post-score check: each candidate's R5 hit frequency by proximity rank was 2.15% at first, 11.95% across ranks 2–10, 7.31% at 11–25 and 2.62% at 26–50. The nearest point is not reliably best. These are descriptive bands, not a rule to pick second.

## 4. Why is Storm Point different?

Its zero points sit farther out than other points (median 452 vs 432 px; WE 394 vs 414; ED 363 vs 405) and lower (median Z 505 vs 753). Despite almost complete mask avoidance, observed SP R5 centers are **farther** from zero points than from matched shuffles, also in development (7.51 vs 4.63 px). The [earlier rotation control](spl-edge.md) found no SP proximity advantage either. A small relative ranking advantage within candidate lists does not establish absolute attraction to these points. Local point spacing, registration and historical revisions remain unresolved.

## 5. Reverse generation plus placement

For each candidate R3–5, use its proposed smaller center and parent radius to compute the [map-dependent reverse floor parameter m](spl-edge.md), using observed R2 then candidate parents. Rank absolute deviation of normalized travel from the distributed median sqrt((1+m)/2). No observed future center enters this decision. This tests median consistency, not full likelihood, rejection sampling or new generation.

| Archive chains | Current | All SPL | Zero path | Zero R5 only | Reverse | Combined | R5 + reverse |
|---|---:|---:|---:|---:|---:|---:|---:|
| WE |10|8|20|1|1|6|8|
| SP |17|3|5|10|9|8|10|
| ED |3|1|1|1|1|0|2|

All SPL and zero path minimize mean within-list nearest-distance rank over three rings; reverse averages its three ranks. Combinations sum ranks with equal weight (R5 + reverse uses only R5 for proximity). Average ties then first minimum in frozen order. No combination beats current on archive chains.

## Coach Raven: two separate retrospective checks

[Direction and edge reasoning at 0:47](https://youtu.be/CtKU9Zeb2VA?t=47), [gap reasoning at 2:58](https://youtu.be/CtKU9Zeb2VA?t=178). Based on captions, not cursor measurements. Our definitions, not claimed thresholds: compare map-center→R1 and map-center→target bearings. Gap = 1 minus R1→2 travel divided by radius difference. Outer = target at least 338.75 px from map center. R5 archive:

| Map | Same half-plane | Within 45° | Gap vs R5 radial distance (Spearman) | All earlier centers more central for outer R5 |
|---|---:|---:|---:|---:|
| WE |96.8%|71.0%|−0.61|31/50|
| SP |89.7%|80.5%|−0.53|42/59|
| ED |100%|69.2%|−0.74|5/7|

Wider gaps generally accompany more central endings. Nesting alone constrains bearings; these are associations, not incremental gains over geometry. The outer pattern has exceptions. R5 is a proxy, not the terminal point.

## Separation and limits

Verified existing frozen pool and shortlist hashes and evaluation path equality. Locked choices before scoring (True = development; False = evaluation including separately reported hand cases). Current may use the separate recursive fallback; challengers only see 50. Archived hitFirst, repair and tuned triangle picks are evaluation-only references. Paired percentile intervals vs current use 3,000 match resamples seed 427, NA below ten. No multiplicity correction. Validation was reused in earlier exploratory work, including the original tag observation; it is not fresh confirmation.

Raven diagnostics cover 765 histories including 379 Public S30 reference games, for which no unified selection lists were evaluated. Frozen tests: 177 Public S31 split 1 development; 193 archive (49 Public S31 split 2 and 144 ALGS S30 Y6 split 2); 16 hand separately. S-prefixed rows are Public. ALGS includes PL and Playoffs; archive includes ALGS and S31S2. Do not sum overlapping rows. No ED ALGS. Season and source are confounded. No private assets or match files included.
