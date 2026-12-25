# Could we recognize an exceptional match at R2?

**Neither opening-only test would have flagged the live World's Edge case.** Its updated mean actual-ring coverage (94.10%) exceeded all 93 WE archive replays. Three of 193 across maps did better. Its R2-only mean (89.63%) was beaten by one WE and five total. These are comparisons with frozen historical replays, not an all-time live leaderboard. A separate hand replay reached 96.81% updated on Storm Point.

[Map, ring, season and competition splits](opening-flag.csv) · [Replay calculation](opening_flag.py)

## 1. Opening geometry

On the 1355 panel R2 used 92.67% of available displacement, leaving about 15 px. The R1 and R2 centers were 0.396 and 0.975 of their respective radii from map midpoint. The angle between midpoint→R1 and R1→R2 was about 114° (cosine −0.404). R2 therefore barely contained the midpoint. But an edge start alone was common (178/193); updated coverage averaged 66.33% vs 67.76% otherwise.

The primary opening-only path covered 97.44%, 93.55%, 77.91% of R3–5. The updated calls covered 97.44%, 93.76%, 91.11%. The latter used actual prior reveals. Coverage is intersection divided by actual area; means weight rings equally. It is not IoU or a probability.

## 2. Three consecutive edges (retrospective only)

Each move into R2, R3 and R4 used ≥90% of the radius difference in 65/193 games (25/93 WE, 38/87 SP, 2/13 ED). Live same-frame values were 92.7%, 93.4%, 96.3%; R5 was about 88%, near the boundary. The first three also clear 90% comparing successive reveals instead of remeasuring parents.

| Validation coverage | Three edges | Other 128 |
|---|---:|---:|
| R2-only chain mean |51.7%|42.3%|
| Updated R3 |84.6%|75.5%|
| Updated R4 |64.4%|58.0%|
| Updated R5 |67.3%|57.2%|
| Updated ≥90% on every ring |3/65|0/128|

Opening-only mean difference +9.4 points [3.7,15.4]. The streak is known only at R4 and partly defines the outcomes being evaluated. Only R5 is still ahead then. Association, not a causal explanation. No R2-only archive path reached 90% on every ring.

## 3. Similar openings

Case-relative absolute tolerances on the four features above: 0.05, 0.15, 0.25 and 0.25 (cosine), ignoring rotation. Exploratory, chosen after seeing the case. Three matches in Public S30 reference (2 split 1, 1 split 2), none in development, one validation match (SP ALGS Playoffs, 89.90% opening mean), two hand matches (WE, 41.50% opening mean). None of these six repeated the three-edge streak. No direct WE validation analogue.

## 4. Would a pre-reveal flag work?

For each map, standardize the four opening features using Public S31 split 1 development only (177 total). Flag if the nearest 20 development openings by Euclidean distance had a higher rate of all three predicted centers within half the actual radius than that map overall. No location labels or later rings from the query. The case had 0/20 vs 1/59 on WE. A secondary check using mean coverage instead of hits also missed (35.5% vs 44.0%).

| R2-only mean coverage | Flagged | Not flagged |
|---|---:|---:|
| WE |52.2% (33)|42.3% (60)|
| SP |45.0% (42)|46.9% (45)|
| ED |42.7% (5)|38.6% (8)|
| Public S31 split 2 |49.5% (21)|38.7% (28)|
| ALGS S30 |47.2% (59)|45.6% (85)|
| Archive |47.8% (80)|43.9% (113)|

Overall difference +3.9 points [−1.7,9.8]. Flagged vs rest R3/R4/R5: 77.9/47.1/18.4% vs 79.1/38.8/13.7%. Just 4/80 vs 4/113 complete half-radius hits. It caught only one of three updated ≥90%-every-ring cases. The secondary mean flag gave +2.4 points [−3.0,8.0]. Neither supports calling a match high confidence.

## Audit notes

Separate live case, Public S30 geometry only, development, validation (Public S31 split 2 plus ALGS S30 Y6 split 2 PL and Playoffs), and hand. Previously studied validation, not fresh confirmation. No ED ALGS. Season and mode confounded. Frozen Hybrid 2 on WE/SP, Terrain V4 on ED. Six cached path hashes verified. Updated results require all three saved calls (193 validation and 14 hand); development supplies only opening forecasts. No generation, model edits or tuning. Intervals: unadjusted bootstrap of match means within comparison arms, 5,000 draws seed 701. Sparse groups and case selection limit generalization.

CSV geometry rows count matches and streaks, value 1/0 indicates membership/complement. Chain half_hits and coverage90 require all three rings; beats_live compares equal-weight mean against the corresponding live mean. Rows overlap; do not sum across reports. Run with private replay data and local case locks from project root; only aggregates published.
