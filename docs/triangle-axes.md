# Does a rolling triangle axis improve selection?

**Not across the archive.** Rolling the first side of each triangle changed 86 of 193 picks versus raw confidence, adding six complete hits and losing nine. It also lost 1.01 percentage points of overlap against the fixed axis (paired 95% interval −2.31 to +0.26) and 1.12 against using the axis at R3 only (−2.65 to +0.26). Keep existing selectors.

[Map × source × ring selection](axes-pick.csv) · [Historical alignment by season and map](axes-obs.csv) · [Feature and selection functions](triangle_axes.py) · [Fixed-axis study](timmy-geometry.md)

## The chain

| Target movement | First side of rolling triangle | Most recent side |
|---|---|---|
| R2 → R3 | Map center → R1 | R1 → R2 |
| R3 → R4 | R1 → R2 | R2 → R3 |
| R4 → R5 | R2 → R3 | R3 → R4 |

Only R1 and R2 are observed for selection. Later vertices come from each proposed path, not the actual later rings. Consequently an R4 or R5 bonus can switch the entire path, including R3. Historical alignment instead uses actual centers to describe movement; it is not forecast accuracy.

## Validation: one frozen path per match

Each IoU is mean disk intersection over union in percent. A hit requires all three selected centers inside their respective actual disks. Deltas are percentage points versus raw shortlist confidence, before rounding.

| Selector | Hits | R3 | R4 | R5 | Mean | Delta |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 30 | 64.65 | 28.33 | 9.07 | 34.02 | — |
| Fixed axis | 29 | 65.48 | 28.05 | 8.47 | 34.00 | −0.02 |
| R3 feasibility alone | 31 | 65.41 | 28.61 | 9.31 | 34.44 | +0.43 |
| 1. R3 parallel only | 29 | 64.71 | 28.93 | 8.68 | 34.11 | +0.09 |
| 2. Rolling first side | 27 | 63.91 | 27.15 | 7.89 | 32.98 | −1.03 |
| 3. Rolling with decay | 28 | 64.32 | 27.60 | 8.26 | 33.39 | −0.62 |
| 4. R3 parallel + feasibility | 30 | 64.53 | 28.67 | 8.42 | 33.88 | −0.14 |
| 5. Independent map/ring rules | 30 | 64.56 | 26.50 | 9.52 | 33.52 | −0.49 |
| 6. Eliminate half | 30 | 65.40 | 27.55 | 8.64 | 33.86 | −0.15 |
| Diagnostic: most recent side | 31 | 64.95 | 27.83 | 9.14 | 33.98 | −0.04 |
| Diagnostic: repeat turn | 20 | 62.95 | 23.73 | 6.63 | 31.10 | −2.91 |
| Diagnostic: mirror turn | 24 | 64.24 | 26.98 | 7.52 | 32.91 | −1.10 |

Adding parallel alignment to feasibility cost one complete hit and 0.57 pp versus feasibility alone (−1.82 to +0.63). R3-only alignment's +0.09 pp interval spans −1.14 to +1.36. Existing benchmarks: current fallback 30 hits / 33.76%, hit-first 32 / 36.61%, repair 30 / 36.95%, separate recursive 35 / 36.65%. No new rule surpassed those strongest benchmarks.

## Which axis matters?

| Slice | n | Hits raw → rolling → recent | Rolling mean change pp | Recent mean change pp |
|---|---:|---:|---:|---:|
| World's Edge | 93 | 10 → 10 → 13 | −1.03 | −0.55 |
| Storm Point | 87 | 17 → 15 → 17 | −0.38 | +1.18 |
| E-District | 13 | 3 → 2 → 1 | −5.35 | −4.58 |
| Public S31 split 2 | 49 | 8 → 7 → 7 | −2.10 | −1.02 |
| ALGS S30 | 144 | 22 → 20 → 24 | −0.67 | +0.29 |
| Separate hand captures | 16 | 3 → 4 → 4 | −2.04 | +1.51 |

Storm Point recent-side alignment improved R3/R4/R5 from 60.15/26.21/9.67% to 62.76/26.97/9.84%. Mean change +1.18 pp (−0.92 to +3.54); ALGS +1.51 vs Public −0.25. On World's Edge it traded lower overlap for three additional complete hits. E-District has only 13 archive matches. These are exploratory differences.

## Does actual movement follow the chain?

Compare rolling alignment to the average after rotating the observed next step by 90°, 180° and 270° about its parent. Positive differences favor the real path. Same step lengths, not necessarily legal terrain. Values are score differences ×100, **not accuracy percentages**.

| Cohort | n | R3 | R4 | R5 |
|---|---:|---:|---:|---:|
| Public S30 split 1 | 121 | +11.61 | +0.79 | +1.72 |
| Public S30 split 2 | 258 | +10.22 | −1.98 | +1.18 |
| Public S31 split 1 | 177 | +5.57 | +7.52 | −1.98 |
| Public S31 split 2 | 49 | +9.66 | −0.79 | +5.54 |
| ALGS S30 | 144 | +8.81 | +5.00 | −2.94 |
| Archive | 193 | +9.03 | +3.53 | −0.79 |

The R3 axis is identical to fixed by construction. The later signal varies by cohort: archive R4 interval −1.51 to +8.43 and R5 −5.57 to +3.87. This does not demonstrate a stable recurrence.

## Protocol

Divide each displacement by available movement (parent minus child radius). Parallel score is negative absolute perpendicular displacement relative to the chosen axis, so both continuation and reversal qualify and short moves can score well. Repeat/mirror project displacement onto the direction obtained by applying the prior signed turn again or negating it. Undefined axes contribute zero.

Add 0.5 times each applicable term to within-list standard-deviation-scaled raw confidence. Decay weights are 0.5/0.25/0.125. Blend uses 0.5 each for R3 parallel and [R3 future space](future-space.md). Elimination keeps the best 25 by summed rolling alignment, stable ties, then picks highest raw confidence without changing the stored 50.

Development separately selected one of five geometry terms and a weight (0, ±0.25, ±0.75) per map and ring by target hit count, target IoU, then smallest absolute weight. Combine the three chosen terms to select one sequence. R3/R4/R5 choices: WE mirror −0.25 / off / mirror +0.75; SP fixed −0.75 / off / recent +0.25; ED recent +0.25 / rolling +0.75 / off.

765 complete matches. Public S30 reference and Public S31 split 1 development have descriptive tables only. Validation = Public S31 split 2 plus ALGS S30 Y6 split 2 (112 Pro League, 32 Playoffs); 16 hand captures separate. Rows overlap between map and population. No E-District ALGS or Broken Moon comparison. Season and source are confounded. Historical archive excluded from fitting but reused across studies, not prospective. Paired match percentile bootstrap, 5,000 draws, seed 700, NA below ten, no multiple-test adjustment.

Frozen 8,192 generation and 50 candidates unchanged. Candidate arrays checked; fixed and feasibility indices reproduced prior locks. Picks locked before scoring and rechecked on replay. Local manifest SHA-256: ea4848a2c6474a6e61e7d50edcaacd94631ba71f754ce31e3217ae657cf00616. Public release contains aggregate tables and scoring functions only.
