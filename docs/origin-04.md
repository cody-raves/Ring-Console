# Origin 04 · Does local 3D terrain break a directional tie?

Next: [Origin 05 · preserving winners and testing reverse generation](origin-05.md).

**No improvement in the registered test.** The joint rule changed 13
of 275 calls, with one new ≥80% hit and one lost. This is a diagnostic
against a simple 2D baseline, **not** the deployed model's accuracy.
No predictor changed. No live or reserved blind matches were used.

## Plan before scoring

No fitting, promotion, live games or reserved blind tests. This reuses
historical cohorts already studied by the project. It tests a fixed
tie-breaker, not whether terrain is used in server code.

1. On the [matched map controls](origin-map-controls.md), compare authored
   ending sites with ordinary locations. Proceed to historical testing only
   if the combined score differs on at least 10% of all 401 pairs.
2. For R5 use only measured R1–R4 history, not a recursive prediction.
   Use the existing 64 directions, half the parent radius and 87.5% of
   available travel. Rank by the mean of 2D center, path and disk openness,
   then previous heading alignment, then lower index. Compare the first
   choice with the highest-ranked alternative at least 90° away. Require
   open centers, both disks at least 75% open, disk difference at most
   5 percentage points, path difference at most one of seven samples.
   Fix both before using 3D. Keep the original on ties or missing support.
3. Estimate center height from the median of nine nearest XY samples.
   Take 128 distinct nearest XYZ points. Require XY support within 256
   units, the 128th point within 2,000 and at least half of eligible
   segments supported. Score the mean of connected pair share, share
   accessible from the nearest point and one minus obstruction.
   Links require positive horizontal distance ≤256, rise ≤64 in absolute
   value and slope ≤0.5. For segments ≥256 horizontally, check all three
   interior quarter steps for a nearest XY sample within 96 units. Count
   a supported segment as obstructed if any sample exceeds the interpolated
   line by >64. These are proxies, not game collision or pathfinding.
4. Also report each component alone, relaxed limits (384, 96, 0.75 and
   obstruction >96), and a placebo scoring both locations rotated 90°
   while choosing between the original directions.
5. Primary: all-game mean IoU change on 133 E-District games, 19,999
   paired whole-game bootstrap draws, 95% interval, one-sided p ≤0.05.
   Require positive change there and on 142 tournament games, beating
   the rotated control, no net loss of first picks ≥80% IoU and positive
   relaxed change on each cohort. Other comparisons are descriptive.
   Seal calls before each historical round is revealed. Earlier rounds
   use only the 2D baseline to advance the archive, not for grading.

### Parallel exploratory check, added before historical scoring

On 240 of the same 401 map-only pairs the authored site was farther
from the nearest door or weapon-location marker (pooled XY distance).
This lead was selected after inspecting static map associations. On the
same historical candidate pairs, separately choose greater distance to
the nearest marker in this union, regardless of 3D support. Compare with
the same 90° rotation placebo and report by map. No threshold, no tuning,
no change to the primary test. These are authored locations, not active
loot or observations about players.

### Support diagnostic, added after map controls but before replay

The primary 3D measure separated 53/401 pairs (24 better at authored
sites, 29 worse); 348 lacked sufficient support. This passes the 10%
variation gate, but limits reach. Separately, test graph connectivity and
single-point access without requiring an obstruction estimate. Keep XY
and 128-point distance limits, fallback and candidate pairs unchanged.
Include a 90° rotation control for each. These are exploratory, not
replacements for the registered joint test.

### Exploratory diagnostic after the primary replay

The combined rule gained one hit and lost one. The full 64-direction
menu contained an 80% IoU option in 206/275 historical games, but the
two-site menu in just 36. Before examining the rest of the menu:

- Trace the loss of available winners through 2D openness, similar
  openness, angular separation and truncation to the two sites.
- Measure all 64 sites. At the heading closest to the observed R5
  direction, compare the score to all other headings ≥90° away with
  comparable 2D openness (same thresholds as above). Report the mean
  within-game percentile with half credit for ties; one vote per game.
  As a check compare also to the reflection across the incoming direction
  (nearest grid heading, ≥90° separation and same openness gates).
  This uses the measured direction for diagnosis, **not** prediction.
- Without any adjustment or pruning, separately report first-pick results
  for choosing the highest score among available directions, with 2D
  ordering to break ties and fallback when no site has support. Report
  availability. Test the same signals against a 90° rotation. No tuning
  or promotion based on these reused matches.

## Registered replay results

IoU = intersection divided by union of the predicted and measured disks.
Each game contributes one first choice, including unchanged fallbacks.
The main comparison had 268 pairs but only 27 with enough 3D evidence on
both sides. Six switches improved overlap and seven reduced it.

| Historical set | Pairs / supported / switches | 2D → joint mean IoU | ≥80% hits | Paired change, points (95% interval) |
|---|---:|---:|---:|---:|
| E-District (133) | 128 / 11 / 7 | 34.65 → 34.30% | 12 → 12 | −0.34 (−2.09 to +1.44) |
| Tournament (142) | 140 / 16 / 6 | 35.64 → 35.59% | 11 → 11 | −0.05 (−1.35 to +1.30) |

One-sided primary p=.658. World’s Edge (73) gained 0.73 points on
four switches, Storm Point (69) lost 0.87 on two. Neither gained a hit.
The small sample with full support limits what a negative result can
say about real obstructions. Reusing previously studied cohorts is
another limitation. Intervals resample games, not maps or tournaments.

| Change vs 2D in IoU points | ED | Tournament |
|---|---:|---:|
| Joint, relaxed thresholds | −0.31 | −0.44 |
| Rotated joint | −1.68 | −0.05 |
| Connectivity, full support | −0.34 | −0.11 |
| Access, full support | −0.34 | +0.05 |
| Lower obstruction, full support | −0.34 | −0.76 |
| Connectivity without obstruction gate / rotated | −3.91 / −7.40 | −7.42 / −5.38 |
| Access without obstruction gate / rotated | −4.23 / −5.27 | −8.05 / −5.40 |
| Door/weapon spacing / rotated | −1.71 / −4.78 | −5.83 / −2.68 |

Dropping the obstruction requirement supported 258 pairs. Choosing
better-connected sites then gave **15** hits; single-point access
gave **12**, versus **23** baseline. Switching just because the other
site is farther from doors and weapon locations also failed: ED +1 hit,
World's Edge −2, Storm Point −2 (mean changes −1.71, −3.27, −8.54 points).
These rules also often abandon continuation, so losses do not establish
that worse terrain is preferred.

## Exploratory: where did the other winners go?

Counts of games with **at least one** ≥80% IoU choice remaining,
not first picks. Keep the 2D baseline throughout. Criteria accumulate
on the alternatives in this order; attrition depends on the order.

| Available choices | ED | World's Edge | Storm Point | Total |
|---|---:|---:|---:|---:|
| All 64 directions | 97 | 57 | 52 | 206 |
| Open center and ≥75% open disk | 97 | 57 | 52 | 206 |
| Similar openness to baseline | 83 | 57 | 48 | 188 |
| Also at least 90° from baseline | 44 | 32 | 17 | 93 |
| Only baseline and best qualifying alternative | 19 | 9 | 8 | 36 |

For this diagnostic, most of the lost opportunity happened **before**
comparing 3D scores. Even perfect selection between these two would hit
only 36/275. This is not an audit of a production shortlist. The 64-way
fixed-distance menu itself has a retrospective ceiling of 206/275
(74.9% ≥80% hits, **not** a ceiling on mean IoU or on varying distance).

### Direct association check planned after the 64-way diagnostic

Use actual historical R3, R4 and R5 centers. For each, reflect the
observed displacement about the incoming heading through its parent.
Keep actual distance and radius, require defined headings, ≥90° between
the two directions and the same 2D openness criteria. Compare the same
terrain and spacing measures, higher preferred, half credit for ties.
Also report the same measures displaced 90° around the parent on the
common supported pairs. This is a retrospective association check, not
a call. Separate each round, no pooling across dependent stages. No
selector fitting, retuning or promotion.

## All-direction checks (exploratory)

For each signal, select the maximum with no filtering except its own
support rule. Percentile compares the measured bearing's nearest grid
direction to comparable alternatives at least 90° away; 50% is even.
Average within game first; include only games with a supported contrast.
Rotation can change which games have support. Reflected comparisons below
use grid headings, not exact positions. First-pick columns include all
275 games including fallback. Each slash separates real / rotated.

| Signal | Sites supported of 17,600 | Games with support | Percentile (games), real / rotated | Reflected win %, real / rotated (games) | ≥80% hits | Mean IoU % |
|---|---:|---:|---:|---:|---:|---:|
| Joint | 5,543 | 260 | 53.5 (50) / 51.1 (77) | 33.3 (12) / 66.7 (9) | 6 / 11 | 26.34 / 26.85 |
| Connectivity, full support | 5,543 | 260 | 60.9 (50) / 49.1 (77) | 50 (12) / 66.7 (9) | 7 / 10 | 26.77 / 26.75 |
| Access, full support | 5,543 | 260 | 55.6 (50) / 53.2 (77) | 33.3 (12) / 72.2 (9) | 6 / 11 | 26.10 / 27.07 |
| Lower obstruction | 5,543 | 260 | 50.5 (50) / 45.6 (77) | 50 (12) / 55.6 (9) | 6 / 11 | 25.37 / 27.45 |
| Connectivity, graph only | 17,223 | 275 | 51.7 (248) / 52.6 (248) | 53.1 (98) / 49.5 (97) | 6 / 12 | 27.13 / 27.53 |
| Access, graph only | 17,223 | 275 | 51.7 (248) / 54.3 (248) | 51.0 (98) / 53.6 (97) | 6 / 14 | 27.30 / 27.92 |
| Door/weapon spacing | 17,600 | 275 | 55.9 (253) / 52.9 (253) | 50 (100) / 50 (100) | 9 / 9 | 29.46 / 27.12 |

Connectivity's 60.9 percentile on the 50 fully supported comparisons
fell to 51.7 (game-bootstrap interval 47.2–56.2) without the obstruction
support gate: 46.5 ED vs 56.4 tournament. This is not a stable selector.
Only 66 games have a winning heading with full support, versus 206 for
graph availability. Unknown obstruction is not grounds to remove a site.

## Exact centers vs equal-turn alternatives (exploratory)

Actual site preferred / supported pairs; ties count half. **Not**
first-pick accuracy. Matching on openness uses centers, path and disk
samples at the measured child radius. For each signal, the control
comparison at right restricts to observations with both original and
rotated measurements available and reports original vs rotated wins.

| Round | Pairs | Joint | Lower obstruction | Connectivity | Access | Spacing | Connectivity vs rotated | Access vs rotated | Spacing vs rotated | Joint vs rotated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R3 | 19 | 2/2 | 2/2 | 14/19 | 12/19 | 12/19 | 13 vs 10 of 17 | 11 vs 10 of 17 | 12 vs 8 of 19 | 1 vs 0 of 1 |
| R4 | 79 | 4/9 | 5/9 | 37/75 | 34/75 | 45/79 | 35 vs 38 of 69 | 33 vs 43.5 of 69 | 45 vs 41 of 79 | 0 vs 1 of 1 |
| R5 | 99 | 4/12 | 3/12 | 42/93 | 43.5/93 | 51/99 | 39 vs 45 of 88 | 41.5 vs 41 of 88 | 51 vs 49 of 99 | 1 vs 1 of 3 |

The R3 connectivity result splits **7/12 ED and 7/7 tournament**.
Too few observations and many checks: replicate on different history
before trusting it. For R4 and R5, greater connectivity failed even
against a displaced graph. This is not evidence of an inverse rule.

## Parallel evidence and limits

- On static map geometry, perturbing XY by two pixels in four cardinal
  directions moved single-root access by ≥25 points at 213/723 sites
  versus 33/723 for whole-graph connectivity. This used up to 256
  unmarked, geometrically supported 5-pixel lattice sites per map,
  retaining sites supported in every shift. Static maps and historical
  masks may differ. Overpasses, stacked surfaces, sample density and
  missing objects limit these proxies.
- Authored sizes also carry information: 115 of 434 distinct authored
  XY sites had a door or weapon marker strictly within their raw radius.
  Shuffling radii within each of five maps 10,000 times gave a mean
  of 141.36 (central 95%: 132–151). Restricting swaps to local 5,000-unit
  cells reduced the mean to about 118–119, with far fewer exchangeable
  sites. Region is a plausible confounder. Neither a mandatory buffer
  nor a general first-choice rule is supported.
- A separate offline review of exported client scripts found no
  demonstrated placement call using these connectivity or obstruction
  checks. A limited two-hop name search cannot rule out native or
  server-side logic. The inspected Hopscotch event explicitly enables
  scripted endings; its parent mode shares an empty radius setting
  without that explicit switch. Do not infer scripted placements from
  that setting alone or mix event markers with standard play as truth.

**Decision:** leave predictors frozen. For follow-up, test whether a
small, spatially diverse menu retains winners at several distances before
learning which site wins. Independently replicate early-ring connectivity
and check mode labels before attributing an effect to authored sites.

## Verification

Local hashes reproduced, including the original 2-site readings within
the 64-way run. Aggregate research only; no individual calls or map files.

- Registered replay protocol: `ae3a783e85a3290bdd7c3b86bac75a3d6ba6bc7493fd976163cb5c3df934c92b`
- R5 replay calls: `a9e44ffeacb5d48e46067858a0fd0c58272c155a519cde082cf88a02bad90a7d`
- Replay report: `e22d419f8d3ea279302465df8656ab021c595fce10e013f85b97a366f9335a47`
- 64-way report: `99e2e17507dbd22eb521c8e76b64d650330a9253dfc9ab7d5bed1e23af86ae20`
- Exact-center aggregate: `74bc303a337af12d966da3acc193023657d896ac750c4c1ed4670c24333ef485`
