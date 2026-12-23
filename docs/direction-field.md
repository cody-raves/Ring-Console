# Direction field · time-ordered next-ring checks

**Try it:** In [Ring Console](https://cody-raves.github.io/Ring-Console/), choose
World's Edge or Storm Point and check **Direction field**. This experimental
option estimates one ring. Defaults are unchanged because the field lost on
the hand-recorded matches. None of these models reached 80% mean overlap.

## Compact browser model

Replay retrained the [compact model](../ring-console/ring_console/grid_model.py)
on earlier Public splits for each test split. Each of the 320 later matches
contributes one call per round. Mean overlap is circle intersection-over-union;
the ≥80% column counts calls clearing that bar, not prediction confidence.
Changes use unrounded values. The map columns show the compact result.

| Target | Default | Compact | Change (pp) | ≥80% calls, default → compact | WE (164) | SP (156) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R3 | 47.69% | 68.30% | +20.61 | 26 → 113 | 71.59% | 64.84% |
| R4 | 31.61% | 48.96% | +17.35 | 19 → 43 | 47.01% | 51.01% |
| R5 | 34.95% | 43.68% | +8.73 | 16 → 20 | 43.90% | 43.44% |

Across all 960 calls, 155 crossed 80% upward and 40 dropped below it.
Calls below 30% fell from 407 to 202. In **10 separate hand-recorded games**,
mean overlap fell from 67.73% to 52.20% (27 calls): R3 64.61% → 62.80% (10),
R4 65.84% → 44.12% (10), R5 74.89% → 48.59% (7). The default was tuned on
some of these games. Neither set is a blind estimate of live performance.

The shipped model uses all eligible Public training paths. It stores six
64×64 grids of estimated movement at synthetic map locations and radius
ratios, not match records. The lookup uses the inner measured circle and
round; it does not adapt to the actual incoming direction. The WE R3 grid
incorporates the terrain adjustment tested below.

### Full archive · compact model

The following **includes** the 320 matches above. It adds 149 ALGS paths
tested against Public S30 training and 121 earliest-split paths, each tested
against the remaining paths in its own map and split (whole-game leave-one-out).
This is mixed retrospective evidence, not a second independent test.

| Ring | Calls | Default | Compact | Change (pp) | ≥80% | Below 30% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R3 | 590 | 46.63% | 68.31% | +21.68 | 51 → 212 | 156 → 38 |
| R4 | 590 | 32.66% | 49.37% | +16.71 | 32 → 89 | 318 → 170 |
| R5 | 590 | 34.73% | 43.88% | +9.16 | 24 → 49 | 288 → 176 |
| All | 1,770 | 38.00% | 53.85% | +15.85 | 107 → 350 | 762 → 384 |

**Storm Point R3 size matters.** Classic uses 400/650 (61.54%) of R2's
radius. The historical SP R3/R2 median in each forward training split was
53.33%. Even at the correct center, the best possible overlap is the
smaller area divided by the larger one: at most about 77% across the 156
later SP paths. The compact model cleared 80% on 49 of those paths.
This is not purely a direction gain. Resizing Classic without changing
its centers cleared 80% on six paths but lowered mean overlap.

### Additional diagnostic checks

These compare offline alternatives to the full field (including WE terrain).
They did **not** change the browser model.

- Extra ending dots were tested only from prior Public categories. They
  were not counted as paths or measured rings. Blending earlier endings
  plus unmatched dots into the R3 bearing scored 71.76% on WE and 65.20%
  on SP, against 71.87% and 65.20%. R4 lost ground on both maps.
- Adjusting WE R3 travel using earlier pulls at similar distances and
  bearings raised overlap to 72.20% (74 vs 67 hits) but increased bad
  misses from three to four. The eight hand examples fell to 62.28%.
- A nearby historical R2 center is not a reliable confidence score. On
  S31 and ALGS combined, 241 cases within 40 px of a prior R2 averaged
  70.79% and 67 others averaged 68.45%. The 95% bootstrap interval for
  the difference included zero. No difficult calls were removed.

## Does a visible gap predict a counter-pull?

For each measured pair, divide the minimum edge gap by the difference
in radii. Classify values above 3% as separated and the rest as tight.
Count a counter when the next displacement turns more than 90°.
Here are the observed rates across all 590 mixed paths:

| Next ring | Tight | Separated |
| --- | ---: | ---: |
| R3 | 106/498 (21.3%) | 44/92 (47.8%) |
| R4 | 62/275 (22.5%) | 151/315 (47.9%) |
| R5 | 28/181 (15.5%) | 165/409 (40.3%) |

The association is real in this sample, but even in the separated group
most calls did not reverse. Location matters: the 22 separated S31 R2
centers averaged 145 px from panel center, versus 341 px for 137 tight
cases. Adjusting the transfer model's heading using local counter rates
with and without the gap did not raise S31 mean overlap at any round.

An [offline R5 experiment](../ring-console/ring_console/gap_travel.py)
preserves the compact heading and radius. On SP it shortens travel by
up to 25% as the gap reaches 15%. On WE it extends tight pulls by 35%
of unused reach, fading to zero adjustment at a 15% gap.

| R5 | Compact → adjusted | ≥80% | Below 30% |
| --- | ---: | ---: | ---: |
| S31 (159) | 45.20% → 45.73% | 16 → 17 | 49 → 44 |
| Mixed WE (306) | 42.84% → 43.01% | 20 → 23 | 85 → 93 |
| Mixed SP (284) | 45.01% → 45.72% | 29 → 29 | 91 → 84 |
| Mixed both (590) | 43.88% → 44.31% | 49 → 52 | 176 → 177 |
| Hand (7) | 48.59% → 48.72% | 0 → 0 | 2 → 2 |

S31 is included in Mixed. These are retrospective results, selected
using S30 development data. Keep WE unchanged because of the eight
additional severe misses. SP needs fresh examples: only one hand call.

## Terrain along candidate bearings

This [offline adjustment](../ring-console/ring_console/terrain_route.py)
samples mountain clearance along 36 rays, adding distance to the valid
ending boundary on WE. Fit on prior paths, controlling for position and
incoming bearing. Use only the learned terrain weights to rotate the compact
forecast, preserving both travel and radius. Training uses a penalty of
100 on SP R3 and 2 on WE R5, scaled by training size divided by 70.

| Mixed paths | Compact → adjusted | ≥80% | Below 30% | Paired 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: |
| SP R3 (284) | 65.18% → 65.44% | 91 → 92 | 29 → 28 | −0.04 to +0.54 |
| WE R5 (306) | 42.84% → 43.16% | 20 → 23 | 85 → 83 | +0.14 to +0.50 |

WE R5 mean rose in all six categories, but S30 split 1 had one more
severe miss. SP R3 lost two ≥80% calls in Pro League. Separate hand
replay: SP R3 58.77% → 58.80% (2), WE R5 47.72% → 47.84% (6).
Intervals resample games 10,000 times, without correcting for variant
selection. This is an exploratory comparison, not a live model change.

## Grid resolution

For the compact field, look at how far each of the four neighboring
movement vectors is from their mean, in units of available travel.
If the maximum exceeds the threshold, sample a 128×128 grid instead of
64×64. Both grids use the same earlier matches. Only required cells
were fitted during replay. This is offline; no larger model was shipped.

| Mixed archive | Threshold | Refined calls | Mean overlap | ≥80% gained / lost | Below 30% |
| --- | ---: | ---: | ---: | ---: | ---: |
| WE R3 | 0.2 | 114/306 | 71.21% → 71.41% | 5 / 0 | 9 → 10 |
| SP R3 | 0.4 | 31/284 | 65.18% → 65.30% | 2 / 3 | 29 → 28 |
| SP R5 | 0.2 | 147/284 | 45.01% → 45.45% | 2 / 1 | 91 → 91 |

WE R3 improved from 73.30% to 73.78% on the included 79 S31 games
and 63.81% to 63.88% on eight separate hand games. No SP hand calls
triggered refinement. Combining the SP R5 lookup with the gap travel
adjustment yielded 46.20% vs 45.01% on 284 paths, but ≥80% hits fell
from 29 to 28 even as severe misses dropped from 91 to 85. Thresholds
were explored on S30. Higher grid resolution alone explains little of
the gap to 80%.

## How much does the archive help?

Same **159 S31 paths** at every training size. For each map and split,
retrain the compact grid on nested random subsets of earlier Public paths
without replacement (12 permutations, seed 193). Average each subset's
mean overlap across runs. Full history uses a single deterministic fit.
The eligible banks for S31 splits 1 and 2 respectively were 152 and 211
paths on WE, 130 and 194 on SP. No tournament or hand training here.

| S31 mean overlap | 25% of history | 50% | 75% | All | All vs 25% |
| --- | ---: | ---: | ---: | ---: | ---: |
| R3 | 64.75% | 67.45% | 69.23% | 69.75% | +5.00 pp |
| R4 | 41.31% | 45.98% | 48.21% | 49.15% | +7.84 pp |
| R5 | 37.04% | 41.08% | 43.71% | 45.20% | +8.16 pp |

Full history beat half in 11/12 R3 comparisons and 12/12 for R4 and R5.
These are repeated subsets of the **same** archive, not independent tests
or gains over the shipped model. R3 gained only 0.52 points from the last
quarter. More history alone may not close the gap to 80%.

On the separate hand sample, a quarter → all available Public history gave
61.69% → 62.80% (10 R3), 44.87% → 44.12% (10 R4), and
49.76% → 48.59% (7 R5). No default change.

## Combined offline trial

Compared with the selectable compact field, not the app default. Pool
older Public paths with the 144 S30 tournament-only paths described below
at equal weight. Use the selective grid refinement above, the terrain
profile rotation on SP R3 and WE R5, and the gap adjustment on SP R5 only.
No S30 or tournament path counts as a test here. Each round starts from
measured rings. This is a retrospective combination of explored variants.

| S31 (159 games) | Compact → combined | ≥80% | Below 30% | Counters caught |
| --- | ---: | ---: | ---: | ---: |
| R3 | 69.75% → 70.78% | 61 → 66 | 11 → 9 | 25 → 25 of 33 |
| R4 | 49.15% → 51.69% | 21 → 18 | 45 → 36 | 26 → 31 of 56 |
| R5 | 45.20% → 47.58% | 16 → 14 | 49 → 38 | 28 → 30 of 53 |
| All 477 | 54.70% → 56.68% | 98 → 98 | 105 → 83 | 79 → 86 of 142 |

R3 gained 12 hits and lost seven. Its 95% paired bootstrap interval
for mean change was −0.15 to +2.27 points. The latest 36 R3 calls
slipped from 74.50% to 74.18%. Across 27 hand calls, mean improved from
52.20% to 54.39%, still below the default's 67.73%. Ten hand R3 calls
went from 62.80% to 65.56%. The new combination is for future paired
pre-reveal checks only; no live change or retroactive forecasts.

### Storm Point R3: rank nearby angles

Compare the original bearing with two alternatives at ±25°. Train a
ridge regression on five out-of-fold groups of earlier compact calls.
Use incoming direction, map position, and local concentrations of
historical R2, R3 and R5 centers to estimate relative overlap. Combine
the three directions by soft weighting, favoring the unmodified call
by 0.04 in predicted overlap. Preserve radius and travel distance.

| Sample | Starting model | Before → after | ≥80% | Below 30% |
| --- | --- | ---: | ---: | ---: |
| S30 split 2 (76) | Compact | 63.36% → 63.63% | 21 → 17 | 8 → 6 |
| ALGS (74) | Compact | 66.42% → 66.82% | 24 → 27 | 9 → 9 |
| S31 (80) | Combined | 67.05% → 67.99% | 28 → 32 | 7 → 8 |
| Hand (2) | Combined | 56.51% → 64.79% | 0 → 1 | 0 → 0 |

Tournament tests use only Public S30 training. S31 and hand tests use
the combined training pools above. This is an offline trial, not a
blind result. Additional S31 hits came with an extra severe miss. The
two gameplay examples do not establish a reliable effect. New SP R3
forecasts can now record the angle alternative separately before reveal.

## Offline transfer trial

This compares the **selectable compact grid** with a new offline candidate,
not the default with that candidate. Each S31 prediction used earlier
Public splits and a separate pool of 144 S30 tournament-only paths
(73 WE, 71 SP). Five paths with mixed Public and ALGS provenance were
excluded. This candidate cannot use ALGS as independent validation.
No change to Pages or to how the radius is estimated.

| S31 sample | Calls | Compact | Candidate | Change (pp) | ≥80% | Below 30% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R3 | 159 | 69.75% | 70.19% | +0.44 | 61 → 60 | 11 → 11 |
| R4 | 159 | 49.15% | 50.95% | +1.81 | 21 → 21 | 45 → 39 |
| R5 | 159 | 45.20% | 46.38% | +1.18 | 16 → 15 | 49 → 43 |
| All | 477 | 54.70% | 55.84% | +1.14 | 98 → 96 | 105 → 93 |

The latest 36 games alone averaged 56.06% → 56.72%, with R3 at 74.50% →
74.58%. Overall S31 counter-pulls caught stayed at 79/142 (R3 unchanged
at 25/33, R4 gained two, R5 lost two). On the 27 hand-recorded calls,
mean overlap rose from 52.20% to 53.61% but remained below the default's
67.73%. Hand R3 went from 62.80% to 64.72% on ten examples.

At each synthetic grid point, [blend](../ring-console/ring_console/region_blend.py)
the Public-only estimate with an estimate from both banks. Nearer
tournament examples increase the latter's weight, up to two thirds.
On WE R3, [adjust each heading](../ring-console/ring_console/density_heading.py)
using the difference between historical R3 and R2 density slopes at the
forecast midpoint. The adjustment can also change travel distance.

The 95% paired interval for the S31 mean change was +0.62 to +1.75 points
(10,000 whole-game bootstrap samples). It does not account for selecting
variants after looking at the archive. The result is exploratory; new
paired forecasts should be saved before the reveal.

### Where the candidate misses

Only the **forecast** column is a prediction. The next two columns use the
answer after the reveal. On each of the same 159 S31 paths per round, keep
the estimated radius and change only one part of the displacement from
the measured parent center. Rotate it to the observed bearing, or replace
its length with the observed travel. Values are mean IoU (calls ≥80%).
All movements were nonzero. These swaps are diagnostics, not bounds or
improvements available before a reveal.

| Target | Forecast | Given true bearing | Given true travel | Median bearing error |
| --- | ---: | ---: | ---: | ---: |
| R3 | 70.19% (60) | 91.18% (134) | 71.58% (70) | 17.3° |
| R4 | 50.95% (21) | 79.98% (92) | 52.83% (38) | 32.0° |
| R5 | 46.38% (15) | 75.71% (73) | 48.29% (28) | 43.2° |

A counter-pull turns more than 90° from the **incoming** movement.
Bearing error compares the **forecast** to the actual outgoing movement.
They are not the same. Actual counter-pulls accounted for 6 of 15 R3
bearing errors over 90°, 21 of 26 at R4, and 20 of 33 at R5.

| Target | Counter-pulls: mean (calls) | Other: mean (calls) |
| --- | ---: | ---: |
| R3 | 66.91% (33) | 71.05% (126) |
| R4 | 40.38% (56) | 56.70% (103) |
| R5 | 36.19% (53) | 51.47% (106) |

Treat gameplay separately: seven of eight recorded WE R3 calls were
counter-pulls, versus 66 of 231 WE Public paths. A small selected sample
cannot establish a change in the game's behavior.

### Can a perfect counter detector solve it?

On the same 159 S31 matches, resolve each predicted movement into a
component along the incoming path and one perpendicular to it. After
the reveal, flip just the signs that were incorrect. This keeps predicted
travel and radius unchanged. The two types of mistakes can overlap.

| Target | Missed reversals | False alarms | Wrong side | Both signs corrected | Perfect circles on reversal errors only |
| --- | ---: | ---: | ---: | ---: | ---: |
| R3 | 8 | 15 | 39 | 77.56% | 79.42% |
| R4 | 28 | 11 | 45 | 63.02% | 69.11% |
| R5 | 27 | 12 | 58 | 57.20% | 64.21% |

Both percentages use the answer. The last column gives 100% overlap to
every missed reversal and false alarm, leaving all other calls untouched.
Even this would miss 80% on R3. It only limits strategies that change
those mistakes alone. Real improvements also need to refine the angle or
distance on calls already classified correctly.

## Full research model on later Public splits

Each prediction uses the two **measured** preceding circles; no chained guesses.
The same inputs go to the browser's first forecast (WE tuned / SP Classic),
a history-restricted Behavior reference, and the new [direction field](../ring-console/ring_console/direction_field.py).
Cells show mean circle intersection-over-union **(number at ≥80% / number below 30%)**.
These are not probabilities of success.

| Target | Calls | Browser | Behavior, prior only | Direction field | Δ vs browser, pp |
| --- | ---: | ---: | ---: | ---: | ---: |
| R3 | 320 | 47.69% (26/74) | 66.13% (93/23) | 68.17% (107/21) | +20.48 |
| R4 | 320 | 31.61% (19/179) | 47.26% (44/99) | 48.33% (50/93) | +16.73 |
| R5 | 320 | 34.95% (16/154) | 45.54% (33/97) | 45.20% (25/95) | +10.25 |
| All | 960 | 38.08% (61/407) | 52.98% (170/219) | 53.90% (182/209) | +15.82 |

Relative to the browser, 161 calls crossed the 80% threshold upward and 40 crossed
downward. The field caught 55/76, 60/114 and 44/102 real reversals (>90°)
at R3/R4/R5, but incorrectly predicted reversals on 21/244, 37/206 and 30/218
other calls. Compared with the restricted reference, R3 improved by 2.04 points.
R4 improved by 1.07 points, but R5 **lost 0.34 points** and eight ≥80% hits.

| Sample | N | Browser | Behavior, prior only | Direction field |
| --- | ---: | ---: | ---: | ---: |
| WE R3 | 164 | 53.26% | 68.48% | 71.00% |
| SP R3 | 156 | 41.83% | 63.66% | 65.20% |
| WE R4 | 164 | 35.38% | 46.34% | 46.06% |
| SP R4 | 156 | 27.63% | 48.23% | 50.72% |
| WE R5 | 164 | 36.02% | 43.90% | 44.64% |
| SP R5 | 156 | 33.83% | 47.26% | 45.79% |

## Other checks (overlapping groups, not extra matches)

| Cohort | Calls | Browser | Behavior, prior only | Direction field |
| --- | ---: | ---: | ---: | ---: |
| S31 Public | 477 | 37.06% (30/214) | 54.06% (91/103) | 55.08% (94/101) |
| S31 Split 2 alone | 108 | 39.54% (8/44) | 55.89% (19/21) | 56.80% (20/19) |
| ALGS transfer | 447 | 37.16% (28/208) | 55.31% (112/92) | 56.23% (106/95) |
| Mixed Atlas replay | 1770 | 38.00% (107/762) | — | 54.08% (360/395) |
| Gameplay | 27 | 67.73% (11/5) | 59.37% (9/4) | 52.22% (4/8) |

Latest Public R3: WE 77.47% (20 calls); SP 71.24% (16). The 10 hand-recorded
games are a separate stress test: 22 WE and 5 SP calls against all prior Public
paths only. Browser → field on gameplay: R3 64.61% → 62.13%, R4 65.84% →
45.41%, R5 74.89% → 47.79%. Both the small sample and prior rule development
on it limit conclusions. Do not extrapolate this to future games.

## Follow-up: terrain and World’s Edge R3

The [terrain experiment](../ring-console/ring_console/terrain_heading.py)
scores 72 bearings by alignment with the field and mountain clearance
around a full-length pull. It rotates the prediction but changes neither
travel nor radius. This is a **separate test**, not part of the field
totals above. Counts in parentheses are ≥80% hits.

| WE R3 only | Calls | Direction field | With terrain |
| --- | ---: | ---: | ---: |
| Later Public splits | 164 | 71.00% (56) | 71.87% (67) |
| S31 subset | 79 | 72.94% (30) | 73.59% (35) |
| Latest split subset | 20 | 77.47% (11) | 77.96% (12) |
| ALGS transfer | 75 | 73.69% (31) | 74.37% (34) |
| Mixed archive | 306 | 70.54% (110) | 71.39% (128) |
| Gameplay | 8 | 63.02% (2) | 64.01% (3) |

On the 164 later Public games, 13 calls crossed 80% upward and two
downward. Both had three misses below 30%. The new version caught **35
instead of 36 of 47 reversals** and raised false alarms from 13 to 15 of
117. The S31-only gain is uncertain (paired game bootstrap, 20,000 draws:
−0.15 to +1.45 pp, 95% interval). Multiple terrain variants were explored;
these are descriptive results. A separate Storm Point R3 terrain trial
lost ground on both S31 splits. No automatic switch on either map.

### What else failed

- Adding earlier history to a two-ring correction did not help on
  322 development R4/R5 calls. The travel-preserving pair version scored
  45.91%, versus 45.89% with extra history.
- On 159 S31 games, even choosing the better of the field and prior-only
  Behavior **after** seeing each target would yield 53.74% R4 and 51.74%
  R5. This limits that selector, not other predictors.
- In Public S30, 44 pairs of cases had same-map, same-stage parents within
  10 px, incoming bearings within 15° and gaps within 5 px. In 24 pairs
  the actual next circles shared less than 60% overlap. Similar inputs can
  lead to very different outcomes; these pairs are not independent.

## What changed

- Learn how much to trust different headings from past observations, separately by
  map and target. Candidates include the incoming pull, the direction away from
  map center, nearby moves and movement toward local clusters. When fitting the
  weights, each example is removed from its own neighborhood. Equidistant
  neighbors share a vote.
- Estimate R3 size from the map's training ratios, not a universal ratio. Rank
  historical destinations by both position and travel distance, projecting the
  earlier travel distance onto the new bearing. At R5, transfer offsets rather
  than fixing the destination. For outer SP R4, use the weighted median of
  nearby pulls only when it agrees with the field within 60 degrees.
- Check against [data-free tests](../ring-console/tests/test_direction_field.py).
  No screenshots or recorded paths are included. Only the compact model
  ships aggregate movement tables.

## Interpretation

S30 Split 2 uses only S30 Split 1. Each S31 split uses only earlier Public
splits. The protocol orders **splits**, not individual matches. S30 was used
for design; the archive has been investigated previously, including S31.
This is a retrospective comparison, not blind validation. Fixed rules and
static map layers are not historical snapshots. The restricted Behavior
reference uses the supplied earlier histories instead of the legacy fixed
banks, with no extra S31 or hand votes. Its results are not interchangeable
with [past mixed-bank tests](ring-behavior.md).

ALGS is scored separately using Public S30 as a transfer test, not a later
time period. The mixed archive adds 121 earliest-split paths with whole-path
leave-one-out within that split to the 320 forward and 149 ALGS paths.
One sequence per distinct retained path. Coverage is partial, including a
provisional earliest-split classification. No R6 endpoint was treated as a ring.
Input detection is not part of the Atlas scores. Future paired forecasts must be
saved before the reveal; no historical forecast is backfilled.

### Recency replay: weighting is not a substitute for direction

Offline comparison, not the deployed default. The reference is the combined
field with Storm Point R3 side ranking. Each entry is mean IoU (count at or
above 80%). S31 uses the same 159 paths per ring; recent means the immediately
preceding Public split, excluding ambiguous aliases. No gameplay trains Atlas.

| S31 target | Reference | Extra local vote ×1 | Extra local vote ×4 |
| --- | ---: | ---: | ---: |
| R3 | 71.25% (70) | 70.85% (59) | 68.54% (52) |
| R4 | 51.69% (18) | 51.34% (22) | 49.88% (21) |
| R5 | 47.58% (14) | 46.59% (18) | 44.35% (14) |

The vote rotates the forecast toward recent movements, using Gaussian
weights on parent position (50 panel pixels) and incoming unit-vector
distance (0.65). It retains predicted travel. A separate R3 test repeated
recent triples inside the field and terrain fit instead, keeping side-ranker
training fixed. Gameplay excludes the entire scored game and adds other
same-map hand triples; this is retrospective leave-one-game-out, not chronological.

| R3 fit | Reference | Recent ×2 | Recent ×4 |
| --- | ---: | ---: | ---: |
| S31 pooled (159) | 71.25% (70) | 71.32% (72) | 71.08% (72) |
| S31 Split 2 (36, included above) | 74.83% (17) | 74.19% (18) | 74.18% (19) |
| Hand (10) | 67.22% (3) | 69.36% (4) | 68.29% (4) |

The doubled fit increased S31 calls below 30% from 10 to 11. Hand data
alone at single weight scored 68.23% (4) when added to the archive.
Keep the reference: the hand gain is exploratory and the newest split
regressed. A separate outward fallback (parent over 350 px from map center,
nearest training parent over 100 px away) changed just one hand call and
zero S31 calls. It is not validated by this archive.

### Opening geometry and spatial smoothing audit

Mean IoU before → after smoothing. Each map uses every retained Atlas
sequence once per stage. S31 is a subset, not additional data. This
paired diagnostic uses the compact reference for earlier Public and ALGS
cases, then the combined reference (plus SP R3 side ranking) on S31 and
hand cases. Do not compare the mixed column to a single deployed model.

| Target | Mixed (306 WE / 284 SP) | S31 (79 WE / 80 SP) | Hand |
| --- | ---: | ---: | ---: |
| WE R3 | 71.53 → 70.82 | 74.55 → 74.82 | 67.83 → 67.12 (8) |
| SP R3 | 65.68 → 64.90 | 67.99 → 66.43 | 64.79 → 66.76 (2) |
| WE R4 | 46.26 → 46.41 | 47.91 → 47.98 | 44.80 → 45.18 (8) |
| SP R4 | 54.14 → 53.91 | 55.41 → 55.94 | 56.77 → 57.84 (2) |
| WE R5 | 43.23 → 45.28 | 46.85 → 49.05 | 48.83 → 41.41 (6) |
| SP R5 | 45.92 → 46.14 | 48.31 → 47.17 | 47.88 → 35.56 (1) |

Gaussian interpolation of normalized historical moves used a 60 px scale
for R3 and 40 px thereafter, with 0.3 diagonal regularization. R3/R4
preserve travel and blend bearings; R5 blends displacement instead.
WE R5 misses below 30% fell from 81 to 72 in the mixed set but the
hand regression argues against shipping this version.

A separate R3 correction added the full field's difference between real
R1 geometry and the grid's radial R1 proxy at the same R2 position.
Mixed WE fell from 71.53% to 71.49%, SP from 65.68% to 65.54%.
This tests one correction, not whether R1 contains any useful signal.

### R3: how much can reversal fixes recover?

The combined reference with SP side ranking scored **71.25% mean IoU**
on 159 S31 paths, including 70 calls at or above 80%. A reversal turns
more than 90° from the incoming movement. Classification accuracy is
not overlap: the reference classified 138/159 correctly but caught only
25/33 actual reversals, with 13 false alarms.

| Forecast vs measured movement | Calls | Mean IoU | At least 80% |
| --- | ---: | ---: | ---: |
| Same reversal class, bearing error ≤30° | 115 | 80.84% | 70 |
| Same reversal class, bearing error >30° | 23 | 52.54% | 0 |
| Wrong reversal class | 21 | 39.18% | 0 |

**After-reveal diagnostics only.** Giving the 21 wrong-class forecasts
their measured bearing while retaining travel and radius gives 77.08%
overall. Replacing those 21 circles with perfect answers gives only
79.28% if all other calls stay fixed. Correcting the bearing on the
138 right-class calls instead adds 13.30 points, versus 5.83 for the 21.

With travel and radius fixed, an all-knowing selector choosing rotations
in 5° steps including zero could reach 80.04% within ±15° or 83.44%
within ±30°. On the 10 hand calls the same menus reach only 70.71%
and 73.50% versus 67.22% forecast. These are not deployable scores.
Small turns alone cannot address the hand sample's large misses.

### Does the closest R2 repeat?

On the 1355 px panel, copying the nearest earlier R3 center when the
R2 centers were less than 10 px apart (clipping movement to fit inside
R2) gave 71.48% versus 71.25% on S31. Hits increased from 70 to 71,
but misses below 30% increased from 10 to 11. On ten hand calls it fell
from 67.22% to 62.47% and lost one of three hits. No switch.

Even choosing after reveal between the reference and four nearest-case
variants gave only 77.80% across S31 and 73.07% on hand games. The
variants copy displacement, copy destination, preserve predicted travel
along the average of those two vectors, or preserve travel along the
earlier displacement. These are limits for this menu only.

For WE R4, an offline bearing blend fitted to overlap using along-pull
and cross-pull offsets improved S31 from 47.91% to 48.69% and hand
from 44.80% to 45.45%. It cost two hits on the 306-path mixed
archive (46.26% to 45.93%) while reducing severe misses from 96 to 94.
The S31 subset used the combined reference; earlier cases used compact
forecasts with the same splits as the smoothing audit.

### R3 experimental track

[Three offline probes and synthetic checks](https://github.com/cody-raves/Ring-Console/blob/945762f/docs/r3-experiments.md)
are isolated from Pages. Of 159 S31 games, 52 had a previous R3 center
within 10 px of the reveal despite an R2 separation over 40 px. This is
a hindsight observation, not a filter available during a forecast.

Ranking prior destinations improved SP S31 from 67.99% to 68.50%
(32 → 34 hits in 80), but only 65.68% → 65.74% across 284 mixed
SP cases. Neither SP hand game had enough nearby examples to change
its call. The private harness saves this alternative separately on
new SP R3 trials; it does not change historical calls. The gain needs
fresh validation, especially since reordering training rows changed
the reference side ranker's five-fold partitions and S31 scores.

### Measuring fresh reveals

The private replay harness now has a read-only scoring preview:

    python -m replay.direction_reveal LOCK.json ORIGINAL.png 3 REVEAL.png --revealed-at UTC_TIME

Use the actual ISO 8601 UTC observation time and the reveal HUD round
(3, 4 or 5). Supply the exact input PNG and a distinct unscanned,
full-map screenshot from the same game. Confirm map, HUD, game and time
manually; checksums and shared geometry cannot prove those facts.
Review the measured white ring before attaching the verification object
and setting status to scored. Leave uncertain cases pending and report
coverage. Do not backfill a lock after seeing the answer.

For a green console scan taken **after** the lock, use the actual HUD
round one below the target (2, 3 or 4) and add `--green`. The original must
be unscanned. The green rim is the reveal and the shared white parent
must match. Never count the later white confirmation a second time.
New locks screen for green scans; this heuristic does not replace visual
review. Use a new cohort directory because the fingerprint changed.

Historical measurement check only: adding scan support increased accepted
pairs from 12/16 to 15/16, including all four WE R5 pairs. Maximum difference
from saved center coordinates or radius was 0.03 panel pixels. All three
WE R3 green scans were rejected when presented as inputs. One SP landmark
mismatch remains unresolved. These are not fresh predictions, and SP R5
and green scans outside WE R3 still need real captures.
The R5 search uses the previous measured circle and the visible rim,
never the predicted center.
