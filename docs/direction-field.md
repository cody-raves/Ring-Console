# Direction field · time-ordered next-ring checks

**Experimental, not enabled in the browser.** A new model trained on prior Public
splits improves on the default browser rules in Atlas replay. It does not yet
reach the 80% mean overlap target, and it loses to the browser on the small
hand-captured set. We are keeping the browser default.

## Results on later Public splits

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
  No screenshots, recorded paths or lookup tables are in this release.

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
