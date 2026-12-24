# Does historical ring area show a 50% floor?

The [guide, constraint 2](https://github.com/ccamfpsApex/ApexLegendsGuide/wiki/Endzone-%26-Ring-Prediction)
asserts a majority of playable space. It does not supply a measurement
procedure or a derivation for 50%. We tested the observed disks, not just
forecast candidates. No claim about internal game code.

## Public and ALGS checked separately

Count pixel centers inside each measured R1–R5 circle at its recorded center
and radius on the 1,355-square map. Exclude 12 cropped disks, not their other
rounds. Of 754 retained Atlas paths, exclude five mixed Public/Pro League
aliases from the split comparison (two WE, three SP). These partial archives
are not a population census. ALGS = Pro League and Playoffs. No supported
Broken Moon history. ED lacks the invalid layer.

| Archive | Paths | Complete disks | Minimum outside mountains | ≤50% outside mountains | ≤50% outside invalid | ≤50% outside both |
|---|---:|---:|---:|---:|---:|---:|
| Public WE | 231 | 1,145 | 56.31% | 0 | 127 | 218 |
| Public SP | 210 | 1,049 | 60.19% | 0 | 53 | 96 |
| Public ED | 164 | 820 | 71.21% | 0 | — | — |
| ALGS WE | 73 | 364 | 60.82% | 0 | 57 | 82 |
| ALGS SP | 71 | 355 | 60.90% | 0 | 16 | 27 |

Minimum mountain-clear share by round:

| Archive | R1 | R2 | R3 | R4 | R5 |
|---|---:|---:|---:|---:|---:|
| Public | 69.58% | 62.20% | 56.31% | 73.02% | 73.01% |
| ALGS | 69.80% | 60.82% | 60.90% | 77.54% | 79.90% |

All 3,733 complete disks pass both 50% and 55% on mountains alone. Two
Public disks fail 60%. All 25 disks from the five mixed paths also pass
50%. A separate check of 81 hand-collected R3–R5 reveals found a minimum
of 59.2% outside mountains; those are not added to the Atlas totals.

The mountain-clear fraction is a proxy, not a direct measure of usable
ground. Missing exclusions such as out-of-bounds and PvE could reduce it.
Conversely, [invalid endings](invalid-zone-audit.md) are not necessarily
unplayable terrain. Under the union of both masks, 423/2,913 disks on WE
and SP fail 50%, 194 fail 40% and 105 fail 30%. Even a lower hard cutoff
would reject real observations under that interpretation.

## Did the game have opportunities to go lower?

Use complete adjacent pairs strictly nested without rounding tolerance.
Hold the observed parent, child radius and center travel fixed. Rotate the
observed bearing in 2° steps through 180 headings including the actual one,
counting full-disk pixels. Sum each case's fraction at or below 50% to
obtain a uniform-heading reference, not an assumption about game behavior.

| Archive | Eligible pairs | Pairs offering ≤50% mountain-clear | Uniform expected | Observed |
|---|---:|---:|---:|---:|
| Public | 1,949 | 52 | 8.05 | 0 |
| ALGS | 473 | 19 | 3.18 | 0 |
| Public, clear centers only | 1,864 | 28 | 1.92 | 0 |
| ALGS, clear centers only | 456 | 11 | 0.70 | 0 |

The last two rows require both observed and alternative centers to be
outside mountains. Only 39 cases then distinguish a 50% area limit from
avoiding mountain centers, with 2.62 expected under uniform headings.
These rotations ignore other constraints. The absence of failures is
consistent with a floor but does not locate it, establish a discontinuity,
or distinguish a hard rule from soft terrain preferences.

## Does changing 50% change predictions?

Separate legacy diagnostic on 589 historical WE/SP R3–R5 calls (201/197/191)
from the existing holdout, transfer and hand cohorts. Not the frozen hybrid
or live blind games. Keep the original two-circle candidate pool, center
penalty and all other scoring components fixed. The classic active-mask
scorer uses invalid-zone clear area, not mountain-clear area. Its 50% is a
soft penalty breakpoint (slopes 0.65 below and 0.10 above, scaled by round).
The frozen Pair v1 uses zero direct area weight, not this breakpoint.

| Breakpoint | Changed vs 50% | Mean IoU |
|---|---:|---:|
| 25%, 30% or 35% | 1 each | 35.273% |
| 40%, 45%, 50% or 55% | 0 | 35.328% |
| 60% | 1 | 35.354% |
| 65% | 2 | 35.427% |
| 70% | 3 | 35.420% |
| 75% | 7 | 35.392% |
| 80% | 8 | 35.455% |
| 90% | 16 | 35.371% |

No breakpoint from 25% through 80% changed a call on the 108-call holdout.
A distinct experiment vetoed classic candidates below or equal to a
mountain-clear threshold, reverting to the original if none passed. At
50% five choices changed, all improved (+0.34 points overall); at 40%
only one changed (+0.06). Even 90% gained 2.82 points but left no eligible
candidate in 122 calls. Ranking gains are not evidence of a game rule.
No threshold selected, no model changes. Next, independently measure
additional terrain exclusions on low-clearance circles and sample cases
where center-valid alternatives straddle 50%.
