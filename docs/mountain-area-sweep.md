# Does a mountain-area rule earn its place?

Historical replay only. No weight changes to saved predictors. We tested
0–100% mountain-clear area by whole percentage point, including no area
requirement. Mountain-clear is not a direct measurement of walkable ground.
The three comparisons below answer different questions.

## What did the historical placements favor?

The [disk audit](playable-floor.md) found 56.31% minimum clearance among
3,733 complete R1–R5 disks. A literal universal floor above that conflicts
with observations. Lower limits including zero are consistent with that
minimum; it does not identify an actual threshold.

For R2–R5 compare observed headings with 179 rotations at 2° spacing,
holding parent, radius and actual travel fixed. Require complete disks,
strict containment and a mountain-clear center for both observed and
alternative headings. No invalid-ending layer. Exclude mixed aliases.
R1 has no observed parent. This tests placement conditional on distance,
not the ability to forecast travel. Rings centered on mountains are omitted
here, not in the disk audit.

Use 1,704 earlier Public transitions for selection and 616 separate Public
S31 split 2 and ALGS transitions for comparison. Within each set of headings
normalize the following weights to probabilities:

- No area preference: equal weight.
- Sharp step: 1 above or at threshold, 0.01 below. A small residual avoids
  infinite log loss on a single exception. Sweep 0–100%.
- Gradual: exp(b × clear fraction), b = 0, 1, …, 20.

Mean log probability gain over equal weights (natural log units per reveal;
positive favors the alternative). Select the step and slope on earlier
Public only, separately for each row. Not overlap percentages.

| Comparison | Cases | 50% step | Selected step | Step gain | Gradual gain |
|---|---:|---:|---:|---:|---:|
| All | 616 | .0014 | 64% | .0192 | .1521 |
| R2 | 107 | .0007 | 62% | .0059 | .0674 |
| R3 | 159 | .0042 | 90% | .2912 | .6344 |
| R4 | 172 | .0006 | 87% | .1193 | .1240 |
| R5 | 178 | .0001 | 73% | .0094 | .0019 |
| World's Edge | 322 | .0015 | 90% | −.0296 | .1375 |
| Storm Point | 247 | .0016 | 64% | .0258 | .1798 |
| E-District | 47 | .0000 | 79% | .0587 | .1421 |

Pooled gradual slope 14; advantage over selected step .133 log units
(95% match bootstrap .091–.174). R3 drives much of this. A smooth preference
outperformed these steps overall, not necessarily in every round. Unmodeled
map and heading preferences may explain some of the association. Neither
the best step nor the slope is an inferred game parameter.

## What happens with no area rule on World's Edge and Storm Point?

Pair v1 already gives zero weight to disk area. Confirmed its primary
forecast was unchanged when the candidate area, validity, zone adjustment
and classic score fields were neutralized. Retain mountain center checks,
ending markers and the rest of Pair v1. Apply a hard minimum to candidate
disks before the usual vote; restore the full pool if none qualify. The
resulting voted center is not itself guaranteed to pass. Exclude two
earlier Public calls with clipped candidates.

Choose by mean IoU on 1,213 earlier Public R3–R5 calls; compare on 540
calls from 180 other matches (432 ALGS and 108 later Public calls). No
hand games in this comparison. Baseline reproduced archived calls.

| Minimum | Mean IoU | Mean center error, 1,355-map px | Changed calls |
|---|---:|---:|---:|
| None | 42.04% | 43.92 | 0 |
| 50% | 42.08% | 43.88 | 4 |
| 60% | 42.19% | 43.66 | 6 |
| 70% | 42.12% | 43.75 | 19 |
| 80% | 42.14% | 43.59 | 48 |
| 87% (selected) | 42.14% | 43.80 | 44 |
| 90% | 42.27% | 43.39 | 48 |

50% changed three for the better and one for the worse (+0.04 IoU points,
95% interval −0.11 to +0.20). At 87%, 89 calls had no passing candidates;
gain +0.10 (−0.54 to +0.71). Separate map choices: WE 87% +0.69, SP 82%
−0.13. Separate R3/R4/R5 choices 82/85/87% averaged 42.31%, +0.27
(−0.45 to +0.99). R5 alone gained 0.50 points on just six changes.
No reliable pooled gain from a cutoff.

## E-District: turn off the area signal itself

Frozen Terrain V4 does not use a 50% area gate. It averages 73 possible
centers with exponentially greater weight on less obstructed circles.
To isolate that input, supply a zero terrain displacement, preserving
the previous pull, outward vector, round weights and later center-clearance
check. Passing a missing vote would instead disable the other vectors.
Four flat pools normally return the center; excluding them gives 51.00%
vs 49.48%. All 71 standard calls reproduced the archive.

| Round | Calls | Area off | Normal V4 | Mean center error off → normal |
|---|---:|---:|---:|---:|
| R3 | 28 | 57.85% | 63.96% | 54.59 → 46.07 px |
| R4 | 25 | 40.56% | 38.20% | 45.10 → 47.74 px |
| R5 | 18 | 50.29% | 49.43% | 17.44 → 17.40 px |
| All | 71 | 49.84% | 51.21% | 41.83 → 39.39 px |

Across 28 matches, the normal vote gained 1.36 points (−1.94 to +4.46).
R3 gained 6.11 (+0.40 to +11.94). Normal vs off: 50.63 vs 48.18% on
39 later Public calls; 51.91 vs 51.86% on 32 hand calls. No ALGS sample
for ED. Adding a 50% floor to normal V4 changed zero calls. Using equal
votes above a cutoff instead peaked at 93% on the same sample (53.53%
IoU), but the 87% choice from hand calls scored 49.04% on later Public,
below normal 50.63%. Treat these sweeps as exploratory.

Intervals use 5,000 paired whole-match resamples, unadjusted for multiple
comparisons. The archive was explored previously, not fresh blind evidence.
Keep area separate from center validity. Prioritize a prospective R3
terrain preference check over imposing a universal 50% veto.
