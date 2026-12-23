# Spatial movement distribution: World’s Edge

Private replay we_angular_gp estimates a histogram of legal movements
using Matérn kernel regression and clips negative bin weights. Compare
expected IoU across candidate moves. A second pass gates the 25% anchored
blend on agreement. R3 gated development winner lost three mixed hits
(126 → 123) and added a severe miss. Reject for R3.

For R4/R5 the same option won among gated alternatives on development:
width 85, mean movement magnitude above 0.6. we_spatial_stack adds
it after the R4 disagreement discount or R5 conditional median.
Retrospective comparisons, not deployment results. S31 overlaps mixed.

| Phase/group | Baseline mean → stacked % | ≥80 | <30 |
|---|---|---|---|
| R4 hand 9 |48.73 → 50.68|3 → 3|3 → 2|
| R4 S31 79 |47.91 → 48.24|6 → 6|22 → 21|
| R4 mixed 306 |46.26 → 46.56|30 → 31|96 → 95|
| R5 hand 6 |49.29 → 49.45|0 → 0|0 → 0|
| R5 S31 79 |48.26 → 48.43|7 → 7|20 → 17|
| R5 mixed 306 |43.95 → 44.25|17 → 18|82 → 77|

R4 discount alone had 94 mixed severe misses, one fewer than stacked.
S31 paired 95% bootstrap intervals for mean change (5000 draws):
R4 −0.07 to +0.75 pp; R5 −0.53 to +0.86. Sixteen input perturbations
(2 px center, 1 px radius SD) gave mean S31 IoU 47.93 → 48.26 R4 and
47.32 → 47.38 R5, but R5 average hit count fell 6.75 → 5.63.
Compare on new blind cases using forecast(t,x) in an isolated process:
returns pinned, prior and stacked calls. No promotion.
