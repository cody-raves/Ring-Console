# Oracle and Velocity | Two separate specialist studies

## Protocol declared before search · December 27, 2026 UTC

Can similar openings help identify the right R5 direction? Can better
distance estimates improve the first circle if the heading stays the same?
Test these separately for two hours each in parallel. Neither study uses
the other's outputs or any running learner. No automatic promotion.

Use only the pinned 443 development matches. Each of five rotations trains
on three folds, checks on a fourth (three map-balanced batches), and
evaluates on the fifth. No state crosses rotations. Every match is evaluated
once, excluded from its own training and checks. This is reused development
data, **not blind performance**. Keep live records, reserved challenge,
final and tournament cohorts, original models and Conductor V2 untouched.

### Oracle: directional signal

Use R1–R4 only, 64 R5 headings, travel fixed at 87.5% of legal center
movement. Search how to compare prior games using location, motion,
turns, terrain and room. Try votes in absolute and motion-relative
coordinates. Rank by out-of-fold training first picks with intersection
over union (IoU) at least 0.80, then mean IoU. Run a separate negative
control with the same search budget and whole outcome vectors shuffled
within training map and fold. One shuffle is a diagnostic, not a p-value.

Compare with continuing the previous heading on the grid. Keep a nominee
only if it adds at least two wins overall on checks, improves in at least
two batches, loses at most one net win in any batch or map and does not
lose mean IoU or net wins on wide turns or reversals. Report the shuffled
control separately; beating continuation alone does not establish signal.

### Velocity: distance

R4 primary, R5 secondary. Fit separate rules from R1–R3 and R1–R4
respectively. Hold the preceding heading fixed, snapped to the same grid
(east for no motion). Try nine distances from 0% to 100% in 12.5-point
steps. Use half the parent radius for the forecast radius in both studies.
Compare with fixed 87.5% travel and the training median snapped to the grid.

Search sparse corrections to 87.5%, stressing strengths by ±20%, penalizing
complexity and checking stability across training folds and maps. Keep a
nominee only if mean absolute travel error falls overall and in at least
two check batches versus 87.5%, without losing overall first-pick wins or
mean IoU. Travel error uses actual displacement divided by the observed
radius difference as the target. Improved distance alone is not a win in
ring placement.

### Readout

Freeze nominees, then seal check predictions before scoring them. Rejected
rotations fall back to the fixed baseline. Seal all evaluation predictions
before scoring. Compare gated and raw rules, controls and family deletions
without retuning; retain misses even when no offered choice reaches 0.80.
Best available is a hindsight diagnostic only. Report paired whole-game
intervals for fixed picks, not uncertainty from retraining. Only aggregate
notes and verification digests are public.
