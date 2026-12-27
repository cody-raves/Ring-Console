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

## Run log · December 27 UTC

**09:04:23 — Parallel search started.** Each study has its own two-hour
clock, ending near 11:04:24 before checks and replay. Sixteen synthetic
tests passed, including both end-to-end replays and rejection of altered
predictions. The [protocol](https://github.com/cody-raves/Ring-Console/commit/a07b881316bc497915c20623b77093bf38f123f9)
was published before launch. SHA-256 of the local protocol records:

- Oracle: `711e5d2045ad6a626b14977de55283582f94dd17f74d7d074b197bdc8f187f88`
- Velocity: `82d5a91721a8c4967c4e62b380e5c571029421afdc849b9806a4412974577be4`

**09:05 — First verified training checkpoints.** Oracle had tested 5,600
proposals including the matched shuffle. Its training first-pick rate was
11.66%, compared with 8.73% on shuffled training outcomes. Velocity had
scored 1,205,016 proposals; training travel error fell from 10.46 to 9.38
percentage points of available movement on R4 and from 13.80 to 12.92 on R5.
Counts include repeated evaluations, not unique rules. Each training rate
uses 1,329 appearances of 443 games across overlapping training folds.
These are search diagnostics, not estimates of performance on unseen games.

## Verified results · December 27, 11:04 UTC

**Neither specialist improved the validated first-pick count.** Each row
uses the same 443 previously studied matches, one evaluation per match.
Cells show **hits at ≥80% IoU / mean IoU**. Raw means always using the
proposed rule; validated means using it only in rotations that passed
the checks. Baseline follows the previous heading at 87.5% travel.

| Task | Passed | Baseline | Raw | Validated |
| --- | ---: | ---: | ---: | ---: |
| Oracle R5 | 0/5 | 34 / 36.08% | 27 / 32.56% | 34 / 36.08% |
| Velocity R4 (primary) | 0/5 | 26 / 32.72% | 28 / 32.30% | 26 / 32.72% |
| Velocity R5 (secondary) | 1/5 | 34 / 36.08% | 36 / 36.85% | 33 / 36.13% |

Oracle and R4 Velocity fell back on every call (paired differences zero).
Validated R5 Velocity gained zero hits and lost one, a −0.23 percentage
point change (95% interval −0.68 to 0.00); mean IoU changed by +0.05
points (−0.10 to +0.20). Intervals use paired whole-match resampling
of fixed predictions. No new live blind tests or changes to any model.

### Oracle: similar games versus straight continuation

Raw Oracle gained 15 hits and lost 22 against continuation (−1.58 points,
95% interval −4.29 to +1.13). It beat the single shuffled-outcome search
(20 hits, 27.71% mean), but not the simple directional baseline. Removing
motion or turn features separately reduced 27 raw hits to 22; removing
location, terrain or room gave 26, 27 and 29 respectively. These are
diagnostics, not a new selection rule.

### Velocity: travel error versus ring overlap

Mean absolute error in percentage points of available travel:

| Target | Fixed 87.5% | Raw | Validated | Raw minus fixed, paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| R4 | 10.46 | 9.97 | 10.46 | −1.09 to +0.11 |
| R5 | 13.80 | 13.53 | 13.75 | −0.96 to +0.45 |

The training-median control matched fixed travel on both rounds. Raw R4
gained two hits but mean IoU fell 0.42 points. Raw R5 gained five and
lost three; mean IoU rose 0.77 points. Removing geometry or movement
separately reduced raw hits to 23 or 25 on R4, and to 31 in both R5 tests.
No deletion was substituted for the locked rule.

**Where distance runs out of room.** Even picking the best of nine
distances after seeing the answer, a straight heading could hit only
37/443 on R4 and 55/443 on R5. By contrast, at 87.5% travel the 64
headings offered an R5 hit in 344/443, including 139/198 wide turns.
Straight plus hindsight distance hit only 1/198 wide turns. These are
opportunity counts, not predictions. [Conductor V2](conductor-v2.md)
tested how often a selector actually found a winning heading.

### Verification

Both two-hour searches and score replays verified against the pinned
protocols. Proposal counts include repeats.

- Oracle: 653,280 proposals including the matched shuffle, 543/543 steps verified.
  Prediction lock: `9ec37e1aa913d9114dd4b29f78420f07d2c3ce4ca24d9787ca6a9657016524e2`.
  Report: `47bf92005d321f1c32bf6ce252d9f4cecf52592055716f21e0e159f0f316d6bc`.
- Velocity: 117,490,503 proposals across both rounds, 586/586 steps verified.
  Prediction lock: `2fa9cc51bea27457261d5a55bca5141355fd05b9c26d88c8ade2b4ba22e608fe`.
  Report: `b6a938f5c1e26328ecfde2495ec6a2fa95c1c7657dddcac7933de2e8694acfc3`.
