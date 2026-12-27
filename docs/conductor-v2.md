# Conductor V2 · can a selector win outside the shortlist?

December 27, 2026. Protocol declared before launch. R5 only, **one first
pick** per match. The distance stays at **87.5% of the available center
travel**. A winning pick has at least 80% intersection over union (IoU).
Mean IoU is a different metric.

## What changes

Compass V3, Compass V1, Arbiter, Genesis, their joint sector approach and
straight continuation offer advice. A selector can now overrule them all.
It scores every 5.625° step around the circle using the prefix, terrain,
turn history, advice and agreement. Check that each of the 64 offsets can
win under the actual scoring function. The advisers are temporary replicas
trained separately in each rotation, not moving checkpoints.

The [development pilot](learning-validation.md) found 275 games with an
80% option that none of the advisers offered. This is a reason to test
the menu, not a forecast of the improvement.

## Locked comparison

Use the same 443 previously studied development matches and the same five
rotations. In each rotation:

1. Use two folds to build temporary advisers. On a third fold, reproduce
   the pilot's three-wave six-choice selector (before its gate). Its chosen
   direction is the control and default for V2. Use the same folds and
   seeds as the pilot. No scores or rules pass between rotations.
2. On that selector fold only, evolve V2 scoring rules for all 64 headings.
   Cycle through the five rotations in complete sweeps for two hours total
   after setup. Increase the focus on previous errors at 40 and 80 minutes.
   Stress-test coefficients at 75%, 100% and 125%; remove terms and
   challenge dependence on the strongest training block. Training progress
   is not validation. No interim evaluation or second nomination.
3. Freeze one nominee per rotation. Seal predictions on the three disjoint
   groups of the fourth fold before checking outcomes. Apply the unchanged
   pilot gate against the six-choice control: gain in at least two groups,
   at least two net hits, no group or map down more than one hit, and no
   decrease in mean IoU, wide-turn hits or reversal hits. A veto uses the
   control for that rotation. Do not retrain.
4. Seal all five evaluation batches before scoring. Primary comparison:
   **gated V2 versus the six-choice control**, counting even games with
   no winning heading. Also report ungated V2, straight continuation and
   V2's own ranking restricted to adviser headings. This last comparison
   tests menu access without changing the ranking rule.

Report approvals, gains and losses, actual heading switches, mean IoU,
map results, wide turns, reversals, hits outside the shortlist and hits
where **no** adviser offered a winner. Use paired whole-match 95% bootstrap
intervals for the fixed predictions, not for refitting uncertainty.
Each evaluation match is excluded from its own training and checks. This
is development cross-validation on reused historical data, not a fresh
blind test. No challenge, final, tournament or live games enter the study.
No original model, other worker, production prediction or blind result
changes. Only aggregate research notes are published.
