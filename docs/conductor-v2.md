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

## Run log · December 27, UTC

**08:00:47 — Search started.** The two-hour window ends at 10:00:47,
followed by checks, evaluation and score replay. The [declared protocol](https://github.com/cody-raves/Ring-Console/commit/5cc2ab610e9f7f2666b0b42c8eb415fc0741a385)
predates the launch. Local protocol SHA-256:
`9f22e066b89aef49af6aa91c8e89666097bf01e03562e1dc507ddc2c7f2a72aa`.
All 21 synthetic and framework tests passed, including forcing every
bearing through the scorer against unanimous advice.

**First complete sweep — training only.** Five learners tried 40,960
rule proposals in total (not necessarily unique). V2 made 164 picks
outside the advisers' headings. Of 39 such hits, 27 occurred where no
adviser offered an 80% option. Training hits were 86/443 versus 61/443
for the six-choice control; mean IoU was 42.59% versus 39.61%.
These are the same examples used to select rules, not evaluation results.

## Verified results · December 27, 10:00 UTC

**No validated gain.** None of five proposed rules passed the checks.
The policy fell back to the six-adviser control in every rotation: zero
heading changes and zero difference in either metric. Each match was
excluded from its own training and checks. These are reused development
matches, not fresh blind tests. No change to the app or frozen models.

| R5 evaluation | First pick ≥80% IoU | Mean IoU | Wide hits | Of those, reversals |
| --- | ---: | ---: | ---: | ---: |
| Six advisers (control and validated policy) | 30/443 (6.77%) | 34.56% | 1/198 | 1/31 |
| V2, all 64 headings before checks | 34/443 (7.67%) | 33.31% | 6/198 | 2/31 |
| Same V2 ranking, adviser headings only | 31/443 (7.00%) | 34.86% | 1/198 | 1/31 |
| Continue straight | 34/443 (7.67%) | 36.08% | 0/198 | 0/31 |

The unrestricted rule changed 261 headings versus control, gaining 14
hits and losing 10. Its hit-rate change was +0.90 percentage points
(paired 95% interval −1.13 to +3.16); mean IoU changed by −1.25 points
(−2.95 to +0.52). Against continuing straight it gained 20 and lost 20,
with mean IoU down 2.77 points (−5.08 to −0.48). Intervals describe
fixed predictions, not refitting.

Of 254 picks outside the advisers' headings, 16 hit. **Eleven** hit
where none of the six offered a winner. The full grid contained a winner
in 344 matches versus 69 for the six; neither offered one in 99. Holding
the ranking fixed, opening the grid gained 14 hits and lost 11 relative
to the restricted ranking. More available winners did not reliably
translate into better first choices.

| Map | Matches | Control / validated hits | Unrestricted hits | Restricted hits | Straight hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| World’s Edge | 164 | 10 | 12 | 11 | 7 |
| Storm Point | 146 | 12 | 15 | 11 | 15 |
| E-District | 133 | 8 | 7 | 9 | 12 |

**Training only:** 104 vs 61 hits after 54,558,720 proposals (not
necessarily unique). The 43-hit training advantage shrank to four before
checks on evaluation and zero under the declared policy.

All 1,334 steps verified against the pinned protocol; the score replay matched.
Prediction lock: `11c02eab22f6b09adb866a6eee369c35cd8608878fa6c73fa18df82c199f6174`.
Report: `0698207cbac438e71c344f32b8ab025071122c76fb3e1003a930c3589299ac1e`.
