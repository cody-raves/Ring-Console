# R5 learning and validation · development pilot

Follow-up: [Conductor V2: all 64 headings versus the six-adviser selector](conductor-v2.md).

December 27, 2026 · declared before the pilot. Does a rule that switches
advisers help when the matches that suggested it cannot also approve it?
The [running experiments](arbiter.md) and the [unified preview](unified-engine.md)
stay frozen with respect to this study. Nothing here can deploy a predictor.

## Five rotations, one evaluation per match

Use only the 443 previously studied development matches. Keep the existing
five whole-match folds balanced by map and season split, with opening
duplicates excluded. All 64 directions stay at 87.5% travel. The primary
metric is first-pick IoU ≥80% over **all** matches, including those where
no heading can win. Mean IoU is a separate safeguard.

For evaluation fold k, count forward cyclically:

1. **Advisers (k+1 and k+2).** Rebuild temporary Genesis, Arbiter and joint
   sector rules plus Compass V1 and V3 using only these two folds. One
   search wave each for V1 and V3. Straight continuation needs no fitting.
   Do not import checkpoints trained on all 443 matches.
2. **Selector (k+3).** The fixed control is the adviser with the most
   first-pick hits here, then highest mean, then fixed adviser order.
   Search three successive Conductor waves with the incumbent carried
   forward. Freeze one nominee. The selector has never trained on an
   in-sample adviser prediction.
3. **Checks (k+4).** Split by deterministic, map-balanced assignment into
   three disjoint groups. Lock the same nominee and control on all three
   groups before checking any outcomes. Require net gains in at least two
   groups, no group or map losing more than one hit, at least two net hits
   overall, no decrease in mean IoU, wide hits or reversal hits. Reversals
   are a subset of wide turns. A veto keeps the control; no second try.
4. **Evaluation (k).** Lock the nominee, control and gated choice for the
   untouched fold. Never retrain after the gate. Start each rotation from
   scratch without using scores from another rotation. Score only after
   all five evaluation batches are sealed and read back.

Publish aggregate control, ungated and gated results, approval counts,
paired gains and losses, uncertainty, map breakdowns and actual direction
changes. Treat this as a development comparison, not five independent
replications. A rule passing checks is not a promotion. The experiment
does not score any of the 106 challenge games, 49 later games, tournament
matches or live blind tests. Any future claim needs a separately frozen
policy and fresh pre-reveal predictions.

## First pilot · verified December 27

**No switch rule passed.** Two rotations made no changes. In two more,
all the net improvement in the checks came from a single group. The
remaining rule lost one hit in each check group. The control therefore
made every validated pick. This preserved average overlap but gave up
three net first-pick hits compared with always using the proposed rules.

| Evaluation across five rotations | First pick ≥80% | Mean IoU | Wide hits | Of those, reversals |
| --- | ---: | ---: | ---: | ---: |
| Adviser selected on the selector fold | 27/443 (6.09%) | 35.01% | 0/198 | 0/31 |
| Proposed switches without checks | 30/443 (6.77%) | 34.56% | 1/198 | 1/31 |
| Apply the checks as declared | 27/443 (6.09%) | 35.01% | 0/198 | 0/31 |

The proposed rules gained 14 hits with no losses on their own selector
training groups. In evaluation they changed 82 headings, gaining five
hits and losing two. The first-pick difference was +0.68 percentage
points (paired 95% interval −0.45 to +1.81); mean IoU changed by −0.45
points (−1.48 to +0.53). Both intervals include zero. These 4,096 paired
whole-match resamples describe the locked predictions, not refitting
uncertainty. Neither the switches nor the checks showed a clear lift.

| Map | Control / validated hits | Proposed hits | Control / validated mean | Proposed mean |
| --- | ---: | ---: | ---: | ---: |
| World’s Edge | 10/164 | 10/164 | 36.34% | 34.71% |
| Storm Point | 9/146 | 12/146 | 34.56% | 35.49% |
| E-District | 8/133 | 8/133 | 33.87% | 33.34% |

The 64-direction grid contained an 80% winner in 344 games. The six
temporary advisers offered one in only 69. That leaves 275 opportunities
unavailable to the selector, 39 offered but missed by the ungated rules,
and 99 games with no winning grid option. Straight continuation alone
hit 34/443. That is a useful comparison for the next study, not grounds
to change the predeclared control or tune for a particular map afterward.

These are smaller fold-trained replicas, not scores for the frozen app,
the two-hour searches or live predictions. Each game has one evaluation
pick from a pipeline that excluded it; games serve other roles in other
rotations. All five batches were sealed before evaluation. A full replay
from scratch reproduced the training, calls, decisions and report. The
[protocol](https://github.com/cody-raves/Ring-Console/commit/bd2bc455b011344d7ca156e9f54ae3b44499eaff)
was published before the pilot. No rule was promoted.
