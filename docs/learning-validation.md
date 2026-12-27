# R5 learning and validation · development pilot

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
