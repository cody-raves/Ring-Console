# Origin 17 · Is changing this R5 call worth the risk?

## Protocol before fitting

[Origin 16B](origin-16.md) sometimes overturned an already good pick.
Predict the **effect of switching**, not the true angle. One original
and one challenger per game. No edited predictor, live calls, blind
tests, reserved challenges, final labels or R6. Aggregate publication only.

- Reuse the verified 246 historical training games and separate 310
  public World's Edge / Storm Point matches. The latter are unseen by
  these fits, **not** untouched by the project. Earlier results motivated
  this test. Treat all findings as historical, not prospective validation.
- Compare full Origin 14 (incumbent) against the top full-circle 16B
  score **before** its old confidence guard, so the learned policy can
  accept or reject any proposed change. Both use R1–R4 history, static
  terrain, 64 headings, travel 87.5% of legal displacement and radius
  half R4. If they agree, keep. No alternative selected after reveal.
- Make out-of-fold training pairs with the five prior map-stratified
  folds. For held fold k, refit temporary 14 replicas excluding k.
  Within the other four folds, generate each j's inputs to the side
  model from 14 trained without either j or k. Fit a temporary 16 side
  model on those four folds only, then use its probabilities and own
  prior with 16B to propose on k. Verify fold isolation by changing the
  held labels with membership fixed. Eligibility for the 246 is itself
  conditioned on earlier four-way geometry checks; no such filter on
  the 310. Training and test populations differ.
- On disagreements, each game votes once for rescue (original below .8
  IoU, challenger at or above), loss (reverse), or neutral (both or
  neither). Fit a three-class linear softmax. Features: turn size in
  half-turns, side confidence, predicted keep probability, original
  score advantage over challenger, adjusted challenger gain, original
  margin outside ±45°, change in alignment with last movement, and
  change in supported disk fraction. Training mean and SD, scale floor
  .05. Mean cross entropy plus .10 times half squared slope norm,
  unpenalized intercepts, no class weighting, tuning or threshold sweep.
  Override only if predicted rescue probability exceeds loss probability
  at 12 decimals. Otherwise keep. Compare with constant training frequencies
  for the same three outcomes on disagreements.
- Verify frozen 14, 16 and 16B artifacts, lock the gate and read back
  all 310 decisions and probabilities **before** querying those R5
  outcomes. Compare to never switch, always take the challenger, and
  the old 16B guard. Count hits, rescues, losses, mean IoU and changes.
  Report the pair's hindsight ceiling, not as a forecast. Compare net
  hits with uniformly selecting the same number of disagreements on
  each map (exact without-replacement null), separating skill at picking
  switches from the effect of making fewer switches.
- Primary success vs never switch: more ≥80% first hits and no lower
  mean IoU on **each map**, pooled paired one-sided exact p ≤ .05.
  Bootstrap 95% intervals use 19,999 whole-game draws conditional on
  the fit. All 310 games count, even if no 80% heading exists.
  Other contrasts and probability scores are diagnostic. No automatic
  promotion, even if the primary comparison passes.

## Implementation seal

Plan `94dc50218c64099d127cf841beb3682854f01448`. Before fitting,
171 tests passed, including a tiny exhaustive random-switch control,
boundary and tie handling, and accounting for neutral disagreements.
The negative control replaces all held R5-derived training tensors,
bearings and overlap labels with missing values one outer fold at a
time, with no cache shared with the check. All proposals, scores,
designs and side probabilities on that fold must reproduce exactly.

Implementation manifest SHA-256:
`d331b465b79f1fc17e590f7feb313e43d8ef28bebddbf6c30a701ec559cc7ac7`.

## Result: do not switch the engine to this rule

The original and challenger agreed on 141 games. Origin 17 accepted
165 of 169 proposed changes (97.6%). It rescued 7 qualifying R5 first
picks but destroyed 14. Four refusals prevented one loss and missed
no rescue. Every net loss came on Storm Point.

| Historical transfer | Games | Original → learned hits | Mean IoU | Changed | Rescued / lost |
|---|---:|---:|---:|---:|---:|
| World's Edge | 164 | 12 → 12 | 36.82% → 36.80% | 91 / 91 proposed | 5 / 5 |
| Storm Point | 146 | 17 → 10 | 37.33% → 33.03% | 74 / 78 proposed | 2 / 9 |
| Combined | 310 | 29 → 22 | 37.06% → 35.03% | 165 / 169 proposed | 7 / 14 |

A hit means the single chosen circle achieved at least 80% intersection
over union. First-hit rate fell from 9.35% to 7.10%, a difference of
−2.26 percentage points (95% paired interval −5.16 to +0.65, one-sided
p=.961 for improvement). Mean IoU fell 2.03 points (−4.89 to +0.81).
The previous 16B guard hit 23 times, always taking its top proposal
hit 21 times. Selecting the same switch count randomly within each map
would average −7.59 net hits vs −7 observed (one-sided p=.399). No
demonstrated selection advantage. The primary criterion failed.

### What did Origin learn?

The out-of-fold training pairs disagreed in 119 of 246 games: 9 rescues,
3 losses and 107 neutral. Just **12 games** taught it which choice
changed hit status. The transfer disagreements went the other way:
7 rescues, 15 losses and 147 neutral. The rule predicted about **+9**
net hits on accepted switches; actual was **−7**. The change in the
balance of rescue to loss matters more here than the number of neutral
examples. We cannot attribute that change uniquely to map, cohort,
the four-pass training filter or sampling noise.

Increasing supported disk fraction favored switching; a larger original
score advantage, higher keep probability and larger turns favored
staying (standardized rescue-minus-loss coefficients +.267, −.194,
−.138 and −.137 respectively). The positive intercept (+1.049) meant
the default was strongly pro-switch. These are associations learned from
the training pairs, not reliable placement rules. Three-outcome log loss
on disagreements was .5222 vs .5261 for constant training frequencies
(improvement .0039, interval −.0123 to +.0209, one-sided p=.308).

### Where the opportunity disappears

The original or its single challenger could hit in only 36 games
(17 WE, 19 SP). Even a perfect switch decision on this pair could
therefore only add seven hits to the original 29. In **211 more** a
winning heading existed elsewhere among the 64, and in 63 none could
hit at the fixed travel and radius. A better binary guard alone cannot
recover the missing 211.

Post hoc audit, **not** a new policy or multi-pick prediction: union
of the incumbent and the first k headings in the sealed unguarded
16B order, counting each game once (incumbent can also be in that list).

| k | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Games with any 80% option in that union | 36 | 47 | 60 | 87 | 121 | 183 | 247 |

On the 22 non-neutral disagreements the net probability score ranked
a rescue above a loss in 73/105 pair comparisons (69.5%; exact
one-sided label-permutation p=.081, not 105 independent observations).
WE 12/25; SP 17/20 with only two rescues. This is weak, inconsistent
evidence and no basis to tune the cutoff here.

Next discriminator: **before** training a more complex selector, test
whether a shortlist with angularly distinct candidates retains more
winners than the same number of top-ranked neighbors at a fixed budget.
Use new non-reserved history for confirmation. Still score one final
pick per game, and compare against the unchanged incumbent.

### Parallel offline code investigation

- All nine direct sites inspected for the current-radius helper read
  existing state. Two need only radius and seven also use a single
  indexed XY center; none writes a new center or compares alternatives.
  Several are similar readers, not independent lines of evidence.
  Equal start/end times switch the **radius** at equality, not the center.
- Current and safe-zone UI origins use the same absolute-position reader
  on separate entities. Its inspected path fetches one position; losing
  the tracked entity unlinks the tracking entry, not a search for a new
  ring. This does not determine how upstream entities receive positions.
- Four external registrations found across the staged survival stage /
  shrink-start / shrink-stop script hooks handled beacon cleanup, modifier
  timing and logging. None passed candidate centers. An apparent nearby
  cluster of retry, terrain area and ring-distance parameters belongs to
  **Evo Harvester** placement. All three visible calls to a separate
  airdrop validator select a mode that skips three of its rejection
  branches. Having a check in a helper is not proof it runs for rings.
- No direct ordinary BR selector or body of
  `IsPositionGoodForAnEndRing` verified. Unseen indirect or server paths
  remain open. These observations were not inputs to the model.

### Verification

All five poisoned-fold checks passed. Recomputed original and challenger
forecasts matched their pinned receipts. New fit, R4-only forecast
batch and report reproduced byte-for-byte in a read-only rerun. No
changes to frozen models, original calls or blind records. SHA-256:

- Gate: `0327538bfd87aab9ffddf3bd4bfadd784bc3f0246c8cde2be1d346d501810410`
- Decisions: `a2f37c6ca4223538d285d73c85667e65c2863785a06c2afd479c6a65c39bb0dd`
- Report: `1efb3e6ec0797c928b63963cf90ec27919d3b94cd22980e250450e545585cd31`
- Post hoc diagnostic: `aa787dc2da1522d66d6f57687368eaeda9b413db8e2cb5be3818a500a1b8f381`

Next: [Evidence and predictability audit](predictability-audit.md)
