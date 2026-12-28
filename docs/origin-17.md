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
