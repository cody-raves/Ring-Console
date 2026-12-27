# Origin 01 · what information changes the next bearing?

Registered before scoring · 27 December 2026. Separate historical research.
No production model, adviser, blind ledger, live or reserved evaluation data.
Development: the pinned 443 Atlas public games. Transfer: the same unflagged
142 PL/Playoffs games as Axiom (73 World's Edge, 69 Storm Point). They are
excluded from all Origin fitting but previously studied by the project.
This is not new blind evidence. No retraining on transfer results.

## Five tests, one primary transition

Predict R4 from measured R1–3, where Axiom Twins saw paths separate.
The question is whether each signal assigns more probability to the actual
direction on held-out games. Positive means better. Also report how often
the first pick reaches 80% intersection over union (IoU) and mean IoU.

1. **History.** Does adding the incoming displacement to current map and
   position beat map and position alone? Challenge by exchanging incoming
   displacements between nearby same-map parents in the evaluation set.
2. **Destination.** With the same inputs and estimator, aim toward the
   predicted R5 center bearing from R3 instead of directly learning R4.
   Compare to direct R4 using position, motion and terrain. Only development
   R5s are training labels; never supply the actual test destination.
   This tests the value of aiming ahead, not when a server chooses a point.
3. **Environment.** Add static obstruction at proposed centers, paths and
   disks to position and motion. Challenge with the same measurements
   rotated 180 degrees around the parent. The mask is not proof of legality.
4. **Persistent match signature.** Beyond the same direct predictor,
   does the previous step's unusual travel length help? Subtract the mean
   fraction traveled among the 16 nearest same-map development parents
   at that earlier step, excluding self. Interact that residual with local
   and incoming directions. Exchange residuals as in test 1. This is one
   observable proxy for persistence, not a measurement of hidden state.
5. **Randomness.** Is the full predictor indifferent to the actual turn
   versus its reflection across the incoming axis? This null preserves
   travel and absolute turn. Report separately when each side has similar
   open disk area (within five points) and the same center mask status.
   A reflection can violate unobserved constraints. This tests fair left/right
   symmetry, not determinism or the presence or absence of a random generator.

## Fixed design and decision rules

- One conditional softmax over 64 absolute directions, spaced 5.625° from
  +x. Target nearest bearing, first index breaks ties. One equal-weight
  row per game. The call travels 87.5% of available room; radius fraction
  .533 for SP R3, .615 for other R3 and .5 thereafter. Undefined target
  directions contribute zero to paired contrasts (omit from fit); no
  incoming axis means zero mirror contrast. Keep all games for IoU.
- Position: axis components, projections on inward unit and scaled
  center displacement, and squared inward alignment, pooled and by map.
  History adds incoming alignment, square and alignment times pull.
  Terrain adds open center, seven interior path samples and 48 disk
  samples (fractions). Signature adds residual times incoming and inward
  alignment. Normalize each column by its development RMS after centering
  across headings (floor .01). Minimize mean negative log probability
  plus .005 × half squared weights; 300 full-batch gradient steps from
  zero, learning rate .1. No tuning, feature selection or adviser inputs.
  For exchanges pair nearest remaining parents greedily by distance
  within map, cycling the final three if odd. No outcomes used to pair.
- Seal and read back all probability vectors and first choices before
  querying each target round. R3 then R4 then R5; actual earlier rings
  replace guesses. R3 and R5 are secondary, not additional routes to pass.
  No signature before R4 and no destination beyond R5.
- Primary: per-game log probability of observed bearing minus comparison
  log probability, in natural log units. Test 5 compares observed and
  reflected bearings under the signature model. Paired 95% percentile
  intervals over whole games; one-sided centered bootstrap tests for
  1–4 and independent paired sign flips for 5 (19,999 each, seeds 271240
  and 271241, plus-one correction). Holm across the five primary tests,
  cutoff .05. Require positive gain, both maps positive and, for 1/3/4,
  improvement over the corrupted input as well. A failed test does not
  exclude other mechanisms. Report absolute log gains, interval and
  first-pick rescues/losses separately. No change to deployed models.
  Intervals condition on fixed fits, not repeated search or refitting.

## Implementation freeze

24 synthetic checks passed before archive scoring, including rejection of
premature queries, altered receipts, wrong rounds, label leakage and
invalid probabilities. Two implementations cross-check first-pick IoU.
Local implementation manifest SHA-256 (canonical filename-to-digest map):
`ea73ff67d5db34deb57b311ddf3d8203336bea65b968929348623dc2f4e15a87`.
The plan and this digest precede the first historical run. Only aggregate
research notes are public.
