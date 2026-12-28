# Origin 10 · When should a specialist override the R5 pick?

## Registered before the run

**One final R5 call per game.** Start with the frozen Origin 08 learned
first pick before rejection or retry (the rank-one choice in Origin 09).
Keep the same measured R1–R4 prefix and the same 64 mixed-distance
proposals. The specialist can keep this pick or replace it with one
alternative from the other 63. No new centers, extra credit for a
shortlist, changes to existing models or promotion.

Use the pinned Origin 02 historical split. Learn only from 310 public
World's Edge and Storm Point games. Hold out an entire map (133 public
E-District) and separately 142 tournament games (73 WE, 69 SP).
These games are excluded from the new fits. Origin 09's analysis of these
same cohorts informed the hypothesis, so this is not a project-untouched
test or evidence of live blind performance. No reserved blind or live
data. Check original inputs, IDs, opening separation, fit and decisions.

1. **Propose.** A new regularized within-game ranker learns the 80%
   hit indicator with mean overlap as a secondary signal. Use travel,
   alignment to previous shifts and map center, nonlinear and contextual
   terms, 2D reference identity, openness, local height and support.
   Do not use game IDs, split labels or map names as features.
2. **Decide.** Build one row per development game by five-fold
   cross-fitting. For each fold fit disposable copies of the original
   scoring rule and the new proposer using only the other four folds.
   Predict the original and best distinct alternative for the omitted
   games. Learn a regularized estimate of switching gain using the two
   score margins, travel, direction, recent history and terrain contrasts.
   Target = difference in hit indicators plus 0.1 times the difference
   in IoU fractions. Switch only on positive predicted gain; ties stay.
   No threshold search. This is gate training, not an evaluation score.
3. **Test.** Freeze gate and proposer (the latter refit on all 310)
   before processing held games. Use the actual stored Origin 08 fit
   for the incumbent, not a proxy. Check the original rank, 2D reference
   and retry decisions. Seal all held choices in a separate receipt
   before the historical R5 target query. Independently check every IoU.
   Compare also with always taking the challenger, and rotating the new
   specialist's 3D inputs 90° while leaving the incumbent and menu fixed.

Primary: paired ≥80% wins gained vs lost against the original rank-one
pick on ED, one-sided exact p ≤.05. Require more hits and no decrease in
mean IoU in **both** transfers. To claim practical progress also require
more hits than 2D, the original retry result and always switching in
both. Report descriptive controls, changes on switches and paired
whole-match 95% bootstrap intervals (19,999 draws). No retuning after
the transfer. Publish aggregate findings only.

## Implementation freeze

[Registered plan](https://github.com/cody-raves/Ring-Console/commit/deca833851e0c817a52474bc318059c16efd1031).
111 Origin tests passed, including an omitted-label perturbation, single
vs batch prediction, missing height, ties and paired scoring. Implementation
manifest SHA-256 before the transfer:
`b36b1f0abe76375ebdded2695abab29b71960beb9f96e2fbeaf0ddefb574c260`.

The proposer uses 25 features and the gate 20. Both use standardized
ridge regression (scale floor .05, clipping at four standard deviations,
mean squared loss plus squared-weight penalty .15 and .75 respectively).
The proposer centers inputs and target within each game. Its target is
the ≥80% indicator plus 0.1 × IoU. The gate predicts the difference in
this utility, not a calibrated probability. Compare scores at 12 decimals.
No hyperparameter selection or tuning using the transfer results.
Origin 08 and 09 have separate read-only receipt chains. The new R5
receipt is checked by the archive reader before any historical R5 reveal.
