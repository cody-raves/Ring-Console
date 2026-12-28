# Origin 10 · When should a specialist override the R5 pick?

Follow-up: [Origin 11 · preserving R5 winners in two slots](origin-11.md).

**Research only.** The specialist got 17 first-pick hits against 14 for
the original ranker, but always taking the proposed alternative got 23.
The override rule did not pass the registered test. No model was replaced.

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

## Held historical results

Cells show first-pick hits (R5 IoU ≥80%) and mean IoU across **all**
games, including the ten with no winning option. These are historical
transfers, not new blind games. The tournament column pools WE and SP.

| One pick per game | E-District (133) | Tournament (142) | Total (275) |
|---|---:|---:|---:|
| Origin 08 rank one | 6 / 34.44% | 8 / 33.04% | 14 / 33.72% |
| Learned override | 8 / 35.11% | 9 / 34.19% | 17 / 34.64% |
| Always take the alternative | 12 / 35.83% | 11 / 34.12% | 23 / 34.94% |
| Origin 08 after retry | 8 / 32.68% | 11 / 34.13% | 19 / 33.43% |
| 2D reference | 12 / 34.65% | 11 / 35.64% | 23 / 35.16% |
| Rotated 3D control | 13 / 35.02% | 10 / 33.32% | 23 / 34.14% |

The specialist changed 191/275 calls. On those games mean IoU went
from 33.41% to 34.73%. It rescued 13 misses and lost 10 winners.
On the 84 calls it kept, it saved three winners but passed up nine.
The rotated control got more hits but lower mean IoU than the specialist;
this does not establish a benefit from correctly oriented 3D inputs.

Changes below are relative to rank one in percentage points, with
paired 95% bootstrap intervals conditional on this fit. The primary
test was E-District, not the pooled result.

| Group | Overrides | Gained / lost | Hit rate change | Mean IoU change | Exact one-sided p |
|---|---:|---:|---:|---:|---:|
| E-District | 84 | 5 / 3 | +1.50 [−2.26, +6.02] | +0.67 [−1.71, +3.12] | .3633 |
| Tournament | 107 | 8 / 7 | +0.70 [−4.23, +6.34] | +1.15 [−1.97, +4.26] | .5000 |
| Combined | 191 | 13 / 10 | +1.09 [−2.18, +4.36] | +0.92 [−1.08, +2.88] | .3388 |

Tournament hits went from 5 to 3 on World's Edge (73 games) and
3 to 6 on Storm Point (69). Neither the primary nor practical threshold
was met. No retuning or promotion.

## Where the winners disappeared (post-run diagnostic)

Of 275 games, 265 had a winning option among the 64 candidates. Only
one game had both proposed picks win. The original alone won 13 and
the alternative alone won 22. Even choosing perfectly in hindsight
between these two would reach **36/275** (17 ED, 19 tournament).
That is a limit for this pair, not a prediction score or a limit on R5.

- 229 reachable games: neither offered pick was a winner.
- 19: one offered pick won, but the specialist chose the other.
- 17: the specialist selected a winner.
- 10: no winner in the 64.

Both picks used 87.5% of available travel on every game, despite 38–39
shorter options per game. [Origin 09](origin-09.md) found 66 games
where only shorter moves won in this menu. Across all 275 offers, not
just accepted switches, the median heading difference was 16.875°.
Only eight differed by at least 90°, including three by at least 135°.

The next test should vary the alternative itself: compare shorter
travel and wider angular separation at the same proposal budget. Check
how many winners survive into the pair, then separately measure actual
first-pick wins. Neither change has been validated here.

## Reproduction

[Implementation freeze](https://github.com/cody-raves/Ring-Console/commit/9b2d305f57c6090a62e34bf89fffb990ad476065).
The verification replay reproduced the sealed report. SHA-256 receipts:

- Protocol: `39f69eab9184eb9001c79dc9ac776ee7107d603880230d9d1cdba68325cf29c2`
- Fit: `c5d6e60bd4bd9ddb3aa41d005144dc7d713bd652ec3eedd27cf48ca413f6edbc`
- Held calls: `93ca133fd1958265b813fd4fdf34142b2cabb2255443b1aadd960333fc71b9cb`
- Report: `246df27e375579904908e66bb77de5d1f9e8eb35959efc0b7508c6010d2779a9`
