# Unified engine · paired benchmark and prospective trials

Declared December 27, 2026, before the development comparison. The aim
is to find out whether a match history improves a **single next-ring pick**
on the same transition, not to choose the best call after a reveal.

## Development only

Use the validation framework's 443 previously studied games. No challenge,
final, tournament, or prospective results. This is an in-sample pipeline
check: frozen models have seen development games. Each method sees only
the available prefix. Score R3, R4 and R5 separately. No recursive path
scores, backfilled earlier rounds or R6.

* Compare the original app, fixed research reference, single screenshot
  and tracking on identical measured inputs and reveals. Single uses only
  the latest pair. R3 is a parity check. R4 and R5 with full history test
  whether tracking adds anything over single. The fixed R5 Conductor
  snapshot and its six advisers are reported separately; moving leaders,
  unapproved experiments and future checkpoints are not substituted.
* Reject out-of-band prefixes without rescaling or relaxing tolerances.
  The initial input audit found all 133 E-District R1 radii outside the
  screenshot gate. Keep usable later pairs in a separate late-start
  diagnostic, not the full-history comparison. Report denominators.
* Seal forecast records before scoring. Report mean IoU and the fraction
  with first-pick IoU ≥80% separately, by map and round. Count wins gained
  and lost on the same calls. Resample whole games for paired 95% intervals
  on fixed predictions. These intervals do not account for model selection.
* Queue development failure reviews by disagreement, missed advisers,
  direction, distance and wide/reversal behavior. Hindsight diagnostics
  describe errors, not attainable gains. Do not refit, promote or change
  any frozen policy automatically.

## Prospective shadow comparisons

Use a separate, opt-in local ledger. Freeze methods and checkpoints before
matchmaking. Confirm map, stationary HUD, match continuity and lack of
earlier disclosure. Check landmarks, panel and both rims. On each accepted
HUD2–4, record all eligible calls with one timestamped SHA-256 commitment,
then check readback. A later HUD may grade only the exact earlier calls,
never regenerated ones. HUD5 is terminal. Require the previous readback
strictly before the last confirmed closing bound, not just before the first
observed new HUD. Exclude missing timing, late calls, possible advance
exposure and unavailable reveals. Preserve late-start fallbacks separately.

Local timestamps and operator evidence are not an independent timestamp
authority. Report these trials separately from established blind results.
Keep live outcomes out of research and never publish captures, individual
calls, identifiers or model files. No app or Pages changes.

## December 27 · development replay results

**No promotion.** Tracking and single agreed on every R3. The tracked R4
forecast moved too little. At R5 the six advisers often did not offer a
winning direction. This is a test of the frozen prototype, **not** a blind
score, a completed Conductor V2 result, or a reason to change the app.

**Important lookup overlap.** In a post-hoc check, 227 of the 310 full-history
games matched a same-map R2–R4 trajectory in the pair predictors' historical
tables (each coordinate and radius within 0.01 panel pixel). Those tables
contain subsequent moves, including endings. Pair predictions can benefit
from their own example. The other 83 games also came from development:
no group here measures generalization. Membership is diagnostic only and
must never route a prediction.

### Matched results

Each cell is **first picks reaching 80% IoU (rate) / mean IoU**. The
[method definitions](unified-engine.md) and adviser snapshot were fixed
before scoring. These are independent next-ring calls using measured
prefixes, not projections from an opening screenshot.

| Map and target | Calls | Original | Reference | Single | Tracked |
| --- | ---: | ---: | ---: | ---: | ---: |
| World’s Edge R3 | 164 | 29 (17.7%) / 55.3% | 96 (58.5%) / 79.3% | 96 (58.5%) / 79.6% | 96 (58.5%) / 79.6% |
| World’s Edge R4 | 163 | 11 (6.7%) / 37.8% | 57 (35.0%) / 64.0% | 48 (29.4%) / 62.4% | 2 (1.2%) / 35.9% |
| World’s Edge R5 | 164 | 3 (1.8%) / 36.0% | 49 (29.9%) / 64.1% | 49 (29.9%) / 63.8% | 31 (18.9%) / 40.1% |
| Storm Point R3 | 146 | 0 (0.0%) / 39.4% | 75 (51.4%) / 77.0% | 71 (48.6%) / 75.4% | 71 (48.6%) / 75.4% |
| Storm Point R4 | 146 | 7 (4.8%) / 30.1% | 55 (37.7%) / 66.7% | 54 (37.0%) / 66.6% | 6 (4.1%) / 40.7% |
| Storm Point R5 | 146 | 4 (2.7%) / 31.7% | 56 (38.4%) / 64.9% | 52 (35.6%) / 62.5% | 33 (22.6%) / 43.0% |
| E-District R4 (late) | 112 | 5 (4.5%) / 27.0% | 9 (8.0%) / 43.2% | 10 (8.9%) / 41.5% | 10 (8.9%) / 41.5% |
| E-District R5 (late) | 133 | 6 (4.5%) / 31.9% | 0 (0.0%) / 37.3% | 0 (0.0%) / 35.4% | 0 (0.0%) / 35.4% |

Of 1,329 potential comparisons, 929 had a full prefix and 245 used a late
pair. All 133 E-District openings failed the frozen radius gate; 21 also
failed for the R4 pair. The remaining exclusion was one off-panel World’s
Edge R4 candidate. No rescaling, zero scores or filling in missing calls.
An initial replay stopped at this geometry error before producing a score;
the completed replay excluded that row for every method.

Tracking versus single across both full-history maps. Differences in
percentage points; brackets show 95% paired intervals (4,096 whole-game
resamples of fixed calls). The last two rows are exploratory.

| Comparison | Tracked vs single hits | Gained / lost | Hit-rate difference | Mean IoU difference |
| --- | ---: | ---: | ---: | ---: |
| R3 · 310 | 167 vs 167 | 0 / 0 | 0 [0, 0] | 0 [0, 0] |
| R4 · 309 | 8 vs 102 | 6 / 100 | −30.4 [−35.9, −24.6] | −26.2 [−29.2, −23.3] |
| R5 · 310 | 64 vs 101 | 47 / 84 | −11.9 [−19.0, −4.8] | −21.7 [−25.9, −17.3] |
| R4 · outside lookup tables, 83 | 5 vs 15 | 3 / 13 | −12.0 [−21.7, −2.4] | −14.9 [−20.4, −9.4] |
| R5 · outside lookup tables, 83 | 19 vs 16 | 17 / 14 | +3.6 [−9.6, +16.9] | −4.7 [−13.6, +4.4] |

### What to test next

* **R4 travel and bearing.** Median travel as a share of available center
  movement: tracked 47.8%, single 82.7%, observed 91.9%. The tracker chose
  averaged movement 242/309 times. On 204 of 301 misses, supplying either
  the correct distance or the correct bearing alone still fell short. Test
  travel and heading separately and together, with the pair as a control.
* **R5 choice set.** Conductor step 92 picked 64 winners (41.5% mean IoU).
  Its advisers individually: Compass V3 58 (40.2%), Arbiter 46 (39.2%),
  Compass V1 39 (38.4%), joint sector 33 (36.9%), Genesis 30 (36.7%) and
  straight 22 (36.3%). It changed 32 calls versus Compass V3, gaining
  six hits and losing none on this development set.
* The six offered a winner on **83/310** games; 19 were selection misses.
  The unfiltered 64 bearings at 87.5% travel offered **164 additional**
  opportunities. In 63 cases neither menu worked. These counts use the
  answer after the fact: 247/310 possible is **not** 247/310 predicted.
  Test the full grid with adviser signals, then test travel separately.
* Keep lookup data on the training side of each split. Require a locked
  candidate to outperform controls on fresh matches without sacrificing
  mean overlap. Do not use this review to change ongoing experiments.

### Prospective status

A separate local study was frozen at 08:25:35.090 UTC with zero matches.
An operator confirms the original PNG, HUD, continuity and timing; the
console checks the geometry, seals the roster and scores only prior
eligible receipts. Full and late starts have distinct scorecards. No
automatic submissions or training. Synthetic tests exercised the full
sequence, timing exclusions, tamper detection and early closure; those
fixtures do not count as games.
