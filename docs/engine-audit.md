# Which parts of the unified preview earn their place?

December 27, 2026 · Frozen component review. No model, app, live ledger,
reserved cohort or scheduled run changes. This is an exploratory audit:
existing aggregate results were already known. Nothing here promotes a rule.

## Comparisons specified before the new component checks

- Reconcile the sealed [Navigator](navigator.md), [Oracle and Velocity](oracle-velocity.md)
  and [Conductor V2](conductor-v2.md) development evaluations. Same 443
  matches, five rotations, one evaluation per game per round. Compare each
  candidate with continuing straight at 87.5% travel. Separate raw choices
  from validation fallbacks. Count changed predictions, ≥80% IoU hits
  gained and lost, mean IoU and variation by map and fold. R4 and R5 are
  different decisions; neither is a recursive opening prediction.
- R4: does adding distance to direction help? What did the direction gate
  reject? R5: do equally scoring direction methods hit the same games?
  How much does learning distance change a straight call? Keep each
  original study's primary test and fallback distinct.
- R5 six-adviser ablation: replay the fold-specific six-choice control.
  Forbid one output slot at a time and take the next highest score,
  holding all scores and adviser signals fixed. Count unique winning offers,
  actual heading changes, gains and losses. This tests the value of an
  output slot, not the cost or effect of removing its inputs. These are
  fold-trained replicas, not deployed checkpoints.
- Separately inspect the [unified preview](unified-benchmark.md) on its own
  matched development calls. Distinguish trajectories in the pair lookup
  tables, the other 83, and late starts. Check the R4 averaging branch
  and the R5 Compass V3 fallback. Membership is an after-the-fact audit,
  never an input. This preview may have seen its own examples.
- Use paired whole-match comparisons, 4,096 fixed-pick resamples for key
  contrasts. Intervals do not cover retraining, model selection or multiple
  comparisons. A useful lead needs more first-pick hits without a lower
  mean. Retain the simpler comparison when evidence is mixed. Fresh,
  separately locked blind tests are required for promotion.

## Decision: test a simpler R4 first

Keep measuring every ring. Test using the latest pair for the R4 call instead
of overriding it with the tracked prediction. That still leaves R1–R4
available for R5. Keep the current preview as the control. **No live change.**

A hit means the first call reached 80% intersection over union (IoU).
The hit count and the average overlap answer different questions.
All results below are development results. The two analyses reuse history
and are not two independent confirmations. The ongoing specialists and
new Conductor experiments are not included.

### What the frozen preview actually does

[Routing](unified-engine.md) uses Hybrid V5 for the single screenshot,
R3 and late starts. With complete history it switches to movement confidence
for R4 and the earlier six-adviser Conductor snapshot for R5.
Navigator and Conductor V2 are not those routes.

The full-history replay includes World’s Edge and Storm Point. Of 310
games, 227 have matching R2–R4 trajectories in the pair lookups, which
can include their own endings. The 83 outside those tables are a subset,
**not unseen games**. The table uses only matched calls; one off-panel R4
was excluded for every method.

| Round and sample | Original app | Hybrid 2 reference | Single V5 | Tracked |
| --- | ---: | ---: | ---: | ---: |
| R3 · 310 | 29 | 171 | 167 | 167 |
| R4 · 309 | 18 | 112 | 102 | 8 |
| R5 · 310 | 7 | 105 | 101 | 64 |
| R3 · outside 83 | 7 | 26 | 21 | 21 |
| R4 · outside 83 | 6 | 12 | 15 | 5 |
| R5 · outside 83 | 3 | 13 | 16 | 19 |

**R4: which part of tracking hurts?** Replace only an averaging decision
with the V5 call already recorded on the same match. All other tracked
calls stay untouched. The denominators include unchanged calls.

| Sample | Times averaged | Hits recovered / given up | Hits before → after | Hit rate change, pp [95%] | Mean IoU change, pp [95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full R4 | 242 | 74 / 3 | 8 → 79 | +22.98 [18.12, 28.16] | +20.32 [17.48, 23.18] |
| Outside lookup | 61 | 10 / 1 | 5 → 14 | +10.84 [3.61, 18.07] | +12.71 [7.56, 17.82] |

On those 61, averaging missed all 32 wide turns. Of 60 misses, supplying
the true bearing alone would fix four, true travel alone six, and 50 needed
both corrected at the forecast radius. This hindsight diagnostic suggests
that only improving angle while keeping the averaged travel is a poor bet.

Replacing the *other* R4 decision as well adds just one net hit outside
the lookup (three gained, two lost). Using V5 throughout gives 15/83
versus 5/83 and 52.99% versus 38.07% mean IoU. This simpler variant is
the first comparison to run prospectively; the extra one hit is uncertain.

**R5: keep the distinction between generating a winner and choosing one.**
Outside the lookup, tracked beat single on hit count (19 vs 16; 17 gained,
14 lost), but mean overlap fell from 47.83% to 43.11%. The 64 tracked misses
break down into distinct failure modes:

- 6 times another one of the six advisers already had a hit.
- 46 times none did, but a different heading on the 64-way grid at 87.5%
  travel would have hit.
- 12 times even that grid had no hit. A selector restricted to that grid
  cannot repair these misses. Check travel, angle resolution and radius.

These are limits observed after reveal, not predictions. Switching all
310 preview calls to Compass V3 changes 32 actual headings and costs six
hits (64 → 58). Joint added four, Compass V1 and Genesis one each. Arbiter
was selected 11 times but gave the same heading as V3 every time. On the
83, V3 alone got 18; only Genesis added a net hit. The adviser snapshot
is fixed at step 92, not the later five-rotation models.

**E-District is separate.** All 133 openings failed the R1 radius check.
Late starts produced identical tracked and single picks: 10/112 at R4,
0/133 at R5 (original app 6/133 at R5). Investigate the input geometry
and fallback separately. Do not relax the gate or pool late starts with
complete prefixes.

### What survives testing on held-out development folds?

Each row below uses 443 games across three maps, once per target. These
are saved predictions on each rotation's evaluation fold, not training
scores. The archive has been studied repeatedly. Compare with continuing
the previous heading at 87.5% of available travel, **not** with the
screenshot engine above. Each cell shows hits / mean IoU. A gate is the
original study's check before evaluation; failures use the original fallback.

| Target and algorithm | Before gate | After gate |
| --- | ---: | ---: |
| R4 straight | 26 / 32.72% | — |
| R4 Navigator direction | 47 / 36.09% | 34 / 34.13% |
| R4 Navigator distance | 27 / 32.47% | 26 / 32.72% |
| R4 Navigator both | 47 / 35.84% | 38 / 34.80% |
| R4 Velocity | 28 / 32.30% | 26 / 32.72% |
| R5 straight | 34 / 36.08% | — |
| R5 Navigator direction | 34 / 33.31% | 34 / 36.08% |
| R5 Navigator distance | 39 / 36.84% | 34 / 36.08% |
| R5 Navigator both | 38 / 34.08% | 34 / 36.08% |
| R5 Oracle | 27 / 32.56% | 34 / 36.08% |
| R5 Velocity | 36 / 36.85% | 33 / 36.13% |
| R5 Conductor V2 | 34 / 33.31% | 30 / 34.56% |

**R4 direction is the strongest algorithm lead.** Before the gate it
changed 433 calls, gained 46 hits and lost 25. Net gains by fold were
+8, +5, +4, +3, +1; by map +7 World’s Edge, +11 Storm Point, +3 E-District.
Wide turns (sectors 2–6) accounted for 18 of the 21 net extra hits.
The hit-rate difference was +4.74 pp [0.90, 8.58] and mean IoU +3.37 pp
[0.33, 6.48]. Adding distance changed 172 calls, gaining two hits and
losing two, with 0.24 pp less mean overlap. The direction gate accepted
3/5 rotations; vetoes avoided eight losses but missed 21 rescues.
The gated net gain was eight hits (+1.81 pp [−1.13, 4.74]). R4 was
secondary. Review what the gate rejects; do not turn it off retrospectively.

**R5 has no validated upgrade here.** Navigator's primary combined
test fell back in every rotation. Distance alone on a straight heading
changed 175 calls, gained six and lost one (+1.13 pp [0.00, 2.48];
mean +0.76 pp [0.51, 1.01]). Keep it as a separate test: 0/5 passed.
All-heading Conductor V2 and Navigator direction each hit 34 but shared
only six hits: 28 wins each on different games, 407 different choices.
That is a reason to study disagreements, not a rule for resolving them.
V2's check fell back to the six-adviser selector, not to straight.
Its 64 directions contained a hit on 344/443 games versus 69/443 for
the six offers. The larger menu did not produce a validated first-pick gain.

### If one R5 adviser cannot be selected

These are the fold-specific six-choice replicas, starting at **30/443**.
Keep every adviser input, forbid just one final slot and choose the best
remaining score in the original tie order. A sole offer means no other
slot could hit on that game, whether chosen or not. Gains and losses are
from **blocking** that slot. These effects are not additive.

| Blocked slot | Selected | Sole offers | Headings changed | Gained / lost | Net hits | Mean IoU change, pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Compass V3 | 8 | 3 | 5 | 0 / 1 | −1 | −0.25 |
| Compass V1 | 8 | 2 | 7 | 1 / 0 | +1 | +0.47 |
| Arbiter | 115 | 9 | 94 | 3 / 3 | 0 | −1.30 |
| Genesis | 90 | 7 | 77 | 0 / 4 | −4 | −0.48 |
| Joint sector | 183 | 0 | 99 | 3 / 5 | −2 | −0.65 |
| Straight | 39 | 8 | 28 | 1 / 3 | −2 | +0.01 |

Blocking Genesis cost four with no offsetting wins; blocking Arbiter
traded three wins on World’s Edge for three on E-District. Joint never
offered a unique winner, yet removing its slot still cost two hits:
the runner-up need not be the other winning vote. Compass V1 is a weak
candidate for a smaller output menu, but only seven headings changed and
the earlier snapshot points the other way. Do not delete these advisers.
Even the full selector lost to straight on both metrics in these rotations.

### How to use the next batch

1. **Cut redundant work before cutting evidence.** In a separate prototype,
   compute the identical World’s Edge / Storm Point pair forecast once
   per request. Defer unused R4 diagnostic circles, not the votes that
   decide the action. Reuse identical features only when the inputs and
   version match. Keep distinct adviser weights, independent lock checks,
   the four comparison calls and all screenshot gates. Require identical
   circles, decisions and rejections before adoption. No speedup measured.
2. **One primary comparison.** Before a fresh batch, freeze the sample
   and stopping rule, versions and straight-through V5 versus tracked R4
   comparison. Keep average-only replacement as a diagnostic. Track R4
   direction-only and R5 straight-with-learned-distance as separate
   challengers only after fixing a real checkpoint for each. Five rotation
   outputs are not a deployable checkpoint. Keep Oracle, Velocity and
   Conductor V2 off the default route. No additional router is justified yet.
3. **Use every disagreement.** Seal each prediction before reveal. On
   eligible matched games report changed calls, rescues, losses, both
   missed, hit rate and mean IoU by round, map and starting mode. After
   reveal, tag wide turns and separate absent candidates from wrong
   selections and grid limits. Keep rejected and missing cases in an
   exclusion count, never a zero. Use failures to design the next
   development test, never to retune or regrade this version.
4. **Require repeatable evidence.** Prefer the simpler route unless a
   frozen alternative improves first-pick hit rate with paired uncertainty
   clear of zero and no drop in mean overlap. Keep live blind, recursive,
   late-start and historical scores separate. No automatic promotion.

The audit verified the source, cohort, prediction and report seals and
reproduced saved scores before substitutions. Four synthetic checks cover
duplicate headings and ties, invalid scores, equal rates hiding different
wins and preserving the full denominator. No retraining or blind records
were needed.

## Lean R4 · comparison declared before the tournament replay

December 27, 2026. Change only the **full-history R4** choice to the same
Hybrid V5 call that a single HUD3 screenshot produces. Continue measuring
every round. R5 still uses measured R1–R4 and frozen Conductor step 92.
The comparator is the **original unified tracker**, not the older app
default. Require identical R3, R5, single and late-start behavior. No
fitting, new distance choice, recursive substitution or automatic promotion.

- **Historical transfer:** 142 clean tournament games outside the 443
  used to propose the change (73 World’s Edge, 69 Storm Point). No
  E-District tournament sample. Exclude flagged or mixed sources and
  near-duplicate openings. Verify no pair lookup matches. Freeze both
  R4 calls from R1–R3 before retrieving R4, then both R5 calls from
  R1–R4 before retrieving R5. Use the original geometry exclusions on
  both sides; count exclusions. These games have been studied elsewhere
  in the project. They are not a fresh blind test.
- **Fresh comparison:** register a separate rule on the existing receipt
  stream before any eligible matchmaking. First 40 eligible full-prefix
  R4 pairs in reveal receipt order, all supported maps, one per match.
  Use the sealed single column vs unified at R4; both use the unified
  column at R3 and R5. No retroactive locks, outcome-dependent stops,
  missing-as-miss, or inclusion of late starts. Keep local operator
  evidence separate from independently verified blind results.
- **Primary:** first-pick IoU ≥80% for lean minus tracked R4. Count
  rescues and losses. Report paired 95% intervals from 4,096 whole-game
  resamples and mean IoU. Show map results separately. Require a positive
  lower hit-rate difference bound and no loss of mean IoU for a follow-up;
  the fresh comparison is a pilot, not authorization to switch models.

### Lean R4 · verified historical transfer results

[Plan recorded before scoring](https://github.com/cody-raves/Ring-Console/commit/be7d68b996b4f86abba10d6371c19909105a7c00).
No games excluded from the 142 eligible tournament matches. No R2–R4
lookup matches at the audit tolerance. These are **not new blind matches**.
They are separate from the 443 development games and have been examined
in other studies. Controls are the frozen unified tracker throughout.

| R4 | Tracked hits | Lean hits | Rescued / lost | Mean IoU tracked → lean |
| --- | ---: | ---: | ---: | ---: |
| World’s Edge | 0/73 | 6/73 | 6 / 0 | 36.08% → 43.92% |
| Storm Point | 2/69 | 20/69 | 20 / 2 | 39.82% → 58.42% |
| Combined | 2/142 (1.41%) | 26/142 (18.31%) | 26 / 2 | 37.90% → 50.97% |

All 142 R4 calls changed. First-pick hit rate rose by **16.90 percentage
points** (paired 95% interval +10.56 to +23.24). Mean IoU rose by 13.07
points (+8.12 to +17.79). The benefit was larger on Storm Point.
This supports the simpler R4 comparison, not a claim of 80% coverage.

**R5 parity:** zero changes in 142 calls, 7/142 hits and 30.29% mean IoU
for both. The tracker used the actual measured R4 for R5, never its
earlier R4 guess. No speed or R5 improvement claimed.

The R4 lock was read back before any R4 targets were queried, then the
R5 lock before R5 targets. The saved report reproduced from both locks.
33 synthetic and regression tests passed, including full screenshot
sequences for the three supported maps, exclusions and score direction.

- R4 batch SHA-256: `50a4d3c75310de7e7950839c530f382a885e2a1033eb3986e0b9ba443d5b6322`
- R5 batch SHA-256: `388ddd42fbeb70bdbaf3ccc2bd6b1c4cb07f4cc7f546f6912faea5453715f1f8`
- Transfer report SHA-256: `46a16b467afcfdca11d136255a376a0f7fca06489ea0d1ece2a7e35b23625fbb`

### Fresh R4 pilot · registered, 0/40 at registration

Only matches whose pre-connection cutoff is strictly after
**2026-12-27 17:19:55.605204 UTC** can enter. Both calls are already
part of the same frozen [trial](unified-benchmark.md) receipt. A separate
read-only scorecard takes the first 40 eligible R4 pairs and reports
aggregate results only after 40. The source console still shows its own
results. Local receipts are not independent timestamps. No trial,
model, blind ledger or deployed app was changed by this registration.

Registration SHA-256: `ec2e292b2317355f7768d7a56d50e565ae66f40b2212ae71662b40507f60b133`
Receipt SHA-256: `50a64bf3f1c53f35739266616535498628ddccff9d37c5261fbe09a81669bc05`

## R5 cuts and successive rings · declared before comparison

Dec 27, 2026. Two questions: which R5 choices rescue misses, and how much
accuracy is lost if we commit to later rings before seeing the next one?
Use the same 142 tournament games as the lean R4 comparison. The original
R5 result is known. This is a historical diagnostic, not a new blind test.

1. **Opening HUD2:** given only R1 and R2, commit to R3, R4 and R5.
   Each later forecast sees earlier predicted circles, never later evidence.
2. **Updated HUD3:** given measured R1–R3, commit separately to R4 and R5.
3. **Updated HUD4:** given measured R1–R4, commit separately to R5.

At each horizon compare the original unified path, lean R4 with tracked
R5, and a path using the single-screenshot rule throughout. The primary
R5 contrast is the single-screenshot rule (Hybrid V5) versus the frozen
six-adviser tracker (Conductor step 92), both from actual HUD4. This swaps
the whole prediction rule, not just the heading. Test the earlier commits
separately. Record invalid calls and compare on matched cases. Seal all
calls at one horizon before reading any additional measured circles.
Never replace an earlier prediction. Stop at R5.

Report first-pick IoU ≥80%, mean IoU, rescues and losses, map splits,
and 95% intervals on paired differences (4,096 whole-game resamples).
Also count fully successful paths, not just individual hits. No credit
for the best branch after reveal. Distinguish when a miss had a winning
adviser, a winning direction only outside the six, or no winner on the
fixed 64-heading grid at 87.5% travel.

For full HUD4 only, also test each adviser alone, prohibit each final
slot once while keeping its signals, and omit each of the five active
selection terms once without refitting. Preserve tie order. Count actual
changes in circles. These secondary checks are exploratory, not additive
or corrected for multiple comparisons. No training, deployment, new live
locks or changes to the existing R4 comparison.

### Relay · same-information follow-up, specified before the replay

A small, isolated succession specialist tests whether choosing one
coherent path helps when independent calls get **exactly the same**
information. Do not change the existing predictors or run a timed search.

- Fit on 443 public development games only. Use the existing five
  whole-game folds for training-side parameter choice. No tournament
  outcomes for fitting. Rank same-map analogues by opening R2 position
  and previous movement, normalized to available travel. Test 4, 8, 16,
  32 neighbors with movement weights 0, 0.5 or 1 alongside location.
  Choose one setting by pooled development mean IoU of both versions
  together, breaking ties by smaller neighbor count then lower weight.
- Translate each analogue's R3–R5 shifts into a nested path from the
  observed R2, using fixed map radii. Exclude any invalid path. Use
  equal weight across eligible neighbors. Score each candidate circle
  by mean overlap against the corresponding ring of that same set.
  **Joint:** one analogue maximizing the mean of all three scores.
  **Independent:** maximize each score separately. No true future
  information in either. Ties go to the earlier ranked analogue.
  Count incompatible independent paths, do not silently repair them.
  Also compare a greedy continuation restricted to nested choices.
- Main contrast: joint minus independent mean three-round IoU on
  matched tournament games. Separately report hits and overlap by
  round, complete three-hit paths, nesting and agreement between
  forecasts. Compare opening versus refreshed forecasts separately:
  refreshing has an information advantage. Use paired whole-game
  intervals. Neither development selection nor this reused tournament
  archive is blind evidence. No automatic promotion.
