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

### R5 cuts and successive rings · verified results

**Recalculate when the real ring arrives.** On the same 140 complete
games, the single-screenshot rule hit 97 of 420 next-ring forecasts
versus 58 of 420 when it had to commit to the whole sequence at R2.
The first call is identical. The difference comes from R4 and R5.

One hit = first pick with intersection over union (IoU) ≥80% against
the measured target. Mean IoU includes misses. Each fresh prediction
uses the latest measured pair. The opening chain uses its own predicted
pairs after R2. These are historical circles, not a new screenshot
detector test or live blind evidence.

| Hybrid V5, same 140 games | Fresh hits | R2 chain hits | Fresh mean IoU | Chain mean IoU |
| --- | ---: | ---: | ---: | ---: |
| R3 | 50 | 50 | 65.71% | 65.71% |
| R4 | 25 | 7 | 50.74% | 31.04% |
| R5 | 22 | 1 | 46.19% | 11.33% |
| All 420 calls | 97 (23.10%) | 58 (13.81%) | 54.22% | 36.03% |

Refreshing gained 22 R4 hits and lost four, gained 22 R5 hits and lost
one. Six games hit all three fresh calls vs one complete opening chain.
The two sets of forecasts themselves averaged 43.61% overlap at R4 and
11.95% at R5. The fresh advantage was +18.19 points of mean IoU (paired
95% interval +15.79 to +20.58) and +9.29 points of hit rate (+5.95 to
+12.62). Refreshing has more information; this contrast alone cannot say
whether joint selection helps.

Two of 142 openings stopped after R3 on Storm Point. The predicted R3
radius failed the next input check. No repair or replacement. Including
both openings, R3 was 50/142 (65.56% mean IoU). With a real R3, all
142 games supported another forecast: committing to V5 R5 from R3 gave
5 hits and 23.81% mean IoU, versus 22 and 45.93% with a real R4.

| Policy, 140 complete games | Fresh vs opening hits / 420 | Fresh vs opening mean IoU | All three hits, fresh vs opening |
| --- | ---: | ---: | ---: |
| Original tracker | 58 vs 51 | 44.66% vs 32.25% | 0 vs 0 |
| Lean R4, tracked R5 | 81 vs 58 | 48.85% vs 35.44% | 0 vs 0 |
| Single screenshot throughout | 97 vs 58 | 54.22% vs 36.03% | 6 vs 1 |

For the single-screenshot rule, fresh vs opening on Storm Point was
56 vs 24 hits / 201 (56.27% vs 34.22% mean IoU); on World’s Edge it
was 41 vs 34 / 219 (52.33% vs 37.68%). No E-District evaluation here.

#### Relay: same information, different decision

The 443-game development pass selected four same-map neighbors and
zero extra weight on previous movement. This is a setting for this
test, not a conclusion that movement never matters. In the separate
142-game tournament replay, all three approaches saw R1 and R2 only.

| Relay at R2 | R3 hits / mean IoU | R4 hits / mean IoU | R5 hits / mean IoU | Hits / 426 | Mean IoU | Nested / 142 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Choose a whole path | 37 / 60.40% | 6 / 27.28% | 0 / 7.21% | 43 | 31.63% | 142 |
| Choose each separately | 33 / 60.84% | 7 / 28.82% | 1 / 7.57% | 41 | 32.41% | 66 |
| Choose each within the previous pick | 33 / 60.84% | 6 / 26.07% | 1 / 6.28% | 40 | 31.06% | 142 |

Joint minus independent: −0.77 points of mean IoU (95% interval
−2.20 to +0.69) and +0.47 points of hit rate (−2.11 to +3.05).
No approach hit all three rings in a game. Joint and independent
forecasts overlapped by 86.15%, 81.78% and 53.76% on average at R3,
R4 and R5. Joint selection guaranteed a nested path, but did not
demonstrate better accuracy. It also trailed the lean opening chain
on the 140 matched games (31.80% vs 35.44% mean IoU).

#### R5: what the selector could and could not fix

From measured R4, changing the whole rule to Hybrid V5 gained 20 hits
and lost five. The advantage in hit rate was +10.56 points (95% interval
+4.23 to +17.34); in mean IoU it was +15.64 points (+10.62 to +20.54).

| R5 | V5 vs tracked hits | Gained / lost | V5 vs tracked mean IoU |
| --- | ---: | ---: | ---: |
| Storm Point, 69 | 17 vs 4 | 16 / 3 | 48.74% vs 33.20% |
| World’s Edge, 73 | 5 vs 3 | 4 / 2 | 43.27% vs 27.54% |
| Combined, 142 | 22 vs 7 | 20 / 5 | 45.93% vs 30.29% |

Of 142 tracker decisions, seven hit and nine passed over a winning
adviser. In 93 more, a winning heading existed on the fixed 64-direction
grid but none of the six offered it. In 33, no grid point reached 80%.
Even perfect selection from those six would have yielded **16 hits**.
V5 got 17 of its 22 hits when none of the six could win. This identifies
a candidate limitation; it does not show that any selector could find
all winning headings without the answer.

Exploratory checks against the same seven-hit control. A blocked slot
can still supply a signal. Two slots may point at the same circle.

| Change | Changed calls | Hits | Gained / lost | Mean IoU |
| --- | ---: | ---: | ---: | ---: |
| Use only Arbiter | 46 | 8 | 2 / 1 | 32.91% |
| Use only Genesis | 138 | 10 | 8 / 5 | 34.97% |
| Use only Joint | 97 | 10 | 7 / 4 | 33.91% |
| Use only straight | 109 | 9 | 6 / 4 | 35.07% |
| Use only Compass V1 | 70 | 10 | 6 / 3 | 31.75% |
| Use only Compass V3 | 14 | 7 | 1 / 1 | 30.38% |
| Block Arbiter | 4 | 7 | 0 / 0 | 30.62% |
| Block Genesis | 0 | 7 | 0 / 0 | 30.29% |
| Block Joint | 5 | 7 | 0 / 0 | 30.43% |
| Block straight | 0 | 7 | 0 / 0 | 30.29% |
| Block Compass V1 | 11 | 7 | 1 / 1 | 30.84% |
| Block Compass V3 | 32 | 5 | 1 / 3 | 29.63% |
| Omit term: distinct alignment | 8 | 6 | 0 / 1 | 29.95% |
| Omit term: joint / last turn cosine | 5 | 7 | 0 / 0 | 30.43% |
| Omit term: local clearance | 1 | 7 | 0 / 0 | 30.72% |
| Omit term: v3 / SP | 6 | 7 | 0 / 0 | 30.57% |
| Omit term: v3 / last turn sine | 14 | 7 | 1 / 1 | 30.38% |

Blocking Genesis or straight as final picks had no effect here. No
single term removal increased hits. Neither finding justifies deleting
their input signals. Test V5 as a standalone R5 challenger before
investing further in ranking the same six choices. Keep the R2 path
as a preview and refresh each decision from actual measurements.

The sealed forecast batches reproduced the result. No predictor was
promoted. The ongoing R4 pilot and all blind records are separate.

- Final linked forecast batch SHA-256: `1365dd84225ee00e0e3124ad13af4cfb325a5b5c53ead63b8a019a6e6427bf07`
- Relay forecasts SHA-256: `60113c5e50e2fb4460504b8b9598649fac2f80beb14dd6b57a5cc5020e000bb9`
- Report SHA-256: `6a0cb07eb8871913ecfd2617790fd394e13ca9995b7106991b3cf2b7aec855fa`

## Can Evolutionary Conductor beat the simplified calls? · protocol

Dec 27, 2026. Independent, bounded follow-up to the running two-adviser
experiment. No changes to that worker, the frozen models, the 40-pair R4
pilot or the blind ledger. No new live predictions or automatic promotion.

**Use the tournament archive, not the 443 games for fitting this selector.**
V5 uses public development paths, including 227 development games in the
local tables. Use the same 142 separate PL/Playoffs games above (73 World’s
Edge, 69 Storm Point). V5 aggregates are known. This is historical
cross-validation, not a pristine test set. Do not tune after scoring.

- Predict R4 and R5 independently from measured prefixes ending at R3
  and R4 respectively. Three choices: the exact single-screenshot Hybrid
  V5 circle, Navigator direction, or the round specialist. For each of
  the latter two, vote across the five frozen development rotations;
  take the most frequent heading, breaking ties by the earliest voter.
  Keep Navigator at 87.5% travel and V5 at its native center and radius.
  Verify the adviser replays and V5 against prior seals.
- Assign whole games deterministically to five folds within map by a
  seeded hash, same folds for both rounds. Each rotation uses three
  folds for discovery (two batches), one for an independent veto, one
  for scoring. Every game contributes once per round to the score.
- Start with V5. Evolve two exceptions per round and rotation: when
  to use Navigator and when to use the specialist. Keep the original
  28 context signals; add pre-call differences in direction, travel,
  agreement and terrain relative to V5. Use the existing search and
  rejection checks, including testing simpler rules. For each exception,
  128 waves of 96 proposals each at limits of two, three and four terms.
  Prioritize the stronger discovery rank if both fire, then Navigator.
- Freeze both exceptions before the veto. On the veto fold require the
  combined policy to switch at least twice, add hits without losing mean
  IoU over V5, and match or beat a discovery-only one-condition alternative
  on both measures. Otherwise keep V5 throughout that rotation. No retry.
  Report the unrestricted nominee separately.
- Seal decisions before pooled grading. Primary question per round:
  more first picks at ≥80% IoU than V5 **without lower mean IoU**?
  Count actual switches, hits gained/lost, map splits, hits available
  among the three in hindsight and 95% paired intervals from 4,096
  whole-game resamples of fixed picks. No best-of-three credit.

### Three-way Evolutionary Conductor · historical results

**No improvement over always taking Hybrid V5.** The selectors learned
exceptions on discovery games, but all five R4 and all five R5 combinations
lost mean overlap on their own veto games. The guarded rule therefore kept
V5 on all 142 held-out games in each round. That tie is a fallback, not a
successful switch.

The comparison used 737,280 rule proposals including repeats. Each choice
used the original 28 signals plus 12 comparisons of the offered circles
with V5. Discovery nominated 10/10 individual exceptions at R4 and 8/10
at R5. Each combined pair faced a single veto, with no retries. The same
games contribute to both rounds; they are not 284 independent matches.

| First pick, 142 games per round | R4 hits | R4 mean IoU | R5 hits | R5 mean IoU |
| --- | ---: | ---: | ---: | ---: |
| V5 alone | 26 | 50.97% | 22 | 45.93% |
| Navigator | 10 | 34.74% | 10 | 35.27% |
| Round specialist | 12 | 34.60% | 11 | 33.64% |
| Switch without veto | 22 | 45.61% | 20 | 43.34% |
| Switch with veto | 26 | 50.97% | 22 | 45.93% |

**Without the veto** (diagnostic only), R4 took V5 / Navigator / specialist
84 / 34 / 24 times. It gained one hit and lost five. R5 chose them
91 / 33 / 18 times and gained two hits but lost four. Across the 109
changes, 97 changed neither the hit nor miss outcome, though the overlap
could still change.

| Unguarded minus V5 | Hit rate change, points [95%] | Mean IoU change, points [95%] |
| --- | ---: | ---: |
| R4 | −2.82 [−6.34, 0.00] | −5.35 [−8.24, −2.42] |
| R5 | −1.41 [−4.93, +2.11] | −2.59 [−5.38, +0.01] |

Guarded differences and intervals were exactly zero. Intervals resample
fixed held-out picks by match, not the fitting process. A hit requires
first-pick IoU ≥80%; the last column is **hindsight only**, not a score.

| Map | Round | V5 and guarded: hits / mean IoU | Unguarded: hits / mean IoU | At least one winning option |
| --- | --- | ---: | ---: | ---: |
| Storm Point (69) | R4 | 20 / 58.42% | 18 / 54.34% | 26 |
| World’s Edge (73) | R4 | 6 / 43.92% | 4 / 37.37% | 15 |
| Storm Point (69) | R5 | 17 / 48.74% | 16 / 48.91% | 25 |
| World’s Edge (73) | R5 | 5 / 43.27% | 4 / 38.07% | 10 |

Among all three advisers, 41 games had an R4 hit available and 35
had an R5 hit available. The alternatives could have rescued 15 R4
and 13 R5 misses, but only V5 had a hit in 22 and 16 games respectively.
This argues for protecting V5 and testing narrower exceptions on new
evidence. It does not establish a reliable trigger for switching.
No live change. No new test data were collected.

Frozen adviser calls matched their original rotation checks and evaluation
predictions. Both single-screenshot baselines matched all prior tournament
picks. A full replay reproduced the decision and report hashes.

- Selection SHA-256: `e9b68fcb91a1968f2d6e648c45cafe0eb0823ad4dd46ec9b2f58badcd4f6f8ab`
- Report SHA-256: `7b90c26356e37e83ee661b291401568e7de19a8ae13a94e0314d06e53538bd48`

## V5 Rescue Conductor · two-hour protocol

December 27, 2026. Can we detect a V5 miss **and** choose a replacement
that actually reaches 80% IoU? V5 stays the default. No change to a live
model, the separate two-adviser experiment, or any prospective trial.

- Reuse only the pinned pre-pick offers and features from the three-way
  comparison. The five whole-match rotations are fixed. Each R4 and R5
  population learns from three folds, gets one veto fold and predicts
  a fifth fold excluded from its own search and validation. Each of 142
  tournament games is scored once per round. Prior results are known:
  this is held-out historical evaluation, **not new blind evidence**.
- Search for two hours at low priority. Evolve a V5 miss alarm and
  conditional rules for Navigator and the round specialist. Start with
  short rules, expand at minutes 40 and 80, mix survivors, mutate and
  inject new rules. The alarm targets balanced separation of V5 misses
  from hits, not simply calling everything a miss. A switch requires
  both an alarm and an adviser rule; conflicts use a learned priority.
  Keep each adviser’s native circle. Never use the actual next ring as
  a signal, or an earlier prediction in place of a measured ring.
- A nominee needs positive alarm skill, ≥4 real switches, ≥2 net rescues,
  no loss in mean IoU and no net hit loss on either discovery half.
  Rank by net hits, fewer sacrificed hits, mean gain, then simplicity.
  Challenge nominees by removing conditions and by comparing against
  a single-condition switch. Freeze before the veto. No retry or access
  to another rotation’s rules. Retain V5 if no nominee qualifies.
- A veto batch must show ≥2 switches, positive net rescues, no lower
  mean overlap and no lost hits or mean relative to the simple switch.
  Seal all final decisions before pooled scoring. Report alarm quality,
  raw and guarded switches, rescues, lost hits, first-pick hits and
  average IoU against V5. Include paired 95% intervals (4,096 whole-game
  resamples of fixed predictions). Improvement requires more hits
  **and** no lower average overlap per round. No automatic promotion.
- Only verified aggregate milestones and the replayed result belong
  here. Proposal counts include repeats. A higher discovery score is
  not evidence of better predictions on the test folds.

### V5 Rescue · launch

Start 2026-12-27T18:30:37.477488+00:00; scheduled search end 2026-12-27T20:30:37.477488+00:00. Ten separate populations. The saved menus, V5 controls, fold assignments and first training checkpoint verified. Historical comparisons only.

Protocol SHA-256: 261b7c2e569426ed2a646054af92527a2efcc5d9e88dc672ca822931c05dbf4b.

### V5 Rescue · 40-minute discovery update

31,218,720 proposals including repeats; 44,853,913 condition-removal checks; 10/10 populations with a nominee. No validation or held-out result yet.

Checkpoint SHA-256: 72fd2aae944dae8f3334e26bb20f96dca79ea791ce11d70fef05b59084df54d9.

### V5 Rescue · 80-minute discovery update

54,685,920 proposals including repeats; 114,320,866 condition-removal checks; 10/10 populations with a nominee. No validation or held-out result yet.

Checkpoint SHA-256: 1f128a3e0c8946407003a134130a627bdcd4d7db95c38f257463fd94740beef2.

### V5 Rescue · verified two-hour comparison

72,173,280 proposals including repeats; 182,730,083 condition-removal checks; 10/10 populations with a nominee.

Historical held-out rotations, not fresh blind evidence. A hit means first-pick IoU ≥80%. The guarded choice uses V5 when a rule fails validation.

| Round | Policy | Hits / games | Mean IoU | Gained / lost vs V5 | Hit rate Δ, pp [95%] | Mean IoU Δ, pp [95%] |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| R4 | V5 | 26 / 142 | 50.97% | — | — | — |
| R4 | Without veto | 23 / 142 | 46.19% | 2 / 5 | -2.11 [-5.63, +1.41] | -4.78 [-7.28, -2.48] |
| R4 | Guarded | 26 / 142 | 50.97% | 0 / 0 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| R5 | V5 | 22 / 142 | 45.93% | — | — | — |
| R5 | Without veto | 18 / 142 | 41.72% | 1 / 5 | -2.82 [-6.34, +0.00] | -4.21 [-7.11, -1.36] |
| R5 | Guarded | 22 / 142 | 45.93% | 0 / 0 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |

Paired intervals resample whole games with choices fixed, not refits. Rescuable misses are counted in hindsight only.

**R4:** 0/5 rotations passed. 0 switches, 0 on V5 misses. Rescued 0 of 15 possible misses (Navigator 0, specialist 0). No switches: a fallback tie, not an improvement.

**R5:** 0/5 rotations passed. 0 switches, 0 on V5 misses. Rescued 0 of 13 possible misses (Navigator 0, specialist 0). No switches: a fallback tie, not an improvement.

R4 before veto: alarms on 59/116 V5 misses and 13/26 V5 hits. Balanced accuracy 50.43%.

R5 before veto: alarms on 76/120 V5 misses and 8/22 V5 hits. Balanced accuracy 63.48%.

Selections and scores reproduced. No promotion. Decision SHA-256: f835d5e90b34fac686b4303a9a8eabd0cdfee1d16a241bd0c932ae435bd62a89. Report SHA-256: 4aa6c47a9cc28381467b1a52bff7469a017e0903940cff8eafd9d87e545ffbea.
