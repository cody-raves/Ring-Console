# Elite80 v3: location, direction and distance through R5

Can the selector learn why one candidate beat another and still find a good
R5 when it has to predict every intermediate ring? This is an archive experiment.
It does not change the live predictor or any prospective scores.

**Result: keep v2 frozen.** With measured previous rings, v3 gained nine
first-pick hits but lost 16 compared with gen128. Both methods missed every
R5 when starting from R2 alone.

## First-pick results

| Inputs | Targets | v2 hits | v3 hits | v2 mean IoU | v3 mean IoU |
|---|---:|---:|---:|---:|---:|
| Measured, development | 93 | 17 | 15 | 47.66% | 44.87% |
| Measured, historical check | 56 | 12 | 7 | 43.70% | 39.88% |
| Measured, combined | 149 | 29 | 22 | 46.17% | 42.99% |
| Opening only, combined | 149 | 23 | 20 | 33.20% | 31.40% |

The paired change in measured hit rate was −4.7 percentage points (whole-match
bootstrap 95% interval: −11.0 to +1.4). This is not evidence of an improvement.
The reported v2 comparison is the simple gen128 selector, not the later
[R5 context experiment](elite80-v2.md), which scored 4/32 with measured R4.

| Round | Targets | Measured hits v2 / v3 | Opening-only hits v2 / v3 | Opening-only targets with a winner v2 / v3 |
|---|---:|---:|---:|---:|
| R3 | 65 | 23 / 17 | 23 / 17 | 65 / 65 |
| R4 | 52 | 4 / 4 | 0 / 3 | 22 / 23 |
| R5 | 32 | 2 / 1 | 0 / 0 | 2 / 3 |

R3 is identical across input modes for a given selector. Only the 84 later
targets test error accumulation. With measured parents, the grid contained
an 80% winner on all 149 targets.

## Where R5 went wrong

**Opening only:** for v3, 13 of 32 actual R5s were out of reach after the R3
pick. Another 16 were lost at R4. On the three remaining paths, the selector
missed the winning candidates. The v2 breakdown was 13, 17 and two.

This is a hindsight check on the fixed predicted R5 radius. Even without
grid spacing, the R5 center can move no farther from its predicted ancestor
than the difference in their radii. We measured the best possible overlap by
moving toward the real center up to that limit. Adding more R5 candidates
inside the same predicted R4 cannot recover the 29 infeasible v3 cases.

**Measured R4:** the v3 first pick hit 1/32, with 28.99% mean IoU. Six targets
had a winner in the spaced top five. Only the first pick counts.

| Map | v3 R5 hits | Mean IoU | Turn alone fixes | Distance alone fixes | Both must change |
|---|---:|---:|---:|---:|---:|
| World's Edge | 0/15 | 23.79% | 12 | 0 | 3 |
| E-District | 1/11 | 29.37% | 4 | 1 | 5 |
| Storm Point | 0/6 | 41.30% | 6 | 0 | 0 |

These are exact grid alternatives checked after scoring. A direction sweep
offers more alternatives than a range sweep. The result does not establish
that heading is easier to learn. On the one E-District hit (81.54% IoU),
clearance, openness and connected terrain outweighed the runner-up's
direction advantage. Both finalists had the same travel distance.

## What the learning loop changed

At 1, 4, 16, 64, 128 and 256 updates the fixed-step development scores were
8, 12, 16, 17, 16 and 16 hits out of 93. The final historical check therefore
used 64 updates. The stricter nested development score was 15/93, because
each outer fold had to choose its own stopping point without its test games.

| Measured-prefix diagnostic | Hits /149 | Historical hits /56 | R5 hits /32 |
|---|---:|---:|---:|
| Full v3 | 22 | 7 | 1 |
| Remove location | 10 | 9 | 0 |
| Remove direction | 30 | 10 | 2 |
| Remove distance | 21 | 7 | 0 |
| Remove interactions | 24 | 8 | 1 |

Removing explicit heading terms helped in aggregate, but still trailed v2
on the historical games. Location can also encode direction indirectly.
These are diagnostics with fixed weights, not retrospectively selected winners.
The next question is whether scoring an earlier choice for the later
possibilities it preserves helps more than refining R5 alone.

## Follow-up: can a choice keep R5 in play?

Keep the v3 ranking and all its fold-specific stopping points fixed. Add one
bonus at R3 and R4 only. For each training candidate, check whether an R5
circle of the forecast size could fit inside it and achieve at least 80% IoU
with that training game's actual R5. This gives a possible/impossible label,
not a promise that the later selector will find that circle. Only 19 development
games reached R5. Each complete training game gets equal weight, with equal
weight for the two classes within an informative round.

The model learns from measured training prefixes. When forecasting, it sees
only the current prefix, terrain and training-game memory. The bonus uses a
fixed half-strength scaling relative to the spread of v3 scores, capped for
nearly flat signals. It can change the predicted parents but never directly
changes the final R5 ranking. All fold models and the final model are sealed
before replay. The two primary checks are the number of opening-only paths
that still offer an 80% R5 candidate and the number that actually pick one
first. Earlier-round hits and mean IoU are reported to show the trade-off.

### Results: more options survived, but the first pick still missed

| Opening-only R5 check | v3 | With future bonus |
|---|---:|---:|
| Geometrically possible after R3 | 19/32 | 19/32 |
| Winning R5 available after R4 | 3/32 | 5/32 |
| Development games with a winning option | 3/19 | 4/19 |
| Historical games with a winning option | 0/13 | 1/13 |
| First pick at 80%+ IoU | 0/32 | 0/32 |
| Mean R5 IoU | 4.96% | 6.35% |

All three previously reachable R5s remained reachable. The two extra options
were on Storm Point (development) and World's Edge (historical). This is
a small descriptive gain, not evidence of reliable improvement. The paired
95% whole-game bootstrap interval for the R5 mean IoU change was about
−0.04 to +3.32 percentage points.

We replayed the five reachable paths and sorted the 513 R5 candidates by
their original scores. The first 80% winner ranked **44th, 152nd, 177th,
185th and 375th**. None made the spaced top five either. Four misses
required changing both heading and travel distance. Turning alone would
have fixed the other one. These checks used the reveals after the picks,
not as inputs to the ranking.

| Opening-only performance | v3 hits | Bonus hits | v3 mean IoU | Bonus mean IoU |
|---|---:|---:|---:|---:|
| R3 | 17/65 | 17/65 | 56.10% | 57.01% |
| R4 | 3/52 | 3/52 | 16.81% | 17.06% |
| R5 | 0/32 | 0/32 | 4.96% | 6.35% |
| Development | 14/93 | 13/93 | 34.14% | 33.92% |
| Historical check | 6/56 | 7/56 | 26.86% | 29.32% |
| Combined | 20/149 | 20/149 | 31.40% | 32.19% |

With measured prefixes the bonus reduced first-pick hits from 22 to 20
out of 149. All measured R5 picks remained identical as required. We are
not promoting this variant. The next test should distinguish choices that
merely leave a winning option from choices that a later selector can rank
highly, using predicted parents from other training folds.

## Follow-up: learn which paths make winners recognizable

This comparison starts from the same R2 opening and the frozen future-bonus
selector. Keep the first choice plus spaced alternatives at R3 and again at
R4, giving eight by eight paths. Each path uses its own predicted parents.
The original path is always included. Score all 513 R5 candidates per path
with the unchanged R5 selector. No reveal enters the path generator.

Compare two learned signals on these identical paths:

- **Available:** credit a path if any R5 candidate reaches 80% IoU.
- **Rank-aware:** give zero without a winner, otherwise give
  1 / log2(1 + rank) for the first winner in the raw ranking. A first-place
  winner gets full credit. This is a training target, not an evaluation hit.

Both models use the same features and regularization. Each path describes
the previous locations, headings, distances, the final first pick and how
strongly the final selector prefers it. Both pay the same penalty for
departing from the earlier top picks. One path is selected before scoring;
no credit for the best of 64.

Only development matches with a measured R5 supply labels. To make each
training example, exclude both its own match block and the outer evaluation
block from the model generating its paths. The final training pass excludes
each example's own block. Keep the historical games out of all training.
Primary outcome: first-pick R5 hits across all 32 available R5s. Also report
R5 reachability, the best possible results among the paths as hindsight
diagnostics, and the cost to earlier rings. This is an opening forecast
only, not a change to measured-prefix or blind calls.

### Result: the final ranking limits the benefit of more paths

**Neither learned method picked an 80% R5 winner first.** With the R5
selector fixed, even someone who knew which of the 64 paths to take after
seeing the result could have hit only 2/32. That ceiling applies to these
paths and this selector, not to the game. If we also let that person choose
any of the 513 final circles per path, the number rises to 31/32.

| Archive R5s | A winner anywhere on any path | A path with a winner ranked first | Rank-aware pick hit |
|---|---:|---:|---:|
| World's Edge | 14/15 | 1/15 | 0/15 |
| E-District | 11/11 | 1/11 | 0/11 |
| Storm Point | 6/6 | 0/6 | 0/6 |
| All | 31/32 | 2/32 | 0/32 |

The first two columns are hindsight checks, not predictions. Of 2,048 paths,
206 contained a winner and only two ranked one first. Both were in the 13
historical games. The 19 development games contained no first-place winner
on any of their evaluation paths. Branches from one game are not extra games.

| Opening-only method | Chosen path contained a winner | R5 first hits | R5 mean IoU | All first hits | All mean IoU |
|---|---:|---:|---:|---:|---:|
| Original future bonus | 5/32 | 0/32 | 6.35% | 20/149 | 32.19% |
| Learned availability | 3/32 | 0/32 | 3.49% | 14/149 | 27.76% |
| Learned rank-aware | 3/32 | 0/32 | 2.81% | 15/149 | 27.27% |

The rank-aware choices scored 9/93 in held-out development folds and 6/56
on historical checks. The three available R5 winners on selected paths ranked
15th, 168th and 358th. Neither new method is promoted. The next useful test
is to isolate the R5 first choice with measured R4 and compare it to simple
movement controls. All results here are archive replays, not fresh blind tests.

## Measured R4: does a learned first pick beat simple movement?

We used the same measured histories, 513 positions and predicted radius for
every rule. The movement rules take the nearest grid point to the specified
move. All learned first picks come from the existing sealed evaluations.

| R5 first pick | Development hits /19 | Historical hits /13 | Total hits /32 | Mean IoU |
|---|---:|---:|---:|---:|
| Keep the R4 center | 0 | 0 | 0 | 35.08% |
| Repeat the last move, capped to fit | 0 | 2 | 2 | 34.33% |
| Repeat heading and fraction of available travel | 1 | 2 | 3 | 36.57% |
| v2 gen128 | 1 | 1 | 2 | 32.01% |
| v2 context | 2 | 2 | 4 | 34.25% |
| v3 | 1 | 0 | 1 | 28.99% |

Compared with repeating the proportional move, context added two hits and
lost one. The paired 95% whole-game bootstrap interval for the change in hit
rate spans −6.25 to +12.50 percentage points. Neither that comparison nor
the 2–2 historical tie establishes an advantage. The six first picks combined
contained a winner in just 6/32 games, even though all 32 full grids did.
Picking between these six outputs cannot solve the remaining 26 cases.

Holding the context model's travel distance fixed and allowing any heading
after the reveal would cover 20/32, including its four hits. Holding heading
fixed and allowing any distance would cover 6/32. These are hindsight
diagnostics, not an accuracy claim. The grid offers 64 directions but only
eight nonzero travel distances. A direction-only change cannot recover all
the misses. No policy was trained or selected in this comparison.

## Genesis pilot: let a failed first pick suggest the next test

Use only the 40 development games (93 targets, 19 R5s). Keep the 25 historical
games, live sessions and production models outside the experiment. Start from
the frozen gen128 scores for 513 candidates per measured prefix. Each of five
searches excludes a different block of whole games. Within the remaining
games, the starting scores and winner-history features for each example
also exclude its own inner block.

Each cycle compares missed picks with the mean features of the 80% winners
on the same training example. Try single features and products from 27
ingredients, conditional on map, round or prior motion. Try both signs.
Test simpler versions of the leading proposal by removing edits, factors
or conditions. Up to four edits can accumulate. After five cycles without
an improvement, restart from the best recipe and original control.

An inner challenger must add hits across multiple blocks, survive dropping
the most helpful game, and avoid reducing R5 hit count or overall mean IoU
versus the control. Search scores are reused and can overfit. The pilot
budget is 600 cycles per search, including the first 100. Freeze all five
sets of first picks before comparing against the excluded games. The
experiment tests the search procedure, not one deployable model. No
automatic promotion or changes to blind records.

### Genesis pilot result: do not promote

The five searches ran 3,000 cycles in total, comparing 113,123 recipes
across folds (112,487 distinct recipe descriptions). They changed their
preferred recipes 81 times. Restarting from cycle 50 reproduced the same
cycle-100 checkpoint, including the record of rejected changes.

| Measured inputs | gen128 hits | Genesis hits | gen128 mean IoU | Genesis mean IoU |
|---|---:|---:|---:|---:|
| R3 | 14/40 | 12/40 | 63.10% | 57.25% |
| R4 | 2/34 | 3/34 | 35.77% | 33.13% |
| R5 | 1/19 | 2/19 | 36.45% | 30.59% |
| All | 17/93 | 17/93 | 47.66% | 42.98% |

Each search found 9–16 extra first-pick hits on the examples it repeatedly
used for feedback. On excluded games the five net changes were 0, −1, +1,
0 and 0. Three hits were gained and three lost. Average overlap fell by
4.68 points (paired whole-game bootstrap 95% interval: −8.32 to −1.23).
These are reused archive games, not prospective results.

This is evidence of overfitting to the feedback examples. Of the 81 recipe
changes, 58 occurred in the first 100 cycles per search and just three in
the final 200. A better next experiment is to challenge a frozen proposal
on a separate group of training matches before accepting it, with a fixed
limit on how often that group can be consulted. More cycles alone do not
generate more independent matches.

### Genesis two-hour challenge · 2026-12-27 UTC

Started at 00:41 UTC, with two hours of search time. This is a measured-prefix
archive experiment on 40 development matches (93 targets). The 25 historical
check matches and prospective tests are excluded. The comparison is against
the frozen gen128 first pick on the same 513 candidates per target.

Five searches run in parallel. Each holds out whole matches for final scoring
and reserves a second group of 6–7 matches for a single challenge. Discovery
uses cross-fitted scores and winner examples rebuilt without either group.
The searches alternate fresh starts with descendants of their strongest
surviving recipes. An attempt is a recipe evaluation within one search batch;
different batches can repeat a recipe.

**Rejection rules fixed before the run:** try opposite signs and simpler
recipes, then vary the strengths of the edits together by ±25%. At each
strength, the net gain in first picks reaching 80% IoU must remain positive
when any one discovery block is left out of the tally. No round can lose net
hits, and mean IoU must not fall. Rank survivors by worst retained hit gain,
then worst overall gain, worst mean improvement and simplicity.

Each search gets one finalist and no retries on its challenge games. Require
a net hit gain, no round losing hits, no mean IoU loss and no net hit loss
when any single game is omitted. Otherwise use gen128. Seal all final picks
before scoring the excluded matches. No automatic promotion.

**First checkpoint:** 58,759 attempts. Of 77 changes that improved a
discovery search's local best, 10 failed the stress checks. All five
searches have provisional candidates. These counts measure search activity,
not accuracy. Challenge and final scores are pending.

**24-minute checkpoint:** 174 verified batches, 10,169,299 recipe attempts.
Of 9,391 local improvements, 1,376 failed stress checks. All five searches
still have provisional candidates. The cumulative leader-change count
stayed at 85 between batches 121 and 174. These numbers describe discovery
only; challenge and outer accuracy are pending.

**Half-hour update (34 minutes):** 232 verified batches and 13,556,744
attempts. Two new leaders broke the earlier plateau, bringing the total to
87 leader changes across the five searches. Stress checks rejected 1,868
of 12,491 local improvements. All five candidates remain provisional; no
held-game results yet.

**Near the one-hour mark (57 minutes):** 371 verified batches, 21,709,462
recipe attempts. Stress checks rejected 3,087 of 20,136 local improvements.
None of the 5,341,203 attempts since batch 280 displaced a leader. Across
the five overlapping discovery subsets, the equally weighted first-pick
hit rate was 37.7% for the leaders versus 18.4% for gen128; mean IoU was
55.1% versus 46.7%. Four leaders gained 2–4 net R5 hits apiece at nominal
strength; one tied. These are selection results, not unseen-match estimates.
The one-shot challenges and final scoring are still pending.

**90-minute checkpoint (91 minutes):** 602 verified batches, 35,230,321
recipe attempts. Stress checks rejected 4,961 of 32,532 local improvements.
Six changes since the one-hour update brought the total to 95. The leaders
held through the last 4,445,929 attempts. Their average discovery hit rate
rose to 38.4% and mean IoU to 55.7%. All five gained 1–4 net R5 hits over
gen128 at each tested strength. The discovery subsets overlap; the one-shot
challenge and held-match scores remain pending.

**Final result: keep gen128.** The two-hour run completed 790 verified
batches and 46,293,857 recipe attempts, including repeats. The search
changed leaders 98 times. Stress checks rejected 6,469 of 42,392 local
improvements. The leaders reached 39.0% first-pick hits on overlapping
discovery subsets. That gain did not carry over to held-out matches.

Two of five finalists passed the one-shot challenge. The other three
reverted to gen128 for 54 of 93 targets. Of the remaining 39 picks,
32 changed. One crossed 80% IoU upward and three dropped below it.
The sealed results cover 40 archive matches, not a new live blind test.

| Held-out targets | gen128 hits | Genesis hits | gen128 mean IoU | Genesis mean IoU |
| --- | ---: | ---: | ---: | ---: |
| All | 17/93 (18.3%) | 15/93 (16.1%) | 47.7% | 46.3% |
| R3 | 14/40 | 12/40 | 63.1% | 61.6% |
| R4 | 2/34 | 2/34 | 35.8% | 34.8% |
| R5 | 1/19 | 1/19 | 36.5% | 34.5% |

Fallback alone does not explain the R5 tie. Ten picks fell back, one
approved pick stayed the same, and eight changed. Two of those eight
improved overlap and six lost overlap; none crossed the 80% threshold.
The challenge, final picks and report were verified. No model was promoted.

### Genesis 1 second generation · 2026-12-27 UTC

Does changing search strategy after a plateau help more than continuing
V1? Both arms start with the same five verified V1 discovery leaders, one
per split. Neither reads the parent's challenge decisions or final picks
during search. The original leaders also remain a frozen comparison.

The two-hour paired search uses matching seeds and equal cycles, alternating
inherited and fresh proposal pools. The standard arm keeps V1's search.
After 15 minutes without a stronger stress-tested leader in a split, the
adaptive arm switches that split's proposal method. It cycles through
balancing evidence across games and blocks, recombining existing rules,
prioritizing reachable late-ring misses, and the standard method. It keeps
the incumbent on ties. Different numbers of duplicates and simplification
checks can give different attempt totals.

The first verified batch reproduced 19,938 attempts per arm with no leader
changes. The final test compares both arms, the unchanged V1 leaders and
gen128 on the same 93 archive targets. Challenge failures fall back to
gen128. This is a repeated development comparison, not a fresh blind test.
No live match or model update is part of the search.

**90-minute checkpoint (verified through minute 93).** All five adaptive
splits first switched at batch 50, just over 15 minutes in. Counts below
are cumulative at the first complete paired batch after each milestone.

| Minutes | Batches | Standard attempts | Adaptive attempts | Leader changes (standard / adaptive) | Switches |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | 95 | 1,901,624 | 1,910,982 | 1 / 0 | 10 |
| 60 | 200 | 4,009,861 | 3,926,400 | 1 / 1 | 15 |
| 90 | 307 | 6,157,438 | 6,082,198 | 3 / 3 | 25 |

Through 325 verified batches: 6,518,331 standard and 6,434,300 adaptive
attempts, 28 switches and no retries. Standard last changed at batch 273,
adaptive at 283. On one discovery split adaptive's transfer rule kept the
same 14 net hits and improved mean IoU gain from 9.46 to 9.86 points versus
the inherited leader's gain. The five splits overlap; these are search
diagnostics, not held accuracy. No challenge or final evaluation yet.

**Two hours · completed and verified.** All 465 paired batches, challenge
decisions and final reports verified. Standard tried 9,323,940 recipes
and changed leaders three times. Adaptive tried 9,154,348, switched strategy
34 times and changed leaders four times. No retries. Original V1 and both
continuations each passed two of five one-shot challenges and fell back
to gen128 on the other three.

| Held archive (40 matches) | First pick ≥80% | Mean IoU | R5 ≥80% | R5 mean IoU | Picks changed vs gen128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| gen128 | 17/93 | 47.66% | 1/19 | 36.45% | — |
| Original V1 | 15/93 | 46.29% | 1/19 | 34.52% | 32 |
| Standard continuation | 14/93 | 46.00% | 1/19 | 34.65% | 33 |
| Adaptive continuation | 16/93 | 46.83% | 2/19 | 37.26% | 32 |

Adaptive changed seven picks versus standard, gaining one R3 and one R5
hit without losing any. Versus original V1 it changed four picks, three
at R5, for one additional R5 hit. It still trailed gen128 overall by one
hit and 0.83 percentage points of mean IoU. These are reused archive
matches, not live blind tests. No model was promoted.

### Offline registration check · dim HUD borders

Two visible panels failed the frozen brightness check before rim detection.
A separate trial checks contrast and the narrow border's intensity profile
without moving or rescaling the map. It registered all five inspected frames
from one session, including the two rejected frames, with eight aligned
landmarks each. The unchanged rim tests then passed on both rejected frames.
Seven synthetic panel tests passed. These examples explain the failure;
they do not estimate the false-acceptance rate. No retrospective calls or
scores were added. The trial is not enabled for live use.

### Genesis Forge · ingredient discovery pilot

**Forge generated new measurements and tests, but did not improve selection.**
It reached 80% IoU on 15 of 93 first picks versus 17 for gen128. This is a
measured-prefix replay on 40 development games, not a new blind test. It
ran separately from the two-hour search.

A measurement reads the static terrain mask inside each candidate circle.
It chooses a bearing relative to movement, an earlier heading or the map
center, then a window over 24 spokes and six sampling depths. It can count
open samples, completely open rays or transitions between blocked and open
ground. It can also subtract one window's reading from another. Open sample
share is not an estimate of land area.

**How rejection informed the next test.** Each of five searches proposed
16 measurements per generation for eight generations. A proposal had to
improve first-pick hits over gen128 even without any one discovery block,
without losing hits in any round or lowering mean IoU. Forge tested the
opposite sign, ±25% strength, ±15° rotations and a change of radial extent
chosen from the rotation results. It also tried simpler versions where
possible. If a simpler measurement matched or beat the original, the simpler
one could enter the next generation for its own tests.

Of 640 proposals across the five searches, 219 passed the initial checks
and 45 survived the additional tests. Of 87 targeted follow-ups to rejected
ideas, 15 survived. In one case the search replaced a count of terrain
transitions with the share of open samples while retaining a corridor
measurement. This simpler contrast passed its challenge. The experiment
does not establish that adaptive follow-ups outperform fresh proposals.

**Evaluation.** Each split reserved whole games for a one-shot challenge
and a separate outer evaluation. A control tested each of the 27 existing
inputs individually with the same strength choices. Both arms sealed all
challenge picks before challenge scoring, used the two-hour run's vetoes
and fell back to gen128 on rejection or no nominee. Outer picks were sealed
before final scoring. Neither held group supplied feedback to its search.
The control was not matched for search budget or spatial tests.

| Selector | Challenge passes / nominees | Changed picks | R3 / 40 | R4 / 34 | R5 / 19 | Total / 93 | Mean IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gen128 | — | — | 14 | 2 | 1 | 17 | 47.66% |
| Existing-input control | 2 / 3 | 13 | 14 | 3 | 1 | 18 | 48.33% |
| Forge | 3 / 4 | 10 | 12 | 2 | 1 | 15 | 47.35% |

Nine of Forge's ten changed picks were R3, one was R4 and **none was R5**.
Two R3 hits dropped below 80%, and no miss became a hit. The control gained
one R4 hit. Neither result warrants promotion. A useful next check for R5
is to measure whether an ingredient changes the ordering of the leading
candidates at all, before spending more cycles on it. No saved model or
blind score changed.

### Genesis V2 · recursive ingredient evolution

This separate archive pilot asks whether inventing ingredients improves a
recipe search with the same proposal budget. It uses the 40 development
matches (93 targets), not live calls or historical check games. It does not
use the ongoing two-hour run's leaders. The development archive has informed
earlier experiments; this is exploratory, not a new blind test.

Both searches get the same five splits, 24 generations per split and 24
proposals per generation. Each proposal tries eight signed strengths. The
control uses only the 27 existing ingredients. The other search can invent
terrain measurements after the first generation. Four proposal slots go to
invention, increasing to eight after two generations without a new leader.
These slots replace ordinary proposals. Stress and removal tests are extra.

For recurring misses, the search compares the selected center with the
average center of the candidates that would have reached 80% IoU. Each
missed target gets one vote. Those corrections guide the bearing and depth
of new terrain measurements. The search also mutates earlier survivors and
tries fresh measurements. Every third generation revisits R5 when at least
two games still have R5 misses with a winning alternative.

A new term must improve hits on the focused misses and over the recipe
before the term was added. Tests include reversing its sign, varying
strength, dropping a block of matches, removing terms and rotating new
measurements. Each invented ingredient must contribute a net hit when
compared with removing its terms. Only discovery survivors can enter later
recipes. Each split keeps its own library and rejection history.

Both searches nominate once per split, with the same challenge rules and
gen128 fallback. Final picks include a reporting-only comparison that drops
all terms using invented measurements without changing the remaining weights.
Picks are sealed and reproduced before scoring. No held results go back into
the search.

**Pilot result: one additional R5 hit; no direct gain from the invented
measurement.** All four seals verified. Each search arm tried 2,880 recipe
proposals at eight strengths (23,040 evaluations), plus 2,192 extra checks
for the combined loop and 974 for the fixed-input control.

| Archive selector | Challenges passed | Picks changed vs gen128 | R3 / 40 | R4 / 34 | R5 / 19 | Total / 93 | Mean IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gen128 | — | — | 14 | 2 | 1 | 17 | 47.66% |
| Fixed-input search | 0/5 | 0 | 14 | 2 | 1 | 17 | 47.66% |
| Genesis V2 | 1/5 | 10 | 14 | 2 | 2 | 18 | 48.10% |

Across the five separate searches, Forge proposed 756 measurements: 348
guided by misses, 84 mutations and 324 fresh draws. The libraries retained
76 entries (70 distinct definitions). Later proposals used retained entries
694 times, counting each proposal once. Three of the five nominees used
invented measurements. Only one passed its challenge. The other four splits
used gen128, as did every split of the fixed-input control.

The passing recipe reused a measurement of open ground relative to the
previous heading. Removing its term cost three R4 hits in discovery but
**changed none of the 17 held picks**, including four R5 picks. The remaining
terms alone produced the same extra hit. Compared with gen128, the recipe
changed three R5 picks, improving one and worsening two. R5 mean IoU fell
from 36.45% to 35.95%. The loop demonstrated invention and reuse, not a
reliable improvement from invented ingredients. No model was promoted.

### Genesis V2 two-hour search · 2026-12-27 UTC

The timed experiment runs separately from the original Genesis search and
the V2 pilot. It starts from fresh seeds on the same 40 development matches.
It does not import their leaders or use blind tests. This is a repeat of
an archive evaluation, not independent confirmation.

After preparation, the search has two hours to start paired waves. It finishes
the last wave before scoring. In each wave and split, V2 and a fixed-ingredient
control each get 24 generations of 24 proposals at eight signed strengths.
V2 invents and reuses measurements within a wave. Libraries reset between
waves; the best discovery recipe for each split and arm survives, with
earlier recipes winning ties. Repeated proposals are possible.

Only after the search closes does each finalist face its one-shot challenge.
Rejection means using gen128. The comparison with invented terms removed is
sealed alongside the final predictions, so it cannot influence selection.
Report first-pick hits at 80% IoU and mean overlap separately, including R5.
No automatic promotion.

**Stopped during discovery.** The run completed 51 verified paired waves
in about 11 minutes. Each arm made 146,880 proposals (1,175,040 strength
evaluations). In the next wave, a worker failed to draw an eligible new
combination for one slot in 96 attempts. This is a local sampling limit,
not evidence that all possible recipes were tested. The incomplete wave
is excluded. The run stopped before the one-shot challenge, so there is
no held-match score, ingredient-removal result or promotion.

### Genesis V2 recovery run · 2026-12-27 UTC

This is a new two-hour archive search with fresh seeds. It does not inherit
the stopped run's leaders, counts or time. The paired budgets, ranking,
challenge, fallback and ingredient-removal comparison above are unchanged.

After 96 unsuccessful draws for a slot, either arm can enumerate unused
legal alternatives. The search logs each rescue and still tests the full
budget. Replaying the failed discovery wave reproduced the original error.
One rescue completed that search; the other nine searches matched their
original proposal logs. This checks reliability, not prediction accuracy.

A lost worker can trigger a bounded retry of the unfinished wave with the
same seeds after the committed history verifies. The deadline stays fixed.
Integrity failures stop the run. The one-shot evaluation is never retried.

**30-minute checkpoint.** At 177 verified paired batches, each arm had
tested 509,760 proposals at eight strengths. Three of Forge's five current
leaders use invented ingredients. Its last change was at batch 82; the
fixed control last changed at 139. Neither arm needed a sampler rescue or
worker restart. These are search results, not held-out accuracy.

**One hour.** At 400 verified paired batches, each arm had tested
1,152,000 proposals. Two of Forge's five leaders included invented terms.
Its latest change was at batch 361, versus 340 for the fixed control.
There were no sampling rescues or worker recoveries.

**77 minutes.** At 510 verified batches each arm had tested 1,468,800
proposals. At batch 502, Forge improved one discovery split from +12 to
+13 first-pick hits relative to gen128. The breakdown changed from
+4/+5/+3 to +5/+6/+2 for R3/R4/R5: one more hit overall but one fewer
on R5. The fixed control had +14 on that split. Two of five Forge leaders
still used invented terms; no rescues or worker recoveries. Neither arm
has faced the held matches yet.

**90-minute checkpoint (verified at 101 minutes).** At 676 paired batches,
both Forge and the fixed control had tested 1,946,880 proposals apiece.
Two of Forge's five leaders still used invented ingredients. Forge last
changed at batch 502; the fixed control last changed at 636. Neither arm
needed a sampling rescue, and no workers were recovered. These are search
counts, not held-out results.

**Completed and verified.** All 808 paired batches, winning traces, challenge
decisions, final picks, report and removal comparison verified. Each arm
tested 2,327,040 proposals; no sampling rescues or worker recoveries.
Each arm passed one of five challenges and fell back to gen128 four times.

| Held archive (40 games) | First picks at ≥80% IoU | Mean IoU | R5 first picks at ≥80% | R5 mean IoU |
| --- | ---: | ---: | ---: | ---: |
| gen128 | 17/93 | 47.66% | 1/19 | 36.45% |
| V2 with Forge | 17/93 | 47.18% | 1/19 | 37.68% |
| Fixed ingredients | 20/93 | 48.69% | 3/19 | 40.14% |

Two Forge nominees used invented terms and one passed. The passing recipe
changed 14 picks relative to gen128, but removing the invented terms changed
**none of its 17 held picks**. The fixed control led on this sample; there is
no demonstrated gain from invention here. Archive only, no promotion.

## Related experiment

[Arbiter](arbiter.md) tests which of 11 existing forecasts to pick first.
It runs separately from Genesis and the live blind tests.

## Comparison fixed before evaluation

Use the [v2 gen128 control](elite80-v2.md) on the same 149 targets across 65
matches. A hit means the **first** circle has at least 80% intersection over
union (IoU) with the measured ring. Mean IoU is a separate metric.

- **Measured prefix:** give both selectors the true preceding rings. This tests
  which of the same 513 candidates they put first.
- **Opening only:** start both at R2. Each selector takes its own unrounded R3
  and R4 picks as inputs. Recompute the terrain, bearing and travel features
  each time. Count every available reveal even if the earlier path left no
  winning candidate. Never substitute a later measurement into this path.

Train on sets of 80%+ winners, one vote per target, with separate learning
signals for heading and travel distance. Share evidence across maps and rounds
while allowing local differences. Withhold the entire example match when
building its winner-history features. Explain the top choice by its score
margin over the runner-up; also remove each feature group and its interactions
to test how first picks change. These checks explain the ranking, not the
game's internal algorithm.

Use nested five-fold splits of the 40 development matches. Choose among
1, 4, 16, 64, 128 and 256 updates by the most first-pick hits on inner
validation games, breaking ties toward fewer updates. Seal the final selector
before checking the other 25 historical matches. Both sets have been studied
before: neither is a new blind test.
