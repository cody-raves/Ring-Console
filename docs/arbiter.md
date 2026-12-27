# Arbiter · choosing one forecast

Can a selector beat the best fixed method from discovery on matches it
has not used to learn? Arbiter chooses **one of 11 existing forecasts**.
It cannot move a circle, average two picks or change the underlying models.
A hit means the first choice has at least 80% intersection over union (IoU)
with the revealed ring. Mean IoU is a separate measure.

## Two-hour archive trial · December 27, 2026 UTC

Search started at 03:27:21 UTC. The two hours exclude preparation. This run
is separate from [Genesis](elite80-v3.md) and from live blind testing.
The historical archive has been studied before. The final games are unseen
by this selector, not fresh independent evidence for the whole project.

| Use | Whole matches | Scored R3–R5 targets |
| --- | ---: | ---: |
| Earlier reference bank only | 216 | — |
| Discovery and stress tests | 227 | 681 |
| First challenge at 40 minutes | 36 | 108 |
| Second challenge at 80 minutes | 35 | 105 |
| Third challenge at 120 minutes | 35 | 105 |
| Final later split, scored once | 49 | 147 |

Each target starts from the measured preceding rings. This tests next-ring
selection, not a recursive forecast from the opening. The menu includes
simple motion controls, terrain rules, geometry, reference-based forecasts
and a vision-based call. It is not the full Elite80 candidate grid.
Some methods produce the same circle. Agreement counts each distinct
circle once. A method switch need not change the geometry.

## How a rule can lose

Arbiter compares missed winners with its own choices and proposes new
combinations of location, direction, travel, terrain, agreement and method
preferences. Before R5 it can also test how much room remains for a smaller
ring, a geometric proxy rather than a future reveal. It records the
score difference between the winner and runner-up and each term's contribution.

Discovery tests include removing terms, perturbing rule strength by 25%,
and dropping a match or a block of matches. The default is the fixed
forecast with the most discovery hits, breaking ties by mean IoU.

At each challenge the selector seals all picks before scoring. To pass,
it must add hits, retain a gain without its best match, preserve mean IoU
and R5 hits, and cost no map more than one hit. A failed rule and rules
making identical discovery choices are retired. The next search gets
no outcomes from that challenge. Each challenge uses different matches.

The third challenge determines whether the final policy uses the nominee
or falls back to the fixed method. The final report also shows the nominee
even if vetoed, available winners, missed chances and paired uncertainty
from resampling matches. No automatic promotion.

### Two-hour result · December 27, 2026 UTC

The 11-forecast run completed 33,300,480 search attempts. Verification
checked 4,070 chained records. All three nominees failed the challenge rules:
the net hits were +1, 0 and −1. The first two lost an R5 hit; the last
also reduced mean IoU. The final policy therefore kept **continue-pull**.

| Final split, 49 games | Accepted policy | Rejected nominee | Any of 11 |
| --- | ---: | ---: | ---: |
| R3 hits | 8 | 10 | 17 |
| R4 hits | 2 | 3 | 7 |
| R5 hits | 9 | 8 | 13 |
| All first picks ≥80% | 19/147 (12.93%) | 21/147 (14.29%) | 37/147 (25.17%) |

Mean IoU was 41.50% for the accepted policy and 45.35% for the nominee.
The latter gained six hits and lost four; its paired 95% interval for
the rate difference was −4.76 to +6.12 percentage points. This later
result does not undo the veto. No live model changed.

## Matched 513-candidate pilot

This separate archive experiment asks whether Arbiter can put an 80% IoU
winner first when it can choose from the full Genesis grid. The grid has
one center and 64 directions at each of eight distances. Neither selector
can shift its pick after seeing the outcome.

Five groups of 48, 46, 45, 44 and 44 matches partition the 227 discovery
games by map and season split. For each group, both selectors start fresh
on the other four groups with the same search budget: up to 2,048 proposals
each. Each held match contributes one next-ring pick for R3, R4 and R5.
All groups' first choices and runner-up explanations are sealed before
pooled scoring. A third control takes the grid point closest to continuing
the last movement within the allowed distance.

This compares two complete selectors, not candidate count alone. The
11-choice selector can use method identity and agreement. Grid choices
use geometry, movement, terrain and room for the next ring, with a default
based on the best fixed continuation rank in training. The menus retain
their native radius rules, including a small R3 difference. Neither pilot
arm borrows the timed run's leader. No challenge or final results, live
captures or blind scores enter this pilot.

### Held-out results · December 27, 2026 UTC

Both selectors completed 10,240 proposal attempts across five folds. Rebuilding
the menus and replaying the sealed choices reproduced the scores. These are
out-of-fold archive estimates, **not** live blind results or scores from the
two-hour Arbiter run.

| First choice | Targets with an 80% option | First pick ≥80% | Hit rate | Mean IoU |
| --- | ---: | ---: | ---: | ---: |
| Arbiter, 11 forecasts | 128/681 | 68/681 | 9.99% | 40.55% |
| Continue last movement, grid | 681/681 | 74/681 | 10.87% | 38.85% |
| Arbiter, 513 circles | 681/681 | 87/681 | 12.78% | 42.18% |

The 513-choice selector gained 51 hits and lost 32 relative to the 11-choice
selector, a net **+19** (+2.79 percentage points). It had more hits in each
fold. The paired 95% interval was +0.29 to +5.29 points. Against continuing
the last movement it added 13 hits (+1.91 points), but that interval included
zero (−0.73 to +4.55). Intervals resample whole matches 4,096 times with
picks fixed; they do not account for retraining or overlapping training sets.

| Breakdown | Targets | 11 hits | 513 hits |
| --- | ---: | ---: | ---: |
| R3 | 227 | 48 | 54 |
| R4 | 227 | 10 | 16 |
| R5 | 227 | 10 | 17 |
| World's Edge | 297 | 24 | 39 |
| Storm Point | 276 | 26 | 32 |
| E-District | 108 | 18 | 16 |

**Selection remains the constraint.** The median grid contained nine winners,
yet the selector missed 594 targets. Looking back after scoring, it rescued
45 of the 553 targets where none of the 11 forecasts could hit. Where the
small menu did contain a winner, the grid selector scored 42/128 versus
68/128 for the small selector. Availability is knowable only after reveal.
A next test could use pre-reveal evidence to decide when to keep an expert
forecast and when to search the grid. Nothing was promoted.

### Switching between the two first picks · December 27, 2026 UTC

The switch did **not** improve on always taking the grid forecast. It chose
the 11-forecast pick 107 times and kept the grid pick 574 times. It gained
six 80% hits and gave up eight: 85/681 (12.48%) versus 87/681 (12.78%).
Mean IoU was 42.19% versus 42.18%. The paired whole-match 95% interval for
the hit-rate difference was −1.32 to +0.73 percentage points. It beat the
grid on one held group, tied on one, and lost on three. R3/R4/R5 hits were
53/16/16 versus 54/16/17. No model was promoted.

This exploratory follow-up reused the same discovery matches and sealed
first picks. To train a switch for each held group, the two selectors
made new predictions on each of the other four groups, always excluding
both the evaluation group and the group being predicted. Ten paired fits
covered all combinations. A single threshold on information available
before reveal had to survive threshold changes and removal of a match or
group in calibration. All five decision sets were locked before scoring.
Replaying the decisions from the sealed calibration picks reproduced the
report. No live data, timed challenges or final evaluation scores were used.

Even with hindsight, choosing the better of those two first picks would
reach only 119/681 (17.47%), including 23/227 on R5. On 562 targets both
first choices missed despite an 80% option elsewhere on the grid. This
sets a limit for switching between these two picks, not for a selector
that ranks the full candidate set.

### Which ingredients moved the first pick?

Replaying all 681 archived grid decisions reproduced the sealed first
picks exactly. The grid's internal default is a fixed rank in order of
closeness to continuing the last movement, chosen on training games. It
is not the nearest-point control or the 11-forecast selector.

| Round (227 each) | Default hits | With learned terms | Changed picks | Median rank of first 80% option |
| --- | ---: | ---: | ---: | ---: |
| R3 | 42 | 54 | 75 | 6 |
| R4 | 17 | 16 | 41 | 52 |
| R5 | 17 | 17 | 5 | 72 |

The learned terms added 11 hits overall (76 to 87), all of the net
improvement coming from R3. Mean IoU rose from 40.38% to 42.18%.
Removing one group of learned terms at a time without retraining left
83 hits without future room, 85 without map position, 86 without terrain
openness and 91 without extra movement terms. The movement-based default
and tie order stayed in place. The apparent four-hit benefit of future
room depended on one fold (+6 there, −2 elsewhere); it is not used on R5.
Group effects overlap and cannot be added. These are exploratory diagnostics,
not a new winner selected on evaluation results.

**R5:** Only 32 of 227 rankings had an 80% option within the first five.
Of 210 misses, 155 could have hit by turning at the chosen distance and
six by changing distance at the chosen heading, including two fixable
either way. Even restricting the turn search to eight random alternative
headings without replacement gives about 57 expected opportunities versus
six across all eight alternative distances (including the center). These
are hindsight opportunities, not predictions. A useful next test is to
compare round-specific rankings across different headings with the same
travel budget, retaining the simple default as a control.

### R5 shortlist diversity · December 27, 2026 UTC

The raw top five were often near-duplicates: in 174 of 227 games every
alternative center was less than 0.35 predicted radii from the first pick.
We replayed the sealed grid rankings on the same discovery games, kept the
first pick fixed and selected four backups before checking outcomes.

| Five choices | Games with at least one ≥80% IoU option | Gained / lost vs raw |
| --- | ---: | ---: |
| First five in rank order | 32/227 (14.1%) | — |
| Greedy spacing of at least 0.35 predicted radii | 54/227 (23.8%) | 27 / 5 |
| Even headings, same travel | 44/227 (19.4%) | 26 / 14 |
| Ranked headings, same travel | 56/227 (24.7%) | 34 / 10 |
| Ranked headings, any nonzero travel | 44/227 (19.4%) | 23 / 11 |

Center five 72° sectors on the first bearing and its four equally spaced
alternatives. Use the nearest grid heading to each alternative for even
spacing, or the highest-ranked option in each other sector for ranked
headings. No first choice was at the center. The same-travel ranked rule
improved availability in all five folds versus raw. Its paired 95% interval
was +5.29 to +16.30 points versus raw, but −5.29 to +7.32 versus simple
spacing (4,096 whole-game draws, rankings held fixed). These exploratory
comparisons reuse development games and are not adjusted for multiple tests.

**First-pick accuracy did not change:** 17/227 hits, 33.49% mean IoU.
This tests which alternatives survive, not whether we can select the right
one. A selector limited to the 56 successful lists would still have no
winner to pick on 171 games. No training, live data or model changes.

### R5 distance and bearing · December 27, 2026 UTC

**Knowing how far to move was not enough.** On the same 227 discovery
games, 17 first picks hit 80% IoU. Of the 210 misses, 50 had a winner
in the first pick's 72° sector at the chosen distance, 105 needed a
different sector at that distance, and 55 had no winning heading there.
These are hindsight checks across 64 directions, not first-pick scores.

With the first choice fixed, ranked backups in the four other sectors
put a winner on 56 lists. Choosing one heading uniformly in each of those
sectors at the same distance gave **46.79 expected** successful lists.
The paired difference was +4.06 percentage points (95% interval −0.55
to +8.92). That leaves open how much ranking adds beyond spreading guesses.
The expectation uses the winning fraction in each sector, not a random run.

Moving the center **7/8 of the maximum nested distance** along the
original bearing left a winner somewhere at that distance on 183 games
versus 172 for the selector. Actual first hits stayed at 17/227; mean
IoU rose from 33.49% to 34.36%. We chose this comparison after inspecting
the development archive.

**Separate test on 216 earlier games.** We sealed one R5 pick per method
from R1–R4, then scored and verified a repeat replay. The control averaged
the ranks from five frozen grid rules. The alternative changed only travel
to 7/8 of the difference between R4 and predicted R5 radii.

| Map | Games | Control hits | Fixed travel hits | Control mean IoU | Fixed travel mean IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| World's Edge | 65 | 1 | 5 | 35.96% | 39.06% |
| Storm Point | 54 | 5 | 6 | 40.95% | 41.53% |
| E-District | 97 | 9 | 9 | 34.12% | 35.31% |
| Total | 216 | 15 | 20 | 36.38% | 37.99% |

Of 111 changed choices, six gained a hit and one lost a hit. First-pick
hit rate rose from 6.94% to 9.26% (+2.31 points, 95% interval 0.00 to
+4.63). Mean IoU rose 1.61 points (+1.06 to +2.13). Intervals use 4,096
paired whole-game resamples with picks fixed. Four net hits came from
World's Edge. At fixed travel, 161 games had a winning direction versus
127 at the control distance. At the control distance, the selected sector
and the sector continuing the last movement each contained a winner in
57 games. That count says nothing about picking the exact bearing.

The earlier games were disjoint from discovery but had served as
historical references. This is an archive comparison, not fresh blind
evidence. Keep 7/8 as a control for testing direction selection. No
training, live changes, challenge data or promotion.

### R5 direction only · protocol · December 27, 2026 UTC

Before tournament scoring: hold the R5 radius at half the measured R4
radius. Move the center exactly 7/8 of the available distance at one of
64 compass headings. No center option or distance correction. Use only
the map and R1–R4 to predict. Genesis V3 evolves directional rules and
Arbiter independently searches context-dependent heading rankings.
**Primary pick:** lowest sum of the two ranks, with ties favoring
continuation of the last move, then compass index. Each model separately
and straight continuation are diagnostics. The main comparison keeps the
prior five-rule grid bearing at 7/8 travel. No best-of-two credit.

Fit on 443 public archive games (216 earlier references and 227 discovery).
Report five-fold development checks separately. Freeze all tournament
picks before scoring any of the 142 eligible Pro League and Playoffs
matches (73 World's Edge, 69 Storm Point). Exclude mixed aliases, flagged
captures and near-duplicate openings. No E-District tournament sample.
These historical matches are unseen by the new selectors but were studied
elsewhere in the project. No timed challenge, final or live blind scores.

Count one first pick with ≥80% IoU per game, including games where no
heading can win in the denominator. Report mean IoU, available winners
and paired whole-game intervals separately. One evaluation, no retuning
on tournament results and no automatic promotion.

### R5 direction only · verified results · December 27, 2026 UTC

**The combined ranking did not beat either control.** The primary call
hit 6/142 (4.23%; Wilson 95% interval 1.95%–8.91%) on the separate
tournament archive. Each first pick was locked before scoring. Repeating
the searches reproduced the model, pick and report hashes.

| First pick at 7/8 travel | Hits ≥80% IoU | Hit rate | Mean IoU |
| --- | ---: | ---: | ---: |
| Genesis + Arbiter rank sum | 6/142 | 4.23% | 33.36% |
| Genesis V3 | 8/142 | 5.63% | 34.72% |
| Arbiter | 8/142 | 5.63% | 33.16% |
| Prior grid bearing | 7/142 | 4.93% | 34.92% |
| Continue the last direction | 9/142 | 6.34% | 35.07% |

Against the prior grid the joint pick gained four hits and lost five
(−0.70 percentage points, paired 95% interval −4.93 to +3.52). Against
straight continuation it gained two and lost five (−2.11 points, −5.63
to +1.41). Intervals use 4,096 whole-game draws with picks fixed.

| Tournament map | Joint hits | Joint mean IoU | Any winning heading |
| --- | ---: | ---: | ---: |
| World's Edge | 4/73 | 33.71% | 57/73 |
| Storm Point | 2/69 | 32.99% | 52/69 |

**Distance ceiling:** 109/142 (76.76%) had an 80% option. Even aiming
directly toward the revealed center at the locked distance and radius
gave the same count. The other 33 were unreachable, not angular misses.
On 103 games a heading could win but the joint ranking missed. Median
absolute angular error was 67.0° versus 58.8° continuing straight.

**Post-score diagnosis:** the two individual selectors hit on different
games. Even choosing between them with hindsight could hit just 16/142.
The rank sum missed 11 of those 16 but found one hit neither first choice
made. Improving the heading candidates' ordering matters more than just
choosing between the two first picks. No model was promoted.

**Separate five-fold development check:** joint hits were 33/443
(7.45%), with 35.57% mean IoU: World's Edge 9/164, Storm Point 12/146
and E-District 12/133. Straight continuation hit 34/443. The five folds
and one full development fit tried 2,304 Genesis and 49,152 Arbiter
proposals in total. No reserved challenges, live data or blind scores
were used. [Protocol before scoring](https://github.com/cody-raves/Ring-Console/commit/597e214fceb510a49f543cfbac632e12e08f83bd).

### R5 sector first · protocol · December 27, 2026 UTC

Lock travel at 7/8 of the available shift and radius at half of R4.
Partition the 64 headings into eight consecutive 45° sectors of eight,
relative to the closest heading to R3→R4 (forward offsets −4 through +3).
Genesis and Arbiter independently learn to select a sector containing an
80% option, then rank the eight angles inside it. For training the fine
step, use one best sector per development game with a reachable winner.
At test time both decisions use R1–R4 and the map only. Combine ranks at
each step; ties favor continuation, then compass order. The fine step
cannot change sectors. No fallback, retries or model promotion.

Train on the same 443 public development games. After the separate timed
run finishes, evaluate on the other 155 eligible public games: 106 earlier
and 49 latest, separately identifiable. These are held out from both
direction experiments, not project-untouched or fresh live games. Do not
use the timed run's predictions, feedback or results to fit or select.
Exclude the 142 previously tested tournament games and all live matches.

Primary: one joint first pick at ≥80% IoU per game versus the frozen
single-stage joint ranking on the same games. Also compare straight
continuation, the two individual searches, sector availability and
agreement with the nearest true bearing. Count every game, including
those with no winning angle. Seal both decisions before scoring.

### R5 sector first · verified results · December 27, 2026 UTC

**17/155 joint first picks hit 80% IoU (10.97%), versus 13/155 (8.39%)
with one-stage ranking.** The difference is uncertain: 14 gains, 10
losses, +2.58 percentage points, paired 95% interval −3.23 to +9.03
from 4,096 whole-game draws with picks fixed. The 95% Wilson interval
for the joint hit rate is 6.96%–16.86%. No model was promoted.

The coarse step trained on 443 games, the fine step on 344 with a
reachable winning angle. We sealed all sectors, then all exact picks,
before scoring. Repeating training and evaluation reproduced the policy,
sector, pick and report hashes. These historical games were held out of
both direction experiments but overlap the separate timed trial above.
Do not add the sample sizes or treat these as live blind scores.
[Protocol before scoring](https://github.com/cody-raves/Ring-Console/commit/ff072bd6ebe0a5e7d0734d27461d148974e763e3).

| Choice, 155 games | True bearing sector | Sector had an 80% option | First pick ≥80% | Mean IoU |
| --- | ---: | ---: | ---: | ---: |
| Joint sector first (primary) | 41 | 39 | 17 (10.97%) | 40.38% |
| Genesis alone | 43 | 40 | 20 (12.90%) | 40.78% |
| Arbiter alone | 33 | 37 | 15 (9.68%) | 39.06% |
| Frozen one-stage joint | 40 | 38 | 13 (8.39%) | 38.78% |
| Continue straight | 45 | 41 | 15 (9.68%) | 40.76% |

The true bearing sector contains the nearest compass heading to the
actual displacement. Depending on distance, several sectors or none can
contain a winning option. For the controls, sector means the sector of the
selected heading. The joint pick converted 17/39 winning sectors (43.59%).

| Subset | Games | Any 80% option | Joint sector had one | Joint hits | One-stage hits | Straight hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier | 106 | 83 | 28 | 11 | 9 | 9 |
| Latest | 49 | 33 | 11 | 6 | 4 | 6 |
| World's Edge | 65 | 49 | 14 | 8 | 5 | 6 |
| Storm Point | 59 | 45 | 16 | 6 | 2 | 6 |
| E-District | 31 | 22 | 9 | 3 | 6 | 3 |

**Where the 138 misses came from:** 39 games had no winning heading
on the fixed grid, 77 had one only outside the selected sector, and 22
had one in the selected sector but the fine step missed it. Even aiming
at the exact revealed bearing between grid points could reach just
117/155 (75.48%) at this travel and radius. On the other 38, the actual
center moved less than the fixed distance. This is a sample ceiling,
not a prediction or a limit on other distance rules.

**Post-score diagnosis:** the joint vote chose the forward sector 142
times; the actual bearing fell there 45 times. When the two-stage and
one-stage methods chose the same sector (92 games), the finer choice
won 12 vs 7. When sectors differed (63 games), it won 5 vs 6. The
observed gain came from angles within shared sectors, not better turns.
Genesis alone had the most hits but chose forward 152 times. Its result
is diagnostic, not a replacement for the predeclared joint pick.

### R5 breakaway test · protocol · December 27, 2026 UTC

Can a separate stay-or-turn decision correct the forward bias? Keep
7/8 travel, the same radius, eight relative sectors and 64 headings.
Use only the 443 development games, with the original five whole-game
folds. This is development cross-validation, not fresh blind evidence.
Exclude the 155 diagnostic games, 142 tournament games and live matches.

For each fold, train five Genesis rules on the other folds to classify
the nearest actual heading as forward or outside forward. Balance the
classes in training only. Inputs are prior movement, location, map
and clearance. A majority decides whether to leave. If leaving, rank
the seven other sectors using Genesis and Arbiter trained on turns.
Reuse the same fold's sector-first fine selector without changing it.
Seal the gate, sector and single angle before pooled scoring.

Primary: first pick at ≥80% IoU versus the joint sector-first selector
retrained on the same folds. Also report straight continuation, Genesis
sector-first alone, true stay/turn recall, balanced accuracy, sector
opportunities, mean IoU and paired whole-game uncertainty. Count every
match even if no angle can win. No retries, promotions or live changes.

### R5 breakaway test · verified results · December 27, 2026 UTC

**More real turns detected, one fewer winning call.** Of 443 development
games, 345 moved outside the forward sector and 98 stayed in it. The new
vote detected 219/345 turns (63.48%) versus 53/345 (15.36%) under the
old joint selector. But it kept only 53/98 forward moves (54.08%) versus
86/98 (87.76%). The average of these two recalls rose from 51.56% to
58.78% (+7.22 percentage points, paired 95% interval +0.52 to +13.89).

| Five-fold R5 results | Winning sector selected | Turn hits | Forward hits | First pick ≥80% | Mean IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Breakaway | 102 | 21 | 22 | 43/443 (9.71%) | 36.19% |
| Joint sector-first | 107 | 11 | 33 | 44/443 (9.93%) | 36.46% |
| Straight | 103 | 0 | 34 | 34/443 (7.67%) | 36.08% |
| Genesis sector-first | 96 | 7 | 22 | 29/443 (6.55%) | 34.63% |

A winning sector contains at least one heading at 80% IoU or better.
The grid had a winner on 344 games. Among 219 correctly anticipated
turns, the new selector picked the actual bearing sector 52 times,
selected a sector with an 80% option 45 times and hit on 21 first picks.
Detecting a turn alone rarely identified the destination.

Compared with the joint selector, the new call gained 15 hits and lost
16 (−0.23 percentage points, paired 95% interval −2.71 to +2.03). Mean
IoU changed by −0.27 points (−2.17 to +1.63). Hits were 18 vs 13 on
World's Edge, 15 vs 17 on Storm Point and 10 vs 14 on E-District.
Against straight continuation the gain was +2.03 points (−0.68 to +4.74).

Intervals use 4,096 paired whole-game draws with picks fixed, not
retraining uncertainty. Full replay reproduced all five policies,
gates, sectors, calls and report hashes. This is archive development
evidence, not live validation. Keep the previous models frozen.
[Predeclared protocol](https://github.com/cody-raves/Ring-Console/commit/bf06d81c7bc0a81dc8fd6520c72087f9ebeae829).

**Post-score turn breakdown.** Using the same locked out-of-fold picks,
split turns by the sector of the nearest actual bearing. Adjacent means
one sector either side of forward; wide means the other five sectors,
including reversals. No models were refit.

| Actual move | Games | Grid had an 80% option | Sector-first hits | Breakaway hits |
| --- | ---: | ---: | ---: | ---: |
| Forward | 98 | 85 | 33 | 22 |
| Adjacent | 147 | 120 | 9 | 19 |
| Wide | 198 | 139 | 2 | 2 |

All ten net turn hits came from adjacent sectors. The new method picked
a wide sector only 45 times, despite 198 wide moves. On those 198 games
it selected the exact bearing sector five times. The priority for a new
test is separating small from wide turns without losing forward hits.
This diagnosis reuses the same 443 games; it is not new validation.

### Compass · R5 wide turns and reversals · December 27, 2026 UTC

**Protocol before launch.** Can a specialist rescue wide turns without
losing more hits elsewhere? Compass gets the measured R1–R4 prefix, never
the actual turn type. Travel stays at **87.5% of the allowed center shift**
with the same predicted radius and 64 headings. Relative to the last pull,
sectors 2–6 of eight are wide; sector 4 (opposite) is the reversal subset.
Stationary outcomes have no bearing but still count in the overall score.

The first pick either keeps the frozen joint sector selector or takes its
fine-angle choice in one of the five wide sectors. Compare with that same
selector and straight continuation on every match. An 80% hit means one
chosen circle reaches 0.80 IoU. Also report mean IoU and the difference
between having an option on the grid and actually picking a winner.

Two hours of separate search on 443 archive games. Weight first-pick hit
changes 1 for ordinary moves, 3 for wide turns and 5 for reversals in
discovery only. Stress candidates at normal strength and ±25%, remove
terms and check whether the gain survives dropping the strongest block.

At 40, 80 and 120 minutes seal picks before opening separate challenges
of 36, 35 and 35 games. Relative to the frozen joint selector require
**at least two extra hits overall**, more wide hits, no fewer reversal hits,
no mean IoU drop and no map losing more than one hit. Retire vetoed rules
and equivalent discovery picks. No challenge examples feed training.
The last veto determines fallback to the control on the final 49 games.
Report the nominee even if vetoed, with paired whole-match uncertainty.

These are historical games held out of Compass training, previously
studied by this project. No tournament evaluation, live blind data,
existing model edits or automatic promotion.

**Launch · 06:17:03 UTC, scheduled finish 08:17 UTC.** The first verified
376,832 search attempts on the development set produced the following
snapshot. Attempts can revisit rules; they are not independent matches.

| Discovery only | First pick ≥80% | Wide hits | Of which reversals | Mean IoU |
| --- | ---: | ---: | ---: | ---: |
| Frozen joint control | 44/443 | 0/198 | 0/31 | 36.42% |
| Compass nominee | 50/443 | 13/198 | 5/31 | 36.68% |

The 13 additional wide hits came with seven fewer hits elsewhere.
The comparison here uses the single frozen selector, not the fold-specific
controls above. Of 139 wide games with an 80% option on the full grid,
only 71 retained one among the six choices. For reversals this was 14
of 23. No challenge results yet.
[Predeclared protocol](https://github.com/cody-raves/Ring-Console/commit/d27eae76d7bd4f7a02799d9e78c53f9bcae2b01e).

**V1 · 20-minute development check.** After 20,471,808 search attempts,
the nominee hit 53/443 first picks at ≥80% IoU versus 44/443 for the
frozen control. It hit 15/198 wide turns, including 5/31 reversals,
versus zero for both control subsets. Six fewer hits elsewhere left
nine extra overall. Mean IoU was 36.95% vs 36.42%. The first held
archive challenge is scheduled for 06:57 UTC; no blind scores changed.

**Restart · 06:54 UTC.** The reboot interrupted the first V1 run before
its first archive challenge. A fresh two-hour run with the same verified
protocol replaces that schedule. At 901,120 attempts it reproduced the
launch result of 50/443. First challenge due 07:34 UTC; finish 08:54 UTC.
The two attempts are not independent evidence.

**V1 · first archive challenge, 07:34 UTC — veto.** On 36 previously
studied games held out of training, Compass reached ≥80% IoU on 4/36
first picks versus 6/36 for the joint control (zero gained, two lost).
Mean IoU fell from 47.81% to 37.13%. Both hit 0/11 wide turns, including
0/2 reversals. The full grid offered a winner on nine of those wide turns;
the six choices offered one on just one, and on neither reversal.
The rule failed the net-hit, wide-turn and mean requirements.

**V1 · replacement rules, development only.** At 60 minutes the
replacement hit 50/443, with 15/198 wide hits including 5/31 reversals,
and 36.66% mean IoU. By 08:08 UTC (44,015,616 proposals), the leader
hit 52/443 versus the control's 44/443; mean IoU was 37.35% versus
36.42%. It added 14 wide hits (including six reversals) to the control's
zero but lost six hits elsewhere. The second archive challenge is due
at 08:14 UTC. These are not live blind results.

**V1 · second archive challenge, 08:14 UTC — veto.** Compass hit one
of 12 wide turns, a reversal (1/4), versus 0/12 and 0/4 for the frozen
joint control. That gain cost two hits elsewhere. Overall, Compass
reached ≥80% IoU on 1/35 first picks versus 2/35 for the control.
Mean IoU was 40.42% versus 41.07%. The six choices offered a winner
on five games versus 22 for all 64 headings. The rule failed the
net-hit and mean requirements and lost more than one hit on World’s
Edge. These previously studied games were held out of training.

**V1 · third search, 08:31 UTC — development only.** At 58,843,136
attempts since restart, the replacement hit 54/443 versus 44/443
for the control, with mean IoU of 37.49% versus 36.42%. Its 16/198
wide hits included 6/31 reversals; the control hit neither subset.
The last challenge and final check are due at 08:54 UTC. No live
blind results changed.

**V1 · third archive challenge, 08:54 UTC — veto.** Compass and the
frozen joint selector each hit 3/35. Compass gained one wide hit
(1/16 vs 0/16) but lost one elsewhere. Both missed all three reversals.
Mean IoU fell from 34.68% to 32.02%. The rule needed two net gains
and no mean decline. All three challenges rejected their nominees.

**V1 · final 49 archive games, 08:54 UTC — keep the frozen control.**

| Fixed 87.5% travel | First pick ≥80% IoU | Wide | Of which reversals | Mean IoU |
| --- | ---: | ---: | ---: | ---: |
| Compass V1 nominee | 5/49 (10.20%) | 0/22 | 0/6 | 34.64% |
| Frozen joint selector / fallback | 6/49 (12.24%) | 0/22 | 0/6 | 38.51% |

The nominee gained zero and lost one. Paired 95% intervals for nominee
minus control were −6.12 to 0.00 percentage points for the hit rate
and −10.95 to +3.03 points for mean IoU. The six choices contained
a winner in only 8/49 games versus 33/49 for all 64 headings. On wide
turns this was 2/22 versus 14/22, including 0/6 versus 4/6 on reversals.
Availability is a hindsight diagnostic, not first-pick performance.

The two-hour restart verified all 10,111 steps and 82,788,352 search
attempts under the original protocol. Training ended at 54/443 versus
44/443. These previously studied archive results are not fresh blind
tests. No model was promoted.

### Compass V3 · all 64 headings · December 27, 2026 UTC

**Before launch.** Can one R5 pick from the full circle recover winners
the six-choice list missed? Keep the same R1–R4 inputs, radius and 87.5%
travel. Score all 64 headings on every match. Frozen Genesis and Arbiter
sector and angle preferences, and a fixed pre-challenge Compass V1
snapshot, are signals, not filters. The joint selector has a default
bonus that any heading can overcome. Test that reachability explicitly.
V1 keeps running independently; V3 never follows its changing leader.

On 443 development matches the full grid had an 80% IoU option in 344
cases versus 115 on the shortlist. Count first hits on the other 229
as rescues. Also count losses against V1. As a separate diagnostic,
apply **the same V3 ranking** to just the original six choices. This
isolates the effect of expanding the list for that ranking. Never take
the better of the two picks after seeing the outcome.

Run a new two-hour search with V1's discovery weights, perturbations
and block checks. Use its same five challenge criteria against the
frozen joint selector. Seal each batch before scoring: 36, 35 and 35
matches at 40, 80 and 120 minutes. Retire failed rules without using
challenge examples to fit. The last veto means fallback to the joint
control. Score the 49 later games once and report the proposed pick even
if vetoed. Compare first-hit counts, mean IoU, wide turns and reversals,
including paired differences against the fixed V1 snapshot. This is
previously studied archive data, not live blind evidence. No model
promotion, tournament evaluation or change to existing predictors.

**V3 launch · 06:24:23 UTC, scheduled finish 08:24 UTC.** All 64 options
were selectable on every prefix. Replaying the fixed V1 adviser reproduced
its picks and six choices across 598 prefixes. V1 remains a separate run.
[Predeclared protocol](https://github.com/cody-raves/Ring-Console/commit/8b73ea2deca84a584d70b44b243652fb0e71e7b9).

| Development at 90,112 attempts | First pick ≥80% | Wide hits | Reversal subset | Mean IoU |
| --- | ---: | ---: | ---: | ---: |
| Frozen joint selector | 44/443 | 0/198 | 0/31 | 36.42% |
| Fixed V1 adviser | 53/443 | 15/198 | 4/31 | 36.84% |
| V3 ranking restricted to six | 54/443 | 17/198 | 4/31 | 37.19% |
| V3 all 64 | 74/443 | 23/198 | 6/31 | 38.23% |

Opening the full list gained 28 hits and lost eight against the same
ranking restricted to six. Of 229 games with an 80% option only outside
the shortlist, V3 hit 26. This snapshot measures training performance;
the independent archive challenges for this run are still pending.

**V3 · interrupted run and restart.** At 06:47 UTC, before the reboot,
641 steps verified at 5,242,880 attempts. The fresh two-hour run began
at 06:54 UTC under the same protocol and reproduced these development
results at 221,184 attempts. The fixed V1 adviser is unchanged.

| Selector | First pick ≥80% IoU | Wide hits | Reversal subset | Mean IoU |
| --- | ---: | ---: | ---: | ---: |
| Frozen joint selector | 44/443 | 0/198 | 0/31 | 36.42% |
| Fixed V1 adviser | 53/443 | 15/198 | 4/31 | 36.84% |
| Same V3 ranking, six choices | 55/443 | 18/198 | 5/31 | 37.24% |
| V3 all 64 | 74/443 (16.7%) | 23/198 | 6/31 | 38.27% |

V3 gained 29 hits and lost eight against the fixed V1 adviser. Against
its own six-choice ranking, it gained 27 and lost eight. Of those 27
gains, 26 came from the 229 games where none of the six could win.
First archive challenge due 07:34 UTC; finish 08:54 UTC. Do not pool
the interrupted run or count these matches as live blind evidence.

**V3 · first archive challenge, 07:34 UTC — veto.** The development
lead did not carry over to these 36 previously studied historical games
held out of the search. No live blind results changed.

| Selector | First pick ≥80% IoU | Wide hits | Reversal subset | Mean IoU |
| --- | ---: | ---: | ---: | ---: |
| Frozen joint selector | 6/36 | 0/11 | 0/2 | 47.81% |
| Fixed V1 adviser | 4/36 | 0/11 | 0/2 | 38.64% |
| Same V3 ranking, six choices | 4/36 | 0/11 | 0/2 | 38.15% |
| V3 all 64 | 2/36 | 0/11 | 0/2 | 35.47% |

The full grid offered a winner on 31 games versus seven for the six
choices. V3 rescued just one of the 24 extra opportunities and lost
three hits versus the restricted ranking (also one gain and three
losses versus V1). Against the control it gained one and lost five.
The rule missed the net-hit, wide-turn and mean requirements and lost
more than one hit on each of World’s Edge and E-District. The search
retired it and equivalent development picks. Next challenge: 08:14 UTC.

**V3 · 60-minute checkpoint, 07:54 UTC — replacement rule.** After
8,740,864 proposals in the restarted run, the new rule hit two more
reversals than the vetoed rule but five fewer first picks overall.
These are development results on the same 443 games, not a new challenge
or a live blind score.

| Selector | First pick ≥80% IoU | Wide hits | Reversal subset | Mean IoU |
| --- | ---: | ---: | ---: | ---: |
| Frozen joint selector | 44/443 | 0/198 | 0/31 | 36.42% |
| Fixed V1 adviser | 53/443 | 15/198 | 4/31 | 36.84% |
| Same V3 ranking, six choices | 52/443 | 19/198 | 7/31 | 36.73% |
| V3 all 64 | 69/443 (15.58%) | 21/198 | 8/31 | 37.93% |

The full ranking gained 25 hits and lost eight versus restricting it to
six. All 25 gains came from the 229 games with no winning shortlist
option. Against fixed V1 it gained 29 and lost 13. The replacement has
not yet faced its own held archive challenge.

**V3 · second archive challenge, 08:14 UTC — veto.** After 11,706,368
proposals since the restart, the rule recovered 39 of 229 extra
opportunities in development (66/443 hits overall). It recovered **none
of 17** in the next 35 previously studied archive games held out of
this search. The full grid offered 22 winners versus five on the shortlist.

| Selector | First pick ≥80% IoU | Wide hits | Reversal subset | Mean IoU |
| --- | ---: | ---: | ---: | ---: |
| Frozen joint selector | 2/35 | 0/12 | 0/4 | 41.07% |
| Fixed V1 adviser | 1/35 | 1/12 | 1/4 | 40.42% |
| Same V3 ranking, six choices | 1/35 | 1/12 | 1/4 | 30.80% |
| V3 all 64 | 1/35 | 1/12 | 1/4 | 30.39% |

All three Compass variants hit the same reversal. V3 went outside the
six on 23 games without a hit. Against the joint control it gained one
hit and lost two. It missed the two-net-hit requirement, regressed on
mean IoU and lost more than one hit on World’s Edge. That rule was
retired. The third search is running; the last challenge and final
check are due at 08:54 UTC. No live blind scores or models changed.

**V3 · third search, 08:38 UTC — development only.** After 16,089,088
proposals since restart, the leader had not improved in 520 waves.
Allowing all headings gained 27 hits and lost nine versus the same
ranking restricted to six. Of those gains, 26 came from the 229 games
where no shortlisted direction could win. Against fixed V1 the full
ranking gained 29 and lost eight.

| Selector | First pick ≥80% IoU | Wide hits | Reversal subset | Mean IoU |
| --- | ---: | ---: | ---: | ---: |
| Frozen joint selector | 44/443 | 0/198 | 0/31 | 36.42% |
| Fixed V1 adviser | 53/443 | 15/198 | 4/31 | 36.84% |
| Same V3 ranking, six choices | 56/443 | 19/198 | 6/31 | 37.08% |
| V3 all 64 | 74/443 | 23/198 | 6/31 | 38.23% |

The extra reach added four net wide-turn hits but no net reversal hits
versus the restricted ranking. The third archive challenge is pending.

**V3 · third archive challenge, 08:54 UTC — passed.** The first two
rules were vetoed. The third gained three first-pick hits and lost none
against each comparator below. All three gains came from the 21 games
where only the full grid offered an 80% winner. One was a wide turn.

| First pick ≥80% IoU | Challenge 3 | Wide | Reversals | Mean IoU | Final | Wide | Reversals | Mean IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen joint selector | 3/35 | 0/16 | 0/3 | 34.68% | 6/49 | 0/22 | 0/6 | 38.51% |
| Fixed V1 adviser | 3/35 | 0/16 | 0/3 | 40.47% | 4/49 | 0/22 | 0/6 | 37.43% |
| Same V3 ranking, six choices | 3/35 | 0/16 | 0/3 | 40.01% | 4/49 | 0/22 | 0/6 | 37.68% |
| V3 all 64 | 6/35 | 1/16 | 0/3 | 42.33% | 3/49 | 0/22 | 0/6 | 36.89% |

**Final archive check — the gains did not repeat.** The pass locked
V3, not the fallback, for the final 49. The grid offered a winner in
33 games versus eight on the shortlist. V3 went outside the six 29 times
and hit once, on a game where the shortlist also had a winner. It rescued
**0/25** extra opportunities versus 26/229 in development. Mean IoU on
wide turns improved by 20.54 percentage points versus the joint control,
but no wide pick reached 0.80. Reversals are a subset of wide turns.

Paired 95% intervals for V3 minus the joint control were −12.24 to 0.00
percentage points for hit rate and −11.56 to +7.94 for mean IoU.
Against fixed V1 and the restricted ranking, V3 lost one hit and gained
none (hit-rate interval −6.12 to 0.00 points for each). The fixed V1
adviser is the pre-challenge snapshot, not V1's final nominee.

The restart verified all 2,464 steps and 20,144,128 proposals. The
development result stayed at 74/443. These previously studied games
are not fresh blind tests. No promotion or change to live predictions.

### Conductor · R5 adviser selection · December 27, 2026 UTC

**Before launch.** Can a selector learn when to switch advisers and beat
the best single adviser from development? One R5 forecast per measured
R1–R4 prefix, fixed 87.5% travel. Choose an existing heading from Compass
V3, Compass V1, Arbiter, Genesis, joint sector or straight continuation.
No averaging or moving circles. Both Compass advisers are fixed before
their first challenges. V3 retains its original internal V1 snapshot.

Choose the fixed control on 443 development games by first picks reaching
0.80 IoU, then mean IoU, then the order listed above. Compare rules using
prior movement, map and terrain, adviser identity, score margins and
directional agreement. Margins are not calibrated probabilities. Count
changes of actual heading separately from changes of adviser name.
Test ±25% rule strength, remove terms and check gains without the
strongest development block.

Two hours, with separate challenges of 36/35/35 games at 40/80/120
minutes. Seal and read back picks before each reveal. Require two net
extra hits, no loss of wide hits or mean IoU and no map losing more
than one hit versus the fixed control. Retire failed rules and equivalent
development picks. Challenge examples never enter training. The last
veto means fallback to the fixed control. Score the last nominee and
fallback policy on 49 later games once, including paired uncertainty,
hits gained and lost, choices by adviser and how often any adviser
offered a winner.

The evaluation matches are held out of Conductor's search. These archives
have been studied before, and the advisers share training data. This is
not a fresh blind test. No automatic promotion or changes to the running
Compass experiments, existing predictors or live records.

**Conductor launch · 06:35:03 UTC, scheduled finish 08:35 UTC.** The
fixed control is Compass V3. The six advisers offered an 80% winner on
108 of 443 development games; the full underlying grid had one on 344.
Conductor can recover at most 34 additional hits beyond V3 on this set.
[Predeclared protocol](https://github.com/cody-raves/Ring-Console/commit/4698950e9958a29f59ce83d7d42d861e183f5517).

| Development at 114,688 search attempts | First pick ≥80% | Wide hits | Reversal subset | Mean IoU |
| --- | ---: | ---: | ---: | ---: |
| Frozen Compass V3 | 74/443 | 23/198 | 6/31 | 38.27% |
| Conductor nominee | 81/443 | 24/198 | 8/31 | 39.60% |

The nominee chose another adviser 114 times but changed the forecast
only 64 times. Five gains and two losses came from V1 switches; four
gains and no losses came from Genesis switches. That is seven extra hits
in training. Results on games held out of this search are pending.

**Conductor restart · 06:54 UTC.** A new two-hour run replaced the
interrupted search. The protocol and both frozen adviser checkpoints
verified. At 745,472 attempts, 47 heading changes gained eight hits
and lost none versus V3: four gains from the joint selector, two from
V1 and two from Genesis. First picks reached 80% IoU on 82/443 versus
74/443, with mean IoU 39.31% versus 38.27%. Wide hits were 25/198
versus 23/198, including 8/31 versus 6/31 reversals. Development only.
First archive challenge due 07:34 UTC; finish 08:54 UTC.

**Conductor · development plateau, 07:28 UTC.** Across 443 games,
Conductor chose a different adviser 100 times but changed the actual
heading only 63 times. Those changes added nine first picks at ≥80% IoU
and lost none versus frozen V3: five gains from the joint selector,
two from Compass V1 and two from Genesis. That is 83/443 (18.7%) versus
74/443 (16.7%), with mean IoU of 39.46% versus 38.27%. The extra hit
since the restart report came from the joint selector. The last
improvement was at wave 117; no further improvement through wave 2,384
(19,529,728 attempts). No archive challenge has been decided yet.
These are training results, not live blind scores.

**Conductor · first archive challenge, 07:34 UTC — veto.** Conductor
and fixed Compass V3 each hit ≥80% IoU on the same 2/36 first picks
(5.6%). Mean IoU fell to 33.55% from V3’s 35.47%. The rule needed
two net gains and no mean decline. Selecting a different adviser eight
times changed only five headings (three joint, one V1, one Genesis),
with zero hits gained or lost. The advisers offered at least one winner
on 10 games. Genesis alone hit 8/36, but its one selection missed.
These are previously studied historical games held out of the search,
not fresh live tests.

**Stage two · development only, 07:39 UTC.** The replacement reached
84/443 versus V3’s 74/443, with mean IoU of 40.32% versus 38.27%.
Across 57 heading changes it gained ten hits (five Genesis, three V1,
two Arbiter) and lost none. This rule has not passed a challenge.
Next archive check: 08:14 UTC. No predictor changed.

**Conductor · 60-minute checkpoint, 07:54 UTC.** After 31,014,912
proposals, the replacement had not improved since wave 2,829. Of 195
training picks credited to an adviser other than fixed Compass V3,
138 still pointed in V3's direction. Arbiter accounted for 134 choices
but only 12 changes and two extra hits. All 22 Genesis choices changed
direction and added five hits. V1 changed 23 of its 39 choices and
added three hits. None of the 57 changes lost a hit. First picks at
≥80% remained 84/443 versus 74/443; mean IoU remained 40.32% versus
38.27%. This is a training plateau, not evidence of a held-out gain.

**Conductor · second archive challenge, 08:14 UTC — veto.** The rule
changed adviser 17 times but changed the actual heading only eight
times. Those eight switches gave up all three of fixed Compass V3’s
hits and gained none. Three Genesis switches cost two hits, four V1
switches cost one, and one Arbiter switch changed neither count.

| Selector | First pick ≥80% IoU | Wide hits | Reversal subset | Mean IoU |
| --- | ---: | ---: | ---: | ---: |
| Fixed Compass V3 | 3/35 | 2/12 | 2/4 | 39.67% |
| Conductor | 0/35 | 0/12 | 0/4 | 37.80% |

At least one adviser offered a winner in six games. The rule failed
the net-hit, mean and wide-turn requirements and lost more than one
hit on World’s Edge. These are previously studied historical matches
held out of the search, not live blind scores.

**Third search · development only, 08:32 UTC.** After 50,855,936
proposals since restart, the replacement hit 81/443 versus 74/443
for fixed V3, with mean IoU of 39.72% versus 38.27%. Of 231 choices
of another adviser, 54 changed direction, gaining eight hits and
losing one. Both hit 23/198 wide turns, including 6/31 reversals.
The last challenge and final check are due at 08:54 UTC.

**Conductor · third archive challenge, 08:54 UTC — veto.** The nominee
and fixed Compass V3 hit the same 6/35 first picks, including 1/16 wide
turns and 0/3 reversals. Choosing another adviser 23 times changed only
six headings, gaining and losing no hits. Mean IoU fell from 42.48% to
40.88%. The rule failed both the two-net-hit and mean requirements.
All three challenges vetoed their nominees.

**Final 49 historical games · verified.** The last veto kept fixed V3
for every game. The proposed selector was scored separately as declared.

| Selector | First pick ≥80% IoU | Wide hits | Reversal subset | Mean IoU |
| --- | ---: | ---: | ---: | ---: |
| Fixed Compass V3 / fallback | 3/49 (6.12%) | 0/22 | 0/6 | 36.64% |
| Conductor nominee | 3/49 (6.12%) | 0/22 | 0/6 | 38.80% |

The nominee selected V3 28 times, Arbiter 12, V1 five, Genesis four,
joint sector zero and straight continuation zero. All 12 Arbiter choices
matched V3's heading, including all three hits. The nine real changes
(V1 and Genesis) gained zero hits and lost zero. At least one adviser
offered a winner in nine games; the full grid offered one in 33.

The paired hit-rate difference was 0 percentage points (95% bootstrap
interval 0 to 0 because the hit outcomes were identical on every game).
Mean IoU improved by 2.16 points (−1.95 to +6.88), an inconclusive gain.
The restarted run finished 69,648,384 proposals. Verification replayed all
8,507 linked steps, including the locked picks and scores. These previously
studied archive games were held out of this search, not fresh live blind
tests. No model was promoted.

### Genesis V3 + Arbiter V2 · round-specific pilot · December 27, 2026 UTC

The pilot learned R3, R4 and R5 separately. It compared 64 headings across
eight distances before distance refinement, keeping the center and direct
joint alternatives. Training rewarded moving an 80% winner up the ranking
when first-pick hits tied, and varied the weight on proportional continuation.
A nominee had to add hits without lowering mean IoU against the default
and against every single-term removal on separate calibration games.

Each rotation used three groups for training, one for calibration and one
for evaluation. All rounds of a game stayed together. The 5,760 proposals
used only the 227 previously studied discovery matches. Replaying the
sealed rankings, gates and removal checks reproduced the results. These
are one-step archive comparisons, not a fresh blind test or a timed run.

| First choice | R3 hits | R4 hits | R5 hits | First ≥80% IoU | Mean IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior sealed 513 selector | 54 | 16 | 17 | 87/681 (12.78%) | 42.18% |
| Proportional default | 47 | 13 | 14 | 74/681 (10.87%) | 40.36% |
| Nominees before veto (diagnostic) | 52 | 23 | 10 | 85/681 (12.48%) | 42.18% |
| Prototype after veto | 48 | 13 | 14 | 75/681 (11.01%) | 40.65% |

Only one of 15 rules passed. Its future-room signal changed 35 held R3
choices, gaining two hits and losing one versus the proportional default.
All R4 and R5 rules fell back. Against the prior grid selector the prototype
gained 37 hits but lost 49 (−1.76 percentage points; paired whole-match 95%
interval −4.41 to +0.88). Top-five coverage fell from 182 to 120 targets.
Training budgets and defaults differed; this does not isolate the effect
of any one change. R4 before veto warrants a separate test, not retrospective
selection. No promotion or changes to frozen models or blind scores.

### Why the rejected R4 rules looked promising

Replaying the five frozen nominees **before** the veto found 23 first-pick
hits in 227 held R4 targets versus 16 for the previous grid selector.
They gained 19 hits and lost 12. The net difference by held group was
−3, +3, +7, +2 and −2. By map it was +5 on Storm Point, +2 on E-District
and zero on World's Edge. The paired 95% interval for the hit-rate change
was −1.76 to +7.93 percentage points (4,096 whole-match draws, fixed picks).

What happened when one signal family was removed without refitting?
Each row compares the full nominee with its own reduced version, **not**
with the previous grid. Positive differences favor keeping the family.

| Family removed | Picks changed | Hits without family | Net hits from keeping it | Mean IoU change from keeping it |
| --- | ---: | ---: | ---: | ---: |
| Room for a later ring | 98 | 12 | +11 | +5.54 pp |
| Terrain | 122 | 13 | +10 | +1.78 pp |
| Travel distance | 88 | 15 | +8 | +3.50 pp |
| Joint movement | 74 | 19 | +4 | +0.43 pp |
| Location | 42 | 19 | +4 | +3.10 pp |
| Direction | 42 | 23 | 0 | −0.12 pp |

The room signal samples possible smaller rings against the obstruction
mask; it never reads a future reveal. Several families encode related
information, so effects overlap and cannot be summed. The standalone
direction result does not rule out heading information in other signals.

Four rules failed to add calibration hits against proportional continuation.
The fifth gained seven there but lost two on its held group against that
same baseline. All five failed at least one individual removal check.
The actual fallback scored 13/227. This is a post-hoc diagnosis on reused
archive data, not grounds to override the veto. A useful next comparison
would hold the fallback fixed and test room, terrain and travel together
on different matches.

### R4 transfer check · future room, terrain and travel

The three signals together **did not improve first-pick hits**. The same
216 earlier games were scored once per method, with 513 options per game.
Every game had an 80% option. Picks changed on 144 games, gaining 14 hits
and losing 14. Average overlap rose 0.55 percentage points. Paired 95%
intervals from 4,096 match resamples were −4.63 to +5.09 points for hit
rate and −3.63 to +4.73 for mean IoU. Neither showed a reliable gain.

| R4 archive | Games | Grid hits | Combined hits | Grid mean IoU | Combined mean IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| World's Edge | 65 | 4 | 6 | 34.71% | 34.45% |
| Storm Point | 54 | 5 | 5 | 41.93% | 36.10% |
| E-District | 97 | 16 | 14 | 40.79% | 45.45% |
| Total | 216 | 25 | 25 | 39.25% | 39.80% |

The control averaged the ranks of the five existing grid rules. The
challenger could replace that pick only if at least three frozen R4 rules,
restricted to the three signal families, preferred the same alternative
and their total score favored it. No refitting. Removing room or terrain
from the challenger changed 70 or 112 picks respectively without changing
the total hits. Removing travel also removed its interactions, leaving
only two rules able to vote. That forced the control on every game and
cannot isolate the effect of distance.

These matches were disjoint from the 227 pilot games but previously served
as references for other research. This is backward transfer, not fresh
blind evidence. Only R1–R3 were used to pick; the protocol and choices
were sealed before scoring, and replay reproduced the report. No challenge
or final cohort was scored, and no model was promoted.

### Can we tell when to override the R4 pick?

A separate selector switched 39 of 144 disagreements. It rescued three
80% hits and gave up three versus the grid. All three policies finished
at **25/216 (11.57%)**. Mean IoU was 39.34% for selective overrides,
39.25% for the grid and 39.80% for the original combination. The paired
95% interval for the hit-rate change versus the grid was −2.31 to +2.31
percentage points (4,096 whole-match resamples with picks fixed).

We reused the two sealed forecasts on these archive games. In each of five
map-balanced groups, the selector learned from disagreements in the other
four groups only. It compared the two choices using R1–R3 movement,
separation, terrain and room for another ring. A switch required a positive
estimated hit gain even after removing any one training disagreement.
All decisions were sealed before pooled evaluation; replay matched.

Even choosing the better of the two forecasts after reveal would reach
only 39/216 (18.06%). Both missed on 177 games despite an 80% option
elsewhere on the grid. These are reused development matches, not a fresh
blind test. No changes to frozen models.

## Progress

**Four minutes · discovery only.** After 114 verified batches (933,888
rule attempts, repeats possible), the leader chose 94 winners in 681
targets versus 76 for the fixed continue-pull forecast. Mean IoU was
42.10% versus 40.48%. The menu contained an 80% option on only 128 targets.
The leader missed 34 available winners; on 553 targets no selector could
reach 80% with these options. No challenge or final scores yet.

**15 minutes · new discovery leader.** Batch 250 added one R4 hit and
batch 251 improved mean overlap. At 391 verified batches (3,203,072
attempts, including possible repeats), the leader picked 95 of 128
available winners versus 76 for the fixed method. Across all 681 targets
that is 13.95% versus 11.16% first-pick hits, with mean IoU of 42.88%
versus 40.48%. The net gain was four R3, eleven R4 and four R5 hits.
This is training performance. The first 36-match challenge is pending.

**20 and 40 minutes · training.** At 562 and 1,109 verified batches
(4,603,904 and 9,084,928 attempts; repeats possible), the batch-251
leader still had 95 first-pick hits versus 76 for fixed continue-pull.
Mean IoU was 42.88% versus 40.48%. Of 681 targets, 128 had an 80% option.

**First challenge · veto.** On 36 separate historical matches, 26 of
108 targets had an 80% option. The selector hit 21 versus 20 fixed,
with 46.67% versus 46.62% mean IoU. It gained two R3 hits, tied R4 and
lost one R5 hit. The gain disappeared when its best game was removed.
Both the R5 loss and that dependence on one match failed the gate.
The search retired this rule without training on the challenge.

**60 minutes · training.** At 1,680 batches (13,762,560 attempts), the
replacement leader from batch 1,415 had 94 hits versus 76 fixed, and
43.06% versus 40.48% mean IoU. It still led at 2,157 verified batches
(17,670,144 attempts, about 74 minutes). These are discovery results on
the same 681 training targets, not further challenge evidence.

**80 minutes · second challenge veto.** After 2,397 verified batches
(19,636,224 attempts, repeats possible), the same leader faced 35 new
archive games. Only 15 of 105 targets had an 80% option. Both selectors
hit 9/105; mean IoU was 40.04% for Arbiter versus 39.19% for fixed
continue-pull. One extra R4 hit was offset by one fewer R5 hit (2 vs 3).
There was no net gain, dropping the best match left a one-hit deficit,
and R5 regressed. The rule was retired.

**After the veto · training only.** At 2,824 verified batches (23,134,208
attempts), the replacement from batch 2,633 picked 93 of 128 available
winners across 681 targets, versus 76 fixed. Mean IoU was 43.11% versus
40.48%. It remained the training leader through batch 4,065 (33,300,480
attempts, possible repeats).

**120 minutes · third challenge veto.** On 35 different archive matches,
23/105 targets had an 80% option. The selector hit 11 versus 12 fixed,
with 42.09% versus 42.20% mean IoU. It gained one R5 hit but lost two
R4 hits. Both total hits and mean overlap fell, and dropping the best
match left a two-hit deficit. The fixed forecast was retained.

**Final audit · 49 later matches.** No option reached 80% on 110 of
147 targets. On R5, the rejected proposal hit 8/49 at 44.88% mean IoU
versus 9/49 at 43.57% after fallback; 13/49 had a winning option.
Across all rounds the proposal's mean gain was 3.84 points (paired 95%
interval −0.07 to +7.44). Both that interval and the hit-rate interval
include zero. See the [final comparison](#two-hour-result--december-27-2026-utc).
