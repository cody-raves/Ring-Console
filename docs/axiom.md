# Axiom · finding exceptions to ring placement rules

December 27, 2026 · historical pilot, specified before fitting. Which parts
of the search space can we safely ignore? A constraint is not a forecast.
One observed counterexample defeats an absolute claim on the recorded
geometry. A finite pass cannot prove an internal game rule.

- Use only the existing 443 development matches on World's Edge, Storm
  Point and E-District. The archive has been studied before. Use its five
  map/split-balanced rotations, with whole matches together: three folds
  for discovery, one independent veto, one evaluation. No other cohorts,
  live data, fitted advisers, new blind claims or deployment.
- Separate one-step R3, R4 and R5. Use only the measured prefix before
  that round. Forecast radius as .533 of R2 on SP or .615 elsewhere
  for R3, then half the parent for R4/R5. Consider 513 nested centers:
  stay or 64 headings at eight equal travel increments. Test any proposed
  exclusion at the continuous revealed center with the same forecast
  radius, not its nearest grid point. Treat map obstruction as a proxy.
- Recursively build an exclusion from at most three alternative clauses.
  Each may combine up to three signed conditions about travel, turn,
  position, map clearance and previous movement. Try adding conditions
  that spare counterexamples; challenge each conjunction by dropping
  terms. Prefer broad removal with few center violations, few games
  losing all 80% options and short rules. Learn from discovery only.
  Never remove the entire menu: abstain on that call.
- Freeze each nominee before checking the veto fold. Require at least
  5% mean removal, at most 2% observed center violations, no game losing
  every available 80% option, and a smaller fraction of winning candidates
  removed than uniform random pruning at the same count per match.
  Otherwise keep all placements; no retry. Seal all evaluation decisions
  before pooled scoring. One prediction per game per round for each policy.
- Show ungated and gated results, map differences, observed violations and
  80% options lost. Compare with the expected damage from random removal
  at identical counts overall and within each travel band. The latter
  checks whether the rule adds information beyond distance. A winning
  option requires intersection over union (IoU) of at least 80%.
- Separately test whether filtering helps a fixed straight-ahead reference:
  rank by proximity to continuing the incoming heading at 87.5% travel,
  breaking ties by grid order. Report first-pick hits and mean IoU on all
  calls, paired 95% intervals from 4,096 fixed-pick match resamples.
  An improvement needs more hits without lower mean. This is not a V5
  comparison. No adjustment after evaluation, automatic promotion or R6.

## Verified pilot · December 27

**Filtering is not picking.** At least one 80% IoU option was available
in every game in every round on the 513 grid. Filtering did not turn that
hindsight result into first-pick accuracy. No live change or V5 comparison.

The independent veto accepted 2/5 policies for R3, 2/5 for R4 and 0/5
for R5. Each round has 443 historical out-of-fold evaluations on the
same matches. The five training sets overlap. Discovery evaluated 8,590,
8,965 and 5,409 clause proposals respectively, including repeats across
stages. No match was counted multiple times in a round's evaluation.

| Round / filter | Options removed | Observed centers rejected | Games losing all winners | Winning options removed | Random / distance-matched |
| --- | ---: | ---: | ---: | ---: | ---: |
| R3 proposed | 29.33% | 10 | 0 | 3.20% | 29.33% / 14.15% |
| R3 guarded | 11.40% | 6 | 0 | 1.75% | 11.40% / 6.17% |
| R4 proposed | 27.42% | 10 | 4 | 5.04% | 27.42% / 18.70% |
| R4 guarded | 6.49% | 2 | 0 | 3.44% | 6.49% / 8.09% |
| R5 proposed | 1.58% | 3 | 1 | 1.13% | 1.58% / 2.24% |
| R5 guarded | 0% | 0 | 0 | 0% | 0% / 0% |

Winning fractions weight each game equally. Last column: expected fraction
of winners removed by uniformly dropping equally many options per game
or per distance band within game. Rejecting a measured center need not
remove all nearby winners. Guarded R5 kept everything.

| Round | Guarded picks changed | Hits before → after | Mean IoU before → after | Hit change (pp, 95%) | Mean change (pp, 95%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| R3 | 0 | 89 → 89 | 55.28% → 55.28% | 0 [0, 0] | 0 [0, 0] |
| R4 | 19 | 26 → 27 | 32.72% → 32.93% | +0.23 [0, 0.68] | +0.21 [0.03, 0.44] |
| R5 | 0 | 34 → 34 | 36.08% → 36.08% | 0 [0, 0] | 0 [0, 0] |

The extra R4 hit came from World’s Edge (8 → 9/164); Storm Point stayed
at 6/146, E-District at 12/133. No first-pick hit was lost. Without the veto,
46 R4 calls changed, also +1 hit and +0.49 points mean IoU. No ungated
R3 or R5 first picks changed. Intervals exclude search and refitting
uncertainty. One gain does not justify deployment.

### Recurrent clauses · exploratory, not new tests

- R4: every rotation proposed rejecting disks with fewer than 36 of 48
  terrain probes clear. At the actual measured center with the forecast
  radius, this clause alone had zero observed violations (164 WE, 146 SP,
  133 ED). It would prune 10.41% of grid options overall (WE 6.66%,
  SP 17.28%, ED 7.50%), affecting 235 games and leaving a winning option
  in every game. This is one clause, not the full policy above. No claim
  about the game’s code, exact playable area or a safe universal cutoff.
- R3: all five proposed rejecting shifts below 62.5% of available travel
  when the parent center is outside half a map radius. Two of 175 applicable
  games contradicted that claim (one WE, one ED). Treat it as a tendency.
- R5: no proposed filter cleared even the 5% pruning requirement on its
  veto fold. The next question is how to **rank** the remaining directions.

These clause summaries were inspected after the sealed evaluation; no
reselection or retuning. The folds exclude each evaluated match from its
own search, but the archive is not fresh blind evidence. Fifteen synthetic
tests passed and an independent replay reproduced the linked receipts.

- Final forecast seal: `28373006bd17692c24820efde90d223a987802696087976d4f68d8df4c41e164`
- Report SHA-256: `bbbbb3e8a5c1eed67706a4f7602fe2032943a43e3498f5310f725374bdf3d3b5`

## Axiom Twins · registered before outcome analysis

Does an almost identical opening imply a similar ending? What separates
the exceptions? A fresh analysis of the same historical development archive,
not new blind data. [Prior neighbor work](fingerprint-audit.md) used another
cohort and allowed repeated references. No predictor edits, protected
cohorts, live matches, or R6. Only aggregate notes leave the workspace.

1. Pair the 443 development games by R1 and R2 centers only. Same map,
   shortest maximum of the two Euclidean gaps first, greedy, ties by
   archive index, no game reused. Circles use the 1,355 px panel. From
   opening-only counts: **33 pairs at ≤25 px** are the primary comparison;
   2 at ≤10 and 8 at ≤15 are nested sensitivity checks. Use the next
   73 pairs (>25 through 50 px) for discovery only. Report radius gaps.
   Keep whole pairs together; never select by outcome.
2. Primary endpoint: R5 disks with no positive intersection after aligning
   their R2 centers. Report raw disjointness too. Separately count when
   overlap falls below 60%: a common placement cannot score 80% IoU on
   both then (Jaccard distance triangle inequality). This is sufficient,
   not necessary. Check that after R2 translation and after aligning only
   the last parent. Separate heading vs length contributions to squared
   **step** disagreement, including at first incompatibility. Also compare
   median absolute step heading and travel gaps. Smaller radii alone can
   magnify differences. Show divergent vs other pairs and map subgroups.
3. Can we flag a split at R2? Use only opening center/radius and motion
   differences, distance to map center and the distribution of sampled
   clear terrain along the 64 R3 headings at 87.5% travel. On the wider
   pairs search simple high/low conditions and recursively refine with
   one extra condition. Cutoffs from discovery quartiles. Rank by balanced
   accuracy, penalize extra conditions, require both sides ≥15% and
   positive advantage on both discovery halves, otherwise abstain. Freeze
   before closest-pair outcomes. Compare to chance and a distance-only
   alarm. Report sensitivity and specificity, map-stratified permutation
   check, no retries. This predicts divergence, not which heading to take.
4. Easier diagnostic: if handed both realized offset vectors without
   their identities, which belongs to which parent? Compare correct vs
   swapped summed scores: incoming alignment, inward alignment, clear
   disk area (48 probes) and clear corridor (seven samples). Evaluate R3,
   R4, R5 from R2 and R4/R5 from their measured parent. Use absolute
   offsets translated onto each parent, common forecast radius per prefix.
   Use identical offsets for both assignments and never score by realized
   radius or direct distance to the revealed center. Half credit ties.
   Chance 50%; paired bootstrap by opening pair. Report all signals;
   secondary diagnostics, not predictions. On the aligned-disjoint R5
   subset separately, compare opening vs refreshed signals. No fitting on
   these pairs or reusing the revealed moves as model inputs.
5. Lock pairs and opening inputs first. Read discovery outcomes then seal
   the alarm and all primary decisions before querying primary R5 labels.
   Reproduce the linked report. Development history has previously been
   studied. A discovery here needs fresh prospective confirmation.

## Axiom Twins · verified historical results

**The clearest split was in direction on the move into R4.** Out of 33
close pairs, 19 ended with disjoint R5 disks even after aligning R2. All
19 were already incompatible by R4. That observation is retrospective.
The R2-only alarm did not reliably distinguish those 19 pairs in advance.

### Where the paths separated

The 33 primary pairs use 66 distinct games. Median R1 and R2 center
gaps were 15.73 and 16.15 px, and the maximum opening radius discrepancy
was 1.33 px rounded up. Median incoming heading disagreement at R2 was
1.96°. The wider discovery set used 146 other games; 46/73 pairs ended
disjoint after R2 alignment. The other 231 games were not paired. The
source already excludes near-duplicate openings; these are similar,
not identical, starts.

| Round | Disjoint raw → R2 aligned | Incompatible raw → R2 aligned | Incompatible after aligning last parent | First incompatible after R2 alignment | Median aligned center gap | Median step heading / travel gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R3 | 0 → 0 | 10 → 10 | 10 | 10 | 25.69 px | 20.45° / 1.50 pp |
| R4 | 7 → 6 | 26 → 26 | 22 | 16 | 68.31 px | 35.47° / 6.78 pp |
| R5 | 21 → 19 | 30 → 32 | 24 | 6 | 68.31 px | 57.76° / 14.85 pp |

Incompatible here means IoU below 60%, sufficient to rule out one shared
80% prediction in that coordinate frame. It does **not** limit models
using the small differences to choose different moves. An independent
circle-overlap implementation reproduced all six aligned counts.
Median R2-aligned IoUs were 76.12%, 18.48% and 0%. The same median center
gap at R4 and R5 illustrates how smaller radii compound the problem.

| Aligned R5 outcome | Pairs | R2 heading gap | R3 heading gap | R4 heading gap | R5 heading gap | R4 travel gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Disjoint | 19 | 1.35° | 26.52° | 100.93° | 75.95° | 8.45 pp |
| Still overlapping | 14 | 2.45° | 12.26° | 19.15° | 32.40° | 4.49 pp |

Each entry is a median. Eight of the 19 first crossed the incompatibility
threshold at R3, the other 11 at R4. On all 19 first-crossing steps the
angular contribution exceeded the length contribution. Across the full 33,
this held for 31 of the 32 first crossings; one pair never crossed. We split
squared step difference into squared length difference and the remaining
angular term. This describes the step, not a causal share of accumulated
displacement. Even after resetting the two starting centers at R3, 16/19
in the disjoint group had incompatible R4 steps, versus 6/14 in the other.

Aligned R5 disjoint counts: World’s Edge 10/16, Storm Point 5/8, E-District
4/9. At tighter maximum opening gaps of 10, 15 and 20 px, respectively
1/2, 5/8 and 14/25 were disjoint. Nested subsets, not replications.

### Did we see it coming?

Axiom tested 3,300 one- or two-condition alarms on the wider pairs, using
14 opening features and discovery quartiles. Conjunctions cost three
balanced-accuracy points. Of 560 passing both discovery halves, the selected
alarm flagged a split for R2 gaps below 40.24 px and travel fraction gaps
below 0.83 pp. The first condition was automatic on the closer pairs.
That shift in the range of inputs matters: even the distance-only control
flagged every pair. No adjustment on the primary matches.

| R2 alarm | Discovery balanced accuracy | Test balanced accuracy | Detected splits | False alarms | Within-map permutation p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Distance only | 57.81% | 50.00% | 19/19 | 14/14 | 1.000 |
| Selected alarm | 65.18% | 56.39% | 16/19 | 10/14 | 0.276 |

Sensitivity 84.2%, specificity 28.6%. Balanced accuracy averages the two.
The one-sided check shuffled outcomes 9,999 times within maps with the
alarm fixed. No reliable opening-only warning emerged.

### Given two known moves, can we assign them correctly?

The following percentages give half credit to ties. The first figure is
all 33 pairs, the second just the 19 disjoint endings. Chance is 50%.
This is a post-reveal two-choice diagnostic, **not** first-pick accuracy
or ring coverage. The later-parent rows also change the offset being
assigned, so they are not a controlled estimate of forecast lift.

| Anchor → target | Incoming direction | Inward direction | Clear disk | Clear corridor |
| --- | ---: | ---: | ---: | ---: |
| R2 → R3 | 51.5 / 47.4 | 69.7 / 68.4 | 63.6 / 63.2 | 53.0 / 57.9 |
| R2 → R4 | 51.5 / 42.1 | 66.7 / 63.2 | 63.6 / 52.6 | 56.1 / 57.9 |
| R2 → R5 | 42.4 / 36.8 | 54.5 / 57.9 | 57.6 / 63.2 | 56.1 / 55.3 |
| R3 → R4 | 60.6 / 73.7 | 54.5 / 52.6 | 63.6 / 55.3 | 53.0 / 52.6 |
| R4 → R5 | 57.6 / 68.4 | 48.5 / 52.6 | 50.0 / 44.7 | 48.5 / 47.4 |

Inward alignment assigned 23/33 R3 pairs correctly (95% pair bootstrap
54.5–84.8%). Incoming direction measured at R3 assigned 20/33 R4 pairs
correctly (42.4–75.8%), including 14/19 disjoint endings (52.6–89.5%).
For R4 → R5, disk and corridor tied in 23 and 32 of 33 cases respectively.
The intervals use 4,096 fixed-pair resamples, not adjusted for multiple
comparisons. The 19-pair split is outcome-defined and unavailable in advance.

**Next test, not a promotion:** from measured R3, rank candidate turns
using the change in direction into R3 alongside the local terrain. Compare
to heading-only, terrain-only and the frozen reference. Require a first-pick
gain on all eligible matches, not just hindsight-selected difficult cases.
Neither a hidden variable nor inherent randomness has been established.

The registered plan and all primary alarm decisions were sealed before
scoring. Thirty synthetic Axiom tests passed. Read-only replay reproduced
the linked output. No live or reserved tests, predictor changes or tuning.

- Alarm decision seal: `eb2981df85a459fc08abaf7120b18502507514afafe48ab9aed62197dd3eb5b6`
- Twins report SHA-256: `ede0fae7534ad5080a2fd4a8927b93d1558a1e7b925459b23e5ada3864ce71f8`

## Axiom · turns into R4 · protocol

December 27, 2026. Can anything visible by R3 warn us to turn? Separate
a warning from choosing the correct circle. No updates to existing models,
live predictions, blind ledgers, reserved cohorts or other experiments.

- Measure the unsigned angle from R2→R3 to R3→R4: wide **>90°**, reversal
  **≥135°**, a subset. Undefined angles excluded from event metrics only.
  Also report both moves ≥25% travel as a sensitivity check only, never
  a pre-pick filter. These are the R4 angle definitions, not Compass bins.
- Use the pinned 443 development games. Discover on folds 0–3, freeze
  one rule per event and family, veto once on fold 4. Confirm on the
  separate 142 PL/Playoffs matches (73 WE, 69 SP). Seal all calls before
  reading their R4 outcomes. Those matches were studied elsewhere but
  are excluded from this search, veto and thresholds. No R5 inputs.
- Motion/position: earlier and incoming pull (distance divided by available
  travel), change, prior angle, outward alignment, location and path
  efficiency. Terrain: forward blockage, difference from rear, best and
  lateral clearance gain, corridor blockage, nested room. Use the frozen
  obstruction masks, not presumed game internals. Search motion alone,
  terrain alone and combined. Recursively try one or two tests on distinct
  features at discovery quartiles, either polarity. Require ≥15% on each
  side, above-chance balanced accuracy on both discovery halves (folds
  0–1 and 2–3). Charge three percentage points for an extra term.
- Independent veto requires balanced accuracy ≥55% and at least five on
  each side. Otherwise no warning. Show proposed and guarded behavior.
  Primary tests: combined guarded alarm for each event. Report flagged
  and unflagged rates, misses, false alarms and within-map permutation
  p-values (9,999 shuffles, one-sided, threshold .025 each). No retries.
  Compare to fixed warnings: straight prior turn ≤30° with two ≥90% pulls
  pointing outward (incoming within 45° of radial) on the outer half;
  forward disk ≥25% blocked; or ≥15 points more blocked than behind.
  Check terrain associations within map × outer half × outward strata.
- Secondary: 64 headings at 87.5% travel and half R3 radius. Compare
  straight, clearest disk (ties nearer straight), and a warning-based
  picker for each family. Prioritize reversal over wide, otherwise continue
  straight. On warning choose the clearest heading in the indicated band
  (wide-only 90–135°, reversal ≥135°), ties nearest band middle. Report
  first-pick IoU ≥80%, mean IoU and gains/losses on all 142. Compare
  guarded combined to straight with 4,096 paired match resamples. An
  improvement needs more hits and no loss of mean. Predictive associations
  are not code-level triggers. No deployment or automatic promotion.

### Turns into R4 · verified transfer results

**Neither primary warning met the registered threshold.** There were
50 turns over 90° in 142 held-out tournament games, including 19 reversals.
No undefined headings. The combined search chose single motion conditions
for both events; adding terrain to the search did not change its winners.

The first 357 development games by fold supplied discovery; 86 others
supplied the veto. The 142 tournament games were excluded from both.
All calls were sealed before grading. Each event saw 798 motion, 304
terrain and 2,278 combined proposals, including repeats across families.

| Proposed warning | Discovery balanced accuracy | Veto | Held-out | Within-map p |
| --- | ---: | ---: | ---: | ---: |
| Wide: incoming pull below 94.75% | 65.49% | 62.16% | 58.35% | .0934 |
| Reversal: over 30.57° away from directly outward | 69.39% | 59.82% | 58.81% | .2043 |
| Wide, terrain only: forward blockage ≥12.5% | 61.60% | 65.84% | 54.59% | .0926 |
| Reversal, terrain only: forward blockage ≥ rear | 62.59% | 53.84% (veto) | 61.83% raw | .0523 raw |

Pull is R2→R3 shift divided by the available shift. Outward is the
direction from map center to R3. The thresholds above are rounded;
the stored decisions use full precision. The terrain reversal alarm
was disabled by the veto, with zero flags; its raw score is diagnostic.
Balanced accuracy averages sensitivity and specificity. The primary
within-map, one-sided p threshold was .025 per event. No retuning.

| Primary warning | Event when flagged | Event when quiet | False alarms | Misses | WE / SP balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wide | 29/67 (43.3%) | 21/75 (28.0%) | 38 | 21 | 51.4% / 62.8% |
| Reversal | 12/68 (17.6%) | 7/74 (9.5%) | 56 | 7 | 50.8% / 67.5% |

Restricting the diagnostic to the 134 games with both pulls ≥25% gave
58.1% / 59.8% balanced accuracy. There were just six reversals on Storm
Point and 13 on World’s Edge. The apparent map difference is uncertain.

#### What survived attempts to disprove the terrain explanation?

| Fixed warning | Wide: flagged vs quiet | Reversal: flagged vs quiet |
| --- | ---: | ---: |
| Prior straight, two strong pulls, outward and outer | 7/44 vs 43/98 | 4/44 vs 15/98 |
| Forward disk ≥25% blocked | 6/10 vs 44/132 | 2/10 vs 17/132 |
| Forward ≥15 points more blocked than rear | 8/12 vs 42/130 | 4/12 vs 15/130 |

The last contrast flagged six games on each map with four wide turns
on each. Rates were 66.7% vs 32.3% for wide turns and 33.3% vs 11.5%
for reversals. But it detected only 8/50 and 4/19 respectively. For
wide turns the contrast's permutation p was .0214 within map and .0330
within map × outer half × outward; for reversals .0540 and .0758.
The forward-only ≥25% warning gave .1074 and .6265 after stratification.
The learned ≥12.5% warning gave .1125 for wide turns after stratification.
These are secondary checks across multiple comparisons. This sparse
contrast deserves independent replication, not a new operating rule.
The fixed strong/straight/outward combination went in the opposite
direction to a high-risk warning.

#### Did it pick better circles?

| Policy on all 142 | Changed vs straight | Hits ≥80% IoU | Gained / lost | Mean IoU | Wide hits / 50 | Reversal hits / 19 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Straight at 87.5% travel | 0 | 6 | — | 33.36% | 0 | 0 |
| Clearest disk, ties toward straight | 66 | 13 | 8 / 1 | 35.23% | 1 | 0 |
| Motion or combined (raw and guarded) | 85 | 7 | 4 / 3 | 32.92% | 4 | 3 |
| Terrain warnings, guarded | 37 | 8 | 3 / 1 | 33.62% | 3 | 0 |
| Terrain warnings, ungated | 95 | 10 | 8 / 4 | 29.40% | 8 | 5 |

Guarded combined minus straight: +0.70 hit-rate points (paired 95%
interval −2.82 to +4.23), **−0.44 mean overlap points** (−5.85 to
+4.99). No pass. The simple open-disk control had the most hits, but
12 of 13 were not wide turns. Its mean advantage over straight was
+1.87 points (−1.57 to +5.28). None of these comparisons is against
V5. Intervals describe fixed predictions, not refitting uncertainty.

The best next check is to freeze the front–rear contrast and test it
on another independent cohort, separating **whether** the heading changes
from **which side** wins. No new blind results or changes to predictors.
All 40 synthetic Axiom tests passed, replay reproduced the report, and
a second angle and overlap implementation cross-checked the counts.

- Forecast seal: `02d929b940a08675927df1e312afcfc4e9f0651299c8ac3335c798722ca5b26f`
- Report SHA-256: `99bb09419a0d8d88952c5d3e490b7a03f47382a4a839f083d2dd02013a612e85`
