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
