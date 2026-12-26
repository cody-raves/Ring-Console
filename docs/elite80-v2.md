# Elite80 v2: learning to rank 80% winners

**The candidate pool contained a winner on every round, but the simple selector
put one first on only 29 of 149 rounds (19.5%).** Finding a circle in hindsight
and selecting it before the reveal are different tests. No production change or
blind score credit.

## How we counted

One hit means the first predicted circle has at least 80% intersection over
union (IoU) with the measurement. Each round counts once, even when many
circles qualify. Inputs stop at the last measured ring. These are independent
next-ring tests, not recursive forecasts.

We used 40 development matches (93 targets) and 25 separate historical matches
(56 targets). Five whole-match folds rebuilt the winner library inside training.
Each training query also excluded its own match from that library. The final
development fit was sealed before the historical check. These matches have
informed previous experiments: the combined counts mix fits and are not a new
blind trial. No public or tournament examples are in the evaluation.

| Procedure | Development, held out /93 | Historical /56 | Total /149 |
|---|---:|---:|---:|
| Original v2 including interactions and map/round corrections | 11 | 11 | 22 |
| Simple control, generation 128 | 17 | 12 | 29 |
| Require every training hit to survive updates | 16 | 10 | 26 |
| Reward probability assigned to the entire winning set | 17 | 12 | 29 |
| Reweight features by their contribution on other matches | 16 | 12 | 28 |

The simple recipe was a control in the first experiment, not its original
primary. Its 29 hits break down as 23/65 for R3, 4/52 for R4 and 2/32 for R5.
Mean IoU was 46.2%. None of the 32 matches with all three reveals had three hits.

## What the selector learned

Among 76,437 proposals (513 per round), 2,293 qualified. A round with many
qualifying placements still supplied just one unit of training weight. The
winner-set experiment adjusted the simple recipe's weights, choosing among
0, 1, 4, 16 and 64 passes inside training folds by first-pick hits, ties going
to the earlier pass. It gained one hit and lost one versus the control. The
median first winner ranked 30th. The final fit kept pass zero.

To test why, we removed one term at a time and reranked all circles with the
other weights fixed. Among rounds whose selected recipe used the unmarked
terrain fraction, R3 went from 15/48 hits to 7/48 without it, but R4 went from
4/37 to 6/37. These are exploratory comparisons, not game mechanics.
Learning adjustments from feature removals inside training folds, with small
map samples pulled toward the other maps at that stage, lost one hit overall.
The terrain mask for E-District is provisional.

No first pick was replaced by a better shortlist member after the reveal.
Live shadow trials, historical research and production defaults remain separate.

## R5 only: distance, direction and open terrain

**No improvement.** All 32 measured R5 targets had qualifying candidates,
344 in total. The new specialist put none first. The original simple control
put two first. Both had a winner in the diversity-spaced top five in 7/32
cases. That is not a first-pick hit.

| Map | Games (development + historical) | Winning candidates | Simple hits | Specialist hits | Mean IoU, simple → specialist |
|---|---:|---:|---:|---:|---:|
| World's Edge | 9 + 6 | 151 | 1/15 | 0/15 | 29.7% → 33.9% |
| E-District | 7 + 4 | 156 | 0/11 | 0/11 | 30.0% → 23.4% |
| Storm Point | 3 + 3 | 37 | 1/6 | 0/6 | 41.5% → 28.9% |
| All | 19 + 13 | 344 | 2/32 | 0/32 | 32.0% → 29.3% |

The model compared the distribution of each game's winners with that of all
513 candidates. It combined relative heading, travel distance, the two together
and terrain openness. Each map borrowed five games' worth of evidence from the
others. The original whole-game splits were retained before filtering to R5.
The development folds scored 0/19 (34.8% mean IoU); the separately sealed
historical check scored 0/13 (21.4%). Only development examples trained the model.

### Why the ranking failed

Each game contributes equally to the following averages. Travel is measured
as a fraction of the maximum distance the center could move while staying
inside R4. Forward means a positive projection onto the R3-to-R4 movement.

| Map | Mean winner travel | Forward share of winners | Mean ranker's travel |
|---|---:|---:|---:|
| World's Edge | 79.0% | 68.9% | 100.0% |
| E-District | 67.9% | 45.5% | 98.9% |
| Storm Point | 94.5% | 83.3% | 100.0% |

The specialist chose a forward move of at least three quarters of the available
distance every time. The winner pool was more varied, particularly on E-District.
Terrain was weak at distinguishing alternatives: 92.2% of the pool and 96.8% of
winners were at least 95% unmarked. Removing distance and its interaction
produced 2/32 hits and 35.9% mean IoU, a diagnostic rather than a replacement
chosen before scoring. With so few games, especially on Storm Point, none of
these patterns establish a placement rule.

## R5 follow-up: do similar earlier pulls help?

**The context model put an 80% winner first on 4/32 targets (12.5%).** It
kept both simple-control hits and added one on World's Edge and one on
E-District. Mean IoU rose from 32.0% to 34.3%. The model found a winner in
the top five on 8/32 targets; only the four first picks count.

| R5 procedure | Development /19 | Historical /13 | All /32 | Mean IoU |
|---|---:|---:|---:|---:|
| Simple control | 1 | 1 | 2 | 32.0% |
| Context model | 2 | 2 | 4 | 34.3% |
| Without extra same-map weight | 3 | 1 | 4 | 32.2% |
| Without earlier-pull weighting | 4 | 1 | 5 | 34.8% |
| Equal votes across games | 5 | 1 | 6 | 37.2% |

The model rotated each training game's winning moves to match the current
R3-to-R4 heading. Each game supplied one vote spread over its winning
placements. Votes received more weight for similar recent pulls and double
weight for the same map. The first pick was the candidate with the most
nearby support. We replayed the same whole-game splits, sealing the policy
before scoring the historical set. No evaluation game supplied its own vote.

| Map | Context hits | Mean IoU | What changed |
|---|---:|---:|---|
| World's Edge | 2/15 | 35.4% | Both hits were long, nearly straight moves. The added hit came from changing direction, not distance. |
| E-District | 1/11 | 29.8% | The added hit was a shorter reversal. Both weighting factors were needed to select it. |
| Storm Point | 1/6 | 39.7% | Both methods hit on the same game with long, nearly straight moves. No added hit. |

Equal votes did better overall but worse on the historical subset. The two
weighting factors helped identify one reversal and also steered the model
away from other winners. The three weighting comparisons are diagnostics, not new
champions. These are repeat experiments on a small archive, not fresh blind
scores. No live model or original call was changed.

### What would have fixed the 28 misses?

We kept the context model's first picks fixed and checked the grid after
each reveal. For 16 misses the chosen travel distance was usable, but the
heading was wrong. For two the heading was usable, but the distance was
wrong. The other ten required changing both.

| Map | Misses | Turn only | Change distance only | Change both |
|---|---:|---:|---:|---:|
| World's Edge | 13 | 9 | 0 | 4 |
| E-District | 10 | 3 | 1 | 6 |
| Storm Point | 5 | 4 | 1 | 0 |
| Total | 28 | 16 | 2 | 10 |

Among the 16 misses fixable by turning alone, the median smallest turn to
a winning candidate at the chosen distance was **73.1°**. Thirteen required
more than 45°. A small heading adjustment would not have fixed most of them.
The next question is how to distinguish different directions before the
reveal, especially when distance is also uncertain on E-District.

These are hindsight counts on 64 headings and eight nonzero distances, not
extra hits. A sweep over headings also offers more choices than a sweep over
distances. The comparison does not establish which variable is easier to learn.
