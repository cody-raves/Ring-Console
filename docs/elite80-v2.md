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
