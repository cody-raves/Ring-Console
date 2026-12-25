# Do edge pulls repeat with a turn?

**R4 edge travel was associated with another long move in R5, especially on Storm Point. It did not reliably predict a turn.** The motivating live World's Edge match is outside this historical sample. No training, selection, generation or model changes.

[All splits, maps, rings and sensitivity checks](edge-chain.csv) · [Calculation](edge_chain.py)

Edge = center travel ≥90% of the difference in radii. Turn = unsigned change >45° between consecutive center movements, not bearings from map center. Compare against the same target following a non-edge move. R5 therefore compares R3→4 with R4→5. First testable target is R3. Use observed paths, not predictions.

## Historical validation archive (193 games)

| Target | Next edge after edge vs other | Next edge AND turn after edge vs other | Among next edges, turn after edge vs other |
|---|---|---|---|
| R3 |117/178 vs 0/15|32/178 vs 0/15|32/117 vs undefined|
| R4 |65/117 vs 29/76|29/117 vs 23/76|29/65 vs 23/29|
| R5 |54/94 vs 23/99|23/94 vs 13/99|23/54 vs 13/23|

R5 repeat travel: 57.4% vs 23.2%. Joint event: 24.5% vs 13.1% (two-sided Fisher p≈0.064). Among R5 edges, turns were actually less frequent after an edge (42.6% vs 56.5%). Edge with >90° reversal: 7/94 vs 9/99. Changing both edge cutoffs to 85% or 95% shrinks the joint difference from +11.3 to +6.3 or +6.8 points. R4 joint difference was negative. Do not force a turn.

| R5 cohort | Edge and turn after edge | After other |
|---|---:|---:|
| World's Edge |8/41|9/52|
| Storm Point |15/48|4/39|
| E-District |0/5|0/8|
| Public S31 split 2 |3/18|1/31|
| ALGS S30 |20/76|12/68|
| Pro League |13/61|7/51|
| Playoffs |7/15|5/17|
| Public S30 reference |50/223|33/156|
| Public S31 split 1 development |16/99|24/78|
| Separate hand sample |1/9|1/7|

Storm Point drove most of the apparent effect: repeat travel 34/48 vs 7/39, compared with WE 19/41 vs 15/52. The Storm Point joint comparison includes 71 ALGS games out of 87. Development did not replicate even the distance difference (44/99 vs 35/78). Map, season and source mix differ; not causal or a demonstrated forecast gain.

## Reading the data

One complete R1–5 path per match per target, private replay.bounded_geo.inputs snapshot, no split pooling for development. Public S30 splits 1 and 2 are reference, S31 split 1 development, split 2 holdout. Archive = that holdout plus ALGS S30 Y6 split 2 (PL and Playoffs). Previously examined validation, not fresh confirmation. No ED ALGS or ED S30 split 1. Totals overlap their components; do not add them. Hand sample separate. No thresholds selected by results.

CSV: edgeTurn is the joint event, edge ignores turn, turnGivenEdge restricts denominators to current edges, edgeReverse requires an edge and >90°. Delta = after-edge minus other rate, low/high = approximate 95% Newcombe interval using Wilson bounds, fisher_p = two-sided Fisher exact. Different methods can disagree near zero. NA for empty denominators. Exploratory, no multiplicity adjustment, assumes independent games within each comparison. Short incoming moves can have unstable bearings.
