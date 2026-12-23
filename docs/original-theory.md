# Original theory | World's Edge R1 + R2 → R3

Decision: keep the existing models. No live change. This is a retrospective
reconstruction, not an official description of the game or a prospective test.

[Guide](https://github.com/ccamfpsApex/ApexLegendsGuide/wiki/Endzone-%26-Ring-Prediction)
· [Illustrated input](https://user-images.githubusercontent.com/102396160/165351754-8160687e-7068-4b31-b6d9-b305e2cbdfba.png)
· [Illustrated result](https://user-images.githubusercontent.com/102396160/165354673-85aea5d0-3437-4f9c-818f-57eeeff51dd3.png)

## What was reconstructed

Map center is zero. Form two V1 segments, origin to C1 and nearest R1 rim
to origin, stopping at first R2 contact. Keep a miss in full; a start in R2
means zero. With V2 = C2 − C1, the raw points are C1 + V2 ± V1 = C2 ± V1.
In illustration coordinates, approximate measured circles (602,706,274) and
(587,829,145) yield (610,878) and (564,780) for the shorter branch. The
drawn sum is about (616,858), roughly 21 px away, not an exact fit.

The guide leaves judgment calls open. Prefer containment, valid land, then
majority playable area around a point. Equal votes for sign and contact/gap
behavior (±2 panel px for contact); optional additional vote for local
historical R5 density. Terrain masks do not isolate every building or PvE area.
We borrow shorter-first from R4. To compare to R3 forecasts only, assign radius
400/650 of R2 and move the endpoint just enough to fit R3 in R2. That adapter
is ours. No hyperparameter search. The guide already discusses historical
clusters; the no-history version isolates the effect of adding that information.

## Mean R3 intersection over union (%)

| Method | Hand 9 | S31 79 | Mixed 306 | Mixed ≥80% | Mixed <30% |
|---|---:|---:|---:|---:|---:|
| App default Gap V2 |65.63|52.31|53.48|51|59|
| Pinned research |67.73|74.97|71.82|126|9|
| Guide reconstruction |54.51|46.86|48.72|45|91|
| Guide + R5 history |54.51|47.15|49.12|46|89|

On 306, headings within 45°: 136, 223, 104, 106 in table order.
As an observable proxy only, 96 actual R3 moves turned >90° relative to
R1→R2. True/false positives: 13/17, 63/25, 30/63, 29/61.
This is not the guide's latent subtraction label. Both guide variants made
21 zero moves (4/9 hand); those count as neither aligned nor reversed.

## Endzone diagnostic (no R6 labels)

Both guide variants put 11/306 raw points inside the measured R5 disk.
Even accepting any of four raw points gave 17/306, versus 22/306 for C2 alone.
All four sit on one line through C2 parallel to origin→C1. Even extending that
line without limit intersects just 108/306 R5 disks. These are exact geometric
checks, not a 75 m test. A nearby miss can still be tactically useful. Median
distance outside the R5 disk was 93.17 vs 92.84 panel px. Neither a verified
R6 point nor independent meter calibration was available. Do not equate
the R3 model centers with forecasts of R6.

## Reproduction

Run ring-console/tools/original_replay.py with the private replay environment
on the import path. Mixed includes S31, whole-game leave-one-out S30 split 1,
later Public splits with prior history, and tournament transfer. Eligible
earlier tournament paths supplement Public history for S31. Hand uses the
separate measured triples. Prior model development has seen these benchmarks.
The script verifies split order, exact pair exclusion for Atlas, diagram math,
and legal derived circles. No raw captures are included.

Next collection: record a prospective R1/R2 forecast before reveal, save R3
and the identifiable final closing point on the same registered map, and
obtain a verified distance reference. Score endpoint distance independently
of R3 overlap. Do not tune the subtraction selector to compensate for points
outside its candidate set.
