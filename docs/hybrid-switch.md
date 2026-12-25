# Can we choose Hybrid 2 vs 3 before R5?

**Keep Hybrid 2 as primary.** The switch improved development by 1.63 IoU points over H2 but not validation. On 180 validation matches the switch averaged 47.03% IoU vs 47.11% for H2 and 47.02% for H3. Paired differences: −0.08 points [−1.33, +1.18] vs H2 and +0.02 [−0.42, +0.44] vs H3. Half-radius hits: 71 switch, 73 H2, 71 H3. Frozen baseline validation means independently match archived sector replay scores to rounding.

[All subgroup counts and intervals](hybrid-switch.csv) · [Replay](hybrid-switch.py)

## Six checks

1. **When H3 wins.** 71 unchanged calls. Of 109 changes H3 won 58; SP 23/35, WE 35/74. SP Pro League illustrates the cost: 12 wins against 7 losses but −0.88 points across 52 games. Frequency alone misses loss size.
2. **Angle.** For small vs large rotations H3 minus H2 was +2.09 vs −1.42 points on SP and +0.10 vs −0.98 on WE. Both small-rotation intervals include zero.
3. **Proximity.** Near vs far: SP +1.19 vs −4.08 (only six far), WE −0.28 vs −0.52.
4. **Steering agreement.** Aligned corrections averaged −0.01 SP and −0.55 WE. No consistent advantage.
5. **Gap.** Wide vs tight: SP +0.08 vs +0.35; WE −4.45 vs +0.27. Only 9 and 10 wide cases respectively. Echo HQ would trigger the SP rule; the similar near/aligned/wide subset won 5/6 on SP but averaged just +1.53 [−12.18,+11.12] and lost one net half-radius hit.
6. **Locked switch.** Correct in 62/109 disagreements (56.9%), not enough to improve overlap. Even perfect hindsight selection averages 49.72%, only 2.61 points above H2. This bounds these two calls, not general R5 predictability. Next test the size of damaging corrections on new matches before adopting any switch.

## Mean IoU (%) by cohort

| Cohort | Map | n | H2 | H3 | Switch |
|---|---|---:|---:|---:|---:|
| Public S31 split 1 (development) | SP |64|41.95|43.75|43.75|
| Public S31 split 1 (development) | WE |59|43.93|45.00|45.37|
| Public S31 split 2 | SP |16|44.94|46.38|46.38|
| Public S31 split 2 | WE |20|44.49|41.63|41.04|
| ALGS S30 Pro League | SP |52|49.00|48.12|48.12|
| ALGS S30 Pro League | WE |60|42.23|43.89|43.81|
| ALGS S30 Playoffs | SP |19|57.73|59.44|59.44|
| ALGS S30 Playoffs | WE |13|53.31|47.93|49.44|

## Protocol

Next-ring R5 only, given actual R3 and R4. No recursive forecasts or changes to weights, generation, terrain layers, or deployed selector. Hybrid 3 keeps Hybrid 2's radius and travel distance, rotating its bearing only when its frozen gates permit. No E-District version. Public S30 is reference data, not test evidence. Excluded hand matches and the motivating Echo HQ reveal. Public S31 Split 1 (59 WE, 64 SP) selected a rule per map; Public S31 Split 2 and ALGS S30 Pro League and Playoffs were evaluated separately after selection. Historical splits have been examined in prior research; these are not new prospective observations. Mode and season are confounded.

Choose Hybrid 2 unless the selected condition applies. Compared never, every rotation, and these fixed rotation subsets:

- Absolute change ≤15° or >15°.
- Nearest same-map Public S30 R4 center ≤30 px or farther, on the registered 1355 px panel.
- Historical fan and combined clearance/validity correction push to the same side of Hybrid 2's heading (positive product of signed perpendicular components), or not. This measures steering, not simply terrain quality.
- Nonnegative R3–R4 boundary gap divided by R4 radius >0.40 or ≤0.40.
- Joint: near, aligned and wide. The motivating match inspired these diagnostics; not an independent test case.

Maximize total paired IoU gain over Hybrid 2 in development, requiring ≥10 switches except for never; first listed rule in code breaks ties. SP chose every rotation, WE chose aligned only. No tuning on validation.

CSV: all = every case; same = no rotation; always = rotations only. Other subsets overlap. Missing subsets have zero cases. ALGS includes both stages; validation includes ALGS and held-out Public. Scores are mean IoU percentages, Hits count center errors ≤ half the observed radius. Wins/losses compare H3 with H2; right counts strict selector wins among non-ties. Oracle takes the better IoU after reveal, unavailable live. vs2/vs3 compare selector against each baseline in percentage points. Intervals are 95% paired match bootstrap (10,000 draws), descriptive, assuming independent matches, without multiple-testing correction. Small subgroups are exploratory. Replay requires the private project modules and archives; from that root run the script with runpy.run_path. No raw match records included.
