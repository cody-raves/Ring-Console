# Four-signal confidence v1

**Useful as a flag on Storm Point ALGS, not a calibrated probability.** The indicator labels an existing next-ring call before the reveal. It does not change the circle. It did not consistently outperform agreement alone, especially on World's Edge R4. Keep logging prospective calls before using it to guide decisions.

[Indicator and replay](confidence_four.py) · [Tier counts, overlap and hit rates](confidence-four.csv) · [Ranking checks and intervals](confidence-check.csv)

## Locked rule

Use the [previously defined signals](model_agreement.py) without density. +2 for maximum pairwise spread ≤0.25 predicted primary radii, +1 for the known parent center >338.75 px from map midpoint on a 1355 panel, +1 for movement ≤0.25 radii from the same target predicted recursively at R2, −1 if original and primary differ by ≥1 radius. Low ≤1, medium 2, high ≥3. Agreement has double weight as the main hypothesis; conflict is a conservative penalty, not a proven cause of poor accuracy. No stability bonus at R3; later evaluations require a saved opening forecast. No outcomes, parameter search or training in the rule.

Use indicator(flags) with flags from model_agreement.signals(map_key, observed_history, calls, reference_parent_centers, recursive_target)[2]. Inputs are panel x,y,r; pass None for recursive_target at R3. Automatic mode uses the trio when available. For Public replay use mode='agreement' and omit Field Grid. Each ring sees the actual previous reveal, never future centers. Lock the tier alongside the prediction.

## ALGS Season 30: Hybrid 2, Local, Field Grid

| Target | Low / medium / high mean IoU | High half-radius hits | High minus rest IoU points [95%] | Score / agreement AUC |
|---|---|---|---|---|
| R3 |64.0 / 63.9 / 76.5%|38/41|+12.6 [5.7,19.1]|.608 / .569|
| R4 |43.5 / 51.4 / 60.5%|23/37|+15.1 [5.0,24.8]|.607 / .643|
| R5 |43.6 / 52.7 / 67.7%|14/20|+23.2 [11.4,34.1]|.614 / .575|

Of 144 games per target, Storm Point contributed 71. Its high calls hit within half the actual radius 19/21, 20/25 and 13/16. High vs rest IoU differences were +9.2, +18.3 and +25.4 points. World's Edge (73) had +16.2, −0.2 and +10.6 points (only four high R5s). Pooled R5 high calls disproportionately come from Storm Point (16/20). No ED tournament data. Small separate hand replay had only 4/0/1 high trio calls.

## Common comparison without Field Grid

Field Grid used Public data, so do not test it against Public as unseen. Use Hybrid 2 and Local for WE/SP and Terrain V4 with V1/V2 for ED. The latter had only one high R3 and zero high R4/R5 across 13 validation games. Missing rows are not zero outcomes.

| Cohort | N | High minus rest IoU points R3 / R4 / R5 |
|---|---:|---:|
| Public S31 split 1 development |177|+13.3 / +7.6 / +10.6|
| Public S31 split 2 validation |49|+8.6 / +2.7 / +8.2|
| Archive including ALGS |193|+7.5 / +2.7 / +10.9|

All Public validation differences had intervals spanning zero. Archive half-radius high rates were 60/70, 47/100 and 38/71. Medium is not reliably better than low. Development is descriptive; some models have seen it. S30 Public is prior reference, not independent evaluation. Archive = Public validation plus ALGS Y6 split 2 (PL and Playoffs). Source and season confounded. This is a previously studied archive that informed signal choices, not fresh confirmation. Live case excluded. No model edits, new candidates or shortlist changes.

CSV fractions, not percentages. IoU is intersection over union. Half hit = center error ≤ half actual radius. AUC compares points against binary close agreement for ranking hits above misses, with half credit for ties; .5 is chance. Intervals bootstrap high vs rest independently by match within each row, 4,000 draws seed 652, omitted below ten per arm; no multiplicity adjustment. NA for undefined comparisons. Do not sum overlapping groups. Reproduce with private replay root on PYTHONPATH and python source-release/docs/confidence_four.py.
