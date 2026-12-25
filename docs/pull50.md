# Predict the pull type first, then choose a heading

**Keep the frozen predictor.** The new classifier identified 301 of 621 pulls (48.47%). That beat always choosing the most frequent historical type for the map and ring (41.06%), but not the type implied by the frozen forecast (52.66%). Switching fully to the direction rule for the most likely type reduced mean ring overlap from 54.33% to 45.18%.

The distinction matters: even a better probability estimate may be a poor reason to replace the entire heading. The classifier improved four-class Brier loss from 0.688 to 0.631 vs historical frequencies (lower is better; paired change interval −0.072 to −0.042). But 70 reversals were called continuations and 29 continuations were called reversals.

## Which heading strategy worked?

All strategies keep the original distance and radius. Mean angular error uses 620 measurable headings; one centered ED R5 call has no heading and stays unchanged. Mean overlap uses all 621 calls. Severe is below 20% intersection over union (IoU); excellent is at least 80%.

| Heading choice | Angular error | IoU | Severe | Excellent |
|---|---:|---:|---:|---:|
| Frozen forecast | 48.85° | 54.33% | 73 | 135 |
| One development-selected heading method per map and ring, ignoring type | 48.25° | 54.39% | 73 | 135 |
| Switch by type implied by frozen forecast | 57.31° | 49.31% | 88 | 95 |
| Switch by predicted type | 64.43° | 45.18% | 129 | 78 |
| Switch by actual type (hindsight only) | 41.08° | 56.22% | 33 | 112 |

The predicted-type change was −9.15 points vs frozen (paired 95% interval −11.33 to −6.99). Giving the same rules the **actual** type gained 1.89 points (−0.10 to +3.82). This last row uses information unavailable at prediction time, not a deployable result or theoretical limit.

- When the type was correct (301 calls), IoU was almost flat: 61.50% frozen vs 61.54% switched. Severe misses fell from 26 to 5 but excellent calls fell from 99 to 71.
- When it was wrong (320 calls), IoU fell from 47.59% to 29.79%. Severe misses rose from 47 to 124.
- A follow-up worth testing is to keep the frozen heading unless there is strong evidence for a small correction. This study tested a full switch, not a confidence threshold or probability-weighted blend.

## Actual versus predicted type

Center takes precedence when travel uses at most half the available distance (parent radius minus next radius). Otherwise use the absolute turn from the previous move: continuation ≤45°, sideways >45° through 90°, reversal >90°.

| Actual | Called center | Continue | Sideways | Reverse | Recall |
|---|---:|---:|---:|---:|---:|
| Center | 1 | 25 | 7 | 23 | 1.79% |
| Continue | 0 | 195 | 17 | 29 | 80.91% |
| Sideways | 2 | 79 | 26 | 49 | 16.67% |
| Reverse | 0 | 70 | 19 | 79 | 47.02% |

## Results by target

WE = World's Edge, SP = Storm Point, ED = E-District. Accuracy and IoU are percentages. Known-type IoU is a diagnostic using the actual outcome.

| Target | Calls | Majority accuracy | Frozen type accuracy | New accuracy | Frozen IoU | Predicted-type IoU | Known-type IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| WE R3 | 108 | 33.33 | 54.63 | 52.78 | 69.03 | 57.11 | 64.74 |
| WE R4 | 104 | 33.65 | 39.42 | 43.27 | 42.37 | 32.48 | 50.85 |
| WE R5 | 102 | 35.29 | 44.12 | 38.24 | 43.91 | 37.07 | 52.18 |
| SP R3 | 93 | 67.74 | 69.89 | 69.89 | 64.61 | 56.15 | 61.50 |
| SP R4 | 93 | 40.86 | 61.29 | 45.16 | 56.09 | 39.90 | 53.39 |
| SP R5 | 89 | 41.57 | 52.81 | 48.31 | 50.68 | 46.65 | 55.21 |
| ED R3 | 15 | 26.67 | 46.67 | 26.67 | 63.72 | 63.72 | 63.72 |
| ED R4 | 12 | 41.67 | 33.33 | 41.67 | 39.30 | 37.67 | 43.34 |
| ED R5 | 5 | 20.00 | 40.00 | 20.00 | 46.73 | 47.40 | 47.41 |

## Which approach was chosen for each type?

The table reports the lowest mean angular error on **development** examples of each true type, then the change in angular error on **comparison examples of that same actual type**. It isolates heading quality from classifier mistakes. Negative is better. A method is not necessarily the true best, especially on small samples. Each cell shows method, development/comparison heading counts and change vs frozen. “Fallback” means fewer than five development examples; “control” means the frozen heading won or tied.

| Target | Center | Continue | Sideways | Reverse |
|---|---|---|---|---|
| WE R3 | fallback (2/11) 0.00° | half (32/36) +3.30° | local60 (10/22) +14.42° | reverse (15/39) -14.31° |
| WE R4 | fallback (2/10) 0.00° | forward (24/21) -35.05° | local30 (18/38) -2.93° | reverse (15/35) -22.48° |
| WE R5 | relative30 (5/11) +8.05° | forward (26/36) -23.93° | half (18/19) -1.51° | reverse (10/36) -26.01° |
| SP R3 | fallback (3/7) 0.00° | forward (39/63) +2.05° | relative30 (16/13) +14.25° | reverse (6/10) -24.58° |
| SP R4 | fallback (2/6) 0.00° | relative120 (18/38) +8.66° | control (15/27) 0.00° | reverse (29/22) -17.83° |
| SP R5 | fallback (2/6) 0.00° | forward (24/37) -24.30° | control (15/26) 0.00° | reverse (23/20) -12.65° |
| ED R3 | fallback (2/1) 0.00° | fallback (4/4) 0.00° | fallback (4/7) 0.00° | fallback (3/3) 0.00° |
| ED R4 | fallback (0/2) 0.00° | fallback (4/5) 0.00° | fallback (2/3) 0.00° | reverse (7/2) -84.55° |
| ED R5 | fallback (2/1) 0.00° | local30 (7/1) -10.50° | fallback (0/1) 0.00° | fallback (1/1) 0.00° |

Forward and reverse use the previous motion or its opposite. Half rotates forward by half the previous signed turn. Local and relative are circular means of historical headings, either absolute or aligned to the latest movement, with the number denoting Gaussian width in map pixels. The other tested choices included triangle turns, reflection, chain memory, terrain and open-sector corrections from the [direction study](heading50.md). No comparison winner was substituted after seeing results.

## Six-runner search

Six families vote for the next type using similarity to earlier Public examples on the same map and stage: turn and shape, travel strength and side ratios, movement chain, mountain blockage, map position, and available space. R3 uses the opening path from map center; R4/R5 can use earlier triangles. ED has no invalid layer, so its available-space feature uses mountains only.

| Target | Locked classifier | Historical Brier | Selected Brier |
|---|---|---:|---:|
| WE R3 | angles0.75 100@soft + location0.02 100@tight | 0.731 | 0.580 |
| WE R4 | location0.08 100@tight + space0.02 100@switch | 0.730 | 0.692 |
| WE R5 | angles0.02 100@straight + chain0.08 100@bend | 0.712 | 0.721 |
| SP R3 | chain0.75 100@soft + location0.08 100@tight | 0.528 | 0.444 |
| SP R4 | gap0.08 100@soft + location0.02 100@tight | 0.690 | 0.647 |
| SP R5 | angles0.25 100@bend + location0.02 100@outside | 0.690 | 0.637 |
| ED R3 | gap0.08 100@straight + location0.02 100@all | 0.754 | 0.736 |
| ED R4 | angles0.08 100@bend + location0.08 100@switch | 0.784 | 0.786 |
| ED R5 | angles0.08 100@bend + location0.02 100@straight | 0.866 | 0.951 |

The number after the family is the scale in exp(−mean squared feature difference / scale). Add three historical-frequency votes for smoothing. The number before @ is the percentage weight applied to the change from the historical prior. Normalize active weights if they exceed 100%. Tight means at least 90% travel; soft below. Switch means crossing that threshold. Bend means a turn at least 90°; straight below. Outside means the latest triangle centroid falls outside the current ring. Use the largest probability to choose the type.

- 50 generations × 100 evaluations × six concurrent runners × nine targets = 270,000 classifier evaluations. Verified all 450 logs. 260,669 distinct rule specifications summed across targets, not necessarily distinct outputs. Seed 417 plus 100 per target in table order and runner index. Refine leading weights and conditions and pair proposals across families. Require a lower Brier loss and at least five changed probability vectors or retain historical frequencies. Heading choices are a separate development comparison, not 270,000 additional searches.
- Reference votes use S30 Public banks. Same [match splits and controls](parallel-campaign.md): 408 development calls from 136 matches. WE and SP use Hybrid V2 with 59 and 64 Public S31S1 development matches respectively. ED uses Terrain V4 with 13 S31S2 development matches. Comparison: 216 separate matches, including later Public and ALGS for WE/SP and hand captures for all three. Only 15 comparison matches on ED. No comparable Broken Moon paths.
- Locked classification and direction choices before scoring. Checked split identities and rounded openings, saved file hashes, probability sums, invariance of classifier outputs to target replacement, unchanged distance and radius. Paired intervals resample whole matches 5,000 times with seed 417. These archives have been studied before. Intervals do not account for multiple testing or archive reuse. No predictor retraining or production change.
