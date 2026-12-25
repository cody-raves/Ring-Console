# Does better travel distance improve circle overlap?

**Keep the frozen one-step forecasts.** The [distance audit](travel-distance.md) found smaller radial errors. Substituting those lengths along the same heading lowered mean intersection over union (IoU) in both rounds. A wrong heading can make even a perfect length costly: squared center error = length error squared + 2 × predicted travel × actual travel × (1 − cosine of heading error).

[All strata and paired comparisons](travel-overlap.csv) · [Reproduction code](travel_overlap.py)

## Historical validation (193 games)

| Method | R4 IoU | R5 IoU |
|---|---:|---:|
| Frozen one-step |47.82%|47.34%|
| 1. Median distance |45.71%|44.72%|
| 2. Edge + terrain + budget |46.21%|45.69%|
| 3. R4 edge + budget, R5 edge + terrain |46.26%|45.56%|
| Current pick from R2 |27.92%|8.96%|
| 4. Rerank 50 using combined distance from observed parent |31.20%|23.78%|

Combined vs one-step: −1.61 points [−2.55, −0.64] R4 and −1.64 [−2.86, −0.35] R5. Reranking vs current: +3.28 [−1.47, +8.08] and +14.82 [+11.11, +18.69]. **Different information:** the current selector committed from R2; reranking saw R3 or R4. It also selected circles extending outside the observed parent in 9/193 and 33/193 games respectively. These are diagnostics, not deployable replacements.

Additional control after the first pass: rerank the same 50 by median distance with the same revealed parent. IoU 27.51% / 22.72%. Combined minus median reranking: +3.69 points [−0.16,+7.41] and +1.06 [−1.05,+3.28]. Neither isolates a reliable gain from the extra features.

## Where results differ

Changes in mean IoU points. Combined vs one-step; reranking vs the earlier R2 pick.

| Cohort | N | Combined R4 / R5 | Rerank R4 / R5 |
|---|---:|---:|---:|
| World's Edge |93|−1.00 / −2.32|+7.28 / +14.84|
| Storm Point |87|−2.17 / −2.00|+1.04 / +14.45|
| E-District |13|−2.16 / +5.56|−10.30 / +17.10|
| Public S31 split 1 development |177|−0.72 / −1.01|−7.77 / +9.48|
| Public S31 split 2 validation |49|−0.06 / −0.86|+8.07 / +16.80|
| ALGS S30 validation |144|−2.13 / −1.91|+1.65 / +14.14|

ED R5 combined gain is uncertain [−5.23,+16.86]. No ED ALGS. Source and season confounded. CSV separates PL, Playoffs, hand and map × split. Archive = Public S31 split 2 plus ALGS S30 Y6 split 2; never add overlapping totals. Development is descriptive only (replayed headings may have seen development, including ED). Archive previously examined, including for ring-specific choices: not a new holdout. Live screenshot excluded.

## Protocol

Public S30 reference only; same distance predictions verified against all six [reference hashes](travel-reference.json). Saved Hybrid 2 (WE/SP) and Terrain V4 (ED) on validation and hand. Methods 1–3 keep their heading and radius from the observed parent, retaining zero displacement if heading undefined. No new terrain correction. Method 4 chooses the smallest absolute difference between predicted and candidate travel from the observed parent, ties by stored order, separately per target. No stitching, refitting, regeneration, shortlist edits or new candidates. Six [shortlist locks](spl-fixed-lock.csv) verified. Index 50 is the existing fallback available to current but excluded from the 50. Hand R4 has some games without full paths; shortlist comparisons use only available locked paths.

CSV IoU and half-radius rates are fractions, center error in 1355-panel pixels, outside_parent a count (strict nesting), delta vs named baseline; paired50 repeats distance50 against median50. Wins/losses exclude ties within 1e−8. Paired bootstrap 95% intervals, 4,000 draws seed 413, NA below ten, no multiplicity adjustment. Run via runpy.run_module('travel_overlap',run_name='__main__') from private replay root with source-release/docs on sys.path.
