# Do we generate the right paths and then miss them?

**Shortlist selection is the larger observed bottleneck at this pool size.** All 193 archive openings had a feasible path with all three centers inside their respective actual rings. Only 29 had a hit at rank one and 90 within the first 50. Across the separate 16 hand openings the corresponding counts were 16, 2 and 8. This is coverage, not exact reconstruction or a claim that the best path is identifiable before reveal.

The best single path in hindsight averaged 80.3% overlap across its three rings, versus 49.7% for the best of 50 and 33.8% for the actual first pick. The hindsight winner ranked a median 742nd, in a median pool of 2,653. Even with hindsight only 86% of openings had a path averaging at least 75% overlap. There is still generation error at stricter thresholds.

**Ranking a single guess and covering alternatives are different jobs.** A single random feasible path hit all three centers 6.3% of the time in expectation, versus 15.0% for rank one. But 50 uniform draws without replacement would cover 81.8% of openings in expectation, versus 46.6% for the first 50. Random sampling is not a better single forecast. Test geographically separated alternatives at fixed shortlist sizes before increasing the simulation budget.

## How concentrated is the shortlist?

Post-score diagnostic. Root mean squared distance to the shortlist's own centroid in 1355-panel pixels, pooled across archive openings: top 50 / random 50. Random uses exact expected mean squared spread under sampling without replacement, then square root. The ranked paths cluster much more tightly on every map.

Map | R3 | R4 | R5
--- | --- | --- | ---
All | 25.5 / 56.7 | 28.5 / 75.6 | 31.1 / 81.0
World's Edge | 28.4 / 51.0 | 31.8 / 73.5 | 34.5 / 79.6
Storm Point | 21.9 / 62.8 | 24.2 / 78.0 | 26.5 / 82.5
E-District | 25.5 / 52.3 | 29.9 / 74.7 | 33.9 / 80.2

## How to read the audit

- Recreated the [locked opening-only paths](opening-joint.md) from 8,192 proposals per opening. Only R1 and R2 observed. Verified every validation grid, selected index, top coordinates and all 627 previously scored overlaps. Rank all retained paths by the original product of stage heatmap values, descending, ties in draw order. Not a new predictor.
- Reference: 379 S30 Public. Development: 177 S31S1 Public (seeds 30000 + case index). Feature choices locked before separate evaluation: 49 later Public and 144 ALGS archive, then 16 complete hand matches (9 WE / 2 SP / 5 ED). Matched IDs and rounded opening pairs disjoint across roles within map. These are reused splits, not fresh validation. Only 13 archive ED matches. Development lock SHA-256: `cc26a3516320603e01188d75230c3e0d989a7c0729f614c0efe4208ae64d4be9`.
- Overlap = mean disk IoU (%). Pick is the actual top forecast. Best 50 and Pool best use outcomes, not available live. For individual rings use closest center (fixed candidate radius); different rings can have different winners. For path use the **same** candidate maximizing average IoU. Error is mean center error of that hindsight winner in pixels. Rank and rank divided by pool size are separate medians; Best in 50 is percent of winners ranked 1–50.
- Hits (%) require a predicted center inside the actual ring. Path requires all three on one candidate. Random 50 is exact expected hit coverage from the hypergeometric distribution averaged over openings. Last two columns count openings missed by top 50 despite a pool hit, or without any pool hit. Quality table uses stricter overlap thresholds, not the center test.
- Characteristic score: within each opening compare the nearest 10% by target center distance against the rest. AUC is probability the closer group scores higher, ties half, averaged equally across matches (0.5 neutral). Joint and Stage are existing ranking product and individual heatmap mass on archive. For each map/target freeze the two other strongest absolute deviations from 0.5 on development. Tested historical same-stage center density (60 px Gaussian), mountain-free disk fraction, non-invalid center where available, opening reconstruction fit, fractional travel, inward alignment and continuation cosine. All selected signs were positive. These are associations, not incremental gains or placement rules.
- Mountain-free area was selected in eight of nine cells. WE R3 historical density was strong on archive but did not transfer to hand captures. SP R3 continuation and SP R5 opening fit were useful archive signals. ED R4 density barely separated the groups. None of these tests establishes which alternative to pick live.

## Archive — overlap and rank

Group | n | Pick | Best 50 | Pool best | Error px | Rank | Rank % | Best in 50
--- | --- | --- | --- | --- | --- | --- | --- | ---
All R3 | 193 | 64.4 | 84.0 | 98.4 | 1.3 | 769.0 | 30.8 | 3.6
All R4 | 193 | 27.5 | 53.0 | 94.9 | 2.1 | 695.0 | 29.5 | 2.6
All R5 | 193 | 9.5 | 30.8 | 88.1 | 2.9 | 929.0 | 39.5 | 4.1
All path | 193 | 33.8 | 49.7 | 80.3 | 10.7 | 742.0 | 28.4 | 5.7
WE R3 | 93 | 65.3 | 86.4 | 98.8 | 1.1 | 928.0 | 40.0 | 4.3
WE R4 | 93 | 26.0 | 53.2 | 95.0 | 2.1 | 974.0 | 38.5 | 1.1
WE R5 | 93 | 9.9 | 30.3 | 90.0 | 2.5 | 965.0 | 42.8 | 3.2
WE path | 93 | 33.7 | 49.9 | 80.4 | 11.3 | 887.0 | 38.5 | 3.2
SP R3 | 87 | 62.4 | 80.5 | 97.9 | 1.5 | 654.0 | 23.3 | 2.3
SP R4 | 87 | 28.9 | 52.0 | 94.7 | 2.2 | 598.0 | 22.5 | 4.6
SP R5 | 87 | 9.1 | 30.5 | 85.6 | 3.4 | 946.0 | 34.4 | 5.7
SP path | 87 | 33.5 | 48.5 | 79.7 | 10.3 | 562.0 | 22.1 | 6.9
ED R3 | 13 | 71.5 | 90.6 | 98.6 | 1.0 | 451.0 | 17.8 | 7.7
ED R4 | 13 | 28.4 | 57.6 | 95.7 | 1.8 | 557.0 | 33.6 | 0.0
ED R5 | 13 | 9.7 | 35.4 | 90.7 | 2.3 | 694.0 | 38.3 | 0.0
ED path | 13 | 36.5 | 55.7 | 82.9 | 8.8 | 543.0 | 31.2 | 15.4

## Archive — center hits (%)

Group | Top 1 | 3 | 5 | 10 | 50 | Random 50 | Pool | Missed by rank | Absent
--- | --- | --- | --- | --- | --- | --- | --- | --- | ---
All R3 | 94.3 | 96.4 | 96.9 | 96.9 | 97.9 | 100.0 | 100.0 | 4 | 0
All R4 | 47.7 | 53.4 | 58.0 | 64.8 | 75.6 | 99.2 | 100.0 | 47 | 0
All R5 | 15.0 | 20.2 | 22.8 | 28.0 | 47.2 | 82.7 | 100.0 | 102 | 0
All path | 15.0 | 20.2 | 22.8 | 28.0 | 46.6 | 81.8 | 100.0 | 103 | 0
WE R3 | 98.9 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 0 | 0
WE R4 | 44.1 | 51.6 | 58.1 | 66.7 | 78.5 | 99.9 | 100.0 | 20 | 0
WE R5 | 15.1 | 20.4 | 22.6 | 28.0 | 45.2 | 88.6 | 100.0 | 51 | 0
WE path | 15.1 | 20.4 | 22.6 | 28.0 | 45.2 | 87.9 | 100.0 | 51 | 0
SP R3 | 88.5 | 92.0 | 93.1 | 93.1 | 95.4 | 100.0 | 100.0 | 4 | 0
SP R4 | 51.7 | 55.2 | 57.5 | 63.2 | 72.4 | 98.4 | 100.0 | 24 | 0
SP R5 | 16.1 | 21.8 | 24.1 | 28.7 | 49.4 | 74.9 | 100.0 | 44 | 0
SP path | 16.1 | 21.8 | 24.1 | 28.7 | 48.3 | 73.6 | 100.0 | 45 | 0
ED R3 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 0 | 0
ED R4 | 46.2 | 53.8 | 61.5 | 61.5 | 76.9 | 100.0 | 100.0 | 3 | 0
ED R5 | 7.7 | 7.7 | 15.4 | 23.1 | 46.2 | 92.7 | 100.0 | 7 | 0
ED path | 7.7 | 7.7 | 15.4 | 23.1 | 46.2 | 92.5 | 100.0 | 7 | 0

## Hand — overlap and rank

Group | n | Pick | Best 50 | Pool best | Error px | Rank | Rank % | Best in 50
--- | --- | --- | --- | --- | --- | --- | --- | ---
All R3 | 16 | 57.4 | 81.8 | 97.4 | 1.8 | 725.5 | 30.7 | 0.0
All R4 | 16 | 30.4 | 57.7 | 95.3 | 1.7 | 1123.0 | 47.8 | 0.0
All R5 | 16 | 8.2 | 30.1 | 87.9 | 3.0 | 1110.5 | 42.4 | 0.0
All path | 16 | 32.0 | 48.5 | 82.5 | 9.6 | 699.0 | 27.2 | 6.2
WE R3 | 9 | 48.7 | 76.7 | 98.2 | 1.4 | 1166.0 | 51.8 | 0.0
WE R4 | 9 | 23.7 | 46.3 | 95.8 | 1.6 | 1454.0 | 60.0 | 0.0
WE R5 | 9 | 7.4 | 22.8 | 89.6 | 2.5 | 1301.0 | 49.9 | 0.0
WE path | 9 | 26.6 | 41.6 | 84.1 | 8.5 | 1240.0 | 62.5 | 0.0
SP R3 | 2 | 64.1 | 84.9 | 94.8 | 4.5 | 352.0 | 9.7 | 0.0
SP R4 | 2 | 68.5 | 84.3 | 94.6 | 2.3 | 602.0 | 14.1 | 0.0
SP R5 | 2 | 23.5 | 51.1 | 84.4 | 3.5 | 727.5 | 17.9 | 0.0
SP path | 2 | 52.0 | 66.3 | 75.0 | 14.6 | 173.5 | 3.8 | 50.0
ED R3 | 5 | 70.3 | 89.8 | 96.8 | 1.3 | 683.0 | 33.9 | 0.0
ED R4 | 5 | 27.2 | 67.5 | 94.7 | 1.6 | 952.0 | 43.7 | 0.0
ED R5 | 5 | 3.6 | 34.9 | 86.2 | 3.7 | 1024.0 | 46.0 | 0.0
ED path | 5 | 33.7 | 53.8 | 82.4 | 9.5 | 497.0 | 19.9 | 0.0

## Hand — center hits (%)

Group | Top 1 | 3 | 5 | 10 | 50 | Random 50 | Pool | Missed by rank | Absent
--- | --- | --- | --- | --- | --- | --- | --- | --- | ---
All R3 | 93.8 | 93.8 | 93.8 | 100.0 | 100.0 | 100.0 | 100.0 | 0 | 0
All R4 | 56.2 | 56.2 | 62.5 | 62.5 | 81.2 | 99.9 | 100.0 | 3 | 0
All R5 | 12.5 | 18.8 | 25.0 | 31.2 | 50.0 | 81.5 | 100.0 | 8 | 0
All path | 12.5 | 18.8 | 25.0 | 25.0 | 50.0 | 81.0 | 100.0 | 8 | 0
WE R3 | 88.9 | 88.9 | 88.9 | 100.0 | 100.0 | 100.0 | 100.0 | 0 | 0
WE R4 | 44.4 | 44.4 | 44.4 | 44.4 | 66.7 | 100.0 | 100.0 | 3 | 0
WE R5 | 11.1 | 22.2 | 22.2 | 33.3 | 33.3 | 85.6 | 100.0 | 6 | 0
WE path | 11.1 | 22.2 | 22.2 | 22.2 | 33.3 | 85.1 | 100.0 | 6 | 0
SP R3 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 0 | 0
SP R4 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.1 | 100.0 | 0 | 0
SP R5 | 50.0 | 50.0 | 50.0 | 50.0 | 50.0 | 49.0 | 100.0 | 1 | 0
SP path | 50.0 | 50.0 | 50.0 | 50.0 | 50.0 | 49.0 | 100.0 | 1 | 0
ED R3 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 0 | 0
ED R4 | 60.0 | 60.0 | 80.0 | 80.0 | 100.0 | 100.0 | 100.0 | 0 | 0
ED R5 | 0.0 | 0.0 | 20.0 | 20.0 | 80.0 | 87.1 | 100.0 | 1 | 0
ED path | 0.0 | 0.0 | 20.0 | 20.0 | 80.0 | 86.6 | 100.0 | 1 | 0

## Candidate characteristics

Target | Joint | Stage | First | Dev / archive / hand | Second | Dev / archive / hand
--- | --- | --- | --- | --- | --- | ---
WE3 | 0.648 | 0.705 | history | 0.762 / 0.779 / 0.479 | free | 0.762 / 0.764 / 0.562
WE4 | 0.635 | 0.628 | free | 0.673 / 0.671 / 0.614 | history | 0.617 / 0.593 / 0.434
WE5 | 0.614 | 0.610 | free | 0.600 / 0.614 / 0.569 | history | 0.581 / 0.575 / 0.369
SP3 | 0.771 | 0.835 | free | 0.778 / 0.797 / 0.865 | continue | 0.761 / 0.728 / 0.968
SP4 | 0.743 | 0.725 | free | 0.692 / 0.670 / 0.684 | opening | 0.626 / 0.643 / 0.897
SP5 | 0.716 | 0.688 | free | 0.638 / 0.612 / 0.616 | opening | 0.611 / 0.632 / 0.889
ED3 | 0.711 | 0.808 | history | 0.779 / 0.667 / 0.766 | continue | 0.730 / 0.608 / 0.742
ED4 | 0.674 | 0.684 | free | 0.739 / 0.748 / 0.769 | history | 0.617 / 0.519 / 0.617
ED5 | 0.628 | 0.611 | free | 0.646 / 0.678 / 0.710 | opening | 0.573 / 0.543 / 0.554

## Archive — quality of available paths

Group | ≥50% IoU in top 50 | ≥50% anywhere | ≥75% anywhere | Median pool size
--- | --- | --- | --- | ---
All R3 | 92.7 | 100.0 | 100.0 | 2653
All R4 | 56.0 | 100.0 | 99.5 | 2653
All R5 | 27.5 | 98.4 | 91.2 | 2653
All path | 47.7 | 100.0 | 86.0 | 2653
WE R3 | 96.8 | 100.0 | 100.0 | 2428
WE R4 | 54.8 | 100.0 | 100.0 | 2428
WE R5 | 28.0 | 100.0 | 95.7 | 2428
WE path | 46.2 | 100.0 | 89.2 | 2428
SP R3 | 87.4 | 100.0 | 100.0 | 3092
SP R4 | 57.5 | 100.0 | 98.9 | 3092
SP R5 | 26.4 | 96.6 | 85.1 | 3092
SP path | 48.3 | 100.0 | 81.6 | 3092
ED R3 | 100.0 | 100.0 | 100.0 | 1960
ED R4 | 53.8 | 100.0 | 100.0 | 1960
ED R5 | 30.8 | 100.0 | 100.0 | 1960
ED path | 53.8 | 100.0 | 92.3 | 1960
