# Does the R1→R2 line constrain R3–R5?

**Storm Point shows a late forward preference in validation, not a universal corridor.** On World's Edge (WE) none of the axis or lateral results clearly separated from matched rotations. On Storm Point (SP), R5 was within 30° of either end of the axis in 60.9% vs 50.5% matched. Almost all the excess was forward (55.2% vs 45.7%), not reverse (5.7% vs 4.8%). R4 looked similar. Development R5 had only +1.8 points excess vs +10.4 validation, so magnitude is uncertain. No forecasts or model changes.

- SP R5 lateral distance averaged 51.9 vs 57.0 matched pixels, WE 45.4 vs 46.1. All three centers stayed in the double cone on 40.2% vs 33.8% matched on SP and 20.4% vs 21.2% WE. Both whole-path intervals include zero. The literal axis intersected R5 only 25.3% on SP and 39.8% on WE.
- A step backward is not a return behind R2. On SP, 35.6% of R4→R5 moves stepped backward, but only 2.3% of all paths newly entered the rear half-plane then. On WE: 43.0% and 3.2%. Matched controls show similarly few crossings.

## Why the direction can look stable

Exploratory containment check after scoring. Divide the map through R2 perpendicular to the opening arrow. Let f be the signed projection from R2 along the arrow. If |f| at ring t exceeds radius(t) − radius(5) + 3 px, a nested R5 disk cannot put its center on the opposite side. The 3 px buffer is for measurement noise. Uses observed radii retrospectively; not a new prediction feature. No buffered violations observed in development or validation.

Map | Split | Earlier ring | N | Same half as R5 | Forced by containment | Same among remaining
---|---|---|---|---|---|---
WE | validation | R3 | 93 | 77 | 0 | 77/93
WE | validation | R4 | 93 | 81 | 58 | 23/35
SP | validation | R3 | 87 | 81 | 36 | 45/51
SP | validation | R4 | 87 | 85 | 78 | 7/9
WE | development | R3 | 211 | 189 | 0 | 189/211
WE | development | R4 | 211 | 194 | 159 | 35/52
SP | development | R3 | 194 | 176 | 87 | 89/107
SP | development | R4 | 194 | 188 | 158 | 30/36

Remaining cases are not necessarily 50/50. This bound concerns the half-plane, not the 30° cone. It cannot distinguish candidates already obeying containment by itself. A next test would ask whether a soft forward preference improves frozen selection beyond containment on fresh SP matches.

## Method

[Core calculation](opening_corridor.py) uses [rotation helpers](entity_paths.py). Fixed opening triangle: map center (677.5, 677.5), R1 center and R2 center. No inferred entity. Project each center relative to R2 onto the unit R1→R2 arrow and its perpendicular. Forward px = signed projection; Side px = absolute lateral displacement. Axis = within 30° of forward or reverse ray from R2. Back step = negative change in forward projection since previous round, not turn angle relative to last movement. Behind = negative position. Enter behind = moved from nonnegative to negative, as a fraction of all matches. Line touches = lateral distance ≤ that ring's radius. Map-center side = same side of the infinite axis as map center.

Triples = **observed / uniform / matched**. Rotate R3–R5 together around fixed R2 in 360 integer-degree orientations including observed. Preserves step lengths, internal turns, radii and distances to R2. Matched averages 36 nearest other rotations plus ties by squared differences across R3–R5 in distance to map center / 100, blocked share / 0.1 (36 bearings at half and full radius) and blocked center × 3. Off-map counts blocked. This conditions on later geometry for diagnostics only; it is not a live forecast or simulation of legal game paths. Δ = observed minus matched before rounding, px or percentage points. Whole-match bootstrap percentile intervals (10,000, seed 412), omitted below ten. Multiple exploratory comparisons, no multiplicity adjustment.

Same [601 paths](entity-paths.md), 405 development, 180 validation (36 later Public + 144 ALGS), 11 hand captures and five mixed aliases separate. Unique opening pairs per map. Calculation hashes locked before scoring validation. Reused historical splits, not new blind games. No tuning of cone width.

### validation

Map | N | Ring | Side px | Side Δ | Forward px | Axis % | Axis Δ | Forward cone % | Reverse cone % | Back step % | Behind % | Enter behind % | Line touches % | Map-center side %
---|---|---|---|---|---|---|---|---|---|---|---|---|---|---
WE | 93 | R3 | 36.0 / 39.1 / 36.6 | -0.6 [-2.6, +1.4] | 19.2 / 0.0 / 17.1 | 41.9 / 33.3 / 39.0 | +2.9 [-2.5, +8.6] | 29.0 / 16.7 / 26.1 | 12.9 / 16.7 / 12.9 | 39.8 / 50.0 / 39.0 | 39.8 / 50.0 / 39.0 | 39.8 / 50.0 / 39.0 | 100.0 / 100.0 / 100.0 | 43.0 / 50.0 / 44.8
WE | 93 | R4 | 41.9 / 50.1 / 43.1 | -1.2 [-4.4, +1.8] | 25.7 / 0.0 / 24.9 | 44.1 / 33.3 / 42.9 | +1.2 [-4.7, +6.9] | 29.0 / 16.7 / 28.0 | 15.1 / 16.7 / 15.0 | 41.9 / 50.0 / 40.4 | 39.8 / 50.0 / 38.3 | 7.5 / 8.2 / 5.5 | 72.0 / 64.2 / 70.2 | 45.2 / 50.0 / 45.1
WE | 93 | R5 | 45.4 / 54.1 / 46.1 | -0.6 [-4.5, +3.0] | 29.5 / 0.0 / 29.2 | 39.8 / 33.3 / 42.2 | -2.4 [-8.8, +3.8] | 25.8 / 16.7 / 27.6 | 14.0 / 16.7 / 14.6 | 43.0 / 50.0 / 41.5 | 33.3 / 50.0 / 34.2 | 3.2 / 4.2 / 2.4 | 39.8 / 32.5 / 38.1 | 47.3 / 50.0 / 47.7
SP | 87 | R3 | 39.6 / 53.6 / 42.6 | -3.0 [-5.9, +0.0] | 54.3 / 0.0 / 52.3 | 50.6 / 33.3 / 47.5 | +3.1 [-4.4, +10.4] | 47.1 / 16.7 / 43.9 | 3.4 / 16.7 / 3.6 | 14.9 / 50.0 / 16.1 | 14.9 / 50.0 / 16.1 | 14.9 / 50.0 / 16.1 | 100.0 / 100.0 / 100.0 | 40.2 / 49.4 / 39.0
SP | 87 | R4 | 48.0 / 69.2 / 53.1 | -5.1 [-9.2, -1.1] | 71.4 / 0.0 / 69.0 | 59.8 / 33.3 / 50.1 | +9.7 [+3.5, +15.9] | 56.3 / 16.7 / 46.5 | 3.4 / 16.7 / 3.5 | 29.9 / 50.0 / 29.2 | 17.2 / 50.0 / 16.3 | 3.4 / 4.6 / 3.0 | 58.6 / 39.2 / 54.3 | 33.3 / 49.4 / 36.4
SP | 87 | R5 | 51.9 / 74.1 / 57.0 | -5.1 [-9.7, -0.6] | 77.4 / 0.0 / 74.3 | 60.9 / 33.3 / 50.5 | +10.4 [+3.7, +17.1] | 55.2 / 16.7 / 45.7 | 5.7 / 16.7 / 4.8 | 35.6 / 50.0 / 37.9 | 19.5 / 50.0 / 17.3 | 2.3 / 2.5 / 1.8 | 25.3 / 18.2 / 24.7 | 34.5 / 49.4 / 36.0

Map | Axis all % | Δ | Forward cone all % | Line touches all % | Any back step % | Ever behind %
---|---|---|---|---|---|---
WE | 20.4 / 14.1 / 21.2 | -0.8 [-5.9, +4.5] | 14.0 / 7.0 / 15.2 | 39.8 / 32.5 / 38.1 | 74.2 / 84.3 / 71.4 | 47.3 / 60.9 / 45.3
SP | 40.2 / 21.1 / 33.8 | +6.4 [-0.3, +13.3] | 39.1 / 10.6 / 32.0 | 25.3 / 18.2 / 24.7 | 49.4 / 78.0 / 52.8 | 20.7 / 56.2 / 20.7

### later

Map | N | Ring | Side px | Side Δ | Forward px | Axis % | Axis Δ | Forward cone % | Reverse cone % | Back step % | Behind % | Enter behind % | Line touches % | Map-center side %
---|---|---|---|---|---|---|---|---|---|---|---|---|---|---
WE | 20 | R3 | 41.2 / 40.5 / 41.9 | -0.7 [-5.8, +4.0] | 17.4 / 0.0 / 17.4 | 40.0 / 33.3 / 30.4 | +9.6 [-1.7, +21.8] | 25.0 / 16.7 / 19.0 | 15.0 / 16.7 / 11.4 | 35.0 / 50.0 / 36.4 | 35.0 / 50.0 / 36.4 | 35.0 / 50.0 / 36.4 | 100.0 / 100.0 / 100.0 | 45.0 / 50.0 / 45.6
WE | 20 | R4 | 47.8 / 51.0 / 48.5 | -0.8 [-7.5, +4.7] | 25.6 / 0.0 / 26.1 | 40.0 / 33.3 / 41.0 | -1.0 [-14.7, +11.5] | 25.0 / 16.7 / 27.2 | 15.0 / 16.7 / 13.8 | 40.0 / 50.0 / 41.1 | 40.0 / 50.0 / 34.7 | 20.0 / 7.7 / 6.4 | 60.0 / 60.0 / 58.8 | 45.0 / 50.0 / 42.8
WE | 20 | R5 | 51.4 / 55.0 / 52.1 | -0.7 [-8.9, +6.3] | 33.2 / 0.0 / 33.8 | 35.0 / 33.3 / 36.5 | -1.5 [-13.6, +11.4] | 25.0 / 16.7 / 26.8 | 10.0 / 16.7 / 9.7 | 30.0 / 50.0 / 28.5 | 30.0 / 50.0 / 25.6 | 5.0 / 5.2 / 2.1 | 30.0 / 28.6 / 27.6 | 45.0 / 50.0 / 47.9
SP | 16 | R3 | 42.0 / 51.7 / 44.8 | -2.8 [-9.8, +3.9] | 50.5 / 0.0 / 48.6 | 37.5 / 33.3 / 42.5 | -5.0 [-22.4, +13.7] | 37.5 / 16.7 / 40.1 | 0.0 / 16.7 / 2.4 | 12.5 / 50.0 / 12.5 | 12.5 / 50.0 / 12.5 | 12.5 / 50.0 / 12.5 | 100.0 / 100.0 / 100.0 | 18.8 / 46.9 / 19.4
SP | 16 | R4 | 49.8 / 69.2 / 55.6 | -5.8 [-15.9, +2.7] | 67.6 / 0.0 / 66.2 | 56.2 / 33.3 / 45.1 | +11.1 [-5.9, +28.1] | 50.0 / 16.7 / 39.6 | 6.2 / 16.7 / 5.6 | 25.0 / 50.0 / 26.4 | 12.5 / 50.0 / 12.5 | 0.0 / 5.1 / 0.0 | 62.5 / 36.3 / 51.0 | 25.0 / 46.9 / 22.6
SP | 16 | R5 | 53.3 / 75.0 / 59.8 | -6.5 [-17.8, +2.9] | 72.4 / 0.0 / 70.4 | 62.5 / 33.3 / 47.7 | +14.8 [-2.6, +32.3] | 56.2 / 16.7 / 43.1 | 6.2 / 16.7 / 4.7 | 43.8 / 50.0 / 43.4 | 18.8 / 50.0 / 14.2 | 6.2 / 1.9 / 1.7 | 18.8 / 16.2 / 21.2 | 31.2 / 46.9 / 26.9

Map | Axis all % | Δ | Forward cone all % | Line touches all % | Any back step % | Ever behind %
---|---|---|---|---|---|---
WE | 25.0 / 16.1 / 18.9 | +6.1 [-3.2, +16.5] | 15.0 / 8.0 / 11.7 | 30.0 / 28.6 / 27.6 | 75.0 / 84.1 / 67.9 | 55.0 / 60.7 / 43.3
SP | 25.0 / 21.2 / 21.9 | +3.1 [-12.2, +20.5] | 25.0 / 10.6 / 19.6 | 18.8 / 16.2 / 21.2 | 50.0 / 75.5 / 52.3 | 18.8 / 56.1 / 14.2

### ALGS

Map | N | Ring | Side px | Side Δ | Forward px | Axis % | Axis Δ | Forward cone % | Reverse cone % | Back step % | Behind % | Enter behind % | Line touches % | Map-center side %
---|---|---|---|---|---|---|---|---|---|---|---|---|---|---
WE | 73 | R3 | 34.6 / 38.8 / 35.1 | -0.5 [-2.8, +1.7] | 19.6 / 0.0 / 16.9 | 42.5 / 33.3 / 41.4 | +1.1 [-5.4, +7.6] | 30.1 / 16.7 / 28.1 | 12.3 / 16.7 / 13.3 | 41.1 / 50.0 / 39.7 | 41.1 / 50.0 / 39.7 | 41.1 / 50.0 / 39.7 | 100.0 / 100.0 / 100.0 | 42.5 / 50.0 / 44.6
WE | 73 | R4 | 40.3 / 49.8 / 41.6 | -1.3 [-5.0, +2.2] | 25.7 / 0.0 / 24.6 | 45.2 / 33.3 / 43.5 | +1.8 [-4.8, +8.1] | 30.1 / 16.7 / 28.2 | 15.1 / 16.7 / 15.3 | 42.5 / 50.0 / 40.2 | 39.7 / 50.0 / 39.2 | 4.1 / 8.4 / 5.3 | 75.3 / 65.3 / 73.3 | 45.2 / 50.0 / 45.7
WE | 73 | R5 | 43.8 / 53.8 / 44.4 | -0.6 [-5.0, +3.6] | 28.5 / 0.0 / 27.9 | 41.1 / 33.3 / 43.8 | -2.7 [-10.2, +4.7] | 26.0 / 16.7 / 27.8 | 15.1 / 16.7 / 16.0 | 46.6 / 50.0 / 45.1 | 34.2 / 50.0 / 36.6 | 2.7 / 3.9 / 2.5 | 42.5 / 33.6 / 41.0 | 47.9 / 50.0 / 47.6
SP | 71 | R3 | 39.1 / 54.0 / 42.1 | -3.0 [-6.1, +0.2] | 55.2 / 0.0 / 53.1 | 53.5 / 33.3 / 48.6 | +4.9 [-3.1, +12.7] | 49.3 / 16.7 / 44.8 | 4.2 / 16.7 / 3.8 | 15.5 / 50.0 / 16.9 | 15.5 / 50.0 / 16.9 | 15.5 / 50.0 / 16.9 | 100.0 / 100.0 / 100.0 | 45.1 / 50.0 / 43.4
SP | 71 | R4 | 47.6 / 69.2 / 52.6 | -5.0 [-9.5, -0.6] | 72.3 / 0.0 / 69.6 | 60.6 / 33.3 / 51.2 | +9.4 [+2.9, +16.0] | 57.7 / 16.7 / 48.1 | 2.8 / 16.7 / 3.1 | 31.0 / 50.0 / 29.8 | 18.3 / 50.0 / 17.2 | 4.2 / 4.5 / 3.6 | 57.7 / 39.8 / 55.0 | 35.2 / 50.0 / 39.6
SP | 71 | R5 | 51.6 / 73.9 / 56.4 | -4.8 [-9.9, +0.2] | 78.6 / 0.0 / 75.2 | 60.6 / 33.3 / 51.1 | +9.4 [+2.1, +16.6] | 54.9 / 16.7 / 46.3 | 5.6 / 16.7 / 4.9 | 33.8 / 50.0 / 36.7 | 19.7 / 50.0 / 18.0 | 1.4 / 2.7 / 1.8 | 26.8 / 18.7 / 25.5 | 35.2 / 50.0 / 38.0

Map | Axis all % | Δ | Forward cone all % | Line touches all % | Any back step % | Ever behind %
---|---|---|---|---|---|---
WE | 19.2 / 13.5 / 21.9 | -2.7 [-8.8, +3.4] | 13.7 / 6.8 / 16.2 | 42.5 / 33.6 / 41.0 | 74.0 / 84.3 / 72.3 | 45.2 / 61.0 / 45.9
SP | 43.7 / 21.1 / 36.5 | +7.2 [-0.4, +14.8] | 42.3 / 10.6 / 34.8 | 26.8 / 18.7 / 25.5 | 49.3 / 78.5 / 52.9 | 21.1 / 56.2 / 22.1

### dev

Map | N | Ring | Side px | Side Δ | Forward px | Axis % | Axis Δ | Forward cone % | Reverse cone % | Back step % | Behind % | Enter behind % | Line touches % | Map-center side %
---|---|---|---|---|---|---|---|---|---|---|---|---|---|---
WE | 211 | R3 | 35.0 / 41.0 / 36.8 | -1.8 [-3.0, -0.6] | 26.6 / 0.0 / 25.8 | 41.2 / 33.3 / 39.1 | +2.1 [-1.7, +6.0] | 32.2 / 16.7 / 30.0 | 9.0 / 16.7 / 9.1 | 28.0 / 50.0 / 27.6 | 28.0 / 50.0 / 27.6 | 28.0 / 50.0 / 27.6 | 100.0 / 100.0 / 100.0 | 46.9 / 50.0 / 45.0
WE | 211 | R4 | 43.6 / 55.0 / 44.4 | -0.7 [-2.5, +0.9] | 41.6 / 0.0 / 41.5 | 52.1 / 33.3 / 47.6 | +4.5 [+0.9, +8.3] | 41.7 / 16.7 / 38.1 | 10.4 / 16.7 / 9.5 | 31.8 / 50.0 / 32.1 | 27.5 / 50.0 / 27.3 | 3.8 / 9.2 / 5.5 | 71.1 / 57.2 / 68.7 | 45.5 / 50.0 / 44.7
WE | 211 | R5 | 48.3 / 60.8 / 49.2 | -0.9 [-2.9, +1.1] | 46.4 / 0.0 / 46.1 | 45.5 / 33.3 / 45.6 | -0.1 [-4.6, +4.3] | 36.0 / 16.7 / 36.6 | 9.5 / 16.7 / 9.0 | 38.4 / 50.0 / 40.0 | 26.1 / 50.0 / 26.7 | 3.3 / 4.1 / 2.6 | 36.5 / 29.3 / 36.2 | 43.1 / 50.0 / 43.6
SP | 194 | R3 | 36.4 / 52.8 / 39.4 | -3.0 [-5.0, -1.1] | 47.8 / 0.0 / 44.1 | 59.3 / 33.3 / 53.1 | +6.2 [+1.9, +10.4] | 51.5 / 16.7 / 45.3 | 7.7 / 16.7 / 7.8 | 20.6 / 50.0 / 23.6 | 20.6 / 50.0 / 23.6 | 20.6 / 50.0 / 23.6 | 100.0 / 100.0 / 100.0 | 36.6 / 50.0 / 42.3
SP | 194 | R4 | 46.1 / 64.6 / 48.1 | -2.0 [-4.4, +0.4] | 61.6 / 0.0 / 58.4 | 54.6 / 33.3 / 51.5 | +3.1 [-1.0, +7.2] | 47.9 / 16.7 / 44.8 | 6.7 / 16.7 / 6.7 | 33.5 / 50.0 / 32.5 | 21.6 / 50.0 / 23.4 | 5.2 / 5.7 / 4.0 | 63.4 / 44.3 / 60.1 | 32.0 / 50.0 / 39.2
SP | 194 | R5 | 49.7 / 69.6 / 51.2 | -1.5 [-4.3, +1.1] | 69.4 / 0.0 / 66.1 | 54.1 / 33.3 / 52.3 | +1.8 [-2.5, +6.3] | 46.4 / 16.7 / 43.8 | 7.7 / 16.7 / 8.4 | 29.4 / 50.0 / 31.7 | 19.6 / 50.0 / 22.5 | 0.5 / 2.8 / 1.6 | 33.0 / 22.6 / 32.1 | 34.0 / 50.0 / 39.9

Map | Axis all % | Δ | Forward cone all % | Line touches all % | Any back step % | Ever behind %
---|---|---|---|---|---|---
WE | 19.4 / 13.4 / 19.4 | +0.1 [-3.4, +3.6] | 16.1 / 6.6 / 16.0 | 36.5 / 29.3 / 36.2 | 60.2 / 81.2 / 60.3 | 33.2 / 61.7 / 34.3
SP | 41.8 / 19.7 / 37.1 | +4.6 [+0.1, +9.1] | 38.7 / 9.8 / 33.5 | 33.0 / 22.6 / 32.1 | 56.7 / 79.7 / 56.9 | 26.3 / 57.3 / 28.4

### hand

Map | N | Ring | Side px | Side Δ | Forward px | Axis % | Axis Δ | Forward cone % | Reverse cone % | Back step % | Behind % | Enter behind % | Line touches % | Map-center side %
---|---|---|---|---|---|---|---|---|---|---|---|---|---|---
WE | 9 | R3 | 38.0 / 32.9 / 37.7 | — | -13.0 / 0.0 / -14.0 | 11.1 / 33.3 / 20.1 | — | 11.1 / 16.7 / 5.6 | 0.0 / 16.7 / 14.5 | 77.8 / 50.0 / 79.6 | 77.8 / 50.0 / 79.6 | 77.8 / 50.0 / 79.6 | 100.0 / 100.0 / 100.0 | 44.4 / 50.0 / 45.7
WE | 9 | R4 | 39.3 / 43.8 / 40.7 | — | -1.9 / 0.0 / -3.0 | 44.4 / 33.3 / 36.4 | — | 22.2 / 16.7 / 17.0 | 22.2 / 16.7 / 19.4 | 33.3 / 50.0 / 38.9 | 55.6 / 50.0 / 54.0 | 11.1 / 12.2 / 6.2 | 77.8 / 74.1 / 77.5 | 55.6 / 50.0 / 59.9
WE | 9 | R5 | 45.1 / 48.4 / 43.6 | — | 6.2 / 0.0 / 5.2 | 44.4 / 33.3 / 36.7 | — | 33.3 / 16.7 / 28.1 | 11.1 / 16.7 / 8.6 | 22.2 / 50.0 / 26.5 | 55.6 / 50.0 / 54.3 | 0.0 / 3.8 / 0.6 | 44.4 / 33.7 / 43.2 | 55.6 / 50.0 / 58.6
SP | 2 | R3 | 4.2 / 58.9 / 31.5 | — | 92.4 / 0.0 / 83.2 | 100.0 / 33.3 / 62.5 | — | 100.0 / 16.7 / 62.5 | 0.0 / 16.7 / 0.0 | 0.0 / 50.0 / 0.0 | 0.0 / 50.0 / 0.0 | 0.0 / 50.0 / 0.0 | 100.0 / 100.0 / 100.0 | 50.0 / 50.0 / 59.7
SP | 2 | R4 | 29.9 / 86.7 / 55.0 | — | 131.9 / 0.0 / 116.9 | 100.0 / 33.3 / 62.5 | — | 100.0 / 16.7 / 62.5 | 0.0 / 16.7 / 0.0 | 0.0 / 50.0 / 8.3 | 0.0 / 50.0 / 0.0 | 0.0 / 4.2 / 0.0 | 100.0 / 25.6 / 51.4 | 0.0 / 50.0 / 27.8
SP | 2 | R5 | 39.3 / 102.5 / 63.3 | — | 155.8 / 0.0 / 140.1 | 100.0 / 33.3 / 69.4 | — | 100.0 / 16.7 / 69.4 | 0.0 / 16.7 / 0.0 | 0.0 / 50.0 / 0.0 | 0.0 / 50.0 / 0.0 | 0.0 / 1.0 / 0.0 | 0.0 / 10.6 / 22.2 | 0.0 / 50.0 / 20.8

Map | Axis all % | Δ | Forward cone all % | Line touches all % | Any back step % | Ever behind %
---|---|---|---|---|---|---
WE | 11.1 / 10.2 / 5.6 | — | 11.1 / 5.1 / 5.6 | 44.4 / 33.7 / 43.2 | 88.9 / 88.5 / 88.9 | 88.9 / 65.8 / 86.4
SP | 100.0 / 23.6 / 52.8 | — | 100.0 / 11.8 / 52.8 | 0.0 / 10.6 / 22.2 | 0.0 / 63.1 / 8.3 | 0.0 / 54.9 / 0.0

### mixed

Map | N | Ring | Side px | Side Δ | Forward px | Axis % | Axis Δ | Forward cone % | Reverse cone % | Back step % | Behind % | Enter behind % | Line touches % | Map-center side %
---|---|---|---|---|---|---|---|---|---|---|---|---|---|---
WE | 2 | R3 | 27.5 / 34.6 / 29.2 | — | 40.9 / 0.0 / 41.5 | 50.0 / 33.3 / 45.8 | — | 50.0 / 16.7 / 45.8 | 0.0 / 16.7 / 0.0 | 0.0 / 50.0 / 0.0 | 0.0 / 50.0 / 0.0 | 0.0 / 50.0 / 0.0 | 100.0 / 100.0 / 100.0 | 0.0 / 50.0 / 6.9
WE | 2 | R4 | 37.6 / 25.9 / 38.1 | — | -6.7 / 0.0 / -6.5 | 0.0 / 33.3 / 0.0 | — | 0.0 / 16.7 / 0.0 | 0.0 / 16.7 / 0.0 | 100.0 / 50.0 / 100.0 | 50.0 / 50.0 / 63.9 | 50.0 / 17.6 / 63.9 | 100.0 / 100.0 / 100.0 | 0.0 / 50.0 / 0.0
WE | 2 | R5 | 32.0 / 28.5 / 35.0 | — | 0.1 / 0.0 / -2.7 | 0.0 / 33.3 / 13.9 | — | 0.0 / 16.7 / 0.0 | 0.0 / 16.7 / 13.9 | 50.0 / 50.0 / 50.0 | 50.0 / 50.0 / 52.8 | 0.0 / 6.8 / 0.0 | 50.0 / 48.6 / 43.1 | 0.0 / 50.0 / 0.0
SP | 3 | R3 | 42.3 / 47.5 / 47.2 | — | 41.9 / 0.0 / 36.1 | 0.0 / 33.3 / 24.1 | — | 0.0 / 16.7 / 16.7 | 0.0 / 16.7 / 7.4 | 33.3 / 50.0 / 33.3 | 33.3 / 50.0 / 33.3 | 33.3 / 50.0 / 33.3 | 100.0 / 100.0 / 100.0 | 33.3 / 50.0 / 36.1
SP | 3 | R4 | 48.5 / 70.7 / 55.3 | — | 48.5 / 0.0 / 46.6 | 33.3 / 33.3 / 50.9 | — | 33.3 / 16.7 / 36.1 | 0.0 / 16.7 / 14.8 | 33.3 / 50.0 / 33.3 | 33.3 / 50.0 / 33.3 | 0.0 / 4.1 / 0.0 | 66.7 / 33.7 / 50.0 | 33.3 / 50.0 / 38.0
SP | 3 | R5 | 49.7 / 76.9 / 57.7 | — | 59.8 / 0.0 / 58.5 | 66.7 / 33.3 / 52.8 | — | 33.3 / 16.7 / 33.3 | 33.3 / 16.7 / 19.4 | 0.0 / 50.0 / 2.8 | 33.3 / 50.0 / 33.3 | 0.0 / 1.2 / 0.0 | 33.3 / 15.7 / 24.1 | 33.3 / 50.0 / 38.0

Map | Axis all % | Δ | Forward cone all % | Line touches all % | Any back step % | Ever behind %
---|---|---|---|---|---|---
WE | 0.0 / 0.0 / 0.0 | — | 0.0 / 0.0 / 0.0 | 50.0 / 48.6 / 43.1 | 100.0 / 95.0 / 100.0 | 50.0 / 71.9 / 63.9
SP | 0.0 / 22.8 / 13.0 | — | 0.0 / 11.4 / 7.4 | 33.3 / 15.7 / 24.1 | 33.3 / 75.2 / 33.3 | 33.3 / 55.3 / 33.3
