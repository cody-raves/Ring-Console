# Does the opening identify a fixed ending seed?

**Early approach, not steady convergence.** On both maps the biggest reduction in distance to the inferred marker came at R2. Only 10/93 World's Edge and 10/87 Storm Point validation paths got closer on every step. By R5 only 3 and 4 centers respectively were inside the inferred zone. The 30% projection is a hypothesis, not an identified game rule.

Map | Mean distance to the same inferred center, R1 → R5 (px) | Net approach | Terrain-matched approach | Difference [95%]
---|---|---|---|---
World's Edge | 284.9 → 222.0 → 214.7 → 210.2 → 211.2 | 73.7 | 69.5 | +4.2 [−4.2, +12.4]
Storm Point | 273.0 → 206.5 → 211.6 → 217.6 → 221.0 | 52.0 | 23.7 | +28.4 [+7.5, +49.6]

- **World's Edge:** the extra approach was +17.6 px in later Public but +0.5 in ALGS. The combined estimate is inconclusive. At R5 the path was on average 67% along the center-to-marker axis but 129 px off it.
- **Storm Point:** extra approach was positive in development (+19.9), later Public (+49.2) and ALGS (+23.7). The absolute gap widened after R2; the relative advantage grew because rotated paths moved away faster. At R5 the average projection was 82% along the axis with 135 px lateral error. Against a point straight along the R1 bearing at the same map-center distance as the inferred marker, the marker was 9.6 px closer to R5 in validation, but 12.5 px farther in development. Not a stable directional advantage.
- The matched comparison controls for the seed selection procedure, not every spatial difference between populated and inaccessible parts of a map. Neither result proves client entities drive live generation. No forecast accuracy claim or production change.

## Do exact locations matter?

Exploratory follow-up: repeat R1 assignment on each of 500 substitute layouts using the [nearby relocation protocol](entity-paths.md). Keep actual paths. Uniformly relocate each marker to a non-mountain pixel 50–100 px away, independently, preserving count. Same layouts for development and validation. Compare mean R1 to R5 gap reduction. Layout counts are descriptive, not calibrated p-values.

Map | Set | True layout px | Substitute mean px | Substitutes at least as good
---|---|---|---|---
WE | Development | 103.59 | 97.94 | 79/500
WE | Validation | 73.68 | 65.20 | 34/500
SP | Development | 31.73 | 33.94 | 302/500
SP | Validation | 52.01 | 50.19 | 259/500

On Storm Point a broad region explains the effect about as well as the exact markers. On WE relocation more often weakened approach, but the terrain-matched result did not clearly separate from chance. Test against geographic controls on new matches before using these features.

## Locked triangle test

[Calculation](seed_triangle.py) uses [rotation helpers](entity_paths.py). For map center O = (677.5, 677.5) on a 1355-square grid and each entity center E, project O + 0.30(E − O). Choose the projection closest to R1 and keep its **original E** through R5. No future rings used to assign seeds. No radius preference or reselection. Triangle vertices are O, E and observed ring center R. The inferred marker need not be the true seed, or even inside R1.

Rotate all five centers together around O through 359 nonzero integer degrees. Reassign the seed from rotated R1 alone each time. This preserves step lengths, turns and map-center radii. Matched = closest 36 rotations plus ties by the [whole-path terrain profile](entity-paths.md). Future terrain is used only to construct the retrospective control. It is not an input to a prediction.

Development 405 earlier Public. Validation 180 = 36 later Public + 144 ALGS. Separate hand (11) and mixed aliases (5). Unique opening pairs within map. Fixed code hashes before validation; checked assignments and distances independently. The 30% fraction had been selected on earlier Public from 10% increments by projected R1 fit. Prior research already inspected these historical splits, including R1 fit; this is not prospective evidence.

## Reading the tables

Triples: **observed / uniform rotation / terrain matched**. Gap = distance R to E. Progress = R1 gap minus current gap, positive toward seed. Extra = paired observed progress minus matched, before rounding. Match bootstrap percentile intervals (10,000, seed 431, omitted below ten), exploratory and unadjusted for multiple comparisons. Along = signed projection of OR on OE as percent of OE. Side = perpendicular distance to that line. Angle = unsigned angle at O. Closer = percent closer than previous round. Touch = marked disk intersects ring. Advantage vs radial = distance to same-radius point on R1 bearing minus gap. Percentages below each table compare R5 to R1, not consecutive steps.

### validation

Map | N | Ring | Gap px | Progress px | Extra vs matched [95%] | Along % | Side px | Angle ° | Closer % | Entity center in ring % | Ring center in zone % | Touch % | Advantage vs radial px
---|---|---|---|---|---|---|---|---|---|---|---|---|---
WE | 93 | R1 | 284.9 / 284.5 / 289.6 | — | — | 33.7 / 33.7 / 33.4 | 17.3 / 17.1 / 16.4 | 8.2 / 7.7 / 7.9 | — | 90.3 / 93.3 / 91.6 | 0.0 / 0.0 / 0.0 | 91.4 / 96.2 / 94.6 | -2.7 / -2.7 / -2.5
WE | 93 | R2 | 222.0 / 229.5 / 230.3 | 62.9 / 55.1 / 59.3 | +3.6 [-3.0, +10.1] | 63.2 / 57.9 / 59.5 | 116.8 / 121.7 / 117.5 | 30.7 / 33.3 / 32.1 | 68.8 / 68.7 / 68.8 | 43.0 / 41.3 / 42.7 | 0.0 / 0.2 / 0.2 | 45.2 / 47.5 / 48.1 | 2.7 / -4.2 / -0.2
WE | 93 | R3 | 214.7 / 224.2 / 222.2 | 70.2 / 60.4 / 67.3 | +2.9 [-4.8, +10.6] | 67.6 / 61.8 / 63.1 | 129.1 / 134.1 / 128.1 | 31.1 / 33.5 / 32.1 | 55.9 / 53.5 / 55.3 | 24.7 / 20.6 / 23.6 | 1.1 / 0.7 / 0.9 | 30.1 / 25.6 / 28.8 | 2.4 / -5.1 / 0.2
WE | 93 | R4 | 210.2 / 223.6 / 219.1 | 74.7 / 60.9 / 70.5 | +4.2 [-3.9, +12.2] | 66.9 / 61.8 / 62.9 | 126.4 / 132.5 / 126.4 | 31.9 / 34.4 / 33.0 | 59.1 / 54.7 / 57.7 | 15.1 / 7.5 / 9.4 | 1.1 / 0.6 / 0.9 | 20.4 / 11.8 / 14.5 | 4.0 / -5.6 / 0.3
WE | 93 | R5 | 211.2 / 225.5 / 220.1 | 73.7 / 59.1 / 69.5 | +4.2 [-4.2, +12.4] | 67.3 / 62.1 / 63.0 | 128.7 / 134.8 / 128.5 | 31.7 / 34.5 / 33.1 | 46.2 / 45.9 / 47.6 | 4.3 / 1.7 / 2.3 | 3.2 / 0.7 / 0.9 | 9.7 / 4.4 / 6.0 | 4.8 / -5.2 / 1.0
SP | 87 | R1 | 273.0 / 269.3 / 266.3 | — | — | 34.3 / 35.3 / 35.5 | 24.5 / 29.6 / 30.7 | 11.4 / 12.7 / 13.0 | — | 95.4 / 95.3 / 95.5 | 0.0 / 0.0 / 0.0 | 100.0 / 99.1 / 99.7 | -5.6 / -9.5 / -10.5
SP | 87 | R2 | 206.5 / 225.6 / 219.9 | 66.5 / 43.6 / 46.4 | +20.1 [+6.8, +33.2] | 64.9 / 64.0 / 64.3 | 105.4 / 125.0 / 123.4 | 31.3 / 35.1 / 34.7 | 70.1 / 64.9 / 65.6 | 54.0 / 47.1 / 47.7 | 9.2 / 2.7 / 5.4 | 64.4 / 56.9 / 57.9 | 6.0 / -12.3 / -8.9
SP | 87 | R3 | 211.6 / 233.9 / 229.9 | 61.4 / 35.4 / 36.4 | +25.0 [+7.8, +42.8] | 76.6 / 75.9 / 75.9 | 124.0 / 151.8 / 147.9 | 31.6 / 36.0 / 35.3 | 47.1 / 44.3 / 43.6 | 28.7 / 16.0 / 19.5 | 1.1 / 1.7 / 2.6 | 41.4 / 25.7 / 29.5 | 8.2 / -12.0 / -9.4
SP | 87 | R4 | 217.6 / 241.9 / 238.5 | 55.4 / 27.4 / 27.8 | +27.5 [+7.7, +47.7] | 80.7 / 79.4 / 79.5 | 134.3 / 161.4 / 157.5 | 31.3 / 35.4 / 34.8 | 44.8 / 40.0 / 40.2 | 11.5 / 4.5 / 7.0 | 2.3 / 2.1 / 3.2 | 14.9 / 10.4 / 13.6 | 9.1 / -11.4 / -9.3
SP | 87 | R5 | 221.0 / 245.5 / 242.7 | 52.0 / 23.7 / 23.7 | +28.4 [+7.5, +49.6] | 82.0 / 80.4 / 80.5 | 134.7 / 163.1 / 159.4 | 31.5 / 35.7 / 35.1 | 37.9 / 40.7 / 37.9 | 3.4 / 1.0 / 1.4 | 4.6 / 1.8 / 2.7 | 11.5 / 5.2 / 8.0 | 9.6 / -11.2 / -9.3

WE: 50 distinct seeds; R5 nearer than R1 (%) 66.7 / 67.7 / 67.7; R5 actual center inside seed zone: 3; R5 actual touch: 9.

SP: 22 distinct seeds; R5 nearer than R1 (%) 65.5 / 67.8 / 63.2; R5 actual center inside seed zone: 4; R5 actual touch: 10.

### later

Map | N | Ring | Gap px | Progress px | Extra vs matched [95%] | Along % | Side px | Angle ° | Closer % | Entity center in ring % | Ring center in zone % | Touch % | Advantage vs radial px
---|---|---|---|---|---|---|---|---|---|---|---|---|---
WE | 20 | R1 | 311.2 / 293.3 / 296.2 | — | — | 32.6 / 34.0 / 33.7 | 17.5 / 16.9 / 15.8 | 6.7 / 6.8 / 6.3 | — | 90.0 / 91.5 / 92.9 | 0.0 / 0.0 / 0.0 | 90.0 / 94.7 / 94.2 | -2.6 / -2.4 / -2.0
WE | 20 | R2 | 210.3 / 209.8 / 211.2 | 100.9 / 83.5 / 85.0 | +15.9 [+8.1, +24.5] | 66.6 / 66.4 / 66.8 | 88.4 / 105.3 / 102.8 | 23.2 / 26.0 / 25.7 | 80.0 / 78.5 / 76.0 | 55.0 / 50.3 / 54.3 | 0.0 / 0.4 / 0.0 | 55.0 / 56.1 / 60.2 | 8.8 / -5.1 / -2.9
WE | 20 | R3 | 200.6 / 205.0 / 202.0 | 110.6 / 88.3 / 94.2 | +16.5 [+5.5, +28.8] | 68.1 / 68.0 / 68.2 | 102.6 / 120.7 / 114.6 | 24.9 / 27.6 / 26.9 | 60.0 / 48.5 / 52.6 | 35.0 / 24.7 / 31.4 | 0.0 / 1.0 / 0.4 | 40.0 / 30.6 / 36.8 | 8.7 / -6.4 / -2.4
WE | 20 | R4 | 203.1 / 210.5 / 205.7 | 108.1 / 82.7 / 90.4 | +17.7 [+5.0, +32.7] | 67.9 / 67.6 / 67.6 | 102.4 / 124.9 / 118.7 | 26.0 / 29.1 / 28.4 | 55.0 / 50.4 / 54.0 | 10.0 / 8.0 / 8.6 | 0.0 / 0.6 / 0.8 | 20.0 / 12.3 / 13.6 | 13.4 / -6.2 / -1.5
WE | 20 | R5 | 208.8 / 215.8 / 211.3 | 102.5 / 77.5 / 84.9 | +17.6 [+4.1, +33.3] | 69.3 / 68.8 / 68.9 | 110.3 / 131.3 / 124.9 | 27.1 / 29.9 / 29.3 | 35.0 / 37.3 / 37.2 | 0.0 / 1.9 / 1.8 | 0.0 / 0.8 / 1.1 | 10.0 / 4.7 / 4.7 | 13.7 / -6.0 / -1.2
SP | 16 | R1 | 262.1 / 281.1 / 275.4 | — | — | 38.2 / 37.7 / 37.8 | 27.9 / 32.7 / 32.7 | 9.6 / 11.4 / 11.2 | — | 100.0 / 93.8 / 94.5 | 0.0 / 0.0 / 0.0 | 100.0 / 99.3 / 100.0 | -5.7 / -11.0 / -10.4
SP | 16 | R2 | 195.0 / 265.2 / 249.1 | 67.2 / 15.9 / 26.2 | +40.9 [+14.0, +69.1] | 65.9 / 59.5 / 60.1 | 90.1 / 138.8 / 131.4 | 28.4 / 38.5 / 37.8 | 75.0 / 57.6 / 59.5 | 62.5 / 35.6 / 42.6 | 6.2 / 2.6 / 7.9 | 62.5 / 43.2 / 49.4 | 40.5 / -11.8 / -4.2
SP | 16 | R3 | 192.4 / 264.7 / 253.1 | 69.7 / 16.4 / 22.2 | +47.4 [+8.8, +87.8] | 79.6 / 72.6 / 72.8 | 89.2 / 150.8 / 142.9 | 29.5 / 39.6 / 39.1 | 50.0 / 47.5 / 44.5 | 43.8 / 11.6 / 18.9 | 0.0 / 1.1 / 2.2 | 56.2 / 20.4 / 27.9 | 46.1 / -12.3 / -8.0
SP | 16 | R4 | 210.5 / 281.0 / 272.6 | 51.7 / 0.2 / 2.8 | +48.9 [+7.4, +92.0] | 83.2 / 75.0 / 75.1 | 111.9 / 169.4 / 162.5 | 29.9 / 39.4 / 39.0 | 37.5 / 33.5 / 32.2 | 12.5 / 1.7 / 2.6 | 0.0 / 0.7 / 1.0 | 12.5 / 5.4 / 7.5 | 47.4 / -10.5 / -7.6
SP | 16 | R5 | 217.2 / 287.0 / 279.7 | 44.9 / -5.9 / -4.3 | +49.2 [+7.3, +92.8] | 84.6 / 76.4 / 76.3 | 114.9 / 173.1 / 168.2 | 30.3 / 39.6 / 39.5 | 25.0 / 31.1 / 28.3 | 0.0 / 0.3 / 0.8 | 0.0 / 0.4 / 0.8 | 6.2 / 1.8 / 2.7 | 48.5 / -9.7 / -7.3

WE: 15 distinct seeds; R5 nearer than R1 (%) 70.0 / 70.0 / 65.0; R5 actual center inside seed zone: 0; R5 actual touch: 2.

SP: 10 distinct seeds; R5 nearer than R1 (%) 62.5 / 62.5 / 50.0; R5 actual center inside seed zone: 0; R5 actual touch: 1.

### ALGS

Map | N | Ring | Gap px | Progress px | Extra vs matched [95%] | Along % | Side px | Angle ° | Closer % | Entity center in ring % | Ring center in zone % | Touch % | Advantage vs radial px
---|---|---|---|---|---|---|---|---|---|---|---|---|---
WE | 73 | R1 | 277.7 / 282.2 / 287.8 | — | — | 34.1 / 33.7 / 33.3 | 17.3 / 17.1 / 16.5 | 8.7 / 7.9 / 8.3 | — | 90.4 / 93.8 / 91.2 | 0.0 / 0.0 / 0.0 | 91.8 / 96.6 / 94.7 | -2.8 / -2.8 / -2.6
WE | 73 | R2 | 225.2 / 234.9 / 235.5 | 52.4 / 47.3 / 52.3 | +0.2 [-7.7, +8.1] | 62.3 / 55.5 / 57.5 | 124.6 / 126.2 / 121.6 | 32.7 / 35.3 / 33.9 | 65.8 / 66.0 / 66.8 | 39.7 / 38.8 / 39.5 | 0.0 / 0.2 / 0.2 | 42.5 / 45.1 / 44.8 | 1.1 / -4.0 / 0.6
WE | 73 | R3 | 218.5 / 229.4 / 227.8 | 59.1 / 52.7 / 60.0 | -0.8 [-10.0, +8.3] | 67.4 / 60.1 / 61.7 | 136.4 / 137.7 / 131.8 | 32.8 / 35.1 / 33.6 | 54.8 / 54.9 / 56.0 | 21.9 / 19.4 / 21.5 | 1.4 / 0.7 / 1.1 | 27.4 / 24.2 / 26.6 | 0.7 / -4.7 / 0.9
WE | 73 | R4 | 212.2 / 227.2 / 222.7 | 65.5 / 54.9 / 65.1 | +0.5 [-9.0, +9.8] | 66.7 / 60.2 / 61.6 | 133.0 / 134.6 / 128.5 | 33.5 / 35.8 / 34.3 | 60.3 / 55.8 / 58.6 | 16.4 / 7.3 / 9.6 | 1.4 / 0.7 / 0.9 | 20.5 / 11.7 / 14.8 | 1.4 / -5.4 / 0.8
WE | 73 | R5 | 211.9 / 228.1 / 222.5 | 65.8 / 54.0 / 65.3 | +0.5 [-9.5, +10.0] | 66.8 / 60.2 / 61.4 | 133.8 / 135.8 / 129.5 | 32.9 / 35.7 / 34.2 | 49.3 / 48.3 / 50.4 | 5.5 / 1.7 / 2.4 | 4.1 / 0.7 / 0.9 | 9.6 / 4.3 / 6.3 | 2.3 / -4.9 / 1.6
SP | 71 | R1 | 275.4 / 266.6 / 264.3 | — | — | 33.4 / 34.8 / 35.0 | 23.7 / 28.9 / 30.3 | 11.9 / 12.9 / 13.4 | — | 94.4 / 95.6 / 95.7 | 0.0 / 0.0 / 0.0 | 100.0 / 99.0 / 99.7 | -5.6 / -9.2 / -10.5
SP | 71 | R2 | 209.1 / 216.7 / 213.3 | 66.3 / 49.9 / 51.0 | +15.4 [+0.7, +30.3] | 64.7 / 65.0 / 65.2 | 108.8 / 121.9 / 121.5 | 31.9 / 34.4 / 34.0 | 69.0 / 66.5 / 66.9 | 52.1 / 49.7 / 48.8 | 9.9 / 2.8 / 4.8 | 64.8 / 60.0 / 59.8 | -1.7 / -12.4 / -10.0
SP | 71 | R3 | 215.9 / 227.0 / 224.7 | 59.6 / 39.6 / 39.6 | +20.0 [+1.1, +39.6] | 75.9 / 76.6 / 76.6 | 131.8 / 152.0 / 149.0 | 32.1 / 35.1 / 34.5 | 46.5 / 43.5 / 43.4 | 25.4 / 17.0 / 19.6 | 1.4 / 1.9 / 2.7 | 38.0 / 26.9 / 29.8 | -0.3 / -12.0 / -9.7
SP | 71 | R4 | 219.2 / 233.1 / 230.8 | 56.2 / 33.5 / 33.5 | +22.7 [+0.9, +45.6] | 80.2 / 80.3 / 80.4 | 139.3 / 159.6 / 156.3 | 31.5 / 34.5 / 33.9 | 46.5 / 41.5 / 42.0 | 11.3 / 5.2 / 8.0 | 2.8 / 2.4 / 3.7 | 15.5 / 11.5 / 14.9 | 0.4 / -11.6 / -9.7
SP | 71 | R5 | 221.8 / 236.2 / 234.3 | 53.6 / 30.4 / 29.9 | +23.7 [+0.6, +47.8] | 81.4 / 81.3 / 81.5 | 139.1 / 160.9 / 157.4 | 31.7 / 34.8 / 34.1 | 40.8 / 42.9 / 40.1 | 4.2 / 1.2 / 1.5 | 5.6 / 2.1 / 3.1 | 12.7 / 5.9 / 9.2 | 0.8 / -11.5 / -9.7

WE: 43 distinct seeds; R5 nearer than R1 (%) 65.8 / 67.1 / 68.5; R5 actual center inside seed zone: 3; R5 actual touch: 7.

SP: 21 distinct seeds; R5 nearer than R1 (%) 66.2 / 69.0 / 66.2; R5 actual center inside seed zone: 4; R5 actual touch: 9.

### hand

Map | N | Ring | Gap px | Progress px | Extra vs matched [95%] | Along % | Side px | Angle ° | Closer % | Entity center in ring % | Ring center in zone % | Touch % | Advantage vs radial px
---|---|---|---|---|---|---|---|---|---|---|---|---|---
WE | 9 | R1 | 258.9 / 287.6 / 289.2 | — | — | 33.1 / 30.3 / 31.0 | 17.0 / 14.3 / 17.4 | 13.3 / 12.1 / 13.4 | — | 100.0 / 93.9 / 85.9 | 0.0 / 2.3 / 0.0 | 100.0 / 95.1 / 89.6 | -4.1 / -3.3 / -4.2
WE | 9 | R2 | 240.9 / 266.0 / 260.4 | 17.9 / 21.7 / 28.9 | -10.9 — | 112.7 / 60.5 / 108.1 | 116.7 / 134.5 / 118.5 | 31.3 / 39.9 / 31.3 | 55.6 / 57.8 / 58.2 | 33.3 / 30.1 / 30.9 | 0.0 / 0.3 / 0.0 | 55.6 / 35.7 / 35.8 | 1.1 / -2.7 / 4.6
WE | 9 | R3 | 262.3 / 276.4 / 273.7 | -3.5 / 11.3 / 15.6 | -19.0 — | 103.7 / 58.0 / 100.5 | 117.9 / 128.2 / 115.2 | 33.7 / 39.9 / 32.5 | 44.4 / 51.1 / 50.0 | 22.2 / 8.1 / 8.3 | 0.0 / 0.0 / 0.0 | 22.2 / 11.4 / 10.2 | -7.8 / -3.4 / 2.2
WE | 9 | R4 | 280.2 / 297.1 / 292.2 | -21.4 / -9.5 / -3.0 | -18.4 — | 103.4 / 55.1 / 99.4 | 124.9 / 141.5 / 125.3 | 37.5 / 45.2 / 36.9 | 22.2 / 19.8 / 24.4 | 0.0 / 0.6 / 1.9 | 0.0 / 0.1 / 0.6 | 11.1 / 2.3 / 5.6 | 0.7 / -2.3 / 5.7
WE | 9 | R5 | 285.0 / 301.5 / 295.8 | -26.2 / -13.9 / -6.5 | -19.6 — | 100.2 / 55.0 / 96.3 | 138.4 / 152.2 / 136.3 | 39.5 / 46.5 / 38.5 | 44.4 / 43.1 / 47.0 | 0.0 / 0.2 / 1.2 | 0.0 / 0.1 / 0.6 | 0.0 / 0.3 / 1.9 | 2.3 / -2.2 / 6.7
SP | 2 | R1 | 191.3 / 260.8 / 210.6 | — | — | 60.8 / 55.8 / 62.0 | 72.5 / 64.9 / 49.1 | 13.5 / 13.2 / 9.5 | — | 100.0 / 95.1 / 100.0 | 0.0 / 0.0 / 0.0 | 100.0 / 98.1 / 100.0 | -26.4 / -30.1 / -20.2
SP | 2 | R2 | 68.4 / 188.8 / 147.6 | 122.8 / 72.0 / 63.0 | +59.8 — | 110.4 / 93.0 / 105.2 | 28.3 / 133.4 / 96.1 | 3.1 / 16.4 / 11.4 | 100.0 / 69.5 / 74.2 | 100.0 / 59.6 / 79.7 | 0.0 / 1.8 / 2.7 | 100.0 / 69.8 / 85.1 | 48.5 / -34.8 / -2.5
SP | 2 | R3 | 121.1 / 211.3 / 183.3 | 70.2 / 49.6 / 27.3 | +42.8 — | 131.8 / 109.0 / 123.8 | 25.8 / 172.3 / 126.9 | 2.7 / 18.0 / 12.9 | 0.0 / 35.4 / 33.2 | 50.0 / 20.5 / 23.3 | 0.0 / 3.2 / 4.2 | 50.0 / 30.5 / 30.2 | 67.8 / -29.7 / 5.5
SP | 2 | R4 | 171.4 / 219.5 / 204.8 | 19.9 / 41.4 / 5.8 | +14.1 — | 143.4 / 119.4 / 135.2 | 33.7 / 174.2 / 125.8 | 3.0 / 16.8 / 11.7 | 0.0 / 40.1 / 26.4 | 0.0 / 6.7 / 6.9 | 0.0 / 3.1 / 5.6 | 0.0 / 14.8 / 11.1 | 40.7 / -35.5 / -3.5
SP | 2 | R5 | 194.1 / 232.6 / 221.3 | -2.8 / 28.2 / -10.7 | +7.9 — | 149.3 / 124.2 / 140.6 | 25.1 / 180.2 / 127.1 | 2.1 / 16.7 / 11.3 | 0.0 / 23.0 / 20.8 | 0.0 / 1.5 / 0.0 | 0.0 / 1.4 / 0.0 | 0.0 / 7.4 / 8.3 | 39.7 / -36.9 / -4.1

WE: 9 distinct seeds; R5 nearer than R1 (%) 33.3 / 44.4 / 44.4; R5 actual center inside seed zone: 0; R5 actual touch: 0.

SP: 2 distinct seeds; R5 nearer than R1 (%) 50.0 / 50.0 / 50.0; R5 actual center inside seed zone: 0; R5 actual touch: 0.

### dev

Map | N | Ring | Gap px | Progress px | Extra vs matched [95%] | Along % | Side px | Angle ° | Closer % | Entity center in ring % | Ring center in zone % | Touch % | Advantage vs radial px
---|---|---|---|---|---|---|---|---|---|---|---|---|---
WE | 211 | R1 | 307.6 / 293.6 / 299.0 | — | — | 33.4 / 34.4 / 33.9 | 17.0 / 18.3 / 16.8 | 7.0 / 7.6 / 7.4 | — | 88.6 / 93.8 / 92.4 | 0.0 / 0.2 / 0.1 | 95.3 / 96.7 / 96.3 | -2.5 / -3.3 / -2.8
WE | 211 | R2 | 218.9 / 215.5 / 214.3 | 88.7 / 78.1 / 84.8 | +3.9 [-0.2, +8.2] | 66.9 / 62.1 / 67.5 | 104.6 / 114.2 / 107.3 | 25.6 / 28.4 / 26.2 | 78.2 / 75.4 / 76.3 | 49.8 / 49.1 / 49.4 | 0.0 / 0.3 / 0.3 | 57.3 / 55.6 / 56.6 | 2.6 / -5.9 / 0.6
WE | 211 | R3 | 206.1 / 207.7 / 203.0 | 101.5 / 85.9 / 96.1 | +5.4 [+0.3, +10.5] | 72.6 / 67.1 / 72.9 | 113.5 / 123.3 / 115.1 | 26.5 / 29.1 / 26.9 | 61.6 / 56.8 / 59.5 | 31.8 / 24.9 / 27.9 | 0.5 / 0.7 / 0.7 | 35.5 / 31.0 / 34.4 | 2.3 / -6.4 / 1.5
WE | 211 | R4 | 204.1 / 210.0 / 202.9 | 103.5 / 83.5 / 96.1 | +7.4 [+1.4, +13.4] | 76.2 / 70.1 / 75.9 | 121.2 / 130.0 / 121.5 | 27.7 / 30.0 / 27.9 | 48.8 / 45.6 / 48.7 | 12.8 / 7.7 / 9.4 | 2.8 / 0.9 / 1.4 | 15.2 / 12.0 / 14.7 | 3.0 / -6.4 / 2.0
WE | 211 | R5 | 204.0 / 211.1 / 203.5 | 103.6 / 82.5 / 95.6 | +8.0 [+1.7, +14.3] | 77.7 / 71.3 / 77.2 | 123.0 / 131.7 / 123.2 | 27.7 / 29.9 / 27.8 | 49.8 / 48.7 / 49.9 | 6.2 / 2.1 / 2.8 | 3.3 / 0.8 / 1.5 | 9.0 / 4.8 / 6.4 | 3.3 / -6.2 / 2.2
SP | 194 | R1 | 291.3 / 266.7 / 269.6 | — | — | 31.8 / 34.5 / 34.3 | 21.9 / 29.9 / 27.5 | 13.9 / 15.6 / 14.4 | — | 92.8 / 95.2 / 96.1 | 0.0 / 0.0 / 0.0 | 98.5 / 98.9 / 99.3 | -5.0 / -10.2 / -9.1
SP | 194 | R2 | 255.4 / 243.8 / 243.2 | 35.9 / 22.9 / 26.4 | +9.5 [+1.9, +17.3] | 51.3 / 55.2 / 55.8 | 122.3 / 124.4 / 124.4 | 40.4 / 41.2 / 40.5 | 62.4 / 58.6 / 59.3 | 38.7 / 40.4 / 41.9 | 3.6 / 1.9 / 2.8 | 50.0 / 50.0 / 52.1 | -11.3 / -14.1 / -11.4
SP | 194 | R3 | 252.0 / 249.0 / 246.9 | 39.3 / 17.7 / 22.7 | +16.6 [+5.9, +27.6] | 61.7 / 66.2 / 66.9 | 143.5 / 147.5 / 147.1 | 40.8 / 42.1 / 41.2 | 50.5 / 46.0 / 46.4 | 17.0 / 14.0 / 16.6 | 1.5 / 1.4 / 2.1 | 27.3 / 22.9 / 24.9 | -12.2 / -15.7 / -13.0
SP | 194 | R4 | 254.5 / 253.7 / 252.0 | 36.8 / 13.0 / 17.5 | +19.2 [+7.4, +31.3] | 64.4 / 69.5 / 70.1 | 148.1 / 152.8 / 151.8 | 41.4 / 42.2 / 41.4 | 50.5 / 45.4 / 44.8 | 6.2 / 3.7 / 4.8 | 3.1 / 1.4 / 2.1 | 12.9 / 8.9 / 10.1 | -12.5 / -15.7 / -13.2
SP | 194 | R5 | 259.6 / 259.1 / 257.8 | 31.7 / 7.6 / 11.8 | +19.9 [+7.5, +32.6] | 65.2 / 70.4 / 71.1 | 152.3 / 156.7 / 155.6 | 42.2 / 42.8 / 42.1 | 35.1 / 34.5 / 34.4 | 1.5 / 0.8 / 1.0 | 3.1 / 1.2 / 1.5 | 6.2 / 3.8 / 4.6 | -12.5 / -15.6 / -13.2

WE: 67 distinct seeds; R5 nearer than R1 (%) 77.7 / 73.5 / 76.3; R5 actual center inside seed zone: 7; R5 actual touch: 19.

SP: 28 distinct seeds; R5 nearer than R1 (%) 55.2 / 57.2 / 54.6; R5 actual center inside seed zone: 6; R5 actual touch: 12.

### mixed

Map | N | Ring | Gap px | Progress px | Extra vs matched [95%] | Along % | Side px | Angle ° | Closer % | Entity center in ring % | Ring center in zone % | Touch % | Advantage vs radial px
---|---|---|---|---|---|---|---|---|---|---|---|---|---
WE | 2 | R1 | 242.9 / 216.8 / 226.0 | — | — | 26.9 / 29.9 / 28.6 | 15.2 / 10.5 / 14.2 | 10.6 / 6.9 / 9.4 | — | 100.0 / 100.0 / 100.0 | 0.0 / 0.0 / 0.0 | 100.0 / 100.0 / 100.0 | -2.3 / -1.4 / -2.4
WE | 2 | R2 | 127.6 / 141.8 / 141.3 | 115.4 / 74.9 / 84.7 | +30.7 — | 79.9 / 82.9 / 79.4 | 99.0 / 118.8 / 116.8 | 20.7 / 26.1 / 25.8 | 100.0 / 89.4 / 91.7 | 100.0 / 87.9 / 81.9 | 0.0 / 0.0 / 0.0 | 100.0 / 93.3 / 87.5 | 22.8 / -0.6 / 1.2
WE | 2 | R3 | 117.8 / 136.4 / 134.3 | 125.2 / 80.3 / 91.7 | +33.5 — | 94.6 / 100.5 / 96.1 | 96.6 / 122.3 / 120.4 | 17.0 / 22.4 / 22.2 | 100.0 / 66.3 / 72.2 | 50.0 / 37.3 / 37.5 | 0.0 / 0.6 / 0.0 | 50.0 / 54.0 / 41.7 | 17.1 / -1.3 / -1.8
WE | 2 | R4 | 91.6 / 104.7 / 106.1 | 151.3 / 112.1 / 119.9 | +31.4 — | 82.9 / 88.9 / 85.1 | 64.9 / 85.4 / 85.5 | 12.4 / 18.0 / 18.1 | 100.0 / 97.4 / 97.2 | 50.0 / 19.1 / 29.2 | 0.0 / 1.4 / 0.0 | 50.0 / 33.0 / 31.9 | 18.2 / -1.9 / -2.7
WE | 2 | R5 | 97.7 / 107.6 / 110.9 | 145.3 / 109.2 / 115.2 | +30.1 — | 82.8 / 87.8 / 84.3 | 76.3 / 92.2 / 91.3 | 14.4 / 19.8 / 19.6 | 50.0 / 46.8 / 43.1 | 0.0 / 2.6 / 5.6 | 0.0 / 1.5 / 5.6 | 0.0 / 9.3 / 20.8 | 14.8 / -1.3 / -2.5
SP | 3 | R1 | 259.4 / 233.9 / 234.7 | — | — | 21.3 / 23.5 / 23.1 | 16.9 / 18.9 / 19.4 | 14.2 / 37.5 / 16.3 | — | 100.0 / 97.4 / 100.0 | 0.0 / 0.0 / 0.0 | 100.0 / 99.6 / 100.0 | -2.2 / -6.0 / -4.8
SP | 3 | R2 | 223.6 / 196.3 / 168.1 | 35.7 / 37.6 / 66.6 | -30.9 — | 49.6 / 49.9 / 66.5 | 160.9 / 118.9 / 124.0 | 46.5 / 46.8 / 34.6 | 33.3 / 59.6 / 62.1 | 33.3 / 52.3 / 71.4 | 0.0 / 1.7 / 0.0 | 66.7 / 64.3 / 79.7 | -48.7 / -30.8 / -10.8
SP | 3 | R3 | 199.8 / 181.7 / 157.3 | 59.6 / 52.3 / 77.4 | -17.8 — | 56.1 / 64.8 / 73.5 | 164.6 / 126.2 / 133.6 | 46.9 / 44.9 / 35.9 | 33.3 / 60.2 / 37.1 | 0.0 / 23.8 / 39.1 | 0.0 / 3.2 / 6.3 | 33.3 / 34.8 / 52.9 | -54.8 / -26.6 / -21.6
SP | 3 | R4 | 202.5 / 191.6 / 176.9 | 56.9 / 42.4 / 57.8 | -0.9 — | 49.8 / 65.7 / 65.6 | 158.5 / 136.6 / 140.5 | 53.4 / 47.4 / 43.3 | 33.3 / 40.3 / 18.0 | 0.0 / 5.7 / 13.5 | 0.0 / 1.9 / 3.6 | 33.3 / 18.1 / 23.4 | -49.4 / -17.8 / -23.0
SP | 3 | R5 | 196.6 / 198.1 / 179.5 | 62.8 / 35.9 / 55.2 | +7.5 — | 54.8 / 67.7 / 70.2 | 159.8 / 143.8 / 144.5 | 50.2 / 47.8 / 40.6 | 66.7 / 29.0 / 44.1 | 0.0 / 1.3 / 1.8 | 0.0 / 1.9 / 2.7 | 0.0 / 7.4 / 16.2 | -42.2 / -21.6 / -19.6

WE: 2 distinct seeds; R5 nearer than R1 (%) 100.0 / 100.0 / 100.0; R5 actual center inside seed zone: 0; R5 actual touch: 0.

SP: 3 distinct seeds; R5 nearer than R1 (%) 33.3 / 33.3 / 66.7; R5 actual center inside seed zone: 0; R5 actual touch: 0 .
