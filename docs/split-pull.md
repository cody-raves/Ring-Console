# Separating bearing from travel

**Keep the existing predictors.** In the [terrain sweep](terrain-sweep.md) replay, averaging candidate centers shortened the predicted pull. Separating the two components improved travel estimates but magnified misses when the bearing was wrong. On 660 reveals the combined rule lost 1.92 IoU points vs terrain-first (95% match bootstrap −3.40 to −0.37) and 0.19 vs the original (−2.36 to +2.03).

## Three paired tests

| Rule | IoU % | Mean center error, px | Mean angle error | Travel MAE, pp | <20% | ≥80% | Hard TP/FP | Counter TP/FP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 42.27 | 45.48 | 69.67° | 22.96 | 113 | 36 | 156/82 | 10/14 |
| Terrain-first reference | 44.00 | 40.77 | 63.27° | 42.84 | 56 | 10 | 0/0 | 20/19 |
| 1. Bearing only | 43.71 | 41.17 | 64.68° | 42.84 | 59 | 11 | 0/0 | 20/19 |
| 2. Travel only | 42.65 | 45.85 | 63.27° | 13.08 | 174 | 85 | 242/140 | 80/109 |
| 3. Both | 42.08 | 46.69 | 64.68° | 13.08 | 177 | 76 | 242/140 | 79/115 |
| New bearing + fixed 85% | 42.26 | 45.72 | 64.68° | 15.05 | 164 | 67 | 0/0 | 79/115 |

IoU is circle intersection over union. Angles exclude the 61 moves using at most half travel. Travel is center shift divided by the radius decrease for the respective circle. Hard = ≥90% travel (323 observed); counter = >50% and turn >90° (181). TP/FP = correct detections / false alarms. Error uses the 1,355 px map. Concentrating on a bearing instead of averaging all candidate centers did not improve mean angle error. Travel alone caught 74.9% of hard pulls at 63.4% precision. With the new bearing, variable travel reduced travel error versus fixed 85%, but not mean IoU (−0.18 points, interval −0.38 to +0.04).

| Subset | N | Terrain-first | Bearing only | Travel only | Both |
| --- | ---: | ---: | ---: | ---: | ---: |
| R3 | 229 | 54.62 | 54.32 | 55.55 | 54.70 |
| R4 | 222 | 38.39 | 37.62 | 36.40 | 34.70 |
| R5 | 209 | 38.33 | 38.56 | 35.15 | 36.10 |
| World's Edge | 314 | 44.19 | 43.88 | 40.74 | 40.20 |
| Storm Point | 275 | 42.63 | 42.38 | 43.99 | 43.36 |
| E-District | 71 | 48.48 | 48.13 | 45.89 | 45.45 |
| Later public | 147 | 43.41 | 43.16 | 41.89 | 41.49 |
| Tournament | 432 | 43.65 | 43.40 | 43.02 | 42.49 |
| Hand captures | 81 | 46.97 | 46.39 | 42.07 | 40.97 |

## Why the better travel estimate lost

Holding the reference heading fixed, compare the old travel with the new one. These bins use **observed** angular error and cannot be used as a live switch.

| Bearing miss | N | Reference IoU | Travel only |
| --- | ---: | ---: | ---: |
| <30° | 193 | 56.91% | 77.32% |
| 30° to <60° | 149 | 45.45% | 44.67% |
| 60° to <90° | 90 | 33.84% | 24.46% |
| ≥90° | 167 | 27.13% | 12.97% |

Next experiment: determine whether agreement between independent bearings or concentration of the terrain scores can identify reliable headings **before** reveal. Compare selective extension to fixed travel and the unmodified reference; track severe misses and high-overlap hits together.

## Protocol

Same 556 development matches and 229 comparison matches as the terrain sweep. Historical reuse, not a fresh blind test. No retraining or changes to production. Intervals use 5,000 whole-match resamples. The three variants keep the reference radius. Checks verify that changing only one component preserves the other.

1. Bearing: score all 360 headings with the prior sweep's last-heading and diagonal terms at unit distance. Average terrain costs across four radial bands, include clearance, smooth over ±30° and choose the best sector. Apply the R4 pressure adjustment. Break ties by reference heading.
2. Travel: rounded development medians with sparse groups pooled. R3: 72% after a non-hard pull; otherwise 99% if centroid outside, 94% inside. R4: 88% unless both preceding pulls were hard, then 98% outside or 94% inside. R5: 82% unless both hard, then 96% outside or 84% inside.
3. Combine the selected heading and travel from the measured current center. Compare to the same heading with fixed 85% travel. Local script + prior result bundle SHA-256 locked before scoring: `ce96714acfee132c4774900f0a073c0dea6296d6fb97108801752d3697f1fcee`.
