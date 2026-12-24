# When to trust the terrain-first bearing

**Research only.** Changing travel selectively improved mean overlap from 44.00% to 45.98%, mainly at R3. It did not meet the safety target of no additional severe misses (56 → 64), and remained below simply using the frozen models that supplied the agreement check (54.11%). No deployment.

## Six questions

We reused the [split-pull](split-pull.md) comparison: 660 historical reveals from 229 matches, not a new blind sample. Confidence uses only pre-reveal circles and masks. The target is the existing terrain-first heading within 30° of the revealed move. Angle rates exclude 61 moves at or below half travel. Counter-pulls require >50% travel and a turn >90°. Counters and IoU use all eligible calls. A plus sign in the table means the signal was present, not that it helped.

| Signal | Moving calls + / − | Within 30° + / − | Miss ≥90° + / − |
| --- | ---: | ---: | ---: |
| Triangle agrees | 237 / 362 | 40.5 / 26.8% | 23.6 / 30.7% |
| Mesh agrees | 238 / 361 | 40.8 / 26.6% | 23.5 / 30.8% |
| Terrain-only agrees | 200 / 399 | 32.0 / 32.3% | 24.5 / 29.6% |
| Map model agrees | 239 / 360 | 48.1 / 21.7% | 12.1 / 38.3% |
| Field grid agrees (subset) | 167 / 273 | 55.7 / 17.6% | 11.4 / 37.4% |
| Concentrated directions | 234 / 365 | 37.2 / 29.0% | 17.9 / 34.3% |
| Competing directions | 104 / 495 | 20.2 / 34.7% | 39.4 / 25.5% |
| Two hard pulls and latest turn <90° | 175 / 216 | 29.1 / 22.7% | 26.3 / 33.8% |
| Dominant mountain corridor | 168 / 431 | 41.1 / 28.8% | 23.8 / 29.5% |
| Combined extension signal | 168 / 431 | 53.0 / 24.1% | 8.9 / 35.3% |

1. **Agreement.** Compare each bearing to terrain-first within 30°. Map model = frozen Hybrid V2 on WE/SP or Terrain V4 on ED. Field grid is limited to eligible WE/SP tournament and hand calls. Triangle and mesh share inputs and are not independent votes. Requiring triangle, mesh and map model agreement yielded 55.5% within 30° on 128 moving calls. Also requiring terrain-only agreement reduced that to 46.9% on 49.
2. **Concentration.** Sum the original 1,440 candidate weights over distance and measure the length of the weighted mean unit heading. Threshold 0.60. At R4 this flag alone was unreliable (21.2% within 30° vs 29.0% without it).
3. **Competition.** Smooth angular weights over ±30°. If a sector more than 120° from the strongest has at least half its weight, flag competition. Counter-pulls were more common overall (33.3% vs 26.0%), but not at R4 (22.2% vs 30.8%). This is a warning, not a reverse command. When more than half the mass pointed backward, counter-pulls occurred 42.4% vs 21.3% otherwise.
4. **Chain.** At R5 the two-hard-pull pattern had 35.6% within 30° vs 21.9% otherwise. At R4 it was 25.9% vs 23.9%. Restricting R4–R5 to a hard latest pull and turn <90°, adding a preceding hard pull yielded 29.1% vs 33.3% (175 vs only 18 moving calls). No clear incremental advantage.
5. **Clearance.** Average unobstructed mountain sample fraction and uninterrupted clear distance along each ray (the latter includes invalid zones where mapped). Smooth ±30°. Require a 0.10 lead over the best sector more than 90° away. Requiring terrain-first within 45° of that corridor reduced ≥90° misses to 12.2% vs 30.1%, but extending on this alone gained only 0.22 IoU points (95% interval −0.22 to +0.67).
6. **Selective travel.** Use the previous split-pull distance rule when the map model agrees, there is no competition, and either triangle and mesh both agree or directions are concentrated. Halve reference travel when directions compete and the map model disagrees. Otherwise preserve the reference circle. Never rotate the heading.

## Paired outcomes

| Rule | Calls changed | IoU | Error (px) | <20% | ≥80% | Hard TP/FP | Counter TP/FP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Terrain-first | 0 | 44.00% | 40.77 | 56 | 10 | 0/0 | 20/19 |
| Use split travel everywhere | 660 | 42.65% | 45.85 | 174 | 85 | 242/140 | 80/109 |
| Extend on map agreement alone | 254 | 46.12% | 39.72 | 79 | 68 | 134/55 | 30/30 |
| Selective extension | 171 | 45.91% | 39.24 | 67 | 57 | 108/33 | 24/21 |
| Shorten weak only | 98 | 44.07% | 40.68 | 53 | 10 | 0/0 | 20/19 |
| Both | 269 | 45.98% | 39.14 | 64 | 57 | 108/33 | 24/21 |

323 actual hard pulls (≥90% travel), 181 counters. TP/FP = correct detections / false alarms. Means rounded independently. Simply using the map models on these same calls gave 137 high hits but 75 severe misses. On the 171 selected calls, changing travel gained 7.37 points; on the other 489 it would have lost 4.40.

| Both vs reference | N | IoU | Change in points [95% match bootstrap] |
| --- | ---: | ---: | ---: |
| All | 660 | 45.98% | +1.97 [1.31, 2.68] |
| R3 | 229 | 59.42% | +4.80 [3.43, 6.28] |
| R4 | 222 | 39.08% | +0.69 [−0.34, 1.80] |
| R5 | 209 | 38.57% | +0.24 [−0.38, 0.88] |
| World's Edge | 314 | 44.94% | +0.75 [0.08, 1.46] |
| Storm Point | 275 | 46.49% | +3.85 [2.63, 5.16] |
| E-District | 71 | 48.59% | +0.11 [−1.47, 1.75] |
| Later public | 147 | 44.91% | +1.50 [0.44, 2.64] |
| Tournament | 432 | 45.89% | +2.24 [1.38, 3.16] |
| Hand captures | 81 | 48.38% | +1.41 [−0.38, 3.23] |

Intervals resample matches 5,000 times, preserving stages. Repeated historical exploration and multiple comparisons limit generalization. All 660 reference and distance-only IoUs reproduced. Local analysis and prior score bundle SHA-256 before scoring: 36a5068172002a898d09f097c7a5978c6c99a1022a2769cba13509d62671159d. No new training or fresh blind data. Next test: use disagreement to flag risky frozen-model predictions, then compare with using those models directly on new matches.
