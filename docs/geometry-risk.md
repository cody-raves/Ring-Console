# When should geometry change a frozen prediction?

**Keep the defaults.** The most promising historical rule changed travel and bearing only when consecutive pulls crossed the 90% strength threshold. Mean overlap rose 0.73 percentage points, with 14 fewer severe misses but six fewer high hits. Simply overriding a model because it disagreed with geometry generally hurt.

## The chain signal

Start with Hybrid V2 on World's Edge and Storm Point, Terrain V4 on E-District. Strength is center displacement divided by the decrease in radius. A hard pull uses at least 90% of available travel. For R4, compare R1→R2 with R2→R3; for R5 compare R2→R3 with R3→R4. Switching from hard to softer, or vice versa, triggers a 50:50 average of the frozen and terrain-first displacement vectors, each normalized by its own available travel. Restore the frozen radius and travel scale. Leave R3 alone.

| Observed history | Calls | Frozen IoU | If blended | Change (points) |
| --- | ---: | ---: | ---: | ---: |
| R4 switch | 74 | 41.93% | 46.26% | +4.33 |
| R4 unchanged | 148 | 50.51% | 45.70% | −4.81 |
| R5 switch | 84 | 43.59% | 45.47% | +1.88 |
| R5 unchanged | 125 | 49.74% | 44.97% | −4.77 |

The 158 switches included 124 hard→softer (+3.08 points) and 34 softer→hard (+2.85, interval −1.98 to +7.20). Only two R4 switches went softer→hard. These are **changes in distance category**, not necessarily direction reversals. The flag was better at finding cases where blending helped than at predicting catastrophe: 28/158 severe misses with a switch vs 42/273 without.

## Paired comparison

660 historical reveals, 229 matches, same splits as the [bearing study](bearing-confidence.md). Error in 1,355-map pixels. Hard and counter columns show correct detections / false alarms. Counter = more than half travel and turn over 90°.

| Rule | Mean IoU | Error | <20% | ≥80% | Hard | Counter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 54.11% | 32.94 | 75 | 137 | 183/69 | 75/49 |
| Always halve | 48.70% | 36.05 | 25 | 22 | 0/0 | 0/0 |
| Always blend | 51.63% | 33.42 | 38 | 36 | 0/0 | 28/16 |
| Switch: halve | 54.53% | 32.26 | 53 | 130 | 173/42 | 48/29 |
| Switch: blend | 54.84% | 32.08 | 61 | 131 | 173/42 | 63/40 |
| Switch: replace | 53.53% | 32.94 | 61 | 128 | 173/42 | 63/44 |
| Multiple warnings: blend | 54.36% | 32.68 | 69 | 139 | 178/56 | 66/42 |

The switch blend rescued 15 severe misses and introduced one; gained five high hits and lost 11. It never called a hard pull on a switched case. Multiple warnings improved both thresholds but mean gain was uncertain (+0.25, interval −0.17 to +0.66).

### Which warnings justified intervention?

Each row identifies a group using only information available before reveal. The last three columns show changes in **overall** IoU points if only that group is modified. Halve scales the frozen vector by 0.5; replace substitutes the normalized terrain-first vector. A conflict requires both normalized lengths ≥0.2 and a bearing difference ≥90°.

| Warning | Flagged | Severe among flagged | Halve | Blend | Replace |
| --- | ---: | ---: | ---: | ---: | ---: |
| Triangle conflict | 121 | 14 | −0.31 | −0.53 | −2.28 |
| Terrain-first conflict | 130 | 17 | −0.60 | −1.00 | −3.43 |
| Both conflict and agree within 45° | 36 | 2 | −0.18 | −0.42 | −1.21 |
| Mountain coverage ≥20% | 42 | 2 | −0.31 | +0.08 | −0.20 |
| Invalid coverage ≥20% (WE/SP) | 300 | 32 | −2.99 | −1.67 | −5.78 |
| Competing sectors | 126 | 15 | −0.18 | −0.17 | −1.56 |
| Strength switch | 158 | 28 | +0.42 | +0.73 | −0.58 |
| Multiple warnings | 98 | 11 | +0.31 | +0.25 | −0.83 |

Coverage uses the existing sweep disk at the frozen center, nominal terrain radius rounded to two pixels, off-map counted unavailable. Competing = a sector over 120° away has at least half the leading sector's mass. Multiple = at least two of triangle conflict, mountain coverage, competition and strength switch (R3: latest pull below 90% instead of switch).

### Robustness and limits

Switch-blend changes [95% paired match bootstrap, 5,000 draws]:

- Overall +0.73 [0.20, 1.27]; R4 +1.44 [0.27, 2.65]; R5 +0.76 [−0.35, 1.88].
- WE +0.78 [−0.02, 1.58]; SP +0.89 [0.07, 1.75]; ED −0.17 [−1.56, 1.28].
- Later public +0.11 [−0.99, 1.14]; tournament +0.89 [0.15, 1.59]; hand captures +1.00 [−0.03, 2.16].

Post hoc controls: taking only the blend's length gained 0.46 points; only its bearing gained 0.41. At R4 bearing contributed more (+1.00 vs +0.72); at R5 length did (+0.69 vs +0.22). These effects are not additive. In 10,000 shuffles preserving the number of switches within map, stage, cohort and latest hard/softer class, random assignment of the blend produced central 95% ranges of +0.24 to +1.29 at R4 and −1.38 to +0.48 at R5. This tests whether the earlier step adds information, not causation or independent validation.

Rules and source bundle locked before this replay (SHA-256 `a8580a90fad364cb50bef11b9bf8d25404a5f9401484f42e5e9222cc42cf4fa4`). All baseline overlaps reproduced. Reused historical data, many comparisons, unadjusted intervals; no training or new blind records. Next: pair frozen and switch-blend on fresh R4/R5, reporting high hits and hard-pull recall as well as mean overlap and severe misses.
