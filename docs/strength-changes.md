# Six checks on consecutive ring pulls

Historical replay only. No model updates, new training, or fresh blind outcomes.
The strongest R5 contrast was between **two hard pulls** and **a newly hard pull**.
This describes distance, not compass direction. A soft pull is not necessarily
a center pull, and a change in strength is not a directional counterpull.

Strength = center displacement divided by the decrease in radius. Hard means
at least 0.90; soft means below 0.90. Compare R1→R2 with R2→R3 before R4,
and R2→R3 with R3→R4 before R5. Delta is latest minus preceding strength.

## Protocol

On 246 development calls (123 World's Edge and Storm Point S31S1 matches),
compare 80 eligible rule/weight pairs, requiring at least 25 activations.
Candidates included absolute and signed changes, hard/soft switches and
subgroups by round, direction of change, terrain, agreement and alternation.
Exclude E-District from selection because its frozen predictor used that season.
Blend normalized displacements toward the terrain-first challenger, restoring
the original travel scale and radius. Baseline: Hybrid V2 on World's Edge and
Storm Point, Terrain V4 on E-District.

Both maximum mean overlap (IoU) and maximum gain with fewer severe misses
(<20% IoU) and no net loss of excellent calls (≥80%) selected the same rule:
**25% terrain when absolute delta ≥0.05**. Development: 132 activations,
+1.30 percentage points, 13 fewer severe misses, unchanged excellent count.
Lock before comparison. Verify disjoint match IDs and reproduce archived
baseline and half-blend scores to within 1e-8.

Comparison: 431 R4/R5 calls from 224 other matches in the
[previous historical study](geometry-risk.md); exclude 229 R3 calls.
This archive has been examined before. Only the selected rule was locked
for this comparison; other contrasts are exploratory. Intervals are paired
percentile estimates from 5,000 whole-match resamples, not adjusted for
multiple comparisons or reuse.

| Locked rule | Calls | Mean IoU before → after | Gain in points (95% interval) |
|---|---:|---:|---:|
| Overall | 431 | 47.47 → 48.65 | +1.18 (+0.66 to +1.73) |
| R4 | 222 | 47.65 → 48.98 | +1.33 (+0.55 to +2.11) |
| R5 | 209 | 47.27 → 48.29 | +1.02 (+0.19 to +1.86) |
| World's Edge | 206 | 43.14 → 44.99 | +1.85 (+1.06 to +2.69) |
| Storm Point | 182 | 53.44 → 54.14 | +0.70 (−0.12 to +1.52) |
| E-District | 43 | 42.90 → 42.93 | +0.03 (−1.10 to +1.25) |

The holdout subset alone (98 calls) gained 0.78 points (−0.23 to +1.77);
transfer (288) gained 1.14 and hand-picked (45) gained 2.32. Broken Moon
was not represented in this paired comparison.

## 1. Increasing versus decreasing strength

Applying 25% terrain to every increase lost 0.65 points within 130 increases;
every decrease gained 0.63 within 301 decreases. Small changes under 0.10
lost 2.19 points on increases and 1.09 on decreases. These are changes in
normalized distance, not speed over time.

## 2. How large a change?

At 25% terrain, absolute thresholds 0.05 / 0.10 / 0.20 / 0.30 / 0.40
activated 255 / 189 / 120 / 80 / 54 times. Gains over all 431 calls were
1.18 / 1.06 / 0.71 / 0.56 / 0.34 points. Broader coverage helped mean
overlap but did not preserve the best calls.

## 3. Switch direction and chain history

| Last two strengths | Actual hard R4 | Actual hard R5 |
|---|---:|---:|
| Hard → hard | 74/130 | 49/71 |
| Soft → hard | 2/2 | 8/32 |
| Hard → soft | 26/72 | 11/52 |
| Soft → soft | 5/18 | 14/54 |

At R5 the prior step mattered most when the latest pull was hard. The
hard-hard vs soft-hard contrast was 13/27 vs 6/17 on World's Edge, 34/40 vs
2/10 on Storm Point and 2/4 vs 0/5 on E-District. Small groups and map mix
limit generalization. The two soft-hard R4 examples cannot establish a rate.

At 25% terrain, hard→soft gained 3.21 points within 124 calls and soft→hard
gained 2.84 within 34. R5 alternating chains (hard-soft-hard or soft-hard-soft)
gained 4.16 within 27 calls versus 1.81 within 57 other R5 switches. A simple
delta sign reversal gained only 0.75 within 109 R5 cases.

## 4. Mountain pressure

Flag at least 3 of 15 mountain-mask samples ahead (0°, ±15°, ±30° at
50%, 75%, 100% projected travel). Before the latest movement, strength
switched in 32/81 pressured vs 126/350 other cases; drops ≥0.20 occurred
in 18/81 vs 74/350. Looking forward from the current center, only 25/222
R4 and **1/209 R5** cases triggered pressure. This test does not establish
a mountain explanation or rule out late terrain effects. A footprint scan
around the candidate circle would test something different from these rays.

## 5. Weight sweep on the 158 switches

| Terrain share | Overall IoU gain (points) | Severe | Excellent |
|---|---:|---:|---:|
| 0% | 0 | 70 | 61 |
| 10% | +0.62 | 67 | 62 |
| 25% | +1.15 | 62 | 62 |
| 50% | +1.11 | 56 | 55 |
| 75% | +0.40 | 50 | 56 |
| 100% | −0.88 | 56 | 52 |

## 6. Protecting excellent calls

The locked rule rescued 15 severe misses and introduced none, but lost 13
excellent calls and added six (61 → 54). It failed the balance requirement
on comparison. The exploratory 25% switch rule rescued eight severe misses,
introduced none, lost four excellent calls and added five. It gained 1.48
points on World's Edge, 1.07 on Storm Point and lost 0.07 on E-District.

There is a cost to averaging directions: on those 158 switches the baseline
predicted 37 hard pulls and the quarter blend predicted **zero**, while 47
were actually hard. Next test: compare direction-only correction retaining
baseline strength against the quarter blend on unseen matches. Do not promote
either rule on this replay alone.

## Follow-up: direction versus distance

Reused the same 431 calls, changing only the 158 hard/soft switches. This is
exploratory, **not** the unseen-match test proposed above. No model fitting.
Reproduced archived baseline and quarter-blend IoU within 1e-8. For the
quarter blend Q = 0.75 baseline + 0.25 terrain (normalized displacement),
test Q's heading at baseline distance, then Q's distance along the baseline
heading. Two centered E-District R5 calls had no heading: leave both isolated
tests unchanged there. A fourth variant keeps baseline distance only when
the baseline predicts a hard pull, otherwise using Q. All retain baseline radius.

| Method | Mean IoU | Gain in points (95% paired interval) | Severe | Excellent |
|---|---:|---:|---:|---:|
| Frozen baseline | 47.47 | — | 70 | 61 |
| Quarter blend | 48.61 | +1.15 (+0.74 to +1.57) | 62 | 62 |
| Direction only | 47.81 | +0.34 (+0.10 to +0.58) | 68 | 62 |
| Distance only | 48.35 | +0.88 (+0.55 to +1.22) | 62 | 59 |
| Keep predicted hard distances | 48.28 | +0.81 (+0.45 to +1.19) | 63 | 64 |

Intervals use the same match bootstrap as above. Gains use unrounded scores
and are not additive. Distance-only gained 0.85 points at R4 and 0.92 at R5;
by map, +0.97 World's Edge, +1.02 Storm Point, −0.08 E-District.

**What got lost when averaging?** Among switches, the baseline called 37
hard pulls but only 10 matched the 47 actual hard pulls. Preserving distance
kept those 10 and all 27 false positives. The quarter blend lost all 10 but
improved overlap on soft outcomes. On actual hard outcomes, direction-only
gained 1.31 points vs −0.11 for Q; on 111 soft outcomes the gains were
0.77 vs 4.51. Actual strength is known only after reveal, not a usable trigger.

**Can the chain tell us beforehand?** At R5, 11/52 hard→soft and 8/32
soft→hard switches preceded a hard outcome. The switch direction alone
did not separate these groups well. Alternation is more interesting:

| R5 switches | Hard outcomes | Direction gain | Distance gain | Q gain |
|---|---:|---:|---:|---:|
| Alternating last three strengths | 8/27 | −0.38 | +4.79 | +4.16 |
| Other switches | 11/57 | +1.06 | +1.12 | +1.81 |

This suggests testing distance-only on alternating chains against Q on
new matches. It does not establish a directional reversal rule. Track hard
recall and false positives alongside overlap; no production change.

## Can consecutive turns and terrain flag a counterpull?

Same 431 historical calls, no training. A bend means the last two observed
shifts turned more than 90° (no minimum distance). Next moves using at most
half the available travel count as central; otherwise classify by angle from
the latest heading: continuing ≤45°, sideways >45° through 90°, counter >90°.
These are relative turns: two counterpulls need not return to the same point.

For terrain, project a candidate with half the current radius at full travel
along each heading within ±30° of forward and of backward (1° steps).
Average free area over the 61 disk footprints per side, with radius rounded
to even pixels and off-map unavailable. Flag a backward advantage of at least
10 percentage points. Combined uses the union of mountain and invalid masks;
E-District lacks the invalid layer and never triggered this flag.

| Prior bend | Backward advantage | Calls | Central | Continuing | Sideways | Counter |
|---|---|---:|---:|---:|---:|---:|
| No | No | 223 | 17 | 92 | 67 | 47 (21%) |
| No | Yes | 69 | 2 | 26 | 20 | 21 (30%) |
| Yes | No | 97 | 14 | 25 | 24 | 34 (35%) |
| Yes | Yes | 42 | 7 | 6 | 5 | 24 (57%) |

Both flags caught only 24 of 126 counters. The 42 cases split into 11/21
counters at R4 and 13/21 at R5; 18/31 on World's Edge and 6/11 on Storm
Point. Only 3/8 in the holdout subset were counters (transfer 18/30,
hand-picked 3/4). Do not use 57% as a calibrated probability.

The strength chain also separated R5 outcomes: hard-hard continued 36/71
times and countered 13/71; hard-soft continued 12/52 and countered 24/52.
At R4 the counter rates were similar (39/130 vs 22/72). Strength and
direction are not interchangeable.

### Beyond strength history

Counter rate differences in percentage points, flag present minus absent.
Compare within map, round and last two hard/soft states; for terrain also
match on prior bend. Weight each group by n_present × n_absent / n_total;
groups missing either side contribute nothing. Parentheses: 95% percentile
intervals from 5,000 whole-match resamples, recalculating weights.

| Flag | Pooled comparable calls | Overall | R4 | R5 |
|---|---:|---:|---:|---:|
| Prior bend | 426 | +16.9 (5.6, 27.7) | +21.4 (5.2, 38.4) | +13.7 (−1.7, 27.7) |
| Mountains | 273 | +20.5 (2.3, 37.4) | +21.2 (0.1, 40.6) | +18.6 (−18.1, 58.0) |
| Invalid zones | 372 | +7.6 (−2.1, 19.1) | +5.8 (−7.7, 21.3) | +9.8 (−5.3, 25.6) |
| Combined | 369 | +14.9 (4.1, 26.4) | +20.6 (5.9, 36.3) | +8.8 (−5.9, 23.5) |

Separate contrasts, not additive effects. Mountain-only flagged just 24 R4
and nine R5 calls. Combined differences were +16.0 on World's Edge and
+13.5 on Storm Point. No E-District terrain contrast. These associations
are exploratory, not causal or corrected for multiple testing.

### Does acting on the flags improve overlap?

Keep the quarter blend on strength switches as the comparator (48.61% IoU,
62 severe, 62 excellent). Requiring both flags as well lowered IoU to
47.81% (70 severe, 63 excellent). Requiring only the bend gave 48.13%
(67 severe, 64 excellent). Substituting distance-only on the 27 alternating
R5 chains gave 48.65% (63 severe, 62 excellent): a 0.04-point gain with
one more severe miss. None warrants replacing the comparator. Next test
these flags prospectively as risk indicators, not automatic heading flips.

## Where do counterpulls land?

Historical replay of the same 431 R4/R5 calls. No training. First examine
the 126 actual counterpulls (66 R4, 60 R5), then apply rules without using
the outcome. The comparator is the quarter blend on strength switches,
otherwise the frozen baseline. Each alternative keeps the comparator's
predicted travel distance and radius; only its heading changes.

| Heading on actual counters | Within 30° | Median angular error | Mean IoU |
|---|---:|---:|---:|
| Comparator | 39/125 | 56.2° | 41.01% |
| Previous center (identical to straight reverse) | 38/126 | 47.0° | 45.78% |
| Center two steps back | 22/126 | 67.1° | 34.94% |
| Last three centers' centroid | 38/126 | 52.0° | 40.45% |
| Most open sector anywhere | 41/126 | 70.9° | 36.01% |
| Most open sector behind | 48/126 | 42.3° | 41.52% |

One centered comparator had no heading; all 126 count for overlap. Median
actual travel was 84.4% of available distance. Sector score is mean combined
free footprint over ±30° at full nominal travel as above. Rear sector centers
range from 91° to 269° relative to the latest shift. Break ties within 1e-6
toward reverse. Excluding ties in either scan leaves 100 counters, with 38
rear-sector hits vs 28 straight back. Restricting analysis to actual counters
already favors rear headings: even a uniform rear semicircle would place
one third within 30° of reverse. Straight reverse vs comparator gained 4.77
IoU points on counters only (paired 95% interval −1.05 to +10.59).

**Pre-reveal check.** Replace the heading only on the 42 prior-bend plus
backward-advantage warnings. Across all 431 calls, the comparator scored
48.61%, reverse 47.96%, older center 47.87%, centroid 48.26%, unrestricted
opening 48.19%, rear opening 48.29%. On the 24 true warnings, rear opening
improved 41.21% to 43.24%; on the other 18 it fell from 41.38% to 30.98%.
None improved overall overlap. Applying these overrides after any bend
also fell short (43.70–45.77%).

### Which side of the reverse line?

Compare mean free footprints on the two rear halves (91–179° vs 181–269°).
Require a 10-point difference. Of the 126 counters, 66 qualified. The freer
side was correct on 46/66 (70%, match-bootstrap interval 58–81%), vs 48/66
for the comparator on those same cases. By round: terrain got 26/35 at R4,
20/31 at R5. By map: 28/40 World's Edge, 16/24 Storm Point, 2/2 E-District
(no invalid layer there). With no gap filter, the side containing the older
center or centroid was correct on 63/126. This is a different denominator.

Using only pre-reveal information, the comparator predicted a counter
(>half travel, >90° turn) with a clear terrain side 48 times. It picked
the correct side 41 times vs terrain's 34, including non-counter outcomes.
On 35 agreements, four severe misses and 51.59% mean IoU; on 13 disagreements,
four severe misses and 43.45% mean IoU. Reflecting those 13 predictions
across the latest heading to follow terrain reduced overall overlap to
48.22% (−0.39 points, 95% interval −1.02 to +0.17). Reflecting on the prior
dual warning instead gave 48.50%; doing it on every clear gap gave 44.75%.

Intervals use 5,000 paired whole-match resamples. The side checks were
exploratory follow-ups, not independent validation. Track disagreement
as a possible confidence warning on unseen matches; do not steer from it.

## Four follow-ups: symmetry, rotation, corridors and confidence

Reused 431 R4/R5 calls from 224 matches. No fitting or new blind validation.
Reproduced the quarter-blend comparator and previous open-sector IoU for every
call. Hold comparator distance and radius fixed when changing direction.
Angle checks exclude 40 central outcomes (≤50% travel); overlap includes all.
Intervals below use 5,000 whole-match bootstrap resamples, not adjusted for
multiple comparisons.

### 1. Does the next triangle mirror the previous turn?

For successive shifts A and B, mirroring the signed turn from A to B means
aiming parallel to A from the newest center. Repeating it rotates B again
by that same signed angle. These are headings, not previous center targets.

| Heading | Within 30° on moving outcomes | Mean IoU, all calls |
|---|---:|---:|
| Quarter-blend comparator | 170/390 | 48.61% |
| Mirror turn | 88/391 | 35.98% |
| Repeat turn | 97/391 | 36.24% |
| Continue straight | 107/391 | 38.23% |
| Largest opening | 98/391 | 33.74% |
| Widest clear corridor by footprint score | 95/391 | 33.89% |

One moving outcome had a centered comparator with no heading. Mirror minus
repeat hit rate: −2.30 points (95% interval −8.29 to +3.75). Neither was
competitive with the comparator. On the 98-call holdout subset, mirror
scored 38.21% vs 45.42% for the comparator.

### 2. Does turn direction alternate?

Exclude undefined turn signs (straight or exactly reversed). Of 390 eligible
pairs, 196 alternated (50.3%, interval 45.2–55.2%): R4 107/204, R5 89/186.
World's Edge 90/185, Storm Point 86/169, E-District 20/36. Restricting both
turn angles to 15–165° gave 129/252; requiring both prior moves above half
travel gave 169/338. At R5, the next turn alternated 41/87 after two turns
in the same direction and 48/99 after opposite turns. No reliable zigzag.

### 3. Does a clear route beat an open destination?

Use the same ±30° sectors and masks as the landing study. For each ray,
replace the endpoint's free footprint fraction with the minimum at 25%,
50%, 75% and 100% travel, then maximize the sector average. This samples
terrain, not continuous path connectivity. E-District has no invalid layer.
Mean IoU change vs endpoint only: +0.15 points (−1.23 to +1.59). R4 improved
35.73% → 36.88%; R5 fell 31.61% → 30.71%. Removing tied maxima from either
scan left 294 moving outcomes: 79 corridor hits vs 85 endpoint hits.

### 4. Does agreement identify reliable predictions?

Award one vote each when the mirror and corridor headings are within 30°
of the comparator. Use only pre-reveal information. Exclude two centered
predictions. Score the unchanged comparator, not a replacement heading.

| Votes | Calls | Mean IoU | Severe | Excellent |
|---|---:|---:|---:|---:|
| 0 | 213 | 47.59% | 33 | 31 |
| 1 | 193 | 50.47% | 25 | 29 |
| 2 | 23 | 42.02% | 4 | 2 |

Two vs zero votes: −5.57 points (−14.65 to +3.72). Mirror agreement alone
vs disagreement: +0.78 (−5.04 to +6.36); corridor alone: −0.09 (−4.99 to
+5.02). A separate check compared corridor quality along the predicted
heading and its opposite. A ≥10-point advantage along the prediction
(156 calls) vs against it (75) gave 49.26% vs 48.86% overlap, difference
+0.41 (−6.68 to +7.39). The other 198 directional calls were neutral.

No evidence for a general confidence ladder or a new heading override.
This does not test away the earlier narrower counterpull-side warning.
Keep that hypothesis separate for prospective scoring.

## Gap inheritance, edge attachment, compression and directional freedom

Replayed the same 431 historical R4/R5 calls from 224 matches. Reproduced
the switch-only quarter blend within 1e-8 IoU. All interventions use only
the prefix and archived predictions. No training or fresh validation.
Intervals use 5,000 whole-match bootstrap resamples, without adjustment for
multiple comparisons. These are associations, not game rules.

### 1. Does the minimum gap repeat?

Minimum edge gap = decrease in radius minus distance between centers.
Dividing by the decrease in radius gives 1 minus pull strength. A tight
gap (≤10% of available travel) therefore measures exactly the same thing as
a hard pull. It is not an independent feature. Central means ≤50% travel.

| Prior gap | Next tight | Next central | Mean next normalized gap |
|---|---:|---:|---:|
| Tight | 133/235 (56.6%) | 10/235 (4.3%) | 13.6% |
| Wider | 56/196 (28.6%) | 30/196 (15.3%) | 24.7% |

Next-tight rate difference +28.0 points (95% interval +17.7 to +37.6).
R4: 76/132 vs 31/90. R5: 57/103 vs 25/106. Holdout subset: 22/47 vs
10/51. World's Edge: 46/94 vs 33/112; Storm Point: 79/119 vs 17/63;
E-District: 8/22 vs 6/21 (inconclusive). The direction held at 80%, 85%
and 95% strength cutoffs, but consecutive normalized gaps correlated only
0.24. Copying the exact gap did not help.

### 2. Does the same edge stay attached?

Near-contact is not literal tangency. Its bearing is the direction of
center movement. Of 133 tight-to-tight pairs, 29 stayed within 15°, 50
within 30° (37.6%, interval 28.2–47.3%), and 72 within 45°. At 30°, R4
was 28/76 and R5 22/57. After wider gaps, 12/56 next-tight pulls stayed
within 30°. From the pre-reveal perspective, just 50/235 prior tight gaps
led to both another tight gap and the same 30° neighborhood.

### 3. Does triangle compression precede centering?

Raw triangle area shrank 355 times. Central outcomes were 33/355 after
shrinkage vs 7/76 otherwise. At R5 normalize each area by the product of
the two available travel distances. Central outcomes were 13/106 after
compression vs 9/103 otherwise (difference interval −4.9 to +11.6 points).
At R4 the earlier triangle starts at map center, with no prior ring radius.
Compare shape instead: area divided by the product of the two actual step
lengths, equivalent to comparing absolute turn sines. Central rates were
6/110 vs 12/112. Applying this shape check at R5 gave 10/80 vs 12/129.
No consistent centering signal.

### 4. How much directional freedom do the masks remove?

Sample 360 candidate center bearings per call at full nominal travel
(next radius half the current radius). Report mean percentage flagged,
not physically impossible. Combined is the union; E-District lacks an
invalid-zone layer. These are endpoint tests, not whole-circle footprints.

| Map / round | Mountains | Invalid layer | Combined |
|---|---:|---:|---:|
| World's Edge R4 | 4.9% | 33.4% | 36.4% |
| World's Edge R5 | 0.8% | 32.3% | 32.8% |
| Storm Point R4 | 11.8% | 21.7% | 31.4% |
| Storm Point R5 | 1.2% | 19.8% | 20.8% |
| E-District R4 | 7.9% | — | 7.9% |
| E-District R5 | 0.9% | — | 0.9% |

Combined coverage averaged 31.1% at R4 and 25.0% at R5. Across rounds,
coverage at 25%, 50%, 75%, 100% travel was 27.3%, 29.1%, 29.2%, 28.1%.
Among 189 actual hard pulls, 46 headings hit the union at projected full
travel vs 57.1 expected under uniform headings on the same circles.
At actual rounded centers (not projected endpoints), mountains flagged
1/431; the invalid layer flagged 54/206 World's Edge and 31/182 Storm Point.
This argues against treating the layer as an absolute intermediate-center
ban. It does not establish what constraints apply to final end locations.

### Prediction checks

| Rule | Mean IoU | Severe | Excellent |
|---|---:|---:|---:|
| Quarter-blend comparator | 48.61% | 62 | 62 |
| Copy preceding normalized travel, capped at 100% | 46.09% | 85 | 60 |
| Move travel 25% toward preceding strength | 48.63% | 70 | 68 |
| Continue previous heading after tight gap | 42.53% | 93 | 36 |
| Shorten predicted travel 25% after compression | 47.77% | 55 | 36 |
| Nearest unflagged full-travel heading for predicted hard pulls | 47.80% | 65 | 58 |

The lighter travel adjustment gained 0.02 points (−0.31 to +0.35) and
added eight severe misses. The heading correction preserved predicted
distance; all 25 changes also occurred with the invalid layer alone.
Mountain-only changed no scores. Storm Point fell 54.51% → 52.44%;
World's Edge rose 44.61% → 44.74%. Keep the comparator unchanged. For
prospective checks, log tight-gap risk separately from exact bearing and
audit the scope and alignment of invalid zones before enforcing them.
