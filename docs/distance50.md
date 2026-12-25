# How far does the ring travel? A fixed-heading test

**The distance estimate improved, but the predicted circle got worse.** Across 621 historical calls from 216 matches, mean absolute travel error fell 19.6%, from 9.39 to 7.55 map pixels. Mean overlap fell from 54.33% to 52.29%, and severe misses rose from 73 to 100. Keep the original predictor.

Travel error asks whether the next center moved the right number of pixels from the current center. It ignores the direction. Center error measures how far the prediction landed from the actual center. Extending a forecast along an inaccurate heading can improve the first measure and worsen the second.

The selected rules improved travel error on 297 calls, worsened it on 244 and tied on 80. They extended 416 forecasts and shortened 125. Extensions lost 3.30 overlap points on average; shorter calls gained 0.88. These are descriptive groups, not a way to know which calls to change in advance.

## Locked comparison

Travel MAE and center error use pixels on a 1,355-pixel map. Negative travel change is better. IoU is intersection over union of predicted and observed circles; higher is better. Severe means IoU below 20%; excellent means at least 80%. Generation rows use development leaders as of that checkpoint. Family rows use the best eligible single proposal from each family separately for each target.

| Strategy | Travel MAE | Change | 95% interval for change | IoU % | Center error | Severe | Excellent |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control | 9.39 | 0.00 | 0.00 to 0.00 | 54.33 | 32.72 | 73 | 135 |
| Generation 10 | 7.44 | -1.95 | -2.65 to -1.26 | 52.41 | 34.85 | 100 | 128 |
| Generation 25 | 7.44 | -1.95 | -2.66 to -1.26 | 52.38 | 34.86 | 100 | 130 |
| Generation 50 | 7.55 | -1.84 | -2.57 to -1.12 | 52.29 | 35.00 | 100 | 128 |
| Gaps | 7.70 | -1.70 | -2.51 to -0.91 | 52.91 | 34.60 | 90 | 135 |
| Sides | 7.88 | -1.51 | -2.08 to -0.95 | 53.18 | 34.24 | 88 | 133 |
| Angles | 8.04 | -1.35 | -1.84 to -0.87 | 53.91 | 33.38 | 80 | 139 |
| Area | 9.09 | -0.30 | -0.77 to +0.13 | 53.76 | 33.21 | 78 | 127 |
| Centers | 7.82 | -1.57 | -2.32 to -0.84 | 51.92 | 35.41 | 101 | 132 |
| Chain / path | 7.51 | -1.88 | -2.54 to -1.25 | 53.12 | 34.39 | 94 | 138 |

The chain/path family had the lowest standalone travel error. It still lost overlap. Generation 50 did not beat generation 25 on comparison travel error. Neither observation was used to reselect the final rules.

As a post hoc check, using just each map and stage's median development travel fraction (actual travel divided by available travel based on the frozen radius) gave 7.85 px MAE and 51.30% IoU. Thus the 1.84 px gain over control should not all be credited to triangle geometry: the extra advantage over that simple distance benchmark was about 0.29 px. This check was not a prelocked competitor.

## Map and ring results

WE = World's Edge, SP = Storm Point, ED = E-District. All nine point estimates improved on travel distance. Only ED R4 gained overlap, on 12 calls. The intervals below are for travel error, not overlap.

| Target | Calls | Frozen MAE | Selected MAE | Change px | 95% interval | IoU change pp |
|---|---:|---:|---:|---:|---|---:|
| WE R3 | 108 | 13.51 | 10.96 | -2.55 | -4.95 to -0.16 | -2.49 |
| WE R4 | 104 | 10.29 | 8.76 | -1.53 | -3.12 to +0.04 | -0.66 |
| WE R5 | 102 | 6.15 | 4.66 | -1.49 | -2.71 to -0.28 | -3.57 |
| SP R3 | 93 | 8.33 | 7.86 | -0.47 | -0.98 to +0.02 | -0.02 |
| SP R4 | 93 | 8.81 | 7.66 | -1.16 | -2.99 to +0.61 | -2.05 |
| SP R5 | 89 | 4.62 | 3.47 | -1.15 | -2.35 to +0.02 | -3.47 |
| ED R3 | 15 | 20.01 | 13.26 | -6.75 | -15.64 to +1.71 | -2.37 |
| ED R4 | 12 | 26.27 | 10.67 | -15.60 | -25.19 to -6.25 | +1.57 |
| ED R5 | 5 | 11.23 | 8.26 | -2.97 | -10.92 to +2.90 | -8.89 |

## Individual families: change in travel MAE (px)

| Target | Gaps | Sides | Angles | Area | Centers | Chain / path |
|---|---:|---:|---:|---:|---:|---:|
| WE R3 | -3.70 | -3.32 | -2.97 | -0.03 | -2.99 | -3.55 |
| WE R4 | -0.00 | -0.57 | -1.34 | -0.68 | +0.31 | -1.42 |
| WE R5 | -0.85 | -0.84 | -0.39 | +0.63 | -1.32 | -1.12 |
| SP R3 | -0.42 | +0.19 | -0.10 | -0.06 | -0.41 | -0.29 |
| SP R4 | -1.01 | -1.79 | -0.97 | +0.48 | -1.89 | -1.15 |
| SP R5 | -1.31 | -0.94 | -0.83 | +0.01 | -1.05 | -1.25 |
| ED R3 | -7.91 | -4.42 | -1.22 | -6.81 | -4.69 | -4.42 |
| ED R4 | -14.26 | -11.16 | -11.84 | -9.70 | -12.07 | -15.63 |
| ED R5 | -5.37 | -0.41 | -1.51 | -0.36 | -5.74 | -5.19 |

## Which combinations were selected?

Each term gives a distance proposal, its percentage weight and its activation condition. The last column shows the standalone path rule, not a third component of the combination.

| Target | Winning generation | Selected pair | Standalone chain / path |
|---|---:|---|---|
| WE R3 | 34 | circum 50@wide + meanPath 42@straight | meanPath 63@tight |
| WE R4 | 5 | cosine 42@tight + meanStrength 100@all | meanStrength 90@shorter |
| WE R5 | 15 | circum 74@soft + strength 86@expanded | meanStrength 86@expanded |
| SP R3 | 29 | shape 31@soft + strength 100@outside | meanPath 25@thin |
| SP R4 | 14 | flat 62@alternating + ortho 71@all | meanStrength 88@straight |
| SP R5 | 11 | chord 59@wide + circum 85@all | meanStrength 95@expanded |
| ED R3 | 15 | chord 93@straight + strength 33@all | efficiency 100@all |
| ED R4 | 14 | flat 100@straight + ortho 99@all | meanStrength 88@all |
| ED R5 | 13 | perimeter 90@switch + trend 94@expanded | trend 82@all |

For A, B, C use the latest three centers, starting with map center for R3. Available travel is the current radius minus the frozen predicted radius. Strength is BC divided by the last radius decrease, clipped to [0,1]. Except for absolute lengths, proposals below are fractions of available travel.

- Gaps: strength, its complement, the remaining gap in pixels, or available travel minus that gap.
- Sides: chord = AC/(AB+BC); perimeter = 2BC/(AB+BC+AC). Also tested each step's share of AB+BC.
- Angles: cosine = (1+cos(turn))/2. Also tested absolute turn, its supplement and the angle at C as fractions of 180°.
- Area: shape = 4√3 times triangle area divided by the sum of squared sides. Flat is its complement. Also tested shape times strength or gap fraction.
- Centers: use only the distance from C to the centroid, incenter, circumcenter (circum) or orthocenter (ortho), never their bearing. Degenerate triangles retain the frozen distance.
- Chain/path: efficiency is net displacement divided by total path length from map center. MeanPath is the magnitude of the average unit step. R3 has no preceding triangle. At R4/R5 also test previous gap fraction, meanStrength of the last two moves, trend (twice latest strength minus previous strength) and absolute wrapped turn change divided by 180°.
- Tight means strength at least 90%, soft below. Straight means turn under 90°. Shorter means BC < AB. Thin means shape below 0.35, wide otherwise. Outside means triangle centroid outside the current circle. Expanded means shape did not decrease; alternating means turn sign flipped; switch means strength crossed the 90% threshold.

Clip proposals to available travel. Add weighted differences from the frozen distance, dividing by the larger of one or the total active fractional weight. Move only along the frozen ray. Centered forecasts have no heading and stay centered.

## Protocol and limits

- Six concurrent workers per target, 50 generations, 100 evaluations per worker per generation. All 450 logs verified: 270,000 evaluations, 260,810 distinct specifications summed within targets. Different specifications can produce identical calls. After a lock-writing error, the development search was rerun before comparison; all 450 log hashes matched. The rerun is not additional evidence.
- Same [triangle search](triangle50.md) seeds, splits and peer exchange, but **rank only by mean absolute travel error**. Require at least five changed development calls and lower error. No overlap or center-error guard. Proposals, pair weights and activation conditions were selected separately for every map and ring. All finalists and checkpoints locked before scoring. Saved forecasts were checked for unchanged radius, heading and containment.
- Development: 408 calls from 136 matches. WE and SP use Hybrid V2 with 59 and 64 Public S31S1 matches. ED uses Terrain V4 with 13 later Public S31S2 matches. Comparison: separate later Public and ALGS games for WE/SP and hand captures for all three; ED has only 15 comparison matches. No comparable Broken Moon data. No fitted predictor, mask, heatmap or production changes.
- Equal weight per call. Paired 95% intervals use 5,000 whole-match resamples (one call per match within each target), seed 417. Archives have been studied before. Intervals do not correct for multiple testing or archive reuse. These are historical results, not a fresh blind trial.
