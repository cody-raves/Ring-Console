# Triangle chains: what predicts a pull?

**Offline only.** On 749 historical matches, two questions were more useful than trying to predict a destination from the triangle alone: Is the forward sector obstructed? Is the average of the last three points inside the current ring? These are candidates for a future blind test, not changes to the [predictor](../README.md).

## R4: terrain ahead and counter-pulls

Project along R2 → R3. Check five directions (−30°, −15°, straight, +15°, +30°) at 50%, 75% and 100% of nominal travel. Call the sector obstructed if at least 3 of 15 points hit the mountain mask. The table counts R4 moves that traveled more than half the available distance and turned more than 90°.

| Map | Obstructed | Below threshold |
| --- | ---: | ---: |
| World's Edge | 31/36 | 82/268 |
| Storm Point | 23/41 | 59/240 |
| E-District | 14/22 | 48/142 |
| Total | 68/99 (68.7%) | 189/650 (29.1%) |

The difference was smaller for R3 (31.7% vs 17.3%); only five R5 cases met the threshold. Across stages, adding this flag to the latest triangle improved four-way Brier loss on World's Edge and Storm Point but slightly worsened it on E-District (+0.0008). The association does not establish that terrain causes reversals. Historical terrain may differ from the masks.

## Strength and memory

A hard pull uses at least 90% of available travel. When the latest triangle's centroid was outside the current ring, 371/498 next moves were hard pulls (74.5%), versus 817/1,749 inside (46.7%). This is a pooled comparison: for R4 only Storm Point had any outside cases. After accounting for map, stage, angle and gap, the centroid flag still reduced strength loss on each map. The centroid itself was a poor R5 target.

For R5 after a hard R3 → R4 move with a turn under 90°, another hard pull occurred in 149/238 cases (62.6%) if R2 → R3 was also hard, versus 20/60 (33.3%) otherwise. This subset did not translate into a consistent general improvement in behavior classification.

## Seven tests

Changes below are **loss differences, not overlap percentages**. Negative is better. Each row adds one signal to the map/stage/latest triangle reference, except the final two combinations. Behavior and hard-pull scores are Brier losses. Center error is in units of available travel. Bits are held-out log loss for behavior. Rows requiring an older triangle use R4–R5 only (1,498 calls); invalid zones use WE/SP only (1,755); otherwise 2,247.

| Test | Behavior | Hard pull | Center error | Bits |
| --- | ---: | ---: | ---: | ---: |
| 1. Previous hard pull | +.00202 | −.00119 | −.00137 | +.00540 |
| 1. Increasing strength | +.00213 | −.00014 | −.00056 | +.00742 |
| 1. Previous turn over 90° | +.00110 | −.00025 | −.00104 | +.00056 |
| 2. Path efficiency ≥75% | −.00036 | −.00157 | −.00290 | −.00071 |
| 2. Map-center distance > current radius | +.00083 | −.00117 | −.00085 | +.00532 |
| 3. Shrinking normalized area | +.00334 | −.00192 | −.00213 | +.01468 |
| 3. Narrowing turn | +.00256 | −.00060 | −.00174 | +.01158 |
| 4. Centroid inside ring | −.00076 | −.00572 | −.00256 | −.00238 |
| 4. Centroid getting closer in radius units | −.00198 | +.00024 | −.00232 | −.00260 |
| 5. Reflected heading points backward | +.00141 | −.00436 | −.00573 | +.01061 |
| 6. Mountain sector | −.00759 | −.00099 | −.00614 | −.01261 |
| 6. Mountain endpoint alone | −.00251 | −.00119 | −.00424 | +.00011 |
| 6. More mountain coverage at +90° than −90° | −.00004 | +.00035 | −.00787 | +.00236 |
| 6. Invalid-zone sector | +.00105 | −.00030 | −.00230 | +.00953 |
| 7. Joint mountain sector, efficiency and prior hard pull when available | −.00535 | −.00139 | −.00646 | −.00854 |
| 7. Equal average of available single-signal estimates | −.00277 | −.00289 | −.00449 | −.00553 |

The latest triangle alone reduced log loss from 1.76060 to 1.68568 bits versus map and stage alone. Adding the mountain sector saved another 0.01261 bits, falling to 0.00224 bits with finer angle bins. The equal average lost its log-loss advantage with those bins (+0.00329 bits). The centroid's strength gain persisted (−0.00534). Adding more signals was not uniformly better.

**Destination checks.** Averaged across R2, R3 and R4 viewpoints, mean R5 center distance in current-radius units was 0.477 from the current center, versus 1.037 from the centroid, 0.972 from the incenter, 1.001 from the circumcenter and 1.073 from the orthocenter. Points outside the current ring were clipped to its rim; the last two omit 16 nearly collinear cases. Among 634 actual counter-pulls, reflecting the last heading across the prior axis landed within 45° of the move 27.4% of the time; reflecting the prior heading across the latest axis did so 21.9%. Straight back scored 47.6%, conditional on already knowing a reversal occurred. This is not a prospective hit rate.

## Late-ring follow-up: test the entire projected circle

Instead of checking the center corridor, project one full pull and sample a 197-point grid inside the predicted circle (integer offsets within eight grid steps, scaled to the nominal radius; ignore off-map samples). Compare at least 20% mountain coverage with less than 20%. This follow-up was chosen after the sector analysis and is excluded from the combinations above.

| Reveal | Counter-pull, ≥20% vs lower | Hard pull, ≥20% vs lower |
| --- | ---: | ---: |
| R3 | 72/231 vs 89/518 | 121/231 vs 339/518 |
| R4 | 57/92 vs 200/657 | 49/92 vs 367/657 |
| R5 | 6/19 vs 210/730 | 3/19 vs 309/730 |

R4 shows the clearest reversal difference, but R3 also carries information. R5 moves averaged 72.3% vs 81.7% of available travel. Just 1/19 obstructed R5 moves stayed within half travel. Only five obstructed R5 cases were on World's Edge and 14 on Storm Point; none on E-District. Do not extrapolate a universal R5 rule. The footprint flag reduced four-way loss overall by .00776, but worsened that loss on R5 on all three maps.

## Method and limits

- 304 World's Edge, 281 Storm Point, 164 E-District historical paths, one R3/R4/R5 each. Mixed public/tournament aliases excluded. No Broken Moon or fresh blind screenshots. Equal weight per reveal. No production model fitting or changes.
- Start at map center, append revealed centers, and use the latest three points. Travel = center shift / radius decrease. Nominal next/current radius ratios for terrain projections: 400/650 at R3 (105/198 on Storm Point), then 1/2. Outcomes use observed radii. Center takes priority at ≤50% travel; otherwise continue ≤45°, sideways through 90°, counter-pull >90°. Hard pull is a separate distance label.
- Compare each match only to other matches on the same map at the same stage. Estimate four outcome frequencies, hard-pull frequency and mean displacement in last-heading coordinates (travel capped at one for this center metric). Smooth map/stage counts with four uniform pseudo-observations, then group by latest strength ≥90% and absolute turn ≥90° with 12 observations of parent weight. Split by each signal with 20 observations of parent weight. Finer check splits angle at 45°, 90°, 135°. History-only tests start at R4. No match contributes to its own estimate.
- Efficiency = net displacement from map center / cumulative distance. Compression compares area divided by sum of squared sides. Reflection mirrors the current heading across the previous heading. The average combines individual estimates, including all four center flags, endpoint, sector and side flags where available. Nearly collinear circumcenter/orthocenter flags default to outside.
- Exploratory, not a chronological holdout or a comparison to deployed circle overlap. Multiple comparisons, correlated stages and small groups limit confidence. Approximate paired margins (1.96 standard errors of match means) are ±.00340 for mountain-sector behavior and ±.00216 for centroid strength; not adjusted for selection. Validate on new matches before deployment.
