# When is Ring 5 predictable?

December 30, 2026 · Storm Point, World’s Edge and E-District · Offline research

**Selection V1.9:** [Limiting heat promotions to one per match](#r5-selection-v19) lost nine net top-five hits versus V1.8 heat. A final-step-only limit with pick three protected gained eight. Both results were inconclusive.

**Selection V1.8:** [Optimizing each backup position independently](#r5-selection-v18) gained 17 net top-five hits with heat and lost 11 with the learned rule versus V1.7. The differences were inconclusive.

**Selection V1.7:** [Allowing backup swaps on first-pick agreements](#r5-selection-v17) gained 48 net top-five hits with heat and 31 with the learned rule versus their V1.6 counterparts. Recent hit counts stayed unchanged.

**Selection V1.6:** [Promoting candidates from ranks six to ten](#r5-selection-v16) added 30 net top-five hits. A simpler heat-map rule added 43. Both preserved the first pick.

**Selection V1.5:** [Reopening all 129 candidates on disagreements](#r5-selection-v15) prevented 253 net severe misses and gained 102 top-five hits, but lost 55 first hits versus V1.4.

**Selection V1.4:** [Candidate agreement and confidence](#r5-selection-v14) separated stronger calls from weaker ones. Reranking disagreements gained 35 first hits but lost 57 top-five hits versus V1.3.

**Selection V1.3:** [Comparing the ten candidates head to head](#r5-selection-v13) gained 130 top-five hits and avoided 44 severe misses, but lost 16 first-pick hits versus balanced V1.1.

**Selection V1.2:** [Switching between balanced and hit-only picks](#r5-selection-v12) gained one net 80% first hit and added one net severe miss across 11,905 games.

**Selection V1.1:** [Reranking the same ten circles](#r5-selection-v11) gained 1.45 overlap points over V1 and avoided 515 net severe misses, with 70 fewer 80% first picks.

**Candidate selection:** [Ranking 129 possible R5 circles](#r5-candidate-selection-v1) raised the top-three hit rate from 26.51% to 39.78% but lowered average first-pick overlap.

**Stay or correct:** [Testing the R5 decision](#should-r5-stay-or-move) prevented one severe miss but lost 0.018 points of overlap.

**Guarded Terrain:** [Risk, terrain and correction distance](#r5-risk-terrain-and-correction-distance) found a small gain from variable steps, but 26 extra severe misses.

**New signals:** [Testing opening rings and terrain](#do-early-rings-and-terrain-improve-ring-5) found that local terrain helped predict miss direction, with no clear gain in average overlap.

**Learned corrections:** [Predicting which R5 moves help](#can-a-model-tell-which-moves-will-help) did not reliably improve overlap while limiting severe misses.

**Correction safety:** [Using confidence to allow moves](#can-confidence-make-corrections-safer) kept 83% of the overlap gain but still added 15 severe misses.

**Placement test:** [Moving the first R5 pick](#can-heat-improve-the-first-ring) gained 0.052 percentage points of overlap but added 23 severe misses.

**Follow-up:** [Adding heat maps to the confidence model](#does-the-heat-map-improve-confidence) improved the ranking of calls without moving any circles.

**The confidence estimate was useful. The rule for hiding backup picks was not.** On 11,905 historical games, our first ring averaged **70.61% overlap** when rated high and **45.02%** when rated low. At a budget of two picks per game, always showing the first two found 101 more endings within 20 m than switching between one and three.

We’re keeping the confidence estimate for prospective testing. This study did not change the [live Locked Hybrid](faxer-comparison.md). The experimental **Spot Hybrid** here keeps Specialist V1’s first prediction, chosen for expected overlap, and adds two distinct targets for 20 m coverage.

## Could we tell before seeing R5?

One model estimated how much the first disk would overlap the eventual R5. Another estimated the chance that the first center would miss by more than 20 m but one of the backups would hit. They answer different questions. Neither moved the first pick.

| Expected first overlap | Games | Mean estimate | Actual first overlap | Under 20% overlap | First within 20 m | Any of three within 20 m |
|---|---:|---:|---:|---:|---:|---:|
| High (≥65%) | 1,437 | 68.31% | 70.61% | 1.88% | 74.74% | 94.36% |
| Medium (50% to <65%) | 5,111 | 56.74% | 57.81% | 9.04% | 53.20% | 82.78% |
| Low (<50%) | 5,357 | 45.18% | 45.02% | 15.14% | 27.46% | 65.95% |
| All | 11,905 | 52.93% | 53.60% | 10.92% | 44.22% | 76.61% |

Overlap is intersection area divided by union area (IoU), always for **pick one**. A 20 m hit counts a game once. High confidence is not a guarantee: only 38.20% of high calls exceeded 80% overlap. They covered 12.1% of the archive, not the full population.

| Map | High calls | High mean IoU | Medium | Low |
|---|---:|---:|---:|---:|
| Storm Point | 1,092 | 71.26% | 59.17% | 46.38% |
| World’s Edge | 121 | 62.87% | 54.22% | 44.95% |
| E-District | 224 | 71.59% | 57.89% | 43.52% |

Storm Point accounted for most high calls, but the ordering held on all three maps. As an extra check, selecting 1,437 games using the smallest disagreement between three forecast methods gave 66.42% mean IoU. The two selections need not include the same games. That is a difference in identifying good calls, not an improvement to the circles.

## Similar inputs, different endings

We paired games on the same map when **both** R3 centers and R4 centers were within the indicated distance. The last column compares two actual R5 disks, not a forecast with an outcome. Thresholds are cumulative.

| Maximum gap at each ring | Pairs | Median R5 gap | Mean R5 gap | R5 gap >40 m | Actual R5 vs R5 IoU |
|---|---:|---:|---:|---:|---:|
| 1 m | 10 | 8.76 m | 14.03 m | 1 | 74.19% |
| 2 m | 47 | 14.58 m | 23.08 m | 13 | 62.30% |
| 5 m | 495 | 15.09 m | 27.46 m | 138 | 58.37% |
| 10 m | 3,626 | 25.39 m | 33.80 m | 1,319 | 50.03% |

The 5 m comparison involved 798 distinct games. After taking the closest pairs first without reusing a game, 104 of 366 still finished over 40 m apart. In those cases, a single center cannot be within 20 m of both. Restricting to the main historical collection also left 106 of 424 over 40 m apart.

Among the 495 pairs:

- When R4 traveled at least 98% of the available distance in both games (center shift divided by the difference in radii), the actual R5 disks averaged 69.56% overlap in 278 pairs. When both fell short of that threshold, the average was 45.06% in 150 pairs. The other 67 straddled the threshold.
- When the model rated both games high, the two endings averaged **12.37 m apart** and overlapped **76.75%** (102 pairs). When both were low, the endings averaged **43.52 m apart** and overlapped **40.37%** (126 pairs). The other 267 pairs averaged 59.84% overlap.

No two R3/R4 center pairs were exactly identical. Near matches are a small, clustered subset, and measured positions have uncertainty. These comparisons show variation, not a hard ceiling on achievable accuracy or proof of randomness.

## Should we hide the backups?

| Strategy on 11,905 games | Picks per game | Within 20 m |
|---|---:|---:|
| First only | 1 | 44.22% |
| Random one or three, expected rate at fixed budget | 2 | 60.41% |
| One or three by earlier disagreement rule | 2 | 63.11% |
| One or three by lower estimated IoU | 2 | 63.33% |
| One or three by predicted backup benefit | 2 | 63.47% |
| **Always first two** | **2** | **64.32%** |
| Always three | 3 | 76.61% |

For the fixed-budget comparison we ranked games within each map before using outcomes. Half received three spots, half one, with two for the middle game if the count was odd. This tests ranking, not a single-game rule. The benefit model added 886 hits but lost 987 versus always showing two (7,556 vs 7,657 hits). It trailed on every map.

For a single game, the model shows three when the predicted benefit reaches the median on its training records and one otherwise. That rule averaged 2.008 picks and hit 63.66% (7,579 games). On 13 recent replays it hit 9/13, compared with 7/13 for one and 10/13 for two or three. Nine were replays and four had earlier pre-reveal controls. None is a new blind test of this model.

### Did R1 and R2 help?

On the same 11,325 games with opening rings, including the earlier movements changed the fixed-budget hit rate from 63.34% to 63.19% (17 fewer hits). Error in the predicted first overlap was nearly unchanged: 22.539 vs 22.544 percentage points of root mean squared error. The extra inputs showed no clear benefit here. We tested them for predicting confidence and choosing the number of spots, not for relocating the first ring.

## Does the heat map improve confidence?

We kept all three Spot Hybrid picks fixed. The original confidence model saw the visible R3/R4 geometry and where the forecasts landed. The new model also sees **how the possible R5 centers are distributed**. A single tight cluster and several separated clusters can produce similar first picks.

The main test added 19 measurements from the hybrid probability grid. These included concentration, spread, expected overlap, probability near the first pick and how much extra area the backups cover in probability terms. Backups never get credit twice for the same probability. We also tested the original Faxer V2 grid and both grids together. The hybrid already incorporates Faxer information; these inputs are related.

**The hybrid heat map helped identify good calls on all three maps.** It did not change the first prediction, so overall average overlap stayed at 53.60%. The original and heat-aware models used the same map exclusions and the same 11,905 historical games.

| Confidence inputs | Overlap error, pp ↓ | Top 1,437 mean IoU | Top picks >80% | Top picks <20% | 20 m hits at two-pick budget |
|---|---:|---:|---:|---:|---:|
| Geometry only | 22.566 | 70.61% | 549 | 27 | 7,556 |
| Geometry + hybrid heat | 22.276 | 72.38% | 618 | 29 | 7,654 |
| Geometry + Faxer heat | 22.444 | 71.56% | 604 | 42 | 7,625 |
| Geometry + both grids | 22.240 | 72.38% | 623 | 32 | 7,653 |

Overlap error is the root mean squared difference between predicted and actual first-pick IoU across **all** games, in percentage points. The main comparison, adding hybrid heat, reduced that error by 0.29 points (approximate 95% interval for the reduction: 0.22 to 0.36). We resampled paired records within maps 5,000 times with models fixed. The interval does not account for past experimentation, dependent matches or retraining.

**Fixed-size ranking:** We took the same number of highest-rated games per map, not necessarily the same games. First-pick overlap rose from 71.26% to 72.62% on Storm Point (1,092), 62.87% to 65.86% on World’s Edge (121) and 71.59% to 74.70% on E-District (224). There were 69 more calls above 80% overlap, but also two more severe misses. Adding the native grid as well barely changed the mean for these selections.

**Single-game confidence:** Using the original 65% threshold instead of a quota, hybrid heat flagged 1,889 games as high (71.51% actual overlap), 4,655 as medium (56.27%) and 5,361 as low (44.97%). The model had access to the hybrid grid on every game. We marked missing native grids explicitly on 45 historical games; we did not drop them.

**Backup decisions:** At exactly two picks per game on average, the hybrid heat rule recovered 98 hits versus the original one-or-three ranking but finished three behind always showing two (7,657). The separate single-game rule using each training set’s median benefit hit 7,706 times with 2.004 picks on average. On the 13 previously studied recent games, that rule hit 10/13 versus 9/13 without heat and 10/13 for always two. These are replays, not new blind tests.

Next test: log the hybrid heat confidence before each live R5 reveal. Keep the original picks visible. The results justify testing the confidence estimate, not suppressing alternatives.

## Can heat improve the first ring?

**Keep the original first R5 pick.** Small moves improved average overlap slightly but added 23 severe misses. The heat map helped identify stronger calls in the confidence test above. Here, it added little to the decision about where to move.

| Historical games | Games | Spot Hybrid | Geometry adjustment | Geometry + heat adjustment |
|---|---:|---:|---:|---:|
| Storm Point | 5,165 | 56.680% | 56.740% | 56.744% |
| World’s Edge | 2,496 | 48.906% | 48.930% | 48.911% |
| E-District | 4,244 | 52.604% | 52.647% | 52.670% |
| **All** | **11,905** | **53.597%** | **53.644%** | **53.650%** |

Only the first R5 circle counts. Spot Hybrid already uses heat to choose its center. We tested whether a second model could improve that choice. Both versions used the same proposed spots and geometry. One also saw the heat distribution around the original and proposed centers, including expected overlap and the probability of a 20 m hit.

For each map, the adjustment models learned from the other two maps’ main collection only, using forecasts made with historical exclusions. They could move 8% or 18% of the R5 radius in eight directions, staying inside R4 and at least 30 m from both unchanged backups. They kept the original unless the estimated overlap gain exceeded 0.25 percentage points. We saved all choices before grading.

- **Average gain:** +0.052 percentage points versus the original (approximate 95% interval +0.018 to +0.086), but only +0.006 versus the geometry adjustment (−0.030 to +0.043). These are 5,000 paired resamples within maps, with fits fixed. They do not account for repeated experiments or dependencies in this archive.
- **Why the average rose despite more losses:** Of 1,919 changed calls, 875 improved by an average of 4.59 points and 1,044 worsened by 3.25. The other 9,986 stayed put.
- **Risk:** Calls above 80% overlap rose from 2,007 to 2,089. Calls below 20% rose from 1,300 to 1,323: 32 new severe misses and 9 avoided. In a follow-up breakdown, the 111 larger moves introduced 7 severe misses and prevented none. Both move sizes added more severe misses than they prevented.

On **11,860 matched historical games** with a native Faxer call, mean first overlap was 53.61% with heat adjustment, 53.60% with geometry adjustment, 53.56% with Spot Hybrid, 52.65% with Upgraded and 51.26% with Faxer V2. Faxer still had more first centers within 20 m than the heat adjustment (45.34% vs 44.23%).

On **13 previously seen recent games**, heat adjustment averaged 58.01% versus 57.73% for geometry adjustment, 57.57% for Spot Hybrid, 61.34% for Upgraded and 52.99% for Faxer V2. Heat changed just two original calls, one better and one worse. These were replays, not new blind tests. The live predictor is unchanged.

## Can confidence make corrections safer?

**Not enough to switch.** Allowing moves only at medium or high confidence preserved 83% of a small gain in average overlap. It still produced 15 more severe misses than leaving Spot Hybrid alone. Adding a second safety check nearly eliminated the gain.

We reused the same forecasts from the two tests above, matched by game. The confidence score estimates how much the **original** first R5 circle will overlap the actual one. It is not the probability that moving will help. We fixed the rules before grading them on this previously studied archive. Each rule could only take the existing heat-guided move or keep the original. Neither backup contributed to the score.

| Rule on 11,905 historical games | Moves | First overlap | Below 20% overlap | ≥20 points behind Upgraded |
|---|---:|---:|---:|---:|
| Keep Spot Hybrid | 0 | 53.5973% | 1,300 | 361 |
| All proposed moves | 1,919 | 53.6495% | 1,323 | 365 |
| **Medium or high (≥50%)** | 990 | 53.6406% | 1,315 | 365 |
| Medium or high + risk veto | 38 | 53.5976% | 1,301 | 361 |
| Risk veto alone | 319 | 53.5916% | 1,294 | 361 |
| Low only (<50%) | 929 | 53.6062% | 1,308 | 361 |
| Medium only (50% to <65%) | 781 | 53.6313% | 1,313 | 364 |
| High only (≥65%) | 209 | 53.6066% | 1,302 | 362 |
| Low or medium (<65%) | 1,710 | 53.6402% | 1,321 | 364 |

**Medium or high was the main test.** Of 990 changes, 462 improved overlap and 528 reduced it. The mean gain across all games was +0.0433 percentage points (approximate 95% interval +0.018 to +0.068). Calls above 80% rose from 2,007 to 2,070. But 15 calls crossed below 20% and none crossed back. That added 8 severe misses on Storm Point, 5 on E-District and 2 on World’s Edge. No move lost 20 points against the original Spot Hybrid, but 4 additional calls fell at least 20 points behind Upgraded, the older Specialist benchmark.

**The risk veto** blocked moves when the heat map assigned more probability to overlap below 20% at the new center. Combined with the confidence cutoff, it kept only 38 moves, added one severe miss and gained +0.0003 points (interval −0.004 to +0.005). Used alone, it prevented 7 severe misses and introduced 1, but mean overlap declined. Intervals use 5,000 paired resamples within maps with models fixed. The individual band and veto-only comparisons are diagnostic.

**Recent games:** On 13 previously seen replays, medium-or-high confidence allowed both proposed moves. One helped and one hurt. Mean overlap was 58.01% versus 57.57% unchanged, with 2 severe misses and 1 large loss versus Upgraded under both rules. The combined rule made no moves. These are not new blind results.

The confidence score remains useful for rating the original call, but none of these rules met both safety tests while improving historical mean overlap. The live predictor is unchanged.

## Can a model tell which moves will help?

**Keep Spot Hybrid unchanged.** The main test, a learned correction model with two safety checks, accepted 18 of 1,919 proposed moves. It prevented one severe miss without introducing any, but average first-pick overlap slipped by 0.0011 percentage points. The model alone showed a tiny positive change with no increase in total misses, but the evidence does not establish an improvement.

| Rule on 11,905 historical games | Moves | First R5 overlap | Below 20% overlap | ≥20 points behind Upgraded |
|---|---:|---:|---:|---:|
| Spot Hybrid, unchanged | 0 | 53.5973% | 1,300 | 361 |
| All proposed moves | 1,919 | 53.6495% | 1,323 | 365 |
| Earlier ≥50% confidence rule | 990 | 53.6406% | 1,315 | 365 |
| Learned model alone | 361 | 53.6021% | 1,300 | 361 |
| Safety checks alone | 113 | 53.5934% | 1,299 | 361 |
| **Model + safety checks** | 18 | 53.5962% | 1,299 | 361 |

**What the model learned.** Two small gradient-boosted models estimated the probability that a move would help and its expected change in overlap. Inputs included confidence in the original call, direction relative to the other forecasts, and how much heat-map probability crossed the 20% overlap boundary in either direction. The learned rule required at least a 50% chance of improving and more than 0.25 points of predicted gain.

**Safety checks.** A proposed circle had to overlap Upgraded by more than 80%, bounding how far it could fall behind that benchmark. The predicted probability of turning an otherwise acceptable ending into a severe miss also had to be at most 0.5%. This second check is an estimate, not a guarantee. Neither backup was moved or scored.

**Why the model alone is not a clear win.** Its average change was +0.0048 points (approximate 95% interval −0.0081 to +0.0178). It caused three severe misses and prevented three. Two new calls fell at least 20 points behind Upgraded and two recovered. Among accepted moves, 168 improved and 193 worsened. The model predicted a 54.7% success rate for those moves, but only 46.5% improved. The moves it rejected actually gained more on average (+0.36 points per proposed move versus +0.16 for accepted moves), before accounting for safety.

**Combined result.** Eight moves helped and ten hurt. The interval versus unchanged was −0.0041 to +0.0017 points. The model added +0.0028 points versus the safety checks alone (−0.0042 to +0.0099). Intervals use 5,000 paired resamples within maps, holding all forecasts fixed.

**How training was separated.** For each test map, only the other two maps’ main-collection games trained the correction models. We regenerated training proposals and confidence for each donor map using the other donor alone, so they could not indirectly learn from the test map. We graded decisions on the original frozen proposals, including all unchanged games in the means. The archive has been studied repeatedly.

On 11,860 historical games with a Faxer prediction, first overlap was 53.564% for the model alone, 53.558% combined, 53.559% unchanged and 51.264% for Faxer V2. On **13 previously seen recent games**, all three new rules rejected both proposals. They matched the original 57.57% with two severe misses and one large loss against Upgraded. These were not new blind tests. No live change.

## Do early rings and terrain improve Ring 5?

Local terrain helped predict **which way** the Spot Hybrid first pick would miss. It did not establish a better circle. There was no clear additional benefit from R1/R2 or connected terrain. No live change.

**Primary test.** We scored the first pick by intersection over union (IoU), not the best of three. Across 11,905 historical matches, the model using all signals moved only 30 picks (16 better, 14 worse). Mean overlap went from 53.5973% to 53.5965%, a change of −0.0008 percentage points (95% interval −0.0063 to +0.0039). All variants kept the same 13 recent picks.

**What changed.** The same model chose one circle from the original Spot Hybrid pick, nearby steps and up to 32 locations sampled across its heat map. All versions used the same legal choices and kept both backups fixed. Each scored a move by averaging the learned and heat-map estimates of overlap gain, requiring more than 0.25 percentage points to switch. We trained separately for each map on the other two maps’ main-collection games, weighting each game equally, and saved the calls before grading.

The R3/R4 version used the existing geometry and heat features. The opening version added the distance and direction of the first two moves relative to later pulls and candidate centers. Local terrain measured ground coverage and clearance. The pocket version also measured the size and predicted probability of the connected area around each center, with and without excluding ground within 4 m of an obstruction. These are static map estimates, not verified navigation data; E-District’s mask is provisional.

The 580 historical records missing R1/R2 kept the original pick in every version. One additional game had no other legal candidate in the set. The feature and direction comparisons use the same 11,325 historical games with full openings. The results table includes all 11,905 historical games. Intervals are approximate 95% paired ranges from 5,000 resamples within maps, with the fitted models fixed. They do not account for repeated experiments on the archive.

Against the R3/R4 model, adding opening rings changed overlap by −0.0042 points and adding local terrain by −0.0011. Adding connectivity to local terrain changed it by −0.0031. All three intervals included zero. Only one game had a second separate patch carrying at least 10% of predicted probability in either terrain mask.

**Exploratory follow-up.** Because so few picks moved, we tested direction separately. A linear model predicted the direction from the first pick to the true center. Local terrain put it on the correct side (within 90°) 56.87% of the time versus 54.77% without terrain. Mean cosine improved by 0.0258 (95% interval +0.0166 to +0.0351). Openings alone scored 54.55%.

We then tried a fixed step of 3% of the R5 radius, about 1.5 m, subject to containment and backup spacing. The safety check also required over 80% overlap with Upgraded before moving. Severe means below 20% actual overlap. A large loss means at least 20 percentage points worse than Upgraded.

| First pick | Historical IoU | Severe | Large losses | Recent IoU (13) |
|---|---:|---:|---:|---:|
| Spot Hybrid | 53.597% | 1,300 | 361 | 57.568% |
| Local terrain step | 53.618% | 1,264 | 372 | 57.696% |
| Safety check, R3/R4 only | 53.556% | 1,276 | 361 | 57.835% |
| Safety check, local terrain | 53.612% | 1,278 | 361 | 57.550% |
| Safety check, terrain + connectivity | 53.616% | 1,278 | 361 | 57.460% |
| Safety check, all signals | 53.614% | 1,276 | 361 | 57.684% |

The guarded all-signal step prevented 32 severe misses and introduced 8, with no new large losses. Overlap changed by +0.017 points (95% interval −0.006 to +0.040): +0.039 on E-District, +0.022 on Storm Point and −0.033 on World’s Edge. These are replays, including the 13 recent games, not new blind tests. The reduction in severe misses is worth checking prospectively.

## R5 risk, terrain and correction distance

**Keep Guarded Terrain 1 frozen for blind testing.** Learning how far to move gained a little average overlap, but increased severe misses. Extra terrain did not solve that trade-off.

First-pick ring overlap is intersection over union (IoU). A severe miss is below 20% IoU. A large loss means at least 20 percentage points behind Upgraded on the same reveal. These are distinct risks: only 57 historical games met both definitions. Backups never replace a first pick.

| Version | Historical IoU | Severe | Large losses | Recent IoU (13) |
|---|---:|---:|---:|---:|
| Spot Hybrid | 53.5973% | 1,300 | 361 | 57.568% |
| Guarded Terrain 1 | 53.6139% | 1,276 | 361 | 57.684% |
| Extra ground samples | 53.6085% | 1,276 | 361 | 57.698% |
| Boundary shapes | 53.6171% | 1,278 | 361 | 57.687% |
| Elevation | 53.6134% | 1,275 | 361 | 57.702% |
| All extra terrain | 53.6144% | 1,277 | 361 | 57.751% |
| Double the fixed step | 53.5310% | 1,266 | 361 | 57.185% |
| Adaptive distance | 53.6514% | 1,302 | 360 | 58.220% |
| Extra terrain + adaptive distance | 53.6601% | 1,305 | 360 | 58.217% |

Across the 11,860 historical games with a native Faxer V2 pick, first IoU was 51.264% for Faxer, 53.576% for Guarded Terrain 1 and 53.613% for adaptive distance. The 45 no-picks are excluded on both sides. On the 13 recent replays Faxer scored 52.988%.

### What warns of a bad pick?

The two alerts use the share of heat-map probability in the corresponding bad region, forecast disagreement, and ring geometry. We trained logistic models on held-out Spot Hybrid predictions from the other two maps and applied them to Guarded Terrain 1. This transfer is approximate.

- **Severe miss alert (estimated risk ≥20%):** 558 of 1,865 flagged games were severe (29.9%), versus 718 of 10,040 others (7.2%). It caught just 44% of severe misses. On the 13 recent replays all three warnings were false alarms and both severe misses went unflagged.
- **Large loss alert (estimated risk ≥10%):** caught 322 of 361 losses, but only 22.5% of the 1,434 warnings became large losses. Switching to Upgraded on every warning also gave up 461 wins of at least 20 points. Mean overlap fell to 52.970%, with 1,508 severe misses.
- Agreement with Upgraded rules out a big relative loss when the two predicted disks overlap by more than 80%. It does not rule out both being wrong: 994 severe misses occurred in those 9,122 games.

### Did better terrain or variable distance help?

We sampled 16 directions at eight distances around the first pick. Static XYZ samples supported 97% of legal probes within roughly 6.5 m. Relative heights can mix floors and support is not proof of walkable ground. With the step held at 3% of R5 radius, the extra features together changed overlap by +0.0005 points (95% interval −0.011 to +0.012).

The distance model estimated overlap gains at 0%, 1.5%, 3%, 6%, 9% and 12% of radius, keeping the original spacing, containment and Upgraded checks. It gained 0.0375 points (95% interval +0.016 to +0.060) but introduced 29 severe misses and prevented only three. In 3,772 games it skipped a move V1 would make. Those skips alone accounted for 20 of the 26 additional severe misses.

**Exploratory follow-ups:** keeping V1 on severe warnings left 19 extra severe misses. Requiring the heat map to show no increase in severe risk brought the count to 1,275, but overlap fell to 53.601%. Neither passed both goals.

### Test design

We saved forecasts before grading. Direction and distance training used only intake games from the other two maps. For distance training, each donor map’s direction came from the other donor. The historical total is 11,905: 11,325 with complete openings plus 580 ending proxies without R1/R2, which kept the Spot pick for terrain and distance tests. Recent games were scored separately, not used to fit. The intervals use 5,000 paired resamples within maps with fixed models. These are repeated archive experiments, not new blind validation or a live model change.

## Should R5 stay or move?

**Keep Guarded Terrain V1 for the blind test.** The new model prevented one severe miss and introduced none, but it lost 0.018 percentage points of first-pick overlap. None of the stay rules improved average overlap without increasing severe misses.

We compared keeping the original Spot Hybrid center with taking V1’s fixed correction (3% of the R5 radius, about 1.5 m). The first estimate was how much overlap staying would gain. The second was whether staying would increase the risk of falling below 20% overlap. We stayed only for positive estimated gain and no estimated increase in risk. The backups never changed or counted toward the score.

| First pick | Historical overlap (11,905) | Severe misses | New / prevented vs V1 | Recent overlap (13) |
|---|---:|---:|---:|---:|
| Spot Hybrid | 53.5973% | 1,300 | 32 / 8 | 57.568% |
| Guarded Terrain V1 | 53.6139% | 1,276 | 0 / 0 | 57.684% |
| Adaptive distance | 53.6514% | 1,302 | 29 / 3 | 58.220% |
| Stay on estimated gain alone | 53.6344% | 1,298 | 24 / 2 | 58.083% |
| **Stay on gain and risk** | **53.5960%** | **1,275** | **0 / 1** | **57.684%** |
| Stay on gain and a geometric safety check | 53.5987% | 1,275 | 0 / 1 | 57.684% |

**Where the gain went.** The risk filter rejected 3,971 of the 4,743 proposed skips. That group included all 24 new severe misses but also averaged **+0.115 points** from staying. Among the 772 skips it allowed, staying helped 332 times and hurt 440, averaging **−0.277 points** per changed game. Overlap fell on each map, most on Storm Point. Both V1 and the new model had 361 large losses (at least 20 points behind Upgraded).

As a separate check, we allowed the learned rule to skip only when adaptive distance also chose to stay. That kept 307 of 3,772 skips and scored 53.6096% with 1,275 severe misses. Applying the same veto while keeping adaptive distance’s other moves scored 53.6020% with 1,281 severe misses.

On the 11,860 historical games with native Faxer V2 picks, the new model scored 53.557%, V1 53.576% and Faxer 51.264%. On the 13 recent replays, the filter rejected all five suggested skips. It repeated V1 exactly, including both severe misses. Those are not new blind tests.

### How we tested the decision

For each held-out map, both models trained on intake games from the other two maps. Each training game’s proposed direction came from the opposite donor map. Features included direction strength, alternative picks, ring geometry and heat-map mass near the severe boundary. Training softened that boundary over four overlap points; grading used the measured circles and a strict cutoff below 20% intersection over union. The geometry comparison used equal-radius containment only to decide, never to grade.

We saved decisions before scoring. A skip required a legal V1 move and both options above 80% overlap with Upgraded. The 580 ending proxies missing the opening rings kept the original pick. On the other 11,325 historical games, the new rule scored 53.6331% versus 53.6520% for V1. Across all history the paired difference was −0.0179 points (approximate 95% interval −0.0262 to −0.0097, 5,000 within-map resamples with models fixed). This repeated archive study does not account for model selection across experiments. The live predictor and blind-test challenger are unchanged.

## R5 candidate selection V1

**The ranking narrows the search, but the first pick is riskier.** Selection V1 put an 80% match in its first three 1,580 more times than Guarded V1 across 11,905 historical games. Its first pick also fell below 20% overlap 930 more times. Keep Guarded V1 frozen for blind tests.

First IoU is the mean intersection over union of pick one with the measured R5. Top *k* counts a match once if any of the first *k* predictions reached **at least 80% IoU**. Severe means the first pick scored below 20%. Guarded has only three picks. No backup substitutes for the first pick.

### Historical R5 results · 11,905 games

| Ranking | First IoU | Top 1 | Top 3 | Top 5 | Top 10 | Severe |
|---|---:|---:|---:|---:|---:|---:|
| Guarded V1 | 53.61% | 16.56% | 26.51% | — | — | 1,276 |
| **Selection V1** | 51.30% | 19.19% | 39.78% | 51.17% | 66.77% | 2,206 |
| Raw hit ranking | 51.30% | 19.19% | 36.29% | 46.59% | 61.50% | 2,206 |
| Rank by expected overlap | 52.62% | 15.21% | 30.46% | 40.20% | 56.43% | 1,576 |
| Rank by heat alone | 50.28% | 20.52% | 40.29% | 51.42% | 66.97% | 2,456 |
| Selection, 30 m spacing | 51.30% | 19.19% | 30.93% | 49.47% | 66.66% | 2,206 |

- **Where the 80% circles landed:** 2,284 at rank 1; 2,452 first appeared at ranks 2–3; 1,356 at 4–5; 1,857 at 6–10; 3,955 after 10. One game had no qualifying circle. Among games with a hit, the median first hit was rank 5.
- **Coverage versus prediction:** If we knew the answer, the best of all 129 would average 91.05% IoU. The best of Selection V1’s top ten would average 79.74%. Neither is a first-pick score. For comparison, ten distinct uniformly random grid choices would contain an 80% circle in 18.95% of games on average, computed from each game’s count of qualifying candidates.
- **Trade-off:** Against Guarded, Selection V1 gained 1,060 first-pick hits and lost 748. It introduced 1,052 severe misses and prevented 122. In 814 of its 2,206 severe misses, ranks 2–10 already contained an 80% option. Its top three beat Guarded on hit rate on all three maps, but its first pick lost mean IoU on all three.
- **Spacing matters:** Favoring less redundant backups added 416 top-three hits over raw ranking. Guarded’s backups must be 30 m apart from each other and the first pick. Applying that same constraint to Selection’s first three reduced its lead from 1,580 to 526 games. The heat-only ranking produced slightly more hits than the trained selector, but also 250 more severe misses.

### Recent R5 replays · 13 games

| Ranking | First IoU | Top 1 | Top 3 | Top 5 | Top 10 | Severe |
|---|---:|---:|---:|---:|---:|---:|
| Guarded V1 | 57.68% | 3/13 | 6/13 | — | — | 2 |
| **Selection V1** | 54.27% | 4/13 | 6/13 | 7/13 | 10/13 | 2 |
| Raw hit ranking | 54.27% | 4/13 | 7/13 | 8/13 | 10/13 | 2 |
| Rank by expected overlap | 60.72% | 6/13 | 7/13 | 8/13 | 10/13 | 2 |
| Rank by heat alone | 58.00% | 5/13 | 6/13 | 7/13 | 10/13 | 3 |
| Selection, 30 m spacing | 54.27% | 4/13 | 7/13 | 8/13 | 10/13 | 2 |

This is the existing replay set, not a new blind test. Ranking by expected overlap led on these 13 games but trailed Guarded on the larger archive. Selection V1 had an 80% option in all 13 pools; six appeared first at ranks 2–10 and three after rank 10.

### How the ranker works

We fixed the same 129 circles before each reveal: the R4 center plus 32 compass directions at four distances, all with radius R4/2. A boosted classifier ranked candidates by estimated chance of reaching 80% IoU. After pick one, we discounted candidates whose possible 80% hits overlapped those of earlier choices, through rank ten. The raw control skips that discount. A separate regressor estimated mean IoU. The heat control ranked by forecast mass inside each candidate’s 80% hit region, using the same backup discount.

The rankers used 43 features including earlier ring movement, terrain, historical ending support from the frozen hybrid heat map and agreement with existing forecasts. For each map, the rankers trained only on intake matches from the other two maps. The upstream map-specific forecasts retained their original exclusions. The 580 ending proxies without R1–R2 had zero opening motion features. On the other 11,325 historical games, first IoU was 51.33% versus 53.65% for Guarded. All rankings were saved before grading.

Historical paired differences in percentage points (approximate 95% intervals): first IoU −2.31 [−2.61, −2.00], top-one hit rate +2.62 [+1.91, +3.31], top-three hit rate +13.27 [+12.27, +14.26]. These use 5,000 within-map resamples with models fixed. They do not account for repeated research on this archive. No live predictor changes.

## R5 selection V1.1

**Reranking the same ten circles improved the average first pick but did not find more 80% first picks.** Across 11,905 historical games, V1.1 gained 1.45 percentage points of first-pick overlap over Selection V1 and had 515 fewer severe misses. Guarded V1 still led on mean overlap and fewest severe misses. The heat map had more 80% hits at all three cutoffs than the main reranker.

First IoU is average intersection over union of the first pick with the measured R5. Top *k* counts games with at least one circle at **80% IoU or higher** in the first *k*. Severe means first IoU below 20%. Guarded returns three circles. The original heat map ranks all 129; the restricted heat comparison reorders only Selection V1’s finalists.

### Reranking results · 11,905 historical games

| Ranking | First IoU | Top 1 | Top 3 | Top 5 | Severe |
|---|---:|---:|---:|---:|---:|
| **Selection V1.1** | 52.76% | 18.60% | 40.09% | 50.90% | 1,691 |
| Selection V1 | 51.30% | 19.19% | 39.78% | 51.17% | 2,206 |
| Guarded V1 | 53.61% | 16.56% | 26.51% | — | 1,276 |
| Heat map (129) | 50.28% | 20.52% | 40.29% | 51.42% | 2,456 |
| Heat map (same ten) | 50.31% | 20.60% | 40.34% | 51.17% | 2,458 |
| V1.1 hit-only | 51.06% | 20.69% | 40.53% | 51.04% | 2,310 |
| V1.1 overlap and risk only | 52.76% | 16.35% | 39.61% | 50.66% | 1,532 |

- **Misses:** V1.1 changed the first circle 6,067 times. It rescued 695 severe misses and introduced 180. Games crossing that threshold accounted for +0.88 of the +1.45 points of average overlap. Mean overlap rose on all three maps: +1.89 on E-District, +1.04 on Storm Point and +1.56 on World’s Edge.
- **Selection:** V1.1 promoted 595 new 80% hits to first place but displaced 665. The net changes were −70 games at rank one, +37 in the top three and −32 in the top five. Both rankings contained exactly the same ten circles in every game, including 7,949 historical games with at least one 80% option. In 5,735 of those, V1.1 still missed it at rank one.
- **Trade-off:** Ranking purely for hits raised first hits to 20.69%, just above heat’s 20.52%, but added 619 severe misses versus the main V1.1. Ranking solely for overlap and risk yielded nearly the same mean as V1.1 with 159 fewer severe misses, but fewer 80% first hits.

### Reranking results · 13 recent replays

| Ranking | First IoU | Top 1 | Top 3 | Top 5 | Severe |
|---|---:|---:|---:|---:|---:|
| **Selection V1.1** | 56.17% | 4/13 | 6/13 | 8/13 | 2 |
| Selection V1 | 54.27% | 4/13 | 6/13 | 7/13 | 2 |
| Guarded V1 | 57.68% | 3/13 | 6/13 | — | 2 |
| Heat map (129) | 58.00% | 5/13 | 6/13 | 7/13 | 3 |
| Heat map (same ten) | 58.00% | 5/13 | 6/13 | 7/13 | 3 |
| V1.1 hit-only | 58.74% | 5/13 | 6/13 | 8/13 | 2 |
| V1.1 overlap and risk only | 59.67% | 5/13 | 7/13 | 7/13 | 1 |

V1.1 changed three first picks and improved overlap on all three without changing which first picks reached 80%. One additional game had an 80% match in the top five. These 13 previously studied replays are not new blind tests.

### Isolating the effect of ranking

We froze Selection V1’s ten finalists per game before grading. The second stage compared each candidate with its nine rivals and V1’s original favorite, using earlier motion, terrain, model agreement, heat, scores and spacing. One model estimated relative IoU with a 0.15 penalty for a severe miss. The other estimated the chance of reaching 80%. We averaged that estimate with local heat support. The first pick maximized the relative score plus half the blended hit estimate. Backups used the blended hit score, discounting redundant coverage among the same ten.

For each test map, we rebuilt training lists on the other two maps’ intake games only. Each donor map’s list came from a first stage fitted on the opposite donor map. Upstream heat retained the original map-specific exclusions. The test lists matched the frozen V1 receipt exactly. Excluding 580 ending proxies without R1/R2, V1.1 averaged 52.78% versus 51.33% for V1.

Paired differences versus Selection V1 in percentage points (approximate 95% intervals): first IoU +1.45 [+1.16, +1.75], top one −0.59 [−1.18, 0.00], top three +0.31 [−0.22, +0.83], top five −0.27 [−0.72, +0.19]. These are 5,000 within-map resamples with fixed models, not a correction for repeated archive testing. The live predictor and blind-test locks are unchanged.

## R5 selection V1.2

**Switching between the two V1.1 rankings did not improve the overall result.** Of 11,905 historical games, the two selectors disagreed on 5,931 first picks. V1.2 chose the hit-only ranking 174 times. It gained 23 first-pick hits and lost 22, introduced six severe misses and prevented five. Average first-pick overlap fell 0.033 percentage points versus balanced V1.1.

First IoU is the mean intersection over union of pick one with the measured R5. Top *k* counts each game once if any of the first *k* circles reached **at least 80% overlap**. Severe means the first pick scored below 20%. Guarded only has three picks.

### Switch results · 11,905 historical games

| Ranking | First IoU | Top 1 | Top 3 | Top 5 | Severe |
|---|---:|---:|---:|---:|---:|
| **Selection V1.2** | 52.722% | 18.61% | 40.13% | 50.86% | 1,692 |
| Balanced V1.1 | 52.755% | 18.60% | 40.09% | 50.90% | 1,691 |
| Hit-only V1.1 | 51.058% | 20.69% | 40.53% | 51.04% | 2,310 |
| Selection V1 | 51.304% | 19.19% | 39.78% | 51.17% | 2,206 |
| Guarded V1 | 53.614% | 16.56% | 26.51% | — | 1,276 |
| Heat map (129) | 50.280% | 20.52% | 40.29% | 51.42% | 2,456 |
| Switch without risk check | 52.683% | 18.71% | 40.06% | 50.86% | 1,718 |
| Switch without overlap check | 52.730% | 18.86% | 40.14% | 50.88% | 1,690 |
| Switch on predicted hit gain alone | 51.663% | 20.78% | 40.51% | 51.09% | 2,180 |

**Where the decision went wrong.** The model estimated a 1.32-point overlap gain on the 174 switches. It actually lost 2.24 points on those games (75 better, 97 worse and two ties). It predicted lower risk, but the severe count rose by one. Across all history, the net change was one extra game at top one, four extra at top three and five fewer at top five.

Removing only the overlap check allowed 228 more switches. Compared with keeping the balanced list on those 228 games, those extra changes gained 30 net first-pick hits and prevented two net severe misses. Across all 402 switches in this variant, that left 31 more hits, one fewer severe miss and 0.025 points lower overall IoU than balanced. The aggregate hides differences: severe misses rose by five on Storm Point. Removing both checks gained 260 net first hits but added 489 net severe misses. These are exploratory comparisons, not reasons to change the live pick.

### Switch results · 13 recent replays

| Ranking | First IoU | Top 1 | Top 3 | Top 5 | Severe |
|---|---:|---:|---:|---:|---:|
| **Selection V1.2** | 56.168% | 4/13 | 6/13 | 8/13 | 2 |
| Balanced V1.1 | 56.168% | 4/13 | 6/13 | 8/13 | 2 |
| Hit-only V1.1 | 58.741% | 5/13 | 6/13 | 8/13 | 2 |
| Selection V1 | 54.271% | 4/13 | 6/13 | 7/13 | 2 |
| Guarded V1 | 57.684% | 3/13 | 6/13 | — | 2 |
| Heat map (129) | 58.001% | 5/13 | 6/13 | 7/13 | 3 |
| Switch without risk check | 56.168% | 4/13 | 6/13 | 8/13 | 2 |
| Switch without overlap check | 56.168% | 4/13 | 6/13 | 8/13 | 2 |
| Switch on predicted hit gain alone | 58.136% | 4/13 | 6/13 | 8/13 | 2 |

The experts disagreed five times. V1.2 kept the balanced ranking every time. This tie provides no evidence about whether switching helps on new matches. These are previously scored replays, not new blind games.

### How the switch was tested

V1.2 chooses one entire V1.1 list. It cannot change a circle or add a candidate. The top ten therefore still included an 80% hit in 7,949 historical games and 10 recent games. A regularized linear model estimated changes in first-pick IoU, 80% hits and severe misses from switching. It used pre-reveal differences in model scores, heat, terrain, candidate separation and agreement. The primary rule required a positive estimated hit-rate gain, no predicted decrease in overlap and no predicted increase in severe misses. Agreements kept the balanced order.

We excluded each evaluation map from switch training and both lower-level training stages. Each training map’s proxy rankings came from the opposite donor map only, using two internal groups of original folds with near-neighbor exclusions to train the second stage. Those single-map proxies are not identical to the two-map experts used for evaluation. The original upstream heat retained its map-specific exclusions. We reproduced the frozen rankings before scoring; the 13 recent outcomes never entered training.

Versus balanced V1.1, the approximate 95% paired intervals in percentage points were [−0.076, +0.008] for first IoU, [−0.101, +0.118] for top one, [−0.034, +0.109] for top three and [−0.092, +0.008] for top five. All include zero. These use 5,000 within-map resamples with fitted models fixed. They do not adjust for repeated research on this archive. The live predictor and blind-test locks remain unchanged.

## R5 selection V1.3

**Pairwise ranking helped the backups, not the first pick.** Against balanced V1.1, V1.3 found an 80% hit in the first five on 130 more historical games, with 44 fewer severe first-pick misses. It lost 16 first-pick hits and changed average first-pick overlap by only −0.001 percentage points. The live predictor and blind-test locks are unchanged.

First IoU is the mean overlap of pick one with the measured R5, using intersection over union. Top *k* counts a game once when any of the first *k* circles reaches at least 80% IoU. Severe means pick one scored below 20%. Guarded returns three circles. Heat (129) selects from the original grid; heat (same ten) only reorders the V1 shortlist.

### Pairwise results · 11,905 historical games

| Ranking | First IoU | Top 1 | Top 3 | Top 5 | Severe |
|---|---:|---:|---:|---:|---:|
| **Selection V1.3** | 52.754% | 18.46% | 40.24% | 51.99% | 1,647 |
| Pairwise only | 49.243% | 19.82% | 39.82% | 52.53% | 2,574 |
| Selection V1.2 | 52.722% | 18.61% | 40.13% | 50.86% | 1,692 |
| Balanced V1.1 | 52.755% | 18.60% | 40.09% | 50.90% | 1,691 |
| Hit-only V1.1 | 51.058% | 20.69% | 40.53% | 51.04% | 2,310 |
| Selection V1 | 51.304% | 19.19% | 39.78% | 51.17% | 2,206 |
| Guarded V1 | 53.614% | 16.56% | 26.51% | — | 1,276 |
| Heat map (129) | 50.280% | 20.52% | 40.29% | 51.42% | 2,456 |
| Heat map (same ten) | 50.313% | 20.60% | 40.34% | 51.17% | 2,458 |

**Where the gain came from.** Top five gained 363 games and lost 233. Of the net 130, 116 came from games where the first pick stayed the same. Even among the 7,558 games with the same three opening candidates in any order, changing picks four and five accounted for 83 net hits. Those are descriptive counts, not a separate test of locking the first three. Top five improved on all three maps: +62 games on E-District, +41 on Storm Point and +27 on World’s Edge. Excluding the 580 external proxies, top five improved by 133 games out of 11,325.

**Why the first pick is still difficult.** The ten candidates contained a hit in 7,949 games (66.77%). In 5,016 of them, neither balanced nor hit-only V1.1 put a hit first. V1.3 recovered 41 of those as first picks. Across all 910 first-pick changes versus balanced, it gained 74 hits and lost 90. It avoided 65 severe misses and introduced 21. Ranking by the pairwise model alone recovered 356 of the 5,016, but dropped mean IoU by 3.51 points and added 883 net severe misses versus balanced.

### Pairwise results · 13 recent replays

| Ranking | First IoU | Top 1 | Top 3 | Top 5 | Severe |
|---|---:|---:|---:|---:|---:|
| **Selection V1.3** | 55.372% | 4/13 | 6/13 | 8/13 | 2 |
| Pairwise only | 52.161% | 4/13 | 6/13 | 7/13 | 3 |
| Selection V1.2 | 56.168% | 4/13 | 6/13 | 8/13 | 2 |
| Balanced V1.1 | 56.168% | 4/13 | 6/13 | 8/13 | 2 |
| Hit-only V1.1 | 58.741% | 5/13 | 6/13 | 8/13 | 2 |
| Selection V1 | 54.271% | 4/13 | 6/13 | 7/13 | 2 |
| Guarded V1 | 57.684% | 3/13 | 6/13 | — | 2 |
| Heat map (129) | 58.001% | 5/13 | 6/13 | 7/13 | 3 |
| Heat map (same ten) | 58.001% | 5/13 | 6/13 | 7/13 | 3 |

V1.3 changed one first pick versus balanced. Its overlap fell, without crossing the 80% or 20% thresholds. Top-ten coverage was still 10/13. These outcomes were not used to train the selector, but the replays have been evaluated repeatedly. They are not new blind tests.

### How we compared candidates

Each training comparison paired an 80% hit with a miss in the same shortlist. We showed both orders and doubled the weight for pairs containing either earlier favorite, whether it won or lost. Each qualifying game had equal total weight. Games without a hit–miss contrast gave no direct signal to this model. The features compared heat at several scales, movement, estimated terrain clearance, earlier rankings and model agreement.

For each forecast we scored all 45 pairs in both directions and combined their margins into relative weights. These are not calibrated hit probabilities. V1.3 used an equal blend of this signal (scaled to match the original total) and V1.1’s hit score, kept the V1.1 overlap and severe-miss term for pick one, and discounted redundant backup coverage. The pairwise-only comparison dropped the older scores from the final ranking rule. Both versions only permuted V1’s ten candidates.

We trained the selector for each map on main-collection games from the other two maps. For training examples on one donor, we rebuilt earlier selectors on the opposite donor only, keeping the internal near-neighbor exclusions. These proxies differ from the two-map selectors used for evaluation. The underlying heat still uses map-specific history with exclusions. We verified the original rankings and saved the new orders before grading.

Compared with balanced V1.1, approximate 95% paired intervals in percentage points were [−0.094, +0.092] for mean first IoU, [−0.353, +0.084] for top one, [−0.235, +0.529] for top three and [+0.689, +1.487] for top five. Only the top-five interval excludes zero. These use 5,000 within-map resamples with fitted models fixed, without adjustment for repeated studies of the same archive.

## R5 selection V1.4

**Agreement identified stronger calls. Reranking disagreements did not improve average overlap.** Compared with V1.3 on 11,905 historical games, V1.4 gained 35 net first-pick hits, lost 31 top-three and 57 top-five hits, and added 36 net severe misses. The 13 recent replays had no first-pick changes. The live predictor and blind-test locks are unchanged.

### What agreement tells us

Agreement means the balanced V1.3 and pairwise-only rankings chose the same first candidate ID before the reveal. V1.4 kept the complete V1.3 order on those games. On disagreements it rescored the existing ten circles. Both rankings share inputs, so agreement is a confidence signal, not independent confirmation.

| V1.4 subset | Games | First IoU | Top 1 | Top 3 | Top 5 | Severe |
|---|---:|---:|---:|---:|---:|---:|
| Historical · agree | 4,600 | 59.13% | 28.63% | 50.52% | 62.24% | 505 |
| Historical · disagree | 7,305 | 48.72% | 12.54% | 33.33% | 44.76% | 1,178 |
| Recent · agree | 6 | 73.67% | 3/6 | 3/6 | 4/6 | 0 |
| Recent · disagree | 7 | 39.68% | 1/7 | 3/7 | 4/7 | 2 |

The split was already present with V1.3: 59.13% versus 48.74%. The ten contained an 80% hit in 75.61% of agreements but only 61.20% of disagreements. This means that part of the challenge is what makes the shortlist, not just which finalist gets promoted.

First IoU is the mean intersection over union of the first pick with the measured R5. Top *k* counts a game once when any of the first *k* circles reaches at least 80% IoU. Severe means first IoU below 20%. A dash means that many predictions were not available.

### Agreement results · 11,905 historical games

| Ranking | First IoU | Top 1 | Top 3 | Top 5 | Severe |
|---|---:|---:|---:|---:|---:|
| **Selection V1.4** | 52.741% | 18.76% | 39.97% | 51.52% | 1,683 |
| Always rerank | 52.700% | 18.51% | 39.91% | 51.23% | 1,683 |
| No added votes | 52.744% | 18.78% | 39.97% | 51.61% | 1,681 |
| Selection V1.3 | 52.754% | 18.46% | 40.24% | 51.99% | 1,647 |
| Pairwise only | 49.243% | 19.82% | 39.82% | 52.53% | 2,574 |
| Selection V1.2 | 52.722% | 18.61% | 40.13% | 50.86% | 1,692 |
| Balanced V1.1 | 52.755% | 18.60% | 40.09% | 50.90% | 1,691 |
| Hit-only V1.1 | 51.058% | 20.69% | 40.53% | 51.04% | 2,310 |
| Selection V1 | 51.304% | 19.19% | 39.78% | 51.17% | 2,206 |
| Guarded V1 | 53.614% | 16.56% | 26.51% | — | 1,276 |
| Heat map (129) | 50.280% | 20.52% | 40.29% | 51.42% | 2,456 |
| Heat map (same ten) | 50.313% | 20.60% | 40.34% | 51.17% | 2,458 |
| Upgraded | 52.627% | 18.35% | — | — | 1,772 |

**What changed.** Of 991 changed first picks versus V1.3, 104 turned a miss into a hit and 69 lost a hit. The new order introduced 69 severe misses and avoided 33. Top-five losses were mostly about the backups: 45 of the 57 net losses came from games where pick one did not change. Each map gained first hits but lost top-three and top-five coverage. Excluding the 580 external ending proxies still yielded 35 additional first hits and 52 fewer top-five hits.

**Does the confidence rule help?** Compared to always reranking, protecting agreements saved 29 net first hits and 34 top-five hits. But keeping the same rule and training without the added vote features gave three more first hits, 11 more top-five hits and two fewer severe misses than V1.4. There is no clear benefit from the extra vote features. The original V1.3 remains the stronger choice for top-five coverage and severe misses.

### Agreement results · 13 recent replays

| Ranking | First IoU | Top 1 | Top 3 | Top 5 | Severe |
|---|---:|---:|---:|---:|---:|
| **Selection V1.4** | 55.372% | 4/13 | 6/13 | 8/13 | 2 |
| Always rerank | 55.372% | 4/13 | 6/13 | 8/13 | 2 |
| No added votes | 55.372% | 4/13 | 6/13 | 8/13 | 2 |
| Selection V1.3 | 55.372% | 4/13 | 6/13 | 8/13 | 2 |
| Pairwise only | 52.161% | 4/13 | 6/13 | 7/13 | 3 |
| Selection V1.2 | 56.168% | 4/13 | 6/13 | 8/13 | 2 |
| Balanced V1.1 | 56.168% | 4/13 | 6/13 | 8/13 | 2 |
| Hit-only V1.1 | 58.741% | 5/13 | 6/13 | 8/13 | 2 |
| Selection V1 | 54.271% | 4/13 | 6/13 | 7/13 | 2 |
| Guarded V1 | 57.684% | 3/13 | 6/13 | — | 2 |
| Heat map (129) | 58.001% | 5/13 | 6/13 | 7/13 | 3 |
| Heat map (same ten) | 58.001% | 5/13 | 6/13 | 7/13 | 3 |
| Upgraded | 61.336% | 3/13 | — | — | 2 |

All 13 first picks matched V1.3. Top-ten coverage was still 10/13. These outcomes did not train the selector, but we have studied the replays repeatedly. The sample is too small to establish how large the confidence split will be on new games.

### Paired comparison with Faxer V2

The archived local Faxer V2 returned three picks in 11,860 historical games. We excluded the 45 no-calls from both sides. These figures measure circle overlap, not center distance. Some underlying heat information is shared.

| Same games | First IoU | Top 1 | Top 3 | Severe |
|---|---:|---:|---:|---:|
| V1.4 · historical | 52.71% | 18.70% | 39.89% | 1,683 |
| Faxer V2 · historical | 51.26% | 17.50% | 28.78% | 2,152 |
| V1.4 · recent | 55.37% | 4/13 | 6/13 | 2 |
| Faxer V2 · recent | 52.99% | 5/13 | 7/13 | 4 |

### How we tested agreement

We blended V1.3 scores equally with a new model for expected overlap adjusted for severe misses and the chance of an 80% hit. The new model used pre-reveal heat, terrain, motion and earlier scores, plus explicit ranks, vote counts and distances to the favorites of six related scoring rules. Backups still discounted redundant coverage. “No added votes” kept the same agreement rule and raw evidence but omitted the explicit support features. “Always rerank” used the full model even on agreements.

We trained on the two other maps’ main-collection outcomes for each target map. On each donor map, proxy rankings came from the opposite donor alone. Within the proxy training, we separated groups of folds and excluded close matches at each split. The earlier heat bank retained its own map-specific historical exclusions. These proxies differ from the full two-donor selectors. We verified V1.3 rankings and the ten original candidates before scoring the saved predictions. All recent rankings and agreement flags were reproduced from R1–R4.

Versus V1.3, approximate 95% paired intervals in percentage points were [−0.111, +0.087] for mean first IoU, [+0.084, +0.512] for top one, [−0.554, +0.034] for top three and [−0.773, −0.176] for top five. These are 5,000 within-map resamples with fixed models, not adjusted for repeated research on the archive.

## R5 selection V1.5

**Reopening all 129 candidates helped avoid severe misses, but fewer first picks reached 80%.** Compared with V1.4 across 11,905 historical games, mean first overlap gained 0.157 percentage points. V1.5 prevented 271 severe misses and introduced 18. First-pick hits fell by 55 games, while top-three, top-five and top-ten hits increased by 32, 102 and 205 respectively.

### What did the wider pool actually contribute?

We kept all 4,600 historical agreements untouched. On the other 7,305 games V1.5 rescored every candidate on the original grid. A control applied the exact same scoring and backup rules to V1.4’s ten candidates only. Compared with that control, expanding the pool:

- Increased first overlap by 0.109 percentage points and prevented 187 net severe misses.
- Lost 33 first hits and 15 top-three hits. Only three of the 102 net top-five gains over V1.4 came from expansion; the other 99 were already present with the new scoring on the old ten.
- Found a top-ten hit in 402 games the old ten missed, while losing 197 that the old ten covered. Of the 402 recovered games, 26 hit on pick one, 31 by pick three, 59 by pick five and **343 only at picks six through ten**.

V1.5 changed 1,942 first picks relative to V1.4. In 1,331 cases it promoted a candidate from outside the old ten. In those games alone, it prevented 224 severe misses, introduced 12 and lost 37 net first hits. The larger pool helped most as protection from bad misses.

### Expanded pool · 11,905 historical games

First IoU is the mean intersection over union of the first pick with the measured R5. Top *k* counts each game once if any of the first *k* predictions reaches at least 80% IoU. Severe means first IoU below 20%. Dashes indicate unavailable predictions.

| Ranking | First IoU | Top 1 | Top 3 | Top 5 | Top 10 | Severe |
|---|---:|---:|---:|---:|---:|---:|
| **Selection V1.5** | 52.898% | 18.29% | 40.24% | 52.37% | 68.49% | 1,430 |
| Same rule, old ten | 52.789% | 18.57% | 40.37% | 52.35% | 66.77% | 1,617 |
| Keep V1.4 first | 52.741% | 18.76% | 40.41% | 52.45% | 68.53% | 1,683 |
| No risk protection | 52.890% | 19.09% | 40.44% | 52.22% | 68.41% | 1,751 |
| Selection V1.4 | 52.741% | 18.76% | 39.97% | 51.52% | 66.77% | 1,683 |
| Selection V1.3 | 52.754% | 18.46% | 40.24% | 51.99% | 66.77% | 1,647 |
| V1.3 pairwise only | 49.243% | 19.82% | 39.82% | 52.53% | 66.77% | 2,574 |
| Selection V1.2 | 52.722% | 18.61% | 40.13% | 50.86% | 66.77% | 1,692 |
| Balanced V1.1 | 52.755% | 18.60% | 40.09% | 50.90% | 66.77% | 1,691 |
| Hit-only V1.1 | 51.058% | 20.69% | 40.53% | 51.04% | 66.77% | 2,310 |
| Selection V1 | 51.304% | 19.19% | 39.78% | 51.17% | 66.77% | 2,206 |
| Guarded V1 | 53.614% | 16.56% | 26.51% | — | — | 1,276 |
| Heat map (129) | 50.280% | 20.52% | 40.29% | 51.42% | 66.97% | 2,456 |
| Heat map (same ten) | 50.313% | 20.60% | 40.34% | 51.17% | 66.77% | 2,458 |
| Upgraded | 52.627% | 18.35% | — | — | — | 1,772 |

All three maps gained mean overlap and top-five coverage and lost first-pick hits. Net severe misses fell by 115 on Storm Point, 75 on World’s Edge and 63 on E-District. Excluding the 580 external proxies, mean overlap gained 0.144 points with 237 fewer severe misses and 55 fewer first hits.

### Expanded pool · 13 recent replays

| Ranking | First IoU | Top 1 | Top 3 | Top 5 | Top 10 | Severe |
|---|---:|---:|---:|---:|---:|---:|
| **Selection V1.5** | 60.117% | 5/13 | 6/13 | 8/13 | 10/13 | 1 |
| Same rule, old ten | 60.117% | 5/13 | 6/13 | 8/13 | 10/13 | 1 |
| Keep V1.4 first | 55.372% | 4/13 | 6/13 | 8/13 | 10/13 | 2 |
| No risk protection | 60.117% | 5/13 | 6/13 | 8/13 | 10/13 | 1 |
| Selection V1.4 | 55.372% | 4/13 | 6/13 | 8/13 | 10/13 | 2 |
| Selection V1.3 | 55.372% | 4/13 | 6/13 | 8/13 | 10/13 | 2 |
| V1.3 pairwise only | 52.161% | 4/13 | 6/13 | 7/13 | 10/13 | 3 |
| Selection V1.2 | 56.168% | 4/13 | 6/13 | 8/13 | 10/13 | 2 |
| Balanced V1.1 | 56.168% | 4/13 | 6/13 | 8/13 | 10/13 | 2 |
| Hit-only V1.1 | 58.741% | 5/13 | 6/13 | 8/13 | 10/13 | 2 |
| Selection V1 | 54.271% | 4/13 | 6/13 | 7/13 | 10/13 | 2 |
| Guarded V1 | 57.684% | 3/13 | 6/13 | — | — | 2 |
| Heat map (129) | 58.001% | 5/13 | 6/13 | 7/13 | 10/13 | 3 |
| Heat map (same ten) | 58.001% | 5/13 | 6/13 | 7/13 | 10/13 | 3 |
| Upgraded | 61.336% | 3/13 | — | — | — | 2 |

Six agreements were preserved. Of the seven disagreements, just one changed first pick, from 19.58% to 81.27% overlap on E-District. The old-ten control also selected it. The 4.75-point gain over V1.4 therefore does not demonstrate a benefit from expansion. These previously studied replays were excluded from selector training and are not prospective blind tests.

### Paired comparison with Faxer V2

Native Faxer V2 returned three picks in the local replay. The 45 historical no-calls are excluded on both sides. The models share some heat information. All scores use IoU, not distance to center.

| Same games | First IoU | Top 1 | Top 3 | Severe |
|---|---:|---:|---:|---:|
| V1.5 · 11,860 historical | 52.87% | 18.24% | 40.16% | 1,430 |
| Faxer V2 · 11,860 historical | 51.26% | 17.50% | 28.78% | 2,152 |
| V1.5 · 13 recent | 60.12% | 5/13 | 6/13 | 1 |
| Faxer V2 · 13 recent | 52.99% | 5/13 | 7/13 | 4 |

### How we tested the wider pool

V1.5 only reopens the grid where the two V1.3 first picks disagree, using the saved V1.4 agreement flag. It generates a new list of ten from all 129 legal centers without moving any circles. First-pick scoring averages V1 forecasts and the hybrid heat map for expected overlap and hit probability. It combines a new severe-risk estimate with heat-based risk. Utility equals expected IoU plus 0.50 times hit probability minus 0.15 times severe risk. Replacing V1.4’s first pick requires more than 0.003 utility gain and no higher estimated risk. Each backup combines remaining uncovered heat with V1 hit likelihood discounted for redundant coverage.

“Keep V1.4 first” opens the grid only for backups. “No risk protection” ranks the primary by expected overlap plus the hit bonus, without the risk penalty, veto or minimum improvement. The new risk model trains on main-collection games from the other two maps only. Earlier forecasts and the map-specific heat bank retain their original exclusions. We saved the new rankings before grading, verified baseline scores, and reproduced all four orders from R1–R4 on all 13 recent games.

Against V1.4, approximate 95% paired intervals in percentage points were [+0.025, +0.284] for first IoU, [−0.714, −0.202] for top one, [−0.126, +0.664] for top three and [+0.437, +1.268] for top five. Against the same scoring on the old ten, first IoU was [+0.005, +0.212] and top five [−0.235, +0.277]. These 5,000 within-map resamples keep models fixed and do not adjust for repeated studies of this archive. The live predictor and blind-test locks are unchanged.

## R5 selection V1.6

**A simple heat-map rule made fewer swaps and gained more top-five hits than the trained model in this replay.** Both kept the first prediction and the same ten circles. The gain came from changing which backups a player would see first.

### Did the swaps help?

On 11,905 historical games, each hit means at least one circle among the first *k* reached 80% overlap (intersection over union) with the actual Ring 5. Gains and losses below are games versus V1.5, not counts of individual circles.

| Promotion rule | Swaps | Top 3 gained / lost | Net | Top 5 gained / lost | Net | Of 343 recovered into top 5 |
|---|---:|---:|---:|---:|---:|---:|
| V1.6 learned | 2,576 | 38 / 41 | −3 | 129 / 99 | +30 | 13 |
| Heat swap | 1,983 | 28 / 17 | +11 | 112 / 69 | +43 | 27 |
| Always swap | 7,305 | 55 / 76 | −21 | 342 / 335 | +7 | 40 |

The 343 are the games where V1.4 missed with all ten and V1.5 found a hit only at ranks 6–10. V1.6 brought one of those into the top three, versus three for each control. This subset is identifiable only after seeing the outcome. Forcing a swap recovered the most of those games, but it also displaced 335 existing top-five hits across the full archive.

**Why did the heat rule finish ahead?** It gained 17 fewer new hits than V1.6 but lost 30 fewer existing hits. When only the trained model proposed a swap (1,287 games), it added 64 top-five hits and lost 68. When only heat proposed a swap (694 games), it gained 41 and lost 31. Both proposed the exact same exchange in 623 games, gaining 17 net top-five hits. The rules proposed different swaps in another 666, where V1.6 gained 17 and heat gained 16. These are post-grade diagnostics, not new rules fitted to the replays.

| Historical map | Games | V1.6 net top 3 | V1.6 net top 5 | Heat net top 3 | Heat net top 5 |
|---|---:|---:|---:|---:|---:|
| E-District | 4,244 | −8 | +9 | +8 | +18 |
| Storm Point | 5,165 | +3 | +13 | +1 | +11 |
| World’s Edge | 2,496 | +2 | +8 | +2 | +14 |

Excluding the 580 external proxies, V1.6 gained 20 net top-five hits and heat gained 36. Of 1,919 games where V1.5 first reached 80% at ranks 6–10, 615 were on agreement lists that this test never changed.

### Promotion test · 11,905 historical games

First IoU is the average overlap of pick one, not the best pick after the fact. Severe means first overlap below 20%. Dashes mean that depth was not available.

| Ranking | First IoU | Top 1 | Top 3 | Top 5 | Top 10 | Severe |
|---|---:|---:|---:|---:|---:|---:|
| **Selection V1.6** | 52.898% | 18.29% | 40.22% | 52.62% | 68.49% | 1,430 |
| Always swap | 52.898% | 18.29% | 40.07% | 52.43% | 68.49% | 1,430 |
| Heat swap | 52.898% | 18.29% | 40.34% | 52.73% | 68.49% | 1,430 |
| Selection V1.5 | 52.898% | 18.29% | 40.24% | 52.37% | 68.49% | 1,430 |
| Selection V1.4 | 52.741% | 18.76% | 39.97% | 51.52% | 66.77% | 1,683 |
| Selection V1.3 | 52.754% | 18.46% | 40.24% | 51.99% | 66.77% | 1,647 |
| V1.3 pairwise only | 49.243% | 19.82% | 39.82% | 52.53% | 66.77% | 2,574 |
| Selection V1.2 | 52.722% | 18.61% | 40.13% | 50.86% | 66.77% | 1,692 |
| Balanced V1.1 | 52.755% | 18.60% | 40.09% | 50.90% | 66.77% | 1,691 |
| Hit-only V1.1 | 51.058% | 20.69% | 40.53% | 51.04% | 66.77% | 2,310 |
| Selection V1 | 51.304% | 19.19% | 39.78% | 51.17% | 66.77% | 2,206 |
| Guarded V1 | 53.614% | 16.56% | 26.51% | — | — | 1,276 |
| Heat map (129) | 50.280% | 20.52% | 40.29% | 51.42% | 66.97% | 2,456 |
| Heat map (same ten) | 50.313% | 20.60% | 40.34% | 51.17% | 66.77% | 2,458 |
| Upgraded | 52.627% | 18.35% | — | — | — | 1,772 |

### Promotion test · 13 recent replays

| Ranking | First IoU | Top 1 | Top 3 | Top 5 | Top 10 | Severe |
|---|---:|---:|---:|---:|---:|---:|
| **Selection V1.6** | 60.117% | 5/13 | 6/13 | 8/13 | 10/13 | 1 |
| Always swap | 60.117% | 5/13 | 6/13 | 7/13 | 10/13 | 1 |
| Heat swap | 60.117% | 5/13 | 6/13 | 8/13 | 10/13 | 1 |
| Selection V1.5 | 60.117% | 5/13 | 6/13 | 8/13 | 10/13 | 1 |
| Selection V1.4 | 55.372% | 4/13 | 6/13 | 8/13 | 10/13 | 2 |
| Selection V1.3 | 55.372% | 4/13 | 6/13 | 8/13 | 10/13 | 2 |
| V1.3 pairwise only | 52.161% | 4/13 | 6/13 | 7/13 | 10/13 | 3 |
| Selection V1.2 | 56.168% | 4/13 | 6/13 | 8/13 | 10/13 | 2 |
| Balanced V1.1 | 56.168% | 4/13 | 6/13 | 8/13 | 10/13 | 2 |
| Hit-only V1.1 | 58.741% | 5/13 | 6/13 | 8/13 | 10/13 | 2 |
| Selection V1 | 54.271% | 4/13 | 6/13 | 7/13 | 10/13 | 2 |
| Guarded V1 | 57.684% | 3/13 | 6/13 | — | — | 2 |
| Heat map (129) | 58.001% | 5/13 | 6/13 | 7/13 | 10/13 | 3 |
| Heat map (same ten) | 58.001% | 5/13 | 6/13 | 7/13 | 10/13 | 3 |
| Upgraded | 61.336% | 3/13 | — | — | — | 2 |

Both selective policies swapped three times. Neither gained or lost a hit at three or five. Forcing a swap on all seven disagreements lost one top-five hit. These replays are excluded from training but have been examined in prior experiments; they are not new blind tests.

### V1.6 compared with native Faxer V2

The paired comparison excludes 45 historical games where native Faxer V2 made no call. Both methods use some shared heat information. We score overlap, not center distance.

| Same games | First IoU | Top 1 | Top 3 | Severe |
|---|---:|---:|---:|---:|
| V1.6 · 11,860 historical | 52.87% | 18.24% | 40.13% | 1,430 |
| Faxer V2 · 11,860 historical | 51.26% | 17.50% | 28.78% | 2,152 |
| V1.6 · 13 recent | 60.12% | 5/13 | 6/13 | 1 |
| Faxer V2 · 13 recent | 52.99% | 5/13 | 7/13 | 4 |

### How V1.6 works

The 4,600 historical agreements stay fixed. On each disagreement, evaluate all 20 ways to exchange one pick at ranks 2–5 with one at ranks 6–10. For each depth, estimate how often a candidate would hit when all retained picks miss. The difference between the incoming and outgoing estimates is the predicted change. Swapping into fourth or fifth has zero effect on top three. V1.6 requires no predicted loss at either depth and more than 0.5 percentage points of predicted improvement averaged across both. This is a forecast threshold, not a guarantee.

The heat control applies that gate to the heat-map mass not already covered by retained circles, using the nominal R5 radius. The forced control takes the trained proposal even when it fails the gate. Both share V1.5’s ten candidates. Neither is a new standalone heat map.

For each target map, train the promotion classifier only on main-collection games from the other two maps. Construct proxy shortlists for each donor map using V1 forecasts trained on the opposite donor map, a heat-based risk estimate for the anchor and V1.5’s backup ordering. This avoids training on saved donor rankings that could depend on target-map labels. The proxies include all donor games and approximate the protected anchor. Evaluation uses exact V1.5 shortlists and only changes disagreements. Earlier heat and forecast exclusions still apply. We saved all rankings before grading and independently checked them against the actual circles.

Approximate 95% paired intervals in percentage points versus V1.5: V1.6 top three [−0.168, +0.118], top five [+0.008, +0.496]; heat swap top three [−0.017, +0.202], top five [+0.143, +0.580]. Heat minus learned at top five was +0.109 points [−0.168, +0.370], so the ranking between them is uncertain. These 5,000 within-map resamples hold the models fixed and do not account for repeated archive experiments. No change to the live predictor or blind-test locks.

## R5 selection V1.7

**Allowing backup swaps on first-pick agreements improved top-five coverage in the archive.** The heat rule gained 48 net hits over V1.6 heat (+0.403 percentage points), and the learned rule gained 31 over V1.6 learned (+0.260 points). Neither showed a clear improvement at three picks. No 80% hit changed on the 13 recent replays.

### Historical results · 11,905 games

Top *k* counts a game once when any of the first *k* predicted circles overlaps the actual R5 by at least 80% (intersection over union). First IoU is mean overlap of pick one; severe means first IoU below 20%. Each V1.7 rule is compared with its own V1.6 counterpart.

| Ranking | First IoU | Top 1 | Top 3 | Top 5 | Top 10 | Severe |
|---|---:|---:|---:|---:|---:|---:|
| V1.6 learned | 52.898% | 18.29% | 40.22% | 52.62% | 68.49% | 1,430 |
| V1.7 learned | 52.898% | 18.29% | 40.21% | 52.89% | 68.49% | 1,430 |
| V1.6 heat swap | 52.898% | 18.29% | 40.34% | 52.73% | 68.49% | 1,430 |
| V1.7 heat swap | 52.898% | 18.29% | 40.41% | 53.14% | 68.49% | 1,430 |

### What changed on the 4,600 agreements?

The two primary selectors agreed on pick one. V1.6 left those lists alone. V1.7 could move one candidate from ranks 6–10 into ranks 2–5. It left all 7,305 historical disagreement rankings unchanged. Both versions kept the same first pick and same ten candidates in every game.

| Rule | New swaps | Top 3 gained / lost | Net | Top 5 gained / lost | Net | Top 5 rate on agreements |
|---|---:|---:|---:|---:|---:|---:|
| Learned | 2,837 | 46 / 47 | −1 | 129 / 98 | +31 | 62.24% → 62.91% |
| Heat | 3,185 | 67 / 58 | +9 | 154 / 106 | +48 | 62.24% → 63.28% |

On **615** of the agreements V1.6 had an 80% hit only among ranks 6–10. Heat moved 154 (25.0%) of these into the first five, including 51 into the first three. The learned rule moved 129 (21.0%) into the first five, including 32 into the first three. These 615 games were identified after grading, not used to choose swaps. The net counts also account for games where an existing hit was displaced.

The largest contribution came from replacing **pick four**. That accounted for 35 of the heat rule’s 48 net top-five gains and 23 of the learned rule’s 31. Replacing pick three cost three net top-five hits for heat and five for learned. This breakdown describes the swaps the rules chose, not a separate test of a fourth-pick-only policy.

| Map | Games | Learned net top 3 | Learned net top 5 | Heat net top 3 | Heat net top 5 |
|---|---:|---:|---:|---:|---:|
| E-District | 4,244 | +4 | +19 | 0 | +28 |
| Storm Point | 5,165 | −7 | 0 | +3 | +12 |
| World’s Edge | 2,496 | +2 | +12 | +6 | +8 |

Excluding the 580 external proxies left 11,325 games. The top-five changes were +32 for the learned rule and +48 for heat.

### Recent results · 13 replays

| Ranking | First IoU | Top 1 | Top 3 | Top 5 | Top 10 | Severe |
|---|---:|---:|---:|---:|---:|---:|
| V1.6 learned | 60.117% | 5/13 | 6/13 | 8/13 | 10/13 | 1 |
| V1.7 learned | 60.117% | 5/13 | 6/13 | 8/13 | 10/13 | 1 |
| V1.6 heat swap | 60.117% | 5/13 | 6/13 | 8/13 | 10/13 | 1 |
| V1.7 heat swap | 60.117% | 5/13 | 6/13 | 8/13 | 10/13 | 1 |

Six games were agreements. Learned changed three of those lists and heat changed four. Neither recovered the two games with a hit only in ranks 6–10, and neither displaced an existing top-three or top-five hit. These are previously studied replays, not new prospective blind tests.

### How we isolated the agreement rule

No refitting. We replayed the frozen V1.6 models and heat forecasts on the same V1.5 shortlists, verified the original V1.6 orders, then enabled the same promotion decision on agreements. For each of 20 possible exchanges, the rules compare the chance of hitting an outcome not already covered by the other retained picks. Neither the estimated top-three nor the estimated top-five hit rate may decline, and the forecast improvement averaged over those two depths must exceed 0.5 percentage points. Actual losses remain possible.

We saved the rankings before grading, checked the first pick and ten candidate IDs, independently rescored the circles and reproduced both orders from the visible R1–R4 inputs in every recent game. The live predictor and blind-test locks are unchanged.

Approximate 95% paired intervals in percentage points versus the matching V1.6 rule: learned top three [−0.168, +0.143], top five [+0.008, +0.512]; heat top three [−0.109, +0.252], top five [+0.151, +0.672]. Directly comparing V1.7 heat to V1.7 learned gives a top-five difference of +0.252 points [−0.109, +0.613]. Heat led on this archive, but its advantage over learned is uncertain. These 5,000 within-map resamples hold the models fixed and do not adjust for repeated use of the archive.

## R5 selection V1.8

**Optimizing the backup positions separately gave the heat rule a small historical gain, but no clear improvement over V1.7.** Combined heat swaps gained four net top-three hits and 17 net top-five hits. The learned rule lost six and 11 respectively. Neither changed the 80% hit outcomes on the 13 recent replays.

### Historical results · 11,905 games

A game counts once at top *k* if any of its first *k* circles reaches 80% intersection over union (IoU) with the actual R5. First IoU averages only pick one. Severe means first IoU below 20%. Each rule starts from its own V1.7 ranking.

| Ranking | First IoU | Top 1 | Top 3 | Top 5 | Top 10 | Severe |
|---|---:|---:|---:|---:|---:|---:|
| V1.7 learned | 52.898% | 18.29% | 40.21% | 52.89% | 68.49% | 1,430 |
| V1.8 learned | 52.898% | 18.29% | 40.16% | 52.79% | 68.49% | 1,430 |
| V1.7 heat swap | 52.898% | 18.29% | 40.41% | 53.14% | 68.49% | 1,430 |
| V1.8 heat swap | 52.898% | 18.29% | 40.45% | 53.28% | 68.49% | 1,430 |

Heat added 65 top-five hits and displaced 48, taking the total from 6,326 to 6,343. At top three it added 18 and displaced 14. The learned version added 42 and displaced 53 at top five, and added 16 and displaced 22 at top three. All 2,178 first-pick hits and all 8,154 top-ten hits stayed on the same games.

### Which backup positions helped?

Each numbered row tests **only** that position against V1.7, with the other four top-five picks held fixed. “All” combines eligible exchanges without reusing a circle. Net counts are games gained minus games lost at each depth. Top one is 18.29% throughout.

| Rule | Position | Games changed | Top 3 | Net top 3 | Top 5 | Net top 5 |
|---|---:|---:|---:|---:|---:|---:|
| Learned | 2 | 185 | 40.13% | −10 | 52.81% | −9 |
| Learned | 3 | 217 | 40.23% | +2 | 52.89% | +1 |
| Learned | 4 | 511 | 40.21% | 0 | 52.89% | +1 |
| Learned | 5 | 603 | 40.21% | 0 | 52.87% | −2 |
| Learned | All | 1,266 | 40.16% | −6 | 52.79% | −11 |
| Heat | 2 | 153 | 40.48% | +8 | 53.20% | +7 |
| Heat | 3 | 206 | 40.37% | −5 | 53.10% | −4 |
| Heat | 4 | 650 | 40.41% | 0 | 53.21% | +9 |
| Heat | 5 | 643 | 40.41% | 0 | 53.25% | +14 |
| Heat | All | 1,401 | 40.45% | +4 | 53.28% | +17 |

With heat, adjusting pick two alone had the highest top-three rate. Pick five alone produced 14 net top-five hits, the largest isolated gain. In V1.7, pick four had contributed the most to the gains over V1.6 on agreements. This new test asks what still helps **after** those earlier changes.

The individual gains do not add up. Two or more positions wanted the same backup in 120 historical heat cases and 147 learned cases. Even distinct backups can cover the same outcome. On 1,201 games with one heat swap, the top-five change was +20. On 200 games with multiple heat swaps it was −3. Those groups were selected by the algorithm, not randomized; this does not establish that limiting swaps to one would improve performance.

| Map | Games | Learned net top 3 | Learned net top 5 | Heat net top 3 | Heat net top 5 |
|---|---:|---:|---:|---:|---:|
| E-District | 4,244 | 0 | −1 | +5 | +20 |
| Storm Point | 5,165 | −3 | −5 | −1 | +2 |
| World’s Edge | 2,496 | −3 | −5 | 0 | −5 |

Removing 580 external proxies left 11,325 games. The net top-five changes were +13 for heat and −12 for learned.

### Recent results · 13 replays

| Ranking | First IoU | Top 1 | Top 3 | Top 5 | Top 10 | Severe |
|---|---:|---:|---:|---:|---:|---:|
| V1.7 learned | 60.117% | 5/13 | 6/13 | 8/13 | 10/13 | 1 |
| V1.8 learned | 60.117% | 5/13 | 6/13 | 8/13 | 10/13 | 1 |
| V1.7 heat swap | 60.117% | 5/13 | 6/13 | 8/13 | 10/13 | 1 |
| V1.8 heat swap | 60.117% | 5/13 | 6/13 | 8/13 | 10/13 | 1 |

The combined heat approach changed a backup in two games. The learned approach made no changes. Neither the single-position tests nor the combined tests changed any game’s hit status at the measured depths. These are previously examined replays, not new blind tests.

### How we tested the positions

We kept the first pick, ten candidates and V1.7 weights fixed. For each position from two through five, compare its incumbent with each of ranks six through ten. Use the original V1.7 list to estimate the coverage each exchange would add beside the retained picks. The V1.7 gate requires no predicted loss at either top three or top five and a mean predicted gain above 0.5 percentage points across those depths. A change to pick four or five cannot alter the first three.

Each isolated test takes the best eligible challenger for its position. The combined rule maximizes the sum of eligible gains subject to each position and challenger being used at most once. These are independent estimates, not a joint coverage forecast. No refitting or outcome-based choice of swaps. We froze all ten rankings before grading, independently rescored the circles and reproduced all ten orders from R1–R4 on every recent replay. Live prediction locks stayed unchanged.

Approximate 95% paired intervals for changes from V1.7 in percentage points: heat top three [−0.059, +0.126], top five [−0.034, +0.319]; learned top three [−0.151, +0.050], top five [−0.252, +0.067]. All include zero. These 5,000 within-map resamples keep the models fixed and do not adjust for repeated archive experiments.

## R5 selection V1.9

**One heat promotion per match did not improve on V1.8 heat.** Across 11,905 historical games, V1.9 lost 14 net top-three hits and nine top-five hits. Applying the restriction only to the final step gained three and eight respectively, but that version allows an earlier promotion. Neither difference clearly establishes an advantage. No hit changed in the 13 recent replays.

### Historical results · 11,905 games

Top *k* counts a game once when at least one of the first *k* circles reaches 80% intersection over union (IoU) with the actual R5. First IoU is the average for pick one. Severe means first IoU below 20%.

| Ranking | First IoU | Top 1 | Top 3 | Top 5 | Top 10 | Severe |
|---|---:|---:|---:|---:|---:|---:|
| V1.8 learned | 52.898% | 18.29% | 40.16% | 52.79% | 68.49% | 1,430 |
| V1.8 heat | 52.898% | 18.29% | 40.45% | 53.28% | 68.49% | 1,430 |
| **V1.9 · one per match** | 52.898% | 18.29% | 40.33% | 53.20% | 68.49% | 1,430 |
| One at final step, protect #3 | 52.898% | 18.29% | 40.47% | 53.35% | 68.49% | 1,430 |
| One at final step, allow #3 | 52.898% | 18.29% | 40.45% | 53.34% | 68.49% | 1,430 |
| Multiple at final step, protect #3 | 52.898% | 18.29% | 40.48% | 53.31% | 68.49% | 1,430 |

### What counts as one promotion?

V1.7 can already promote a backup before V1.8 evaluates the list. To enforce **one for the entire match**, V1.9 goes back to the ten candidates before those exchanges (V1.5), keeps picks one and three fixed, and permits one heat-based swap from ranks 6–10 into 2, 4 or 5. If nothing qualifies, it keeps the original order.

V1.9 made a promotion in 4,707 games: 662 into second, 1,549 into fourth and 2,496 into fifth. It kept all 2,178 first-pick hits and the same 8,154 top-ten hits. Against V1.8 heat, it gained 69 top-three hits but displaced 83, and gained 84 top-five hits but displaced 93. Against V1.8 learned, it gained 20 net top-three and 49 net top-five hits.

### Isolating the last step

These controls keep V1.7’s earlier decisions and only change the final step. Net results are against V1.8 heat. They do **not** impose a one-swap limit across the whole match.

| Final step | Rankings different from V1.8 heat | Net top 3 | Net top 5 |
|---|---:|---:|---:|
| Cap at one, allow pick three | 200 | +1 | +7 |
| Protect pick three, allow multiple | 202 | +4 | +3 |
| Cap at one and protect pick three | 369 | +3 | +8 |

With the final step capped, also protecting pick three contributed just one more net top-five hit. The additional earlier opportunity to promote a circle matters more in this replay: the final-step-only rule had 17 more hits at both top three and top five than strict V1.9.

| Map | Games | Strict net top 3 | Strict net top 5 | Final step only, net top 3 | Final step only, net top 5 |
|---|---:|---:|---:|---:|---:|
| E-District | 4,244 | −6 | −15 | 0 | 0 |
| Storm Point | 5,165 | −3 | +3 | +2 | +6 |
| World’s Edge | 2,496 | −5 | +3 | +1 | +2 |

Removing the 580 external proxies left 11,325 games. Strict V1.9 lost 14 net top-three and seven top-five hits against V1.8 heat. The final-step-only rule with both restrictions gained three and eight.

### Recent results · 13 replays

| Ranking | First IoU | Top 1 | Top 3 | Top 5 | Top 10 | Severe |
|---|---:|---:|---:|---:|---:|---:|
| V1.8 learned | 60.117% | 5/13 | 6/13 | 8/13 | 10/13 | 1 |
| V1.8 heat | 60.117% | 5/13 | 6/13 | 8/13 | 10/13 | 1 |
| **V1.9 · one per match** | 60.117% | 5/13 | 6/13 | 8/13 | 10/13 | 1 |
| One at final step, protect #3 | 60.117% | 5/13 | 6/13 | 8/13 | 10/13 | 1 |
| One at final step, allow #3 | 60.117% | 5/13 | 6/13 | 8/13 | 10/13 | 1 |
| Multiple at final step, protect #3 | 60.117% | 5/13 | 6/13 | 8/13 | 10/13 | 1 |

Strict V1.9 made seven promotions. Two rankings differed from V1.8 heat. Neither change moved a match across the threshold at any measured depth. These are previously examined replays, not new blind tests.

### Method and uncertainty

For each allowed exchange, estimate the heat-map mass covered by the incoming circle but not the retained picks, minus the corresponding mass for the outgoing circle. Keep V1.8’s gate: no predicted loss at top three or top five, with more than 0.5 percentage points of predicted gain averaged over both. Take the best qualifying swap, breaking ties by earlier destination then earlier challenger. No model refitting. We reproduced V1.7 and V1.8 heat rankings, froze all new calls before scoring, checked the actual circle overlaps independently, and reproduced all four new rankings from R1–R4 for all recent games. No live predictor or blind-test lock changed.

Approximate 95% paired intervals in percentage points versus V1.8 heat: strict V1.9 top three [−0.319, +0.084], top five [−0.302, +0.151]; both restrictions at the final step only, top three [−0.042, +0.092], top five [−0.025, +0.160]. All include zero. These 5,000 within-map resamples hold models fixed and do not correct for repeated archive tests.

## Other R5 experiments

The table below compares the **same 11,860 historical games** with native Faxer V2 picks. Its 45 no-calls were excluded from both sides, not counted as misses. Upgraded uses Faxer’s probability map; these are related approaches, not independent systems.

| Experimental method | Mean first IoU | Hit within 20 m, first | Hit within 20 m, any three |
|---|---:|---:|---:|
| Specialist V1 with Spot Hybrid backups | 53.56% | 44.16% | 76.56% |
| V1 targeting 20 m for all picks | 52.14% | 48.01% | 79.02% |
| Faxer V2 (local replay) | 51.26% | 45.34% | 75.70% |

Optimizing for a 20 m hit helped center coverage but cost first-ring overlap. The three-pick score must not be compared with a single-pick score.

- **Directional corrections:** V1.7 averaged 53.34% first overlap on the paired history, V2.1 52.77% and Upgraded 52.65%. None of V1.1–V1.7 improved on V1 overall. A one-hour search improved on V1.7 by 0.07 percentage points on 1,210 records held apart for that check (approximate paired 95% interval −0.12 to +0.25). A later low-confidence adjustment changed 83 calls with essentially no mean gain.
- **Random 100-game test:** The goal was over 80% mean first overlap. We reserved 100 games and excluded 33 near neighbors, selected on 1,000 validation games and refit on 11,772 records. The selected center (80% hybrid, 20% learned) averaged **51.19%**, versus 51.26% for the hybrid and 49.91% for the learned model alone. Fourteen of the 100 blend calls exceeded 80%. These games were withheld for that experiment only; this archive has been studied repeatedly.

## Method and limits

Historical records: 10,695 from the main collection, 588 Atlas additions, 42 captures and 580 external ending proxies with nominal radii. The proxies lack R1/R2. Source matching and removal of near duplicates can change observed spread; records are not guaranteed independent. The 13 recent games are separate.

The original Spot Hybrid used forecasts made with historical exclusions. We trained two shallow gradient-boosted models for each target map using only the other two maps’ main-collection forecasts and outcomes. The new models use normalized R3-to-R4 movement, direction relative to map pull, and the geometry and disagreement of proposed spots. The optional version adds R1/R2 motion. We fixed the confidence bands and saved forecasts before scoring. The 98% pull observation came from earlier exploration of this same archive.

These are retrospective results, not live accuracy claims. The next check is to record the confidence band before R5 appears in new matches, including misses, without changing the original prediction.
