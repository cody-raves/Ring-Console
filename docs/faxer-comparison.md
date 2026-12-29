# Next-ring comparisons and detector notes

## 2026-12-29 · Locked Hybrid on 28 screenshot matches

**Locked Hybrid averaged 69.24% next-ring overlap**, versus 68.20% for upgraded on every call and 61.18% for Faxer V2 with our early-round projection. These are paired replays and sequential comparisons, **not a new blind trial**. The 580 historical paths below are separate.

| Target | Calls | Locked Hybrid | Upgraded | Faxer V2 |
|---|---:|---:|---:|---:|
| R2 → R3 | 28 | 72.01% | 70.65% | 65.04% |
| R3 → R4 | 21 | 70.48% | 67.71% | 57.00% |
| R4 → R5 | 11 | 59.82% | 62.90% | 59.29% |
| All next rings | 60 | **69.24%** | **68.20%** | **61.18%** |

One score per reveal: the intersection area of the predicted and measured disks divided by their union, averaged across calls. No recursive guesses or missing outcomes. We used 49 primary overnight calls (24 games), eight sequential calls from Energy Bank, East Village and Monument, and three Boardwalk calls replayed after the screenshots arrived together. Without Boardwalk the same columns are 69.41%, 68.23% and 61.49%. We excluded 13 diagnostic calls, the console-only reveal and unconfirmed endings.

The original 70.13% hybrid score used only those 49 overnight calls. They informed the routing choice. The larger sample's 1.04-point lead over upgraded is inconclusive (descriptive 95% interval −1.10 to +3.67 points, 10,000 paired resamples of whole matches, seed 5060). Keeping Storm Point unchanged and replacing the other ten R5 picks with upgraded scored 69.88% (+0.64 points, −0.40 to +1.74). This exploratory variant is **not** the Pages option.

**[Try Locked Hybrid](https://cody-raves.github.io/Ring-Console/predictor.html):** select Storm Point, World's Edge or E-District, then check Locked Hybrid. Storm Point always uses the original Hybrid2. Elsewhere R3 and R4 use the upgraded model and R5 uses the native top ending. For the standalone Faxer comparison only, R3/R4 project that ending in proportion to the remaining radius decrease. The upgraded model itself uses Faxer's ending distribution.

The browser implementation reproduced all 84 saved next-ring calls within 0.001 pixels on identical measured inputs. This checks the port, not accuracy: some calls have no usable outcome. Detecting circles again from a screenshot can shift the inputs. The browser uses the public data credited below and runs the calculations locally. The model selection does not read a later screenshot.

## 2026-12-29 · Four methods on 580 historical paths

**The upgraded model led on the R4 projection. On the native ending task, the small difference did not establish a winner.** This was an offline paired replay, not a live blind trial.

We used [Faxer07's V2 data snapshot](https://github.com/Faxer07/Ring-PredictV2-Apex/tree/f952a5f9be44fd2132be50171ae9c79b982b5e7a) and [published V2 prediction engine](https://github.com/Faxer07/Ring-PredictV1-Apex/tree/6375eb3e9b7613a1af232ccedccf9be11872fe28/Ring_PredictV2) through local numeric adapters, not the standalone app. Thanks to Faxer07 for making this comparison possible.

### What we compared

- **Original:** Ring Console Hybrid2 on Storm Point and World's Edge, Terrain V4 on E-District.
- **Faxer V2:** one top ending location. For R4 we project two-thirds of the way from the observed R3 center toward that ending and constrain the disk to its parent. **This projection is our adaptation**, not a native R4 feature of Faxer V2.
- **Upgraded:** uses Faxer's ending probability map, works backward through plausible paths, weights movement distances and map-specific history, and chooses one disk for expected overlap. This tests what the extra steps add to Faxer, not an independent replacement for it.
- **Hybrid:** original for Storm Point, upgraded for other R4s, Faxer for other endings. The rule was selected on an earlier, smaller replay. Its 462 shared ending calls are ties by design.

### Results

Mean overlap = intersection area divided by union area (IoU), reported as a percentage. Every method returned one disk on each of the 1,160 calls. A point difference is computed before rounding.

| Task | Calls | Original | Faxer V2 | Upgraded | Hybrid | Upgraded − Faxer, points (95% interval) |
|---|---:|---:|---:|---:|---:|---:|
| R4 → ending, full input | 580 | 38.98 | 52.21 | 52.68 | 49.75 | +0.47 (−1.03 to +1.99) |
| R3 → R4, adapted | 580 | 45.59 | 50.00 | 57.17 | 55.14 | +7.17 (+5.67 to +8.66) |
| Both tasks | 1,160 | 42.29 | 51.11 | 54.93 | 52.44 | +3.82 (+2.75 to +4.89) |
| Stricter subset, both tasks | 746 | 41.54 | 48.51 | 50.80 | 48.58 | +2.29 (+1.00 to +3.59) |

Upgraded vs Faxer: **702 wins, 458 losses**. At least 80% overlap: 278 vs 138 calls. Under 20%: 201 vs 212. The hybrid beat Faxer by 1.34 points overall, but by only 0.07 on the stricter subset. Intervals use 10,000 paired bootstrap resamples of whole paths, keeping both stages together (seed 5060). They do not account for screening or prior development exposure.

| Map, both tasks | Paths | Original | Faxer V2 | Upgraded | Hybrid |
|---|---:|---:|---:|---:|---:|
| Storm Point | 118 | 45.25 | 53.63 | 56.55 | 45.25 |
| World's Edge | 73 | 44.13 | 47.42 | 51.22 | 51.59 |
| E-District | 389 | 41.04 | 51.03 | 55.13 | 54.79 |

### R5 routing replay

We rebuilt the same 580-path split and reproduced every original prediction and score. We then kept all 580 hybrid R4 calls fixed and changed who picked the ending. This is a retrospective comparison on the same data, not another 580 games or a deployed change.

| Ending rule | R5 proxy IoU | Both stages, 1,160 calls | Overall change vs locked hybrid (95% interval, points) |
|---|---:|---:|---:|
| Locked: original on Storm Point, Faxer elsewhere | 49.75% | 52.44% | Reference |
| Replace only the 462 Faxer picks with upgraded | 50.11% | 52.62% | +0.18 (−0.45 to +0.83) |
| Use upgraded for all 580 endings | 52.68% | 53.91% | +1.47 (+0.64 to +2.31) |

Most of the gain came from replacing **our original Storm Point model**, not Faxer. On those 118 endings, original scored 41.60%, Faxer 53.72% and upgraded 54.24%. On the 462 directly replaced calls, upgraded beat Faxer 263 times and lost 199, with a mean difference of +0.46 points (−1.11 to +2.03). On the stricter 373-path subset the overall means in table order were 48.58%, 48.69% and 49.70%.

**What to test next with V2:** keep the native ending pick as a baseline. For R4, sample possible endings from the full V2 heatmap, work backward to R4 circles that fit inside the observed R3 and contain each ending, then choose the reachable disk with the highest probability-weighted average IoU. Normalize candidate weights within each ending so endings with more possible paths do not get extra votes. Our +7.17 points on R4 were against our own straight-line projection, not a native V2 R4 feature. We also used movement and map priors, so test the selection rule and path weighting separately on new games.

### Limits and reproducibility

The archive contains R3/R4 offsets and an ending center, not measured HUD radii or R2. We used nominal radii of 203.2, 101.6 and 50.8 m and treated the ending as an R5 proxy. Methods requiring R2 movement received zero incoming movement on R3 → R4. R4 → ending used the real R3/R4 pair where needed. There were no R2 → R3 calls. Thus the hybrid's earlier 70.13% on 49 selected overnight calls (24 with R2 input) is not directly comparable.

All 580 rows were removed together for this run. From 8,986 source rows on these maps, candidates had to be over 12 m from local history and Atlas and over 6 m from published peers, using Euclidean distance across concatenated R3, R4 and ending coordinates. We removed another 66 nearby training paths using a 12 m whole-path guard and 6 m guard on either transition. This left 3,711 SP, 1,048 WE and 3,581 ED rows. The screened local arms used 129 SP, 152 WE and 151 ED records. POI frequencies and movement priors were rebuilt without test paths. The stricter subset requires over 20 m from local history and peers on the whole path (373 rows).

We locked R3 calls before opening R4 inputs, then locked ending calls before grading. Prediction-chain SHA-256: `4128f50d6a1fdba796b2cb17658c1bf76f57e6f5c389704a37ba5e48fcceaa60`. This identifies the local prediction record; it is not an independent timestamp. The original archive and previous work included these rows. No source match IDs or dates establish true independence. E-District dominates this sample and its older Atlas registration is approximate. **Next test:** freeze both methods and record calls before live reveals, reporting uncontaminated calls separately from replays.

## 2026-12-29 · Can we read cluttered spectator R5s?

This measures **detector coverage, not forecast accuracy**. From the same two full-map screenshots per match, V2 automatically read 6 of 12 primary HUD5 images. The new offline reader read 11 of 12. Counting two additional backup frames from one match, the comparison is 6/14 vs 12/14. No new games are implied by the backups.

The new reader checks landmarks and the shared R4 boundary, tries the existing detector, then looks for newly visible pale stroke and fill using aligned HUD4/HUD5 pixels. It tests independent subsets of the edge and rejects competing or poorly supported circles. Changes include screenshot registration as well as clutter handling.

All ten previously measured rims agreed within 0.4 panel pixels in center distance and radius on the 1,355-pixel map. Those references are cross-checks, not server truth. The additional Storm Point result is provisional, corroborated by a backup. A heavily obscured World's Edge rim and one Storm Point backup remained unreadable. This small retrospective check does not change any live eligibility or production settings.

## 2026-12-29 · One sequential E-District comparison

Two next-ring calls from one clipboard sequence, **outside the formal blind series**. Local prediction files preceded the corresponding reveal files, but there is no independent timestamp, and the player did not receive the R3 lock before providing the reveal. These calls are separate from the 580-path replay. Faxer here means our projection of the V2 ending spot onto the target ring. The hybrid selects the upgraded method on both stages.

| Target | Original | Faxer projection | Upgraded | Hybrid |
|---|---:|---:|---:|---:|
| R3 | 84.45% | 85.75% | 93.17% | 93.17% |
| R4 | 32.14% | 39.34% | 24.72% | 24.72% |
| Mean IoU | 58.29% | 62.54% | 58.94% | 58.94% |

The hybrid was closest on R3 but projected southeast while R4 moved northwest. The observed R4 boundary was measurable. As input to R5, however, that frame triggered the possible-scan check near a stack of markers. That does not establish a scan. R5 is excluded from this comparison. Two related calls do not establish a general ranking.

## 2026-12-29 · World’s Edge, East Village

Sequential clipboard comparison, separate from the historical replay and the formal OBS trial. Each score compares a single saved circle to the measured pale rim on the next screenshot. Faxer V2 uses our projection of its ending spot for R3 and R4. The hybrid uses the upgraded model for those targets, so the identical calls are not independent.

| Target | Original | Faxer V2 | Upgraded | Hybrid |
|---|---:|---:|---:|---:|
| R3 | 68.73% | 67.20% | 85.78% | 85.78% |
| R4 | 38.75% | 62.49% | 71.50% | 71.50% |
| R5 | 66.57% | 83.18% | 97.69% | 83.18% |
| Mean IoU, R3–R5 | 58.02% | 70.96% | 84.99% | 80.16% |

All three prediction files preceded their respective clipboard reveals. Eight landmarks aligned at each step. The hybrid led the Faxer projection by 18.58 percentage points on R3 and 9.01 on R4. On R5 the frozen hybrid used Faxer's native pick, so they tied by design. The hybrid averaged 9.20 points above Faxer across these three related calls in one match.

On the 1,355-pixel map, the hybrid missed the measured centers by 14.4, 15.7 and 4.3 pixels respectively. The upgraded model alone missed the measured R5 center by about 0.5 pixels, inside the detector's 2-pixel uncertainty. With a measured radius of just 29.7 pixels, treat the R5 percentages as estimates. This one result does not establish which model is better on R5 generally.

## 2026-12-29 · World’s Edge, Monument

Separate sequential clipboard comparison, outside the formal OBS trial. Each prediction file preceded its corresponding reveal file. Eight map landmarks aligned on the R3 and R4 comparisons and seven on R5. For R3 and R4 we projected V2's ending pick; R5 uses its native prediction.

| Target | Original | Faxer V2 | Upgraded | Hybrid |
|---|---:|---:|---:|---:|
| R3 | 75.08% | 55.63% | 80.26% | 80.26% |
| R4 | 42.14% | 53.21% | 63.82% | 63.82% |
| R5 | 33.14% | 17.19% | 40.89% | 17.19% |
| Mean IoU, R3–R5 | 50.12% | 42.01% | 61.66% | 53.76% |

The R3 center moved 65.0 pixels west and 12.3 south on the 1,355-pixel map. The shared upgraded and hybrid pick missed the center by 20.7 pixels and led the Faxer projection by 24.63 percentage points.

R4 moved 8.0 pixels west and 11.9 north. The upgraded and hybrid pick correctly called northwest but went 20.8 pixels too far west. It led the northeast Faxer projection by 10.61 points.

R5 moved 22.0 pixels east and 8.7 north. The upgraded model stayed near center and missed by 20.0 pixels. The frozen hybrid used Faxer's northwest pick, missing by 35.3 pixels. The measured radius was 29.8 pixels, so the detector's 2-pixel uncertainty matters. Upgraded led the hybrid by 23.70 percentage points on R5 and 7.90 on the three-round mean. The entire difference came from one ending in one match.
