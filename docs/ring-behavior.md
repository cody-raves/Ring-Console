# Next-ring research · World’s Edge and Storm Point

[Open Ring Console](https://cody-raves.github.io/Ring-Console/) · [Source](../README.md)

These are **offline experiments**, not the model running in the browser. They use
the last two measured circles to predict one R3, R4 or R5, never a chain of
predicted inputs. Mean overlap is circle intersection over union. An 80% hit
means overlap of at least 0.80, not 80% confidence.

## Backwards end-zone experiment

**Decision: keep the browser predictor unchanged.** Starting with the offline
Behavior V1 call, we tested which next circles could contain a plausible R5.
The change gained 14 Atlas hits at 80% overlap but lost eight, with mean overlap
up just 0.007 percentage points. The 95% interval for that change was −0.066 to
+0.079 points (resampling whole Atlas paths, without adjusting for tuning).
One fewer counter-pull was caught (337 → 336 of 556), false calls stayed
at 125 of 1,214 and misses below 30% increased from 303 to 304.

Mean overlap **(count at ≥80%)**, one-step forecasts on the same inputs:

| Sample | Calls | Behavior V1 | R5 history |
| --- | ---: | ---: | ---: |
| All Atlas | 1770 | 56.019% (364) | 56.026% (370) |
| Public S30 | 846 | 56.845% (168) | 56.794% (166) |
| Public S31 | 477 | 54.205% (87) | 54.290% (90) |
| ALGS | 447 | 56.392% (109) | 56.426% (114) |
| Gameplay | 27 | 63.176% (10) | 63.027% (10) |
| SP Atlas | 852 | 56.605% (180) | 56.603% (181) |
| WE Atlas | 918 | 55.475% (184) | 55.491% (189) |
| SP R3 | 284 | 65.354% (78) | 65.316% (81) |
| SP R4 | 284 | 54.608% (55) | 54.564% (51) |
| SP R5 | 284 | 49.854% (47) | 49.930% (49) |
| WE R3 | 306 | 70.006% (114) | 70.054% (113) |
| WE R4 | 306 | 48.805% (36) | 48.773% (43) |
| WE R5 | 306 | 47.614% (34) | 47.645% (33) |
| SP gameplay | 5 | 80.636% (3) | 80.636% (3) |
| WE gameplay | 22 | 59.208% (7) | 59.025% (7) |

[Scoring module](../ring-console/ring_console/backward.py) ·
[Synthetic tests](../ring-console/tests/test_backward.py)

Three checks, all offset from the same forecast:

1. Favoring available space in the next disk alone scored **55.830% (352)**.
2. Scoring accessible endpoints inside possible R5 circles, then propagating
   scores to larger enclosing circles, scored **55.587% (342)**. This assumes
   half-radius steps after R3; it neither observes nor scores R6.
3. Instead, use other Public S30 paths’ R5 centers on the same map. Require at
   least two nearby, reachable endings. Move toward compatible disks by at
   most 10% of the next radius, skipping moves that lose too much terrain
   support. This scored **56.026% (370)**. Of the 332 changed Atlas calls, 167
   improved and 165 declined. On gameplay only three changed: one improved
   and two declined. This version is for future paired testing only.

The module accepts aligned boolean map layers, an existing prediction, and
optional independently sourced R5 coordinates. It does not ship the research
history or replace the browser engine. The historical variant was designed
after seeing the terrain results, so the comparison is exploratory.

## Checkpoint: Hand Priority V2 → Ring Behavior V1

| Sample | Calls | Mean overlap before → after | 80% hits before → after |
| --- | ---: | ---: | ---: |
| Atlas | 1,770 | 55.857% → 56.019% | 342 → 364 |
| World’s Edge | 918 | 55.389% → 55.475% | 177 → 184 |
| Storm Point | 852 | 56.361% → 56.605% | 165 → 180 |
| Public S31 | 477 | 53.885% → 54.205% | 78 → 87 |
| ALGS | 447 | 56.216% → 56.392% | 103 → 109 |
| Separate gameplay | 27 | 62.066% → 63.176% | 9 → 10 |

Behavior V1 estimates edge contact, counter-pull risk, travel and outward
preference. It groups Public S30 observations by map, round, incoming gap
(≤2 px vs larger on a 1,355 px panel), and distance to the far rim from
panel center. Sparse groups borrow from their parent groups. It extends
some short forecasts and considers a terrain adjustment within 15° on
World’s Edge R5. Atlas counter-pulls caught went from 338 to 337 of 556;
false calls fell from 129 to 125 of 1,214. A counter is a turn over 90°.

## What the sample supports

- 590 distinct usable [Apex Legends Status Map Atlas](https://apexlegendsstatus.com/interactive-map)
  sequences: 306 World’s Edge and 284 Storm Point. The archive is partial.
  Map and season rows overlap. The 27 gameplay calls come from ten other
  matches (22 calls on World’s Edge, five on Storm Point).
- Only measured targets count. No R6 markers, pending reveals or duplicate
  exports are scored. Historical lookups omit the evaluated match.
- The common starting model can use other S31 and gameplay examples.
  Rule selection used these replays. These comparisons are retrospective,
  not predictions on unseen matches or a live accuracy guarantee.
- Only aggregate results are published here, not player captures or raw
  match records.
