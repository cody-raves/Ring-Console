# Next-ring research · World’s Edge and Storm Point

[Open Ring Console](https://cody-raves.github.io/Ring-Console/) · [Source](../README.md)

These are **offline experiments**, not the model running in the browser. They use
the last two measured circles to predict one R3, R4 or R5, never a chain of
predicted inputs. Mean overlap is circle intersection over union. An 80% hit
means overlap of at least 0.80, not 80% confidence.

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
