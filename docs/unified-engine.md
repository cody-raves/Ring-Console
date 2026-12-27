# Unified engine · local comparison protocol

December 27, 2026 · experimental. The [public predictor](../README.md)
and existing blind-test records stay unchanged. This is a local comparison
of **one next-ring forecast per method**, not a replacement model or a
new accuracy result.

## Which forecast gets made?

| Input on World’s Edge, Storm Point or E-District | Unified call |
| --- | --- |
| Single stationary screenshot, HUD2–4 | Choose from the frozen pair-only forecasts using the Hybrid V5 agreement rule. |
| Tracking from HUD2 | Use the same pair rule for R3. |
| Tracking with measured R1–R3 | For R4 use the terrain and movement confidence switch, including room for a later ring. |
| Tracking with measured R1–R4 | For R5 use a fixed development version of Conductor to choose one adviser. |
| Tracking started late | Keep the pair rule when earlier measurements are missing. Never invent them. |
| Tracked HUD5 | Compare the previous R5 calls with the revealed circle and stop. |

The R5 advisers are Compass V3, Compass V1, Arbiter, Genesis, the joint
sector selector and straight continuation. Their travel is fixed at 87.5%
of the available center shift. The [searches](arbiter.md) run independently.
Advancing a search, passing a challenge or failing one cannot silently
change this prototype. The snapshot is for comparison, not an approved winner.

## Fair comparison

**Original** means the existing app default on the same measured pair:
World’s Edge tuned, Storm Point classic, E-District geometry without a
mask. **Research reference** means Hybrid 2 for World’s Edge and Storm
Point or Terrain V4 for E-District. Never select the better baseline
after seeing a reveal.

Check the unzoomed map, stationary HUD, match identity and absence of a
scan before submitting. Require both measured rims, a stable panel and
consistent landmarks and shared rim on consecutive frames. Score earlier
forecasts only. Missing or rejected reveals are not misses. A score is
intersection over union (IoU); report mean IoU and the fraction of first
picks reaching 80% separately, by map, round and input mode.

This preview is not a blind lock. A prospective trial would need a
pre-match version freeze and independently timed, hash-verified calls
before any reveal. Never combine it with existing blind scores, archived
search results or recursive opening-only paths. No automatic promotion.
