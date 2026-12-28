# Genesis Mass 01 — when does the movement pick work?

[Arbiter 64](arbiter-64-01.md) found 66 first hits and 813 misses
using frozen movement mass: how much of each map's historical movement
distribution falls within 80% IoU of a candidate. It was the observed
leader, not a proven improvement over all alternatives.

## Discovery only: 879 previously scored games

Mass chose 87.5% travel in all 879. Relative to the nearest of
64 incoming headings, its first pick was straight on SP, −11.25°
on ED and usually +33.75° on WE, in screen coordinates.
This is mostly a map-specific turn, not an individualized prediction.

| Visible before R5 | Hits / games if true | If false |
|---|---:|---:|
| R3→R4 uses ≥90% of available travel | 46/457 | 20/422 |
| R4 center farther than 60% of panel half-width from map center | 43/371 | 23/508 |
| Both conditions | 38/294 | 28/585 |
| R2→R3 and R3→R4 headings within 60° | 42/440 | 24/439 |

**Hindsight only:** of the 813 misses, 594 already had a different
winning bearing at that distance among the 64. Nine more had one
elsewhere on the 513 grid and two more could have won with continuous
angles. For 208 no angle at that distance could work. These are
not recoveries and are never inputs. The above contrasts were explored
on these matches and are hypotheses, not a validation.

## Registered before fitting or new outcomes

1. **Prediction of reliability.** On new matches test the joint
   long-pull and outer-location flag above vs all others. Compare
   hit rates conditional on map using the exact distribution of summed
   flagged hits at fixed per-map margins, two-sided. Require higher
   observed rates on both maps. Also report the single conditions and
   actual-distance breakdowns descriptively.
2. **Prediction of the ring.** Keep the mass first pick inside that
   region. Outside it let a new Genesis selector rerank the exact
   same 64 candidates, never move or add a disk. Evolve sparse
   adjustments to movement mass for 64 cycles on the 879 spent
   games, using map, incoming and earlier movement, location,
   terrain, travel and frozen model signals available by R4.
   Require gains beyond the best game/block, gains in ≥3/5 blocks
   and no mean IoU loss in discovery. If none pass, keep mass.
   Compare first hits against mass on every valid new game; require
   a positive paired difference, no map losing hits and no mean IoU
   drop. Use an exact two-sided paired test. Report 10,000 resampled
   paired game intervals and gains/losses. No abstention.

Use p < .025 for each of the two primary questions. Diagnostics:
ungated version of the same rule, same-distance-only changes, original,
Arbiter and continuation. No retuning on these results. Independent
of live blind tests; all existing models and the 443-game reference
bank stay frozen. No automatic promotion.

New historical panel: same pinned archive, consecutive eligible
hash ranks 894–1293 (400 each for Storm Point and E-District).
World's Edge exhausted; no recycled confirmation games. Same alias,
joint opening, schedule, estimate and geometry exclusions as the
three earlier windows. No replacements. Only openings checked for
new roster selection; publish fit before full intake and sealed
predictions before grading. This tests disjoint historical games,
not a new season. Report only aggregates.

## Credits

[Placement / Rings](https://placement.gg/rings/) and its upstream
providers Overstat, Apex Legends Status and ALGS supply historical
matches. [akilatrades](https://github.com/akilatrades/apex-algs-model/blob/4eb0a5cbd3afdc43afc0940dcb4836a315882dd0/data/rings/ring_sequences.txt)
pointed to that archive. [eastiro / Apex Ring Lab](https://github.com/eastiro/apex-ring-lab/tree/235150fd2a923b9b21ed74448441763165eebd88/data)
provides registration checks. [Faxer07 / Ring-PredictV1-Apex](https://github.com/Faxer07/Ring-PredictV1-Apex/blob/0c7f083813258ce87521fae1dd1cbdb9c8be6cd7/README.md#L106-L186)
inspired the reverse geometry in our frozen baseline. See
[Motion 01](genesis-motion-01.md) for the full overlap sources,
map registration and archive pins, and [Origin 05](origin-05.md)
for prior menu work. No external model code or weights imported.

## Frozen before new intake

The old selector, movement ordering and shortlist replayed exactly.
Seven synthetic checks passed. Over 64 cycles Genesis tested 2,472
proposals and retained four terms, with term-removal challenges.
When the two conditions hold it keeps the mass ordering. Else:

- E-District: favor higher estimated unobstructed area inside the
  candidate and discount priority from the original shortlist.
- Storm Point: discount the mass favorite and reward bearings
  consistent with repeating the last signed turn.
- No World's Edge-specific adjustment survived. No fresh WE test.

These are ranking preferences, not claims about the game's code.
The 879-game discovery score went from 66 to 81 (22 gained,
7 lost). Without the joint flag it was 73. These are training
numbers only. The protected flag applies to the center of R4,
not a measurement of terrain or distance from a playable boundary.

Rule SHA-256: `ed1317fce3ee7150737b1eefeefa412593c79083aaff97ef7432e6ef88e08a37`.

## Predictions before scoring

All 800 selected games passed (400 per map), no replacements.
Earlier pools excluded, 2,748 eligible games outside this test
and earlier windows. Replaying discovery reproduced the fitted
digest. All seven rankings of the same 64 candidates were sealed
at 2026-12-28T09:03:51.314078+00:00 from R1–R4. SHA-256:

- Intake: `aacadef6c276a6b721a5600810f24a64dbfe5b1762a83a2afce22de3d17b5318`
- Predictions: `e7507a2395ad329adb3dc02a1196db22fc22ddc53d2fd1c14844ecdf27a522e5`
