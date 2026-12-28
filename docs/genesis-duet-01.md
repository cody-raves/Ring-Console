# Genesis Duet 01 — two R5 angles, one Arbiter choice

[Stride](genesis-stride-01.md) committed to travel before direction.
This test keeps both options alive until a separate selector sees
the two **predicted** disks. Success is first disk IoU ≥80%, not
a win somewhere in the pair.

## Registered before fitting

- Use the same [64 candidates](genesis-elimination-01.md), original
  443-game reference bank, normal R5 radius and frozen controls.
  Only map and visible R1–R4 as match inputs. No moving candidates.
  Existing models, blind tests and previous results stay frozen.
- Train two independent Genesis angle rules on the same 1,386
  previously scored SP and ED games used to develop Stride. One
  may choose only 62.5% travel, the other only 87.5%. These are
  fractions of available center movement, not R4 radius. Start from
  frozen movement mass within each distance. Test sparse adjustments
  using movement, turns, position, map and terrain for 96 cycles
  each. Stress by block and deleting terms. Require net first-hit
  gains beyond the strongest game/block and gains in ≥3 of five
  game blocks. Mean IoU breaks ties. No pass → keep that distance's
  mass favorite. Count all games, including impossible distances.
- Freeze the angle rules before teaching Arbiter on the **different**
  800 already scored Stride test games. No retraining the specialists.
  Arbiter sees both proposed disks and pre-R5 context, not the
  outcomes at inference. Use its sparse search with three 64-cycle
  waves of up to 128 proposals per cycle, term removal, ±25% weight
  stress and map/block checks. If no rule passes, keep the better
  fixed specialist on Arbiter's training split. No retries.
- Test only the next eligible historical games in the same pinned
  hash order: SP ranks 1694–1849 (156) and ED ranks 1694–2093
  (400); no unused WE games. Preserve prior alias, opening,
  geometry, schedule and estimate exclusions. No replacements.
  Report raw counts and per-map rates; pooled result weights each
  game equally. These are disjoint games, not a new season or live
  blind predictions. No use of the new outcomes to select rules.
- Seal both angle calls before applying Arbiter. Seal its choices
  before grading. **Primary:** Arbiter vs frozen movement mass
  first-hit rate. Use paired two-sided exact p < .05, positive
  net gain, no hit regression by map and no mean IoU decline to
  support replacement. Separately require better first-hit results
  vs both fixed specialists (positive and exact p < .05 against
  each) to credit adaptive selection. Wilson intervals for rates,
  10,000 paired bootstrap game resamples for lift. Other contrasts
  descriptive: raw within-distance picks, previous selectors,
  availability at each distance, and how often the winning option
  survives the pair but is not chosen. No automatic promotion.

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

## Angle freeze before selector training

Eight synthetic tests passed. Both specialists stayed on their
designated travel. The archived movement rankings reproduced
exactly on the 1,386-game SP/ED development set.

| Specialist | Proposals | Raw first hits | Optimized first hits |
|---|---:|---:|---:|
| 62.5% | 3,620 | 31 | 49 |
| 87.5% | 3,582 | 120 | 140 |

Training only. Short combines alignment with the last pull, nearby
candidate density, a repeat-turn term on ED and a turn-dependent
continuation term on SP. Long combines repeat-turn, the earlier
heading, an inward term near the periphery on ED and radial location
on SP. These are empirical scores, not claims about the game's code.

Angle rules SHA-256: `2b724895d0dbaf154adb8789acfa747f3eb71ce2bac50d2460819028c7f632f0`.

## Arbiter freeze before test intake

The angle fit reproduced the same digest. On the disjoint
800-game selector development panel, the frozen short specialist
hit 30 times (raw short 9), the long 63 (raw long 65). At least
one proposal won in 91 games, including two where both won.
Arbiter chose short 272 times and scored 78 total hits **in training**.

Across 24,576 proposals, Arbiter learned to start with long and
discount short near the map periphery. The remaining terms compare
alignment with the cumulative pull on ED, movement mass on SP
(negative coefficient), inward direction following reversals
and a repeat-turn score after straighter pulls. The five-term
rule passed its discovery stress checks against default long.
Neither training panel counts as independent evidence.

Selector SHA-256: `545563bb0a6d20648ba852a4e096516441485e0a6c6d36d1fd7fa7cf7b2fd52a`.

## Holdout intake and pair seal

All 556 games passed (156 SP, 400 ED), no replacements.
1,392 ED records remain outside these tests. Arbiter's training
digest reproduced. Both specialist angles and control calls sealed
before applying Arbiter; R5 not used to rank the candidates.

- Intake SHA-256: `9df07f556959a239a525791beb17bf9cfa825f3971194b9003ae04c84a77dd78`
- Paired calls SHA-256: `75eeda614156142b41e9e150ef145d598e8b4545467ba318bc5f81a6f752e7d9`

## Arbiter choices before scoring

At 2026-12-28T09:17:43.893146+00:00 Arbiter sealed 201 short and 355 long
choices, each one of the two previously locked predictions.

Selections SHA-256: `6e7e6b1e6dc7623ae34d0d5807f7b1c752eaccb1d68b55005c6c210fb2daf5b2`.

## Held-out R5 results

**No improvement in first hits.** Arbiter scored 34/556 vs 42/556
for frozen movement mass. Mean overlap rose from 35.89% to 37.70%,
but fewer first picks reached 80% IoU on both maps. Neither
replacement nor adaptive selection met the registered criteria.
No promotion or retuning. No live blind games or model changes.

Counts are games where the first disk reached 80% IoU. The final
column is the average overlap across all 556 games, not a hit rate.

| First pick | Storm Point /156 | E-District /400 | All /556 | Wilson 95% | Mean IoU |
|---|---:|---:|---:|---:|---:|
| Arbiter choice | 9 (5.77%) | 25 (6.25%) | 34 (6.12%) | 4.41%–8.42% | 37.70% |
| Frozen movement mass (primary control) | 10 (6.41%) | 32 (8.00%) | 42 (7.55%) | 5.64%–10.05% | 35.89% |
| Genesis 62.5% | 2 (1.28%) | 9 (2.25%) | 11 (1.98%) | 1.11%–3.51% | 35.99% |
| Genesis 87.5% | 12 (7.69%) | 32 (8.00%) | 44 (7.91%) | 5.95%–10.46% | 36.74% |
| Movement mass at 62.5% | 3 (1.92%) | 13 (3.25%) | 16 (2.88%) | 1.78%–4.62% | 36.31% |
| Movement mass at 87.5% | 10 (6.41%) | 32 (8.00%) | 42 (7.55%) | 5.64%–10.05% | 35.89% |
| Genesis Mass | 11 (7.05%) | 30 (7.50%) | 41 (7.37%) | 5.48%–9.85% | 34.90% |
| Arbiter 64 | 10 (6.41%) | 24 (6.00%) | 34 (6.12%) | 4.41%–8.42% | 33.24% |
| Continuation | 10 (6.41%) | 23 (5.75%) | 33 (5.94%) | 4.26%–8.22% | 35.66% |
| Original pick | 9 (5.77%) | 12 (3.00%) | 21 (3.78%) | 2.48%–5.70% | 29.04% |

Paired changes on the same games; lift and 95% bootstrap intervals
are percentage points. Exact p-values use discordant pairs.

| Comparison | Gained | Lost | Lift | 95% interval | Two-sided p |
|---|---:|---:|---:|---:|---:|
| Arbiter vs frozen mass | 13 | 21 | −1.44 | −3.60 to +0.54 | .2295 |
| Arbiter vs always short | 31 | 8 | +4.14 | +1.98 to +6.29 | .0003 |
| Arbiter vs always long | 3 | 13 | −1.80 | −3.24 to −0.54 | .0213 |
| Short specialist vs raw short | 10 | 15 | −0.90 | −2.70 to +0.90 | .4244 |
| Long specialist vs raw long | 12 | 10 | +0.36 | −1.26 to +1.98 | .8318 |

The short specialist's training improvement did not transfer.
The long specialist added two hits versus the raw long favorite;
that is weak evidence for an angle improvement. Arbiter switched
away from long 201 times, rescuing three hits but giving up 13.
It chose 3 of 11 short winners and 31 of 44 long winners.

### Where the winning options disappeared

Games with at least one qualifying candidate at each step, computed
after scoring. Availability is a hindsight ceiling, not a forecast.

| Candidate set | Storm Point | E-District | All |
|---|---:|---:|---:|
| Frozen 64 | 156 | 400 | 556 |
| Any retained angle at 62.5% | 30 | 120 | 150 |
| Any retained angle at 87.5% | 128 | 280 | 408 |
| Either distance, any retained angle | 145 | 365 | 510 |
| One Genesis angle per distance | 14 | 41 | 55 |
| Arbiter's first pick | 9 | 25 | 34 |

Restricting travel lost 46 games. Choosing just one angle per
distance lost another **455**. Arbiter then missed **21** of the
55 remaining opportunities (eight short, 13 long; no simultaneous
hits). Even perfect selection between these two predictions would
have topped out at 55/556 (9.89%). The clearest next question is
how many distinct angle options to retain per distance before
selection, not how to tune this chooser again on these games.

Specialist pairs, selector choices and final report reproduced
their digests. Independent scalar IoU agreed with vectorized IoU
within 1e-9 across 35,584 candidates, including every threshold
decision. Treat these 556 games as spent. The sample has no
World's Edge and is weighted toward E-District; it does not
establish performance on a new season or in live play.

Report SHA-256: `d923517f098c352b75aa83a3f25900c764838cb54fecd816292d4d5d56d40220`.
