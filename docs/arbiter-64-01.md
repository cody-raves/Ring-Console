# Arbiter 64 · R5 first-choice test 01

Can [Arbiter](arbiter.md) select **one** disk with IoU ≥ 0.80 from
the exact [Genesis Elimination](genesis-elimination-01.md) shortlist?
An available winner is not a first-choice hit.

## Registered before fitting

- Preserve the existing models and all blind tests. Separate archive
  experiment, measured R1–R4 only. No new disks, circle moves, distance
  tuning, or post-reveal substitutions. Keep the original first choice,
  all 63 rotated safety sites and, when needed, the same filler. Use the
  original Sieve ordering and break ties by that order.
- Freeze the 443-game reference bank. Train a separate selector on
  Motion's 900 previously scored Placement games. Use Elimination's
  different 900 games as one veto check, not test evidence.
- Apply Arbiter's existing evolutionary search to these 64 alternatives.
  Use geometry, travel, incoming movement, map, terrain, the original
  score, and frozen movement estimates. Default to the best fixed
  shortlist rank on discovery (hits, then mean IoU). Three seeded
  64-cycle waves, up to 128 proposals per cycle. Retain the strongest
  discovery stress rank across waves. Stress weights ±25%, remove
  terms, check map losses and drop the strongest block or game.
- **Primary** is that frozen nominee vs the original pick on fresh
  matches, even if vetoed. Also report the fallback policy: use the
  nominee only if it gains hits beyond its best game and block on
  the veto set, no map loses more than one hit and mean IoU holds;
  otherwise keep the original. Report fixed rank, continuation and
  frozen movement mass as controls. No retries or automatic promotion.
- Next **293 per map** from the pinned historical archive, same
  hash order, ranks 601–893. No new labels for training or selection.
  Same alias, opening, schedule, estimate, range and nesting exclusions
  as Elimination. No replacements. Prior openings screened; this is
  a disjoint holdout from a known source, not a new season or live data.
- Publish the rule before intake and the order hash before grading.
  Count all valid games, even when no disk wins. Report availability,
  first-hit rate, mean IoU, map splits, gains/losses and top-k separately.
  Require positive paired lift over the original, exact two-sided
  p < .05, no map regression in hits and no mean IoU regression for
  a positive finding. Wilson intervals for rates, paired 10,000-draw
  game bootstrap for lift. Other comparisons are descriptive.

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

## Frozen selector before test intake

All 900 challenge shortlists matched the prior Elimination order
slot for slot. Development re-created all 900 original first picks.
Seven synthetic tests passed. Three 8,192-proposal waves used
24,576 attempts (not necessarily unique). The first wave produced
the strongest rule; subsequent waves did not improve its stress rank.

The best fixed slot on discovery was **third**. Arbiter starts from
that preference. On Storm Point it rewards travel along the R2→R3
heading. After a short R3→R4 pull (<50% of room) it downweights
continuing that pull. After a tight pull (≥90%) it uses the original
score and early shortlist position but discounts the original slot's
identity. These are associations in a score, not game mechanics.
A fixed slot is still a different location in each match.

| Earlier panel, 900 each | Original | Fixed third | Continue | Movement mass | Arbiter |
|---|---:|---:|---:|---:|---:|
| Discovery | 56 | 66 | 65 | 59 | 88 |
| Challenge | 38 | 48 | 68 | 70 | 58 |

Continue ranks by proximity to repeating the last displacement,
clipped to available travel. Mass ranks by the frozen map-relative
movement probability covered by each disk before removing overlaps.
Neither was used to swap the nominee after checking the challenge.

The nominee passed the veto vs original: +20 hits (WE +8, SP +2,
ED +10), +12 after removing the best block or game, +3.19 points
mean IoU. It **trailed both simple motion controls** on challenge.
The fallback policy therefore uses the nominee under the registered
original-only gate. No evidence of superiority over controls claimed.

Rule SHA-256: `93edec4a14fb91ab6893b1f90708f580923ab2e2e301f10de7c9a8537acb1606`.

## Test predictions sealed before scoring

All 879 selected historical games passed without replacements.
No prior ID, alias or joint opening overlap within 6 px. Remaining
in this pinned screen: WE 0, SP 956, ED 2,592. Replaying discovery
and challenge reproduced the frozen rule digest.

At 2026-12-28T08:56:42.887779+00:00, all 64 candidate IDs and each
complete ordering were sealed for each visible prefix. SHA-256:

- Intake: `93b8c81d89c723cd892ea8e3a0c58e11402415b996f3fa23c440a1b7ffa541c1`
- Predictions: `7b2d396b4892f82cd74fffd4bf0babf8c8051a03a41b0e2eaf31696fb946a0d7`

## Results · 879 held-out games

**Arbiter picked an 80% winner first in 59/879 games (6.71%,
95% Wilson interval 5.24–8.56%).** Every 64-list still contained
a winner, just as every 513-list did. Of 56,256 candidate disks,
1,664 qualified. A uniform random pick among the 64 would give
26 hits in expectation (2.96%). No unavailable games were dropped.

| Method | First ≥80% | Hit rate | Mean IoU | Top 3 | Top 5 | Top 8 | Top 16 | Median first winning rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Arbiter | 59 | 6.71% | 33.68% | 165 | 255 | 364 | 538 | 11 |
| Original / protected first | 35 | 3.98% | 31.45% | 163 | 259 | 364 | 547 | 11 |
| Always the third slot | 59 | 6.71% | 33.73% | 163 | 259 | 364 | 547 | 11 |
| Continue | 61 | 6.94% | 35.42% | 123 | 171 | 233 | 373 | 20 |
| Movement mass | 66 | 7.51% | 34.90% | 137 | 203 | 301 | 479 | 14 |

Top-k counts mean at least one winning option anywhere in those k,
not a correct first pick. Original uses Sieve order throughout.
Fixed third moves the third option first and preserves the order
of the others. The veto policy and nominee made identical calls.

| Map | Games | Available | Original | Arbiter | Rate | Fixed third | Continue | Mass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| World’s Edge | 293 | 293 | 13 | 20 | 6.83% | 19 | 18 | 25 |
| Storm Point | 293 | 293 | 16 | 17 | 5.80% | 19 | 24 | 24 |
| E-District | 293 | 293 | 6 | 22 | 7.51% | 21 | 19 | 17 |

### What improved, and what did not

- **Versus original:** +24 first hits, +2.73 percentage points
  (95% paired bootstrap +0.57 to +4.78, exact p = .0149).
  Arbiter gained 57 hits, lost 33 and kept two original hits.
  Mean IoU improved by 2.23 points and no map lost hits overall.
  This passes the registered original comparison. E-District
  accounts for 16 of the 24 net gains.
- **Versus the fixed third slot:** 715/879 identical picks. On
  the 164 overrides Arbiter gained 12 and lost 12 (net zero).
  153 overrides were on Storm Point. The third slot changes with
  each game's geometry and frozen Sieve ranking. We have no evidence
  that the additional adaptive decisions improved first hits.
- **Versus frozen movement mass:** Arbiter gained 51 and lost 58
  (−0.80 points, paired interval −3.07 to +1.59, p = .566).
  Movement mass had the most observed hits, but its lead is uncertain.
  The control comparisons are exploratory, not a new model choice.

**Decision:** no promotion. The current evidence supports keeping
the shortlist for research and requiring future selectors to beat
fixed third and movement mass on separate data. These 879 games
are spent for confirmatory testing. Historical games may be correlated;
the intervals assume independent games and fixed predictions.

Training, predictions and grade replayed to identical digests. A
second scalar scorer agreed on all 56,256 hit classifications.
Existing models and blind results were unchanged. Aggregate notes only.

Report SHA-256: `db37ebd1a2eaf76a8b5877545248d3b4ec0e47127b07d0824ebd17121733d564`.

Follow-up: [Genesis Mass — why first picks worked or missed](genesis-mass-01.md).
