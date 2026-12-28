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
