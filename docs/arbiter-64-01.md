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
