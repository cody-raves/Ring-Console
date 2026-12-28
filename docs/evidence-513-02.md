# Evidence 513 replication — all 513 or the original 64?

Does the extra choice yield more first-pick R5 hits? On the
[first 400 games](evidence-513-01.md), unrestricted Evidence hit
28 vs 30 when restricted. Those results motivated this comparison.
They do not count toward the new test.

## Registered before intake

- Reuse the exact Evidence 513 classifier trained on 5,635 games.
  No fitting, tuning, new features or promotion. The 400 previous
  test games stay out of training. No live blind data or model edits.
- Take only the remaining 192 E-District games, ranks 3294–3485 in
  the pinned Placement archive's eligible hash order. Replay all
  nine opening screens, schedule, alias, identity, near-opening,
  estimate and geometry checks. No replacements. No other maps.
- Seal the R1–R4 menus and controls, then all probabilities and
  choices before scoring. Use exactly the same scores on all 513
  disks and on the [original 64](genesis-elimination-01.md)
  geometrically distributed disks, not the highest 64 scores.
  Highest probability wins, lowest global candidate ID breaks ties.
- **Primary:** one first pick per game, hit if R5 IoU ≥ 80%.
  Compare full minus restricted with paired exact two-sided
  McNemar p < .05. Require positive lift and no mean IoU decline
  for the better menu to be recommended. Include all quality-passing
  games, even if no qualifying disk exists. No retries.
- Report Wilson 95% intervals, gains and losses, paired bootstrap intervals
  (10,000 resamples) for hit-rate and mean-IoU differences,
  choice overlap, winner availability, ranks and tie sensitivity.
  Replicate the comparison to frozen Fan as secondary. Additional
  controls and any pooled counts are descriptive, not promotion tests.

Frozen Evidence 513 SHA-256: `833e2a509aad8a0d1e3c2f025a27e72d7df0aa80b6bb24d3e613fcfa6e2a88de`.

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

## Replication freeze

The original model, prior results, code and parameters matched
their receipts. All 12 Evidence tests passed, including synthetic
tie, rank, no-winner and paired-score cases. The separate
replication runner has no fit step. Its receipt includes the
original model hash and the new intake and diagnostics code hashes.

Protocol SHA-256: `da5d0c549673a544fca087c43dd32cac26a9830de913bf546cbb9d55823b0962`.

## Final archive intake

The nine previous selection screens matched. All 192 games
passed quality checks; none were replaced. No shared keys or
aliases with the prior games. Minimum joint R1–R2 separation
was 6.03 px against earlier windows and 8.34 px within the new
window, both above the registered 6 px exclusion. No eligible
holdout games remain in this pinned archive after this batch.

Intake SHA-256: `32c40e65f72b591672b6de8fcac6227f89406bc93c3a031d65a89da82c09e428`.

## Candidate sets and controls

At 2026-12-28T18:23:30.573479+00:00 the full candidate grid hash,
original 64 distinct candidates per game, eight-candidate
subsets and frozen control choices were sealed from R1–R4.
The two Evidence arms will share one probability table.

Control SHA-256: `adb59d2e54fbc904b4d4996173087dc10395b4e409aaf6eb2ff5f8c4e0aa5760`.

## First picks before grading

At 2026-12-28T18:24:00.212260+00:00, all 98,496 candidate probabilities
and one choice per game for each Evidence arm were sealed.
All probabilities matched exactly after independently shuffling
the candidate order in each game and restoring global IDs.
The menus and frozen controls replayed byte for byte.

Selections SHA-256: `3eeef3c8c344497f5f019dee844b2bbaa24db45d8350f0d3e2c016b04bff82bf`.

## Replication results — 192 held-out E-District games

**13 first hits with all 513 vs 10 with the original 64.** Both
sets contained a qualifying disk in all 192 games. The extra
449 candidates changed the pick 101 times, but changed hit versus
miss only nine times. The larger set gained six hits and lost
three. This does not establish that either menu is better.

| First pick | Hits /192 | Rate | Wilson 95% | Mean IoU |
|---|---:|---:|---:|---:|
| Evidence 513 | 13 | 6.77% | 4.00%–11.24% | 36.41% |
| Same scores, original 64 | 10 | 5.21% | 2.85%–9.32% | 35.17% |
| Frozen Fan | 12 | 6.25% | 3.61%–10.61% | 33.37% |
| Same scores, Fan's eight | 12 | 6.25% | 3.61%–10.61% | 33.86% |
| Frozen movement mass | 14 | 7.29% | 4.39%–11.87% | 35.28% |
| Frozen Duet | 8 | 4.17% | 2.13%–8.01% | 36.41% |
| Frozen Merit | 12 | 6.25% | 3.61%–10.61% | 34.59% |
| Frozen Arbiter 64 | 5 | 2.60% | 1.12%–5.95% | 30.30% |
| Original pick | 7 | 3.65% | 1.78%–7.33% | 26.68% |

### What changed on the same games?

| Pick comparison | Both hit | Only 513 hit | Only 64 hit | Neither hit |
|---|---:|---:|---:|---:|
| Identical picks (91) | 5 | 0 | 0 | 86 |
| Different picks (101) | 2 | 6 | 3 | 90 |
| All games (192) | 7 | 6 | 3 | 176 |

- **Primary, 513 minus 64:** +1.56 percentage points in hit rate
  (paired bootstrap 95% interval −1.56 to +4.69; exact two-sided
  McNemar p = .5078). Mean IoU rose 1.24 points (95% interval
  −0.09 to +2.64). Both intervals use 10,000 paired resamples.
  The registered decision threshold was not met.
- **Secondary, 513 minus Fan:** +0.52 points, 13 gains and 12
  losses (95% interval −4.69 to +5.73; exact p = 1.0000).
  The earlier +3.25-point lead narrowed to one extra hit here.
  The 64 version gained 10 and lost 12 vs Fan. Other comparisons
  are descriptive. No model was promoted or retrained.

### Why availability and ranking differ

- Of 98,496 disks, 2,131 met the threshold. A uniformly random
  first pick over 513 would average 4.15 hits. The first winning
  disk ranked 33rd at the median. The highest-scoring 1, 5, 10,
  32 and 64 disks contained a winner in 13, 28, 47, 95 and 119
  games. In contrast, the original geometry-based 64 contained a
  winner in 192 games. Fan's eight contained one in 67 games.
  Only the first pick counts for scoring.
- Top scores tied in 90 games for 513 and 64 games for the
  restricted version. Only three and two ties, respectively,
  included both a hit and a miss. Uniform tie-breaking would
  average 12.83 and 9.53 hits. No recorded pick changed.
- The unrestricted top probability averaged 6.25% vs 6.77%
  observed. Candidate Brier score was 0.020882. These are
  diagnostics; 192 games, not 98,496 disks, are the sample.

### Context, not another independent test

The original 400 favored 64 by two hits; these 192 favored
513 by three. Across both windows the same frozen model scored
41/592 (6.93%) vs 40/592 (6.76%). The original 64 contained an
80% winner in **592/592**. For this map and archive, ranking
the available choices is the outstanding problem. The combined
counts are descriptive because the first window informed this
test. No inference about live blind results or other maps.

The control, selection and report digests reproduced on read-only
replay. Independent scalar and vector IoU agreed within 1e-9
on every disk and classified all threshold hits identically.
Future independent comparisons require fresh, disjoint games.

Report SHA-256: `66ef6e9349f8c813b23965ccb6144414c984f9f92620e0688efe0bccbcd59a2b`.
