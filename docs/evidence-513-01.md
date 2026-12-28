# Evidence 513 — learn from every R5 win and loss

Does scoring the whole field before any cuts beat the frozen
[Fan](genesis-fan-01.md) selector? A qualifying disk has at least
80% intersection-over-union with R5. Only one first pick counts.

## Registered before fitting

- Use all eight already scored Placement windows through
  [Merit](arbiter-merit-01.md): 5,635 games (2,893 E-District,
  1,849 Storm Point, 893 World's Edge). Keep games intact. All 513
  disks per game: stay plus eight travel distances × 64 headings.
  Label every qualifying disk positive and every other disk negative.
  No thinning, picking a single correct label, rebalancing or
  treating the 2,890,755 examples as independent matches.
- Fit one shared binary classifier: scikit-learn histogram gradient
  boosting, log loss, 64 rounds, learning rate .08, at most 12 leaves,
  minimum 1,800 examples per leaf, L2 10, 128 bins, seed 289401,
  no early stopping or hyperparameter search. These are estimated
  chances for individual disks, not a softmax over a single winner.
- Inputs: map and R1–R4 only, candidate travel and location,
  directions relative to recent pulls and map center, turn and
  travel history, static terrain and the frozen 443-game movement
  reference. No rank, slot, prior shortlist membership, game ID or
  later outcome as a feature. Highest probability across **all 513**
  wins, with stable physical-ID ties. Check order invariance.
- Freeze before the next 400 E-District games in pinned archive
  hash order (2894–3293). Use previous schedule, identity, alias,
  near-opening, estimate and geometry exclusions; no replacements.
  Reserve 192 games. Historical test only: no unused SP or WE games
  in this archive. No blind data, live calls or existing model edits.
- Publish the model digest and then seal full probability tables,
  first picks and controls before grading. **Primary:** first hits
  vs frozen Fan on the same games. Require positive change, paired
  exact two-sided p < .05 and no average IoU decline for a win.
  Also require the same vs frozen movement mass and Duet before
  recommending replacement. No automatic promotion or retries.
- Compare identical scores restricted to Fan's eight and the
  [original 64](genesis-elimination-01.md) to isolate candidate
  access. Report first hits, paired gains/losses, Wilson intervals,
  10,000 paired game bootstrap resamples for lift, winner ranks,
  top-choice calibration and candidate Brier score. Top-k availability
  and probability diagnostics are descriptive, not new first picks.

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

## Model freeze before intake

Eight synthetic tests passed. All eight previous Placement rosters
and opening screens matched their receipts. The 5,635 training
games contributed 62,592 qualifying disks and 2,828,163 misses
(2.17% positive). These are correlated labels, not independent games.

One 64-tree fit used 24 inputs. The numeric tree export reproduced
the training probabilities within 1e-12 for every disk. Deterministic
refitting reproduced the same digest. No published weights, private
game data or changes to frozen models.

Model SHA-256: `833e2a509aad8a0d1e3c2f025a27e72d7df0aa80b6bb24d3e613fcfa6e2a88de`.

## Holdout intake

All 400 E-District games passed quality checks with no replacements.
The joint opening separation was above six pixels both within the
test set and against prior windows. No identity or alias overlap.
192 games remain reserved.

Intake SHA-256: `70af54355836341af168aee666a6b23deb715750ed04ac075ddd7ce14ba09662`.

## Grid and frozen controls

At 2026-12-28T18:16:24.844890+00:00 the full grid hash, prior 64- and
eight-disk subsets, and frozen comparisons were sealed. The
subsets are used for comparison only, never as classifier inputs.

Control SHA-256: `35f0e7f81318d2e145359f04c752e5389a0e9e82a50e10f5ccaedcaa99316efc`.

## First choices before scoring

All 205,200 probability estimates, 400 first picks and both
restricted comparisons were sealed at 2026-12-28T18:16:50.040456+00:00.
All probabilities matched after independently shuffling the 513
candidate rows per game and restoring their physical identities.
The frozen candidate menus and controls replayed exactly.

Selections SHA-256: `19b454c77b589ca77ad991929f0f2c55085b28802f71c0f1b0f6144bc745e2e4`.

## Held-out results — 400 E-District games

**Evidence 513 selected 28 winners first vs 15 for frozen Fan.**
It gained 26 hits and lost 13 on the same games. Mean overlap
also rose. The primary exact test (p = .0533) did not meet the
registered .05 threshold. The comparison with movement mass
also fell short. Promising on this batch, not a replacement.

| First choice | Hits /400 | Hit rate | Wilson 95% | Mean IoU |
|---|---:|---:|---:|---:|
| Evidence 513 | 28 | 7.00% | 4.89%–9.93% | 35.48% |
| Frozen Fan (8) | 15 | 3.75% | 2.29%–6.09% | 31.82% |
| Same scores restricted to 8 | 26 | 6.50% | 4.47%–9.35% | 33.32% |
| Same scores restricted to 64 | 30 | 7.50% | 5.30%–10.50% | 34.65% |
| Frozen movement mass (64) | 19 | 4.75% | 3.06%–7.30% | 33.07% |
| Frozen Duet | 14 | 3.50% | 2.10%–5.79% | 33.84% |
| Frozen Merit | 20 | 5.00% | 3.26%–7.60% | 33.84% |
| Frozen Arbiter 64 | 13 | 3.25% | 1.91%–5.48% | 31.66% |
| Original pick | 12 | 3.00% | 1.72%–5.17% | 27.56% |

Paired comparisons are unrestricted Evidence minus each control.
Lift and percentile bootstrap intervals are percentage points.
Exact two-sided p-values use discordant games, without multiple
comparison adjustment. The bootstrap interval for Fan excludes
zero narrowly; the preregistered decision uses the exact test.

| Control | Gained | Lost | Lift | 95% interval | p |
|---|---:|---:|---:|---:|---:|
| Frozen Fan (8) | 26 | 13 | 3.25 | 0.25 to 6.25 | 0.0533 |
| Frozen movement mass (64) | 20 | 11 | 2.25 | -0.50 to 5.00 | 0.1496 |
| Frozen Duet | 26 | 12 | 3.50 | 0.50 to 6.50 | 0.0336 |
| Frozen Merit | 18 | 10 | 2.00 | -0.50 to 4.50 | 0.1849 |
| Same scores restricted to 64 | 3 | 5 | -0.50 | -2.00 to 0.75 | 0.7266 |
| Same scores restricted to 8 | 14 | 12 | 0.50 | -2.00 to 3.00 | 0.8450 |

### What did scoring all candidates change?

- Fan's eight contained at least one winning disk in 106 games.
  On those exact menus the classifier picked 26 winners vs 15
  for Fan. This descriptive gain of 11 came with no extra options.
- All 400 games had a winner in both the 64 and 513 sets. Restricting
  these scores to 64 gave 30 hits. Full selection went outside
  those 64 in 233 games (13 hits), but gained only three hits
  while losing five compared to the restricted choice.
- The unrestricted pick fell outside the eight in 312 games
  (18 hits). Relative to restricting identical scores to eight,
  14 games improved and 12 got worse. Neither comparison establishes
  a benefit from widening the menu. The classifier also had more
  training games than Fan, so this does not isolate model architecture.

### Ranking, calibration and ties

The first winning disk's median rank was 41.5. The top 1, 5, 10,
32 and 64 by classifier score contained a winner in 28, 60, 95,
182 and 244 games respectively. These are not additional first
picks. The 64 highest scores are not the geometrically distributed
64 comparison candidates.

The mean predicted chance on the top disk was 6.36% vs 7.00%
observed. This is one aggregate check, not proof of calibration.
Across 205,200 disks, 4,625 qualified (2.25%), equivalent to
9.02 expected first hits for uniform random choice over 400 games.
Candidate Brier score was 0.021770 (lower is better). Games, not
candidate rows, are the units for inference.

Top scores tied on 178/400 unrestricted choices. Post-score
sensitivity check: only 11 games had both a winner and a miss
among tied leaders. Uniformly breaking ties would average 27.5
hits instead of the recorded 28. The 64 and eight restrictions
had 115 and four tied maxima, respectively. No calls were changed.

Model, control, probability and report digests reproduced.
Independent scalar IoU agreed to within 1e-9 on every candidate
with identical threshold labels. No promotion or post-test fit.
These 400 games are now spent. This is one historical map, not
a blind live or future-season result. A future replication should
keep the classifier fixed and declare its primary menu in advance.

Report SHA-256: `aab325dae500b3511f782473c0c21f7f2a7093e56c1738d5ef3e1237f2736bb0`.
