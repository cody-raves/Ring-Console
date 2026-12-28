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
restricted comparisons were sealed at Monday, December 28, 2026 10:16:50 AM.
All probabilities matched after independently shuffling the 513
candidate rows per game and restoring their physical identities.
The frozen candidate menus and controls replayed exactly.

Selections SHA-256: `19b454c77b589ca77ad991929f0f2c55085b28802f71c0f1b0f6144bc745e2e4`.
