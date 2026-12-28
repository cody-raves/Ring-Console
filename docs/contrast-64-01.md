# Genesis + Arbiter: Contrast 64

Can a selector trained to compare **the 64 choices in the same
game** pick more R5 winners first than [frozen Evidence](evidence-513-02.md)
on exactly those choices? A hit is one first disk at ≥80% R5 IoU.

## Protocol before fitting

- Train a separate research selector on the same 5,635 Placement
  games as [Evidence 513](evidence-513-01.md). No live or blind data.
  Exclude both earlier Evidence test windows from fitting. Keep all
  existing models fixed. Use the original [geometric 64](genesis-elimination-01.md),
  not the 64 highest predictions. Same R1–R4 inputs, checked terrain,
  443-game movement reference and stable lowest global ID tie rule.
- Genesis compares every qualifying disk to the misses within
  each game. Summarize equal-game winner and miss means, and the
  chance a randomly chosen winner scores higher than a miss on
  each feature (half credit for ties). Use 2,000 game-level bootstrap resamples for descriptive intervals. Contrast travel,
  prior pulls, map location, prior movement mass, obstruction and
  local space. Training contrasts are not causal or validation wins.
- Arbiter learns one listwise selector. Start with equal preference
  over 64. Give every game with a win one unit of target mass split
  evenly among its hits. Fit 64 small trees to the difference between
  that target and the within-game softmax, with log target/predicted
  leaf corrections (0.5 smoothing, clip ±1.5, step 0.12), up to eight
  leaves, minimum 1,800 candidates per leaf, seed 640701 plus round.
  No tuning or validation-based selection. Include game context,
  disk attributes and within-game contrasts. No ID, rank, score from
  a previous test, future circles or shortlist position as predictors.
- **Fresh historical transfer**, not new live games: [Placement's
  Storm Point index](https://placement.gg/data/zones/index.json)
  lists 1,720 season 25–27 records excluded from earlier tests
  by R1 radius 30,500 rather than 31,000. Keep the actual schedule
  (30,500 / 15,000 / 8,000 / 4,000 / 2,000) and original projection.
  R1–R2 openings were previously screened, not new R5 evaluations.
  Verify registration and exclude known IDs, aliases, estimated
  positions and openings within six joint panel pixels of peers
  or prior references. Take the first 800 eligible in existing
  Genesis Motion hash order before geometry checks, no replacements;
  reserve the rest. Freeze model before intake and choices before grading.
- **Primary:** Arbiter minus frozen Evidence restricted to the same
  64. Require more hits, paired exact two-sided McNemar p < .05
  and no mean IoU decline. Keep all admitted games in the denominator.
  Report gains/losses, Wilson rates, 10,000 paired bootstrap resamples,
  ranking and hit availability. Frozen unrestricted Evidence and
  movement-mass picks are descriptive controls. Repeat the feature
  contrasts on held-out games after scoring, without retuning.
  No automatic promotion or retry.

Evidence model SHA-256: `833e2a509aad8a0d1e3c2f025a27e72d7df0aa80b6bb24d3e613fcfa6e2a88de`.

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

## Implementation checks

Eleven synthetic tests passed. They cover game weights, tie-aware
contrasts, a held-out toy signal, numeric serialization, candidate
permutations and invalid input. The 5,635 training keys and full
513-disk label matrix matched Evidence's original hashes.

Genesis describes 21 candidate attributes. Arbiter sees those,
nine map/history inputs and five deviations from the same game's
candidate means. Local clearance averages the frozen obstruction
proxy for proposals within 0.25 R5 radii; it is not a server rule.
The 64 trees use up to 64 training-quantile bins per input,
depth at most three and deterministic split tie order. Games
without a winner cannot supply a training preference, but remain
in every held-out first-pick rate.

**Source boundary:** only the R1 schedule is relaxed for this
separate test. The new intake replays the prior 1,849 Storm Point
openings and checks registration across the map, not a new fit to
the alternate profile. The historical map and mode mix can differ
from both the training archive and current matches.
