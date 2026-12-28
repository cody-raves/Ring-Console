# Genesis Stride 01 — choose R5 travel before bearing

[Genesis Mass](genesis-mass-01.md) found that in 180 of 800 games
even a perfect heading could not rescue 87.5% travel. A useful
predictor must also avoid discarding first hits at long travel.

## Registered before fitting

- New research selector only. Existing models, [64-candidate safety
  set](genesis-elimination-01.md), live blind records and the 443
  game reference bank remain unchanged. Use only measured R1–R4
  and map at prediction time. No new disks or interpolation.
- Develop on the already scored SP and ED games from Arbiter 64
  (586) and Genesis Mass (800). Replay frozen predictions and
  labels, then treat these 1,386 games as spent training data.
- **Stage one:** choose 87.5%, 62.5%, 37.5% or 12.5% of available
  center movement using only prior movement lengths, relative
  turns, location and map. These four distances are on every
  shortlist. Never use candidate bearing scores or the incumbent
  to decide the distance. Protect the prior long-pull/outer-location
  region (≥90% R4 pull and normalized panel radius >.60) at 87.5%.
- **Stage two:** within the chosen travel take the highest frozen
  movement-mass score; ties in Sieve order. This isolates shortening.
  Keep all games, no abstention. Separately score the same rule
  without protection, frozen previous Genesis and original pick,
  continuation, and a distance-only learner that optimizes radial
  feasibility instead of first hits. No post-test switching.
- Genesis evolves sparse preferences over the four distances for
  96 cycles per objective. Contrast switches with always 87.5%.
  Require net gain beyond the best block and best game and gains
  in ≥3 of 5 deterministic game blocks. Remove terms to challenge
  the leader. If no rule passes, retain the long distance. First
  hits are the primary search objective; mean IoU breaks ties.
- Fresh historical test: next 400 SP and 400 ED, hash ranks
  1294–1693, same pinned archive, opening, alias, measurement,
  range and nesting checks. No replacements. No fresh WE records
  remain. These are disjoint games, not a new season or a live test.
- **Primary:** proportion of games with first disk IoU ≥80% vs
  frozen movement mass, paired two-sided exact p < .05, positive
  net hits, no map losing hits and no mean IoU drop to support
  replacement. Paired 10,000-game-resample intervals for lift.
  All other comparisons descriptive. Report how many games
  required shortening, how many were flagged, and how many
  gained/lost a geometrically feasible distance and a first hit.
  Publish fit before intake, then hashes of travel choices and
  final rankings before grading. No tuning or promotion.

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

## Frozen distance rules before intake

Seven synthetic tests passed. Replaying both prior movement rankings
reproduced all slots and the two control hit totals. The first-hit
search tested 3,487 proposals. Its best rule shortens from 87.5%
to **62.5%** when outside the protected region and:

`−(c−b) + 0.5(b−a) + outward + straight > 1`

Here a, b, c are the first three movements divided by available
travel and capped at 1. Outward is the cosine of R3→R4 relative to
the outward map-center axis at R4. Straight is 1 when the two most
recent movements form a turn under 60°, else 0. No shorter shell
term survived. The separate radial feasibility search tested 2,840
proposals and found no passing switch; it defaults to 87.5%.

**Training only:** shortening in 255/1,386 games produced 126 first
hits vs 120 (+11, −5). Of the switched games 75 needed less than
87.5% for a hit to be possible. The chosen distance recovered
geometric feasibility in 53 games but lost it in 129. That cost
is a reason to inspect both outcomes in the new test.

Rule SHA-256: `a5585c87908443bffa3eab86883580d8dc36e812e2d8545a4b07ade39386320a`.

## Distance seal before bearing selection

All 800 selected games passed, no replacements, 1,948 eligible
games held back. The fitted rules replayed identically. Using
prefixes only, Genesis shortened in 149/800. Travel locked
at 2026-12-28T09:10:32.751542+00:00 before running the direction scorer.

- Intake SHA-256: `6f2179a4abbb036648917ec0c4996466c284561ad43cc9235349d424759695fc`
- Distance SHA-256: `d024f908234333c1ec53e1c9e2e7e62f4cb37281a09f5c584fefb101ea433630`

## Prediction seal before scoring R5 outcomes

Travel replayed identically. Shortlists and rankings were
sealed at 2026-12-28T09:11:04.539518+00:00, linked to the earlier travel record.

Predictions SHA-256: `e053acd6e3c689051d96c04d1678ba5990970152fc124e1980134cadf56351f4`.
