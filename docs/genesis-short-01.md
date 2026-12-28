# Genesis Short 01 — when does the fitted minimum overstate travel?

**Credit:** [Faxer07 / Ring-PredictV1-Apex](https://github.com/Faxer07/Ring-PredictV1-Apex/blob/0c7f083813258ce87521fae1dd1cbdb9c8be6cd7/README.md#L160-L175)
for the radius-dependent reverse hypothesis and prior observation of near-stationary
exceptions; [eastiro / Apex Ring Lab](https://github.com/eastiro/apex-ring-lab/tree/235150fd2a923b9b21ed74448441763165eebd88/data)
for versioned match records from Apex Legends Status. Independent research
using [our frozen Backchain 01 equations](genesis-backchain-01.md), not
a test of Faxer07's constants or an assertion about live server code.

## Discovery only: 38 failures, not 38 known overrides

The old 186 matches are now discovery data. Across 744 transitions in
reverse, 38 fell more than 2 panel pixels below the predicted minimum,
in 36 games (WE 8, SP 7, ED 23 steps). R5→4: 5; R4→3: 6; R3→2: 13;
R2→1: 14. 31/38 missed by less than a tenth of available travel.
All 23 ED shortfalls were under 10 px. All eight WE misses were R2→1.
On SP, five R5→4 moves were within 0.02 px of stationary, four of
which broke the minimum. Their projected coordinates differ by about one
export tick per axis. Compare the underlying coordinates too.
No live, reserved or blind results. No explanatory information comes from
counting only failures: all four steps of each game enter risk estimation.

## Protocol before test access

- Freeze all original predictors. Use only the 186 scored games to evolve
  research risk rules. Target stays fixed: actual travel < Backchain minimum
  minus 2 px. No changing the threshold to erase failures. Predict each
  step from the inner center, map and radius schedule, **never** the outer
  center being tested or a later step's diagnostic. This is conditional
  reconstruction, not forward accuracy. Freeze rules and checksums on
  GitHub before loading external test records, then batch all predictions
  before computing outcomes.
- Base: smoothed frequency by map and reverse step, zero for impossible
  violations. Genesis evolves additive log-odds edits on top of base
  (48 cycles, seed 2812, bounded sparse terms, delete terms to challenge
  leaders). Geometry uses raw edge pressure, saturation, proximity to
  saturation, minimum travel, scale and boundary. Terrain adds obstruction
  of possible expansion centers within the fitted cone, with the identical
  search on 90°-rotated mask samples as a negative control. Combined adds
  an explicit SP R5→4 near-stay probability to a terrain rule trained
  without near-stays. Compare against a separate simple radial diagnostic:
  how often would travel ≤2 px occur even with the floor removed?
  Check raw starting/ending coordinates and schedule changes, not just
  rendered duplicates. These observations cannot distinguish server retries
  from source artifacts conclusively.
- Primary: ED Split 2 Pro League + Playoffs. Replication: ED Split 1
  Pro League. Separate SP Split 1 Pro League for the near-stay signal.
  No new WE group established. Require verified projections, unique IDs,
  complete first five and matching schedule, nesting within 4 px. Remove
  both sides of any same-map near opening (joint R1–2 centers ≤6 px),
  also checking 443 development and non-test Eastiro openings. These
  matches are unseen by this learner, not a chronological or hypothesis-blind
  test: prior duplicate screening used openings and public research examined
  the overarching archive.
- Primary comparison: geometry minus base Brier score (mean squared
  probability error; lower is better). Require paired whole-match 95%
  bootstrap upper bound below zero on pooled Split 2 ED and a negative
  point estimate on Split 1 ED (10,000 draws, seed 2812). Secondary:
  top-decile concentration, terrain vs geometry and rotated control,
  combined vs terrain, and near-stays (≤2 px) vs an independent smooth
  floor-free upper bound on SP. Separately report incidence ≤0.02 px.
  No retry inference from recurrence alone; no post-test tuning.

## Discovery rule lock

The [registered test](https://github.com/cody-raves/Ring-Console/commit/5af7c14abadc2c9e5a26b22843fc987c9c511e3d)
uses within-step observations, not an R5-only rollout. Six synthetic
checks passed, including isolation from other centers, the frozen
distance law, terrain rotation, probabilities and bootstrap.

Let z = (d + aR − b)/w before clipping in Backchain 01. At z=1 the
model first demands the entire travel budget. Define shoulder s =
max(0,1−|z−1|/0.20). Start from Jeffreys-smoothed map/stage failure
rates among possible failures. When the frozen minimum exceeds 2 px,
add to log odds:

    −1 − 2 × I(z > 1.2) + gap / 210 + 2 × s

Otherwise predict zero. The search with real terrain retained this same
rule. The 90° placebo chose a different four-term rule. The combined
arm learned the same edits with ≤2 px shifts excluded from its rate fit
and a 5/86 stay probability mixed in on SP R5→4 only. Total proposals
across four 48-cycle runs: 4,958. Discovery-replay SHA-256:
`bc876b4663fdae80c1e8d691df0c2e02425d61ce0a8742ba080686adc7bc9761`.

Secondary descriptive breakdown on eligible steps: compare z in
[0.8,1.2] vs outside, and specifically the bands [0.8,1), [1,1.2]
and >1.2. Leave raw centers private. A concentration at the shoulder
would point to a weakness in our model's transition, not prove a server
threshold.

## Event probability lock

[Rules frozen before test access](https://github.com/cody-raves/Ring-Console/commit/76789a0828e07203f6bf8f872e1776cfb6398289).
264 raw, one incomplete SP game and one ED opening near another event
removed. Retained **262 games / 1,048 moves**. ED: 83 Split 2 league +
20 playoffs, 79 Split 1 league. SP: 80 Split 1 league. The screened
roster, frozen floors and five probability vectors were sealed before
calculating transfer shortfalls or scoring:
`b9e1305547039dc3d425e7690e345dd2ffe1be25a7a4f43367875a9ea1f4ff76`.
