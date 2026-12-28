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

## Results — 800 new historical games

**Do not adopt the switch.** At least one 80% IoU disk existed
in every shortlist. Stride picked one first in **61/800 (7.625%)**
vs **65/800 (8.125%)** for frozen movement mass. One first hit
gained and five lost; paired difference −0.50 percentage points
(95% bootstrap −1.125 to 0.000; exact two-sided p = .219).
Only six pairs differed in hit status. This fails the replacement
criteria; it does not prove all distance-first strategies fail.

| First pick | Storm Point /400 | E-District /400 | Total /800 | Mean IoU |
|---|---:|---:|---:|---:|
| Genesis Stride | 40 | 21 | 61 | 36.23% |
| Movement mass | 43 | 22 | 65 | 35.80% |
| Feasibility learner (no switch) | 43 | 22 | 65 | 35.80% |
| Stride without protection | 10 | 17 | 27 | 32.36% |
| Previous Genesis Mass | 43 | 24 | 67 | 35.54% |
| Continue | 41 | 22 | 63 | 36.20% |
| Original | 31 | 13 | 44 | 32.66% |

Only Stride vs movement mass was primary. Higher mean overlap
did not imply more first picks above threshold. No fresh WE test.

### Where the 149 switches went wrong

Travel units are fractions of R4 radius minus R5 radius. At the
nominal half-radius step, the best possible center error for any
heading is the absolute difference in normalized travel. A hit at
87.5% therefore requires actual travel ≥70.0244% (and ≤104.9756%).
These checks use actual R5 **after** sealing.

- 194 games needed a shorter move. The rule flagged 42 and missed
  152. Short travel was needed in 42/149 switched games (28.2%)
  vs 152/651 unswitched (23.3%, descriptive Fisher p = .244).
- Of the switched games, 8/44 needed shortening on Storm Point
  and 34/105 on E-District. First hits fell by three and one
  respectively vs mass.

| Among switches: could any angle hit? | Games | Winner at 62.5% in shortlist | Stride first hits | Mass first hits |
|---|---:|---:|---:|---:|
| Only 62.5% of the two distances | 35 | 35 | 1 | 0 |
| Neither distance | 7 | 0 | 0 | 0 |
| Only 87.5% of the two distances | 89 | 0 | 0 | 5 |
| Both distances | 18 | 15 | 0 | 0 |
| Total | 149 | 50 | 1 | 5 |

The switch restored the possibility of an 80% hit in 35 games
but removed it in 89. In all 35 restored cases, a winning shorter
disk was on the actual list. The frozen bearing rule selected it
once. Across all switches it found one of the 50 available
shorter wins. Hindsight identifies a bearing problem **as well as**
a travel problem; those 50 were not predictions.

**Research implication:** preserve the long option while comparing
the best short and long alternatives. Test any switch against both
retaining the long pick and a bearing rule specific to shorter moves,
on other games. Do not tune and reconfirm on this panel.

Rule, travel choices, full rankings and grade reproduced identical
hashes. A second scalar implementation agreed on all 51,200
shortlist classifications. Historical games can be correlated;
intervals assume independent games with fixed predictions. Only
aggregate research published, no existing models or blind tests changed.

Report SHA-256: `188fec0bfa275847c197d32b1f39f2f1ece6b0846e0794a4866f620847e41622`.

Follow-up: [Genesis Duet — two optimized angles and one Arbiter pick](genesis-duet-01.md).
