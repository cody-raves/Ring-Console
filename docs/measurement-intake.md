# R5 measurement and fresh-data checkpoint

Follows the [predictability audit](predictability-audit.md). Research branch only.
No changes to past predictions, model weights, experiments or blind records.

## Protocol before comparison

1. Check all 142 unflagged World’s Edge / Storm Point tournament histories
   in the pinned diagnostic roster. Require the original export’s hash
   and correct frame. Independently locate R4 and R5 strokes using the
   map’s nominal size bands, not the archived centers or ending marker.
   Require at least 75% angular support and at most two source pixels
   disagreement between angular subsets. Report failures without replacing
   them. Compare unsnapped estimates in 1,355-panel pixels, including
   whether perfect-angle reach at 80% coverage changes under the old control.
   This is Atlas export reproducibility, not live HUD or server ground truth.
2. Keep new acquisitions in a separate intake. Report source, duplicate,
   geometry and comparability limits before any use. No acquisition here
   counts as a prospective prediction or a new validation win.
3. Distinguish client display, upstream inputs and actual placement logic.
   A reader of a center is not the code that chose it.
4. Future tests must let distance vary. Default to center plus 64 bearings
   at each of eight distances (12.5% increments through 100% of available
   travel). A fixed 87.5% sweep is a historical comparator only.
   Compare one first pick per match, with hindsight availability separate.
   Do not use target geometry to construct the menu.

## Independent rim check A

All 142 tournament source hashes and panel registrations checked out.
The independent pass used annular voting and subpixel band midpoints
with alternating 15-degree arc blocks. No archive center or ending marker
guided the fit. Estimates were sealed before reading comparison labels.

| Group | Both pass | R4 fails | R5 fails | Old → new reachable among pairs |
|---|---:|---:|---:|---:|
| World’s Edge | 57/73 | 8 | 11 | 41 → 41 |
| Storm Point | 39/69 | 16 | 25 | 22 → 22 |
| Combined | 96/142 | 24 | 36 | 63 → 63 |

No individual reachability flip under either the 64-way or continuous-angle
historical control. This is **not** 63 winning forecasts. R4/R5 failures
overlap in 14 games. All 46 excluded pairs were originally reachable
(109 total minus 63 retained). Failure is selective; do not generalize
the pass rate or precision to missing cases.

| Absolute difference, 1,355-panel units | Median | p95 | Max |
|---|---:|---:|---:|
| R4 center | .018 | .139 | .232 |
| R4 radius | .082 | .128 | .184 |
| R5 center | .018 | .306 | .377 |
| R5 radius | .066 | .144 | .199 |
| Travel, px | .016 | .373 | .496 |
| Travel / measured room, percentage points | .126 | 2.336 | 3.199 |

Check A reproduced: measurements `ff83bd547bad351d6992c057275a13f6fdc80ce416640b03526fed0d347b1e63`,
report `0688b4ed3635098716cb746f3107dfcf479fa2abbb6b9b159e2d57af0b80dfec`.
Exploratory follow-up B: permit separated bands on one ray only with an
unambiguous closest midpoint; keep the same support and agreement gates.
Never overwrite check A.

## Exploratory check B and intake

B paired separated stroke edges, requiring at least 0.5 raw pixels of
separation and a 0.5-pixel lead over any competing midpoint. The same
angular support, split and radius checks applied to all 142. It retained
every pair from A and recovered 44 more, all previously reachable. **140/142**
passed (72 WE, 68 SP). One pair per map remains unresolved. On the 140,
107 were reachable under both old and remeasured geometry with **zero**
individual changes at perfect angle or 64 headings. R5 center difference
median / p95 / maximum: .015 / .188 / .218 panel px; radius .057 / .090 /
.160. Travel difference .018 / .245 / .302 px. This checks two readings of
the same drawing, not the game’s true coordinates. B was added after A;
it is not an independent replication. B verified report:
`6eff900cc36b8d47c4074f0674757cd8046ddd7d73b98ad719501a34c8efee6e`.

### Newly acquired ≠ newly played

Two research-only cohorts, kept outside all existing stores. No lookup,
training, evaluation or upload of raw records. **Zero new blind results.**

- [Apex-Ring-Searcher, March 2024](https://github.com/BoYanZh/Apex-Ring-Searcher/tree/dd02fb44a6306c9415e9cc3e78860b689b0161f6/src/lib/assets):
  WE and SP only, first five circles only. Use its 16,384 coordinate scale;
  require the dominant exact schedule for each map, integer coordinates
  in range and containment within two source units. Collapse identical
  first-five geometry. Exclude both sides of any remaining same-map
  near opening (Euclidean distance ≤6 panel pixels in concatenated R1/R2
  centers), also checking against the 443 + 142 eligible histories and
  all rows of the other intake. No reserved or blind comparison. The
  screening is exploratory: schedules were inspected before filtering.
  Store R1–R4 and R5 separately.

| Map | Source | ≥5 rings | Schedule + geometry | Distinct | Near excluded | Quarantined |
|---|---:|---:|---:|---:|---:|---:|
| WE | 5,595 | 5,222 | 3,927 | 3,269 | 188 | 3,081 |
| SP | 3,691 | 3,362 | 2,262 | 1,879 | 121 | 1,758 |
| Total | 9,286 | 8,584 | 6,189 | 5,148 | 309 | 4,839 |

- [Four-ring ALGS export, June 2026](https://github.com/Ge1sT0327/ALGS-circle-prediction-project/tree/d718be398f2b4b7ea554c701c7d8d896407c1c12/collected_data):
  460 rows, 451 distinct paths, 444 plausible after its own rounding and
  near-opening screens (155 WE, 242 SP, 47 ED). No paired R5. Do not
  impute a fifth circle from an aggregate ending map.
- 40 unmatched loose download filenames reduced to 18 unassigned file
  hashes after exact deduplication. No cohort provenance; none admitted.

These are not necessarily unique matches across all sources. Old map
builds, coordinate registration, game modes, event provenance and
sampling bias remain unresolved. Do not pool with current-season data.
Both intake receipts reproduced: five-ring
`679f71c4cf834fc8ae30fffd469d7e1889529a6db7f534a4328c70fed318b433`;
four-ring `4d7af1d4c830681d72f198d592885295f37047597d653aa3aafe6a5c47ddbe0f`.

Next check, only on the previously studied 443 and 142: compare menu
availability and probability of hitting with one uniformly random choice
using the new variable distances and the historical fixed control.
This cannot demonstrate better first-pick skill.

## Variable-distance check on the original history

The new research entry point constructs 513 circles from the measured
prefix, preserving the nominal child radius. It requires the complete
ordered menu and a finite score for each option before selecting one.
The 64-at-87.5% subset is diagnostic only. Old entry points are unchanged.
Four synthetic tests cover geometry, all distances, ties, tampering,
fixed-only grids and input leakage. Sealed the menu before loading the
R5 target. All 17 existing Origin receipt chains verified.

| R5 group | Old grid reachable | Variable reachable | Uniform hit, old → variable |
|---|---:|---:|---:|
| Public | 344/443 | 443/443 | 4.14% → 1.94% |
| Tournament | 109/142 | 142/142 | 4.03% → 1.96% |

A winning option means ≥80% disk IoU **somewhere** in the menu, with
hindsight. No learned scores or forecasts here. The median game has
nine winning options instead of three, but the menu is eight times as
large. The uniform baseline averages each game's fraction of winning
options; it is not an estimate of model accuracy. All 132 previously
unreachable cases now have an option. Changing travel fixed this menu
constraint; selection is still unproven. The extra candidates are
geometrically nested, not necessarily valid under unknown terrain rules.
These are the original archived measurements on all 585 histories,
not scores on the 140 rechecked subset or either new intake.
Verified report `5ce1c16baa1ed2d13850a4e5a2ff01f5bbf12da73d85a8e2744d47fb8281ab07`.

## Additional source check — protocol

[Apex Ring Lab, 2026 match records](https://github.com/eastiro/apex-ring-lab/tree/235150fd2a923b9b21ed74448441763165eebd88/data)
lists per-stage end positions and radii in game and registered grid units.
It may share upstream data with Atlas, so test agreement, not independence.

- Use only Y6 Split 2 Pro League / Playoffs WE and SP for comparison
  against the 142 eligible tournament paths. Pair within map and event
  by unique R1–R2 center matches within joint 6 px (1,355 panel, direct
  16,384 scaling, no fitting). No later information for pairing. Seal
  pairs before comparing R4/R5. Report unmatched, incomplete and discordant
  records, displacement as a fraction of radius difference, change in
  fixed-control reach and size of discrepancies. No label corrections.
- Keep the November 2026 last-chance qualifier (LCQ) event separate as
  potential fresh historical data. Screen stage completeness, schedule,
  containment, IDs and near openings against eligible history and the two
  other intakes. Seal the outcomes separately from input prefixes; no
  prediction, scoring, training or pooling on LCQ.

### Cross-source results

All 142 openings matched one-to-one using only R1/R2, with no later
rings used to resolve ambiguity. Worst joint gap 2.018 panel px. All
142 had five complete circles. The two Atlas cases lacking an independent
stroke pair remain flagged as such; this other check compares archived
coordinates to a separate record and does not waive the stroke gates.

| Group | Pairs | R5 center difference median / p95 | R5 radius difference median / p95 | Historical control reach | Gained / lost |
|---|---:|---:|---:|---:|---:|
| WE | 73 | .673 / 1.230 px | .356 / .968 px | 57 → 57 | 1 / 1 |
| SP | 69 | .966 / 1.714 px | .008 / 1.315 px | 52 → 53 | 1 / 0 |
| All | 142 | .853 / 1.600 px | .356 / .968 px | 109 → 110 | 2 / 1 |

Median absolute R4 center difference .788 px, R5 maximum center
difference 2.051 px. Absolute R4→R5 travel difference .363 px median,
1.090 px p95. As a share of each source's measured radius gap that
was 1.48 / 5.10 percentage points (median / p95). Three individual
reachability flips for both perfect-angle and 64-way controls, net one
extra reachable game. This is a sensitivity check, not changes to any
actual prediction or a claim that either source is ground truth.
Source disagreement matters near the boundary but does not explain
the fixed-distance shortfall on these games.

**Fresh historical comparison pool:** 155 November LCQ records complete.
Five WE candidates were flagged (three near prior or non-LCQ openings,
three near the other sources, one in both sets). Retained **150** in
quarantine: 43 WE, 49 SP, 58 ED. First four stages stored separately
from the fifth. No raw match IDs published. As an additional prefix-only
check, none of the 92 WE/SP histories were within 6 panel px of a single
local WE/SP lookup trajectory at every R2–R4 center. This does not
screen ED, all models, reserved sets or prior human exposure. No LCQ
predictions or analyses of R5 success. This is not live collection.

Verified cross-source receipt:
`488eb606e396a88f7a029f55dc9e9b247d9d625c07a20e8f4789fbea4ef9e208`.

## Offline client follow-up

- The active field passes a normalized radius to a floating-point UI
  setter. Both immediate and queued writes preserve finite float32
  values; a separate integer path truncates. A synthetic round trip
  through the 65,536 scaling step kept all 32,001 test radii from
  2,000 through 4,000 in 1/16 steps. The safe-zone preview uses a
  separate objective-area layer and can track a floating-point entity
  object scale, distinct from map zoom. Neither reader demonstrated
  whole-unit rounding. This is not a test of upstream quantization,
  shaders, the Atlas renderer or the live detector. The nominal
  2560×1440 default unzoomed full-map width is 1354.67 px.
- In the staged script utility that generates 32 trial positions, the
  first requested point has **no previous selections** to space against.
  The first shuffled point therefore passes. A 32-order synthetic control
  returned 32 different first items, not a best-of-32 terrain ranking.
  A prior point and an impossible spacing requirement forced fallback.
  No ordinary BR caller was established.
- A compiled entity rejection does occur before a nearby 3D sample
  check in a special placement path. Visible script calls are from two
  abilities, Riot Drill and Fuse Bunker Buster. A next-zone beacon in
  that context is an object rejected for placement, not evidence of
  a ring rule. No ordinary-BR caller or implementation of
  `IsPositionGoodForAnEndRing` was recovered.

**Decision:** retain the original labels and their uncertainty. For
current live evidence, a separate prospective capture must compare the
same ring as stationary HUD4 preview and HUD5 outer field after registering
landmarks. For the next historical test, freeze one variable-travel
selection rule and the matched controls before revealing LCQ outcomes,
and first complete provenance, lookup and version checks. No selector
promotion or additional tuning on the 585.

Next: [Inverse 01](inverse-01.md).
