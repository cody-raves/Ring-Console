# Origin 13 · Which location matters for R5?

## Protocol registered before the new replay

[Origin 12](origin-12.md) left three possibilities. Test whether a viable
point is needed **at the center**, **within one quarter of the radius**,
or **anywhere inside the disk**. The last is a necessary-space proxy for a
possible later end point, not an observation of it. No later round is read.
These are nested tests of an explicit proxy, not recovered game rules.

Use the fixed Origin 08 R5 ranking and its 64 mixed-distance candidates
from measured R1–R4. No refit or new candidates. Evaluate 133 public
E-District and 142 tournament matches (73 World's Edge, 69 Storm Point),
excluded from the 310 development games. These historical groups have
previously been analyzed; this is not a never-opened or live blind test.
Keep the live and reserved blind records out. Lock menu, masks, ranked
selections and checksums before reading the historical R5 outcomes.

- On the same 1355-pixel map grid, a point must be open in the frozen
  terrain mask and within 256 world units horizontally of a static terrain
  sample. Round centers to the nearest pixel. Use Euclidean distances to
  the nearest qualifying grid point; include equality. This measures
  support, not navigability, vertical clearance or server approval.
- For each gate keep the first passing candidate in the original order;
  if empty, restore the original first pick and report the empty set.
  Count retained games with any ≥80% IoU winner **before** fallback.
  Report first-pick hits and mean IoU across all games, plus rescues and
  losses vs unfiltered Origin. Also report the frozen 2D reference.
- Only after locking, compare the **measured** R5 with three controls:
  rotate its displacement from R4 by 90°, 180° and 270°, preserving travel
  and radius. Count violations and difference in acceptance vs the game
  average of controls. No use of observed travel for predictions.
  Report the impact of allowing one pixel of slack on actual violations.
  These controls test direction at matched travel, not a fitted null model.
- Primary directional screen: whole-game paired differences on E-District,
  19,999 centered bootstrap draws, one-sided, Holm over the three gates
  at .05; require positive difference on tournament too. Separately test
  first-pick gains vs Origin with paired exact one-sided discordant counts
  and Holm over three on E-District; require more hits and nondecreasing
  mean IoU on both groups. Report descriptive paired 95% intervals.
  No automatic promotion. Near-universal acceptance cannot identify a
  mechanism; a violation only contradicts the strict measured proxy.
- Descriptive tournament controls: repeat all gates excluding points
  strictly inside any matched base-map invalid-end disk (XY). Separately
  check for a stored survival ending **origin** inside the actual or rotated
  R5 disk, ignoring its own radius. No assumption that markers are active,
  exhaustive, version-matched to historical play, or mutually compatible.
  No corresponding matched layer assumed on E-District.

## Before replay

Protocol `eead469b84f5e33cfeb774753e468badbd287c08`. Implementation manifest
SHA-256: `165edafd821019804950440e2d3c29539c198d8a4f4d1515fd84bcbe3df9bc32`.
130 Origin tests passed, including nearest-pixel checks against direct
distances, nested gates, ties, fallback, boundary and rotation checks.
The two exported map layers matched the independently parsed source
records: 293 distinct XY exclusions and 93 ending origins on World's
Edge, 286 and 28 on Storm Point. No historical outcomes used in this
map check.

## Historical results

**Do not add any of the three gates to the predictor.** There was at
least one 80% IoU candidate in 265/275 menus. Each gate still chose
only 14/275 (5.09%) first. Reachability is a hindsight count, not a
forecast. This is an R5-only replay from measured R4, not a score for
the whole project, an opening path, or a live blind session.

| First pick | Games retaining an 80% option | Mean candidates left | Picks changed vs Origin | First hits ED / WE / SP | Mean IoU overall |
|---|---:|---:|---:|---:|---:|
| Frozen 2D reference | 265 | 64 | — | 12 / 6 / 5 | 35.16% |
| Frozen Origin rank | 265 | 64 | 0 | 6 / 5 / 3 | 33.72% |
| Center | 263 | 62.47 | 3 | 6 / 5 / 3 | 33.82% |
| Near center | 265 | 63.94 | 0 | 6 / 5 / 3 | 33.72% |
| Anywhere inside | 265 | 64 | 0 | 6 / 5 / 3 | 33.72% |

All rows use the same menu. The 2D reference got 23/275 first hits
(8.36%). No filter exhausted a menu, rescued a first hit or lost a
first hit. All three adjusted first-hit p-values were 1. The stricter
center rule lost the last available winner in two games (one ED, one
SP). Its mean IoU change was +0.10 percentage points overall (paired
95% interval −0.06 to +0.37), −0.06 on ED and +0.26 on tournament.
No gate passed either registered test.

### Did the real direction stand out?

Values in brackets are paired 95% intervals for observed minus control
acceptance in percentage points, one vote per game. Controls hold the
start, travel and radius fixed, not the terrain. They are not 825
independent matches.

| Gate | Real R5 | Rotated controls | Pooled difference | ED difference | Tournament difference |
|---|---:|---:|---:|---:|---:|
| Center | 270/275 | 800/825 | +1.21 [−0.85, +3.03] | +1.25 [−1.25, +3.51] | +1.17 [−1.88, +3.99] |
| Near center | 275/275 | 824/825 | +0.12 [0, +0.36] | +0.25 [0, +0.75] | 0 [0, 0] |
| Anywhere inside | 275/275 | 825/825 | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |

**Zero games** had the real direction pass and all three controls fail
under any primary gate. In 246 games all four passed the center rule.
Five real centers failed (two ED, three SP); two SP still failed with
one pixel of slack. ED adjusted p-values: .52545, .5292, 1. A constant
observed difference gives a degenerate bootstrap interval, not proof of
population equality. These measures cannot resolve the preferred angle.

### Authored geometry: descriptive, not used to select

On the 142 tournament games only, applying the stored exclusion disks
to the supported grid changed acceptance:

| Test | Real | Controls | Difference in points [95% interval] | Real failures after 1 px slack |
|---|---:|---:|---:|---:|
| Center outside exclusions | 111/142 | 313/426 | +4.69 [−1.88, +11.03] | 27 |
| Nearby point outside | 127/142 | 368/426 | +3.05 [−2.11, +7.98] | 12 |
| Any point outside | 140/142 | 419/426 | +0.23 [−0.94, +1.41] | 2 |
| Stored ending origin inside R5, no other checks | 34/142 | 100/426 | +0.47 [−6.10, +7.04] | — |

The nearby difference was +7.76 points on WE but −1.93 on SP.
A stored ending origin was present in 29/73 on WE and 5/69 on SP;
the controls had nearly the same rates within each map. This does not
test a randomly displaced location around a marker.

### Post-replay check of the two full-disk exceptions

Both were on Storm Point. Independent direct distances over every grid
point in all 142 tournament disks reproduced the counts. Using unrounded
centers, a **single** exclusion strictly covered each entire measured
disk with 44.03 and 6.35 map pixels to spare, respectively. This is not
a rounding discrepancy. These are different 6,000-unit exclusions, the
only two of that radius on this base map. Both have scale 1 and the
survival flag set; their XY/radius records also exist on the inspected
Hopscotch variant. That does not establish runtime activation.

Testing the static samples inside the two measured XY disks against
3D exclusion spheres instead yielded 0/737 and 0/457 clear samples.
That is not a proof about all possible heights. The archive importer
labels the tournament sources Season 30; the installed build and
historical map revision, registration and active rule set are not proven
identical. These examples contradict a **universal simultaneous XY veto
under the assumed projection and layers**, not exclusions in general.
Do not tune the radius or discard the exceptions to repair that theory.

## Parallel offline investigation

- **Compiled client:** an independently reproduced inventory covered
  451 distinct named callbacks with signatures across four registration
  groups. Only one inspected boolean signature begins with a vector:
  `CodeCallback_BreachTraceIsValidPos`. A conditional native placement
  path tests nearby 3D positions from a derived probe, then can pass a
  separately returned endpoint to this callback. The exported Riot Drill
  implementation simply returns true. So even finding a typed callback
  is not proof of a veto. A separate safe-position branch can expand
  from 16 to 128 nearby samples. These are placement controls, **not**
  verified ring-generation paths.
- **Still missing:** no matching end-ring validity entry in those 451
  or direct BR caller of `IsPositionGoodForAnEndRing`. The previous
  profiling reference remains distinct from an implementation. The
  tables do not exhaust internal script calls or server-side code.
  A client map-partition helper builds radial bands around a safe zone,
  but the visible off-center check is map bounds, not terrain selection.
  No direct client call to that generator was identified in the exports.
- **Static markers only:** reran the five-map, 435-record experiment
  with reachable radii equal to marker radius plus illustrative offsets
  of 0, 250, 500, 1,000 and 1,999 world units. With all exclusions applied
  to the point, 26 / 20 / 15 / 10 / 0 markers lacked a clear XY sample;
  66 / 41 / 30 / 17 / 8 lacked a clear XYZ sample. The eight remaining
  XYZ cases were on Broken Moon. At the widest offset 88.2–100% of
  exclusion-centered controls also had a clear XY sample (cross each
  map's exclusion centers with its marker radii; not independent games).
  Broad feasibility alone is therefore a weak discriminator. None of
  these offsets was used in the R5 replay.

## Reproduction and next discriminator

Read-only replay regenerated the same decision and report chain. No
model, live prediction, reserved test or original receipt changed.
SHA-256 digests (local artifacts; no raw match records or client dumps):

- Protocol: `0c95f9d9814a304f3abae14340e005036658d83c8e604a7cb9332ceaf34a7f50`
- Calls before R5 query: `858d9945e9cc1017279e521fa59019f1ae38839b9c970e1262e63b6c069293a5`
- Report: `d0bde765af743663e26a7c58952bda54da96b7c2e1643138852c2efceb04874c`
- Independent exception summary: `04f30a80193d43f6dcfa157dcc1ed8f3163b988ef779edd9831e679023d57aeb`
- Marker sensitivity: `154ddcc4d3b06bc045cac87ea374e045aa8b620c6367873e116cdbe7ec199fdf`
- Callback name/signature inventory only: `5bc67dad53a318b4b56070e23e62fe320488c456412b5a15b8eae5eb14882599`

Next: look for an independent version-matched historical source for
the two anomalies and test whether the active exclusions actually
differ. For ranking, compare the real direction with equal-travel
alternatives **when all pass**. A useful signal must distinguish
plausible options and then improve the first pick against the 2D
reference, not just explain why a location was possible.

Follow-up: [Origin 14 — direction among passing options](origin-14.md)
