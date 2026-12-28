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
