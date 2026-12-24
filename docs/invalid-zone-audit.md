# What do the invalid zones actually rule out?

**Decision: do not add an invalid-center veto at R4 or R5.** The layer
contains information, but the current circles do not function as universal
exclusions in this archive. No production changes, new fitting or R6 calls.

The [prior study](strength-changes.md) had 431 paired late calls. Here the
denominator is **388** (197 R4, 191 R5) on World's Edge and Storm Point.
E-District has no bundled invalid layer. Broken Moon has a layer but was
not in this paired comparison. A separate, overlapping Atlas inventory
checks geometry only; it is not additional independent validation.

## 1. End locations versus intermediate rings

The [importer](../ring-console/tools/fetch_invalid_zones.py) records separate
Apex Legends Status layers named invalidEndZones and endLocation. Snapshots:
[World's Edge](https://apexlegendsstatus.com/interactive-map?map=mp_rr_desertlands_mu5&v=1672869791778687707)
and [Storm Point](https://apexlegendsstatus.com/interactive-map?map=mp_rr_tropic_island_mu2_landscape&v=1672869791778687707),
build 1672869791778687707 (S31 split 1). The layer names alone do not specify
round, playlist, exception rules or game enforcement. Of the supplied
endLocation circle centers, 6/93 and 4/28 respectively lie in the corresponding
invalid mask; none lie in the mountain mask. These are map annotations, not
measured match endings. We have no verified final-point labels for the pairs.

A necessary condition for a universal final-point ban, **if the ending must
stay in R5**, is that some of R5 remains outside the prohibited area. Across
306 World's Edge and 284 Storm Point retained Atlas paths, one and nine
respectively have their entire R5 disk inside a single invalid circle with
over 3 map pixels to spare. Check: distance between centers + R5 radius + 3
< invalid radius, using unrounded source circles. The same ten cases occur
with the pre-refresh layers. Two are Storm Point S31 split 1, each with about
6.6 pixels of clearance. This is counterevidence to a blanket rule under the
stated assumption, not proof of the actual ending. Mixed seasons, variants,
source errors and mode-specific rules remain possible.

## 2. Registration and sensitivity

The current layer fingerprints passed the stored screenshot registration
checks on both maps: 8 landmarks per map within 1 pixel, 90th-percentile
overlay edge errors 2.0 px (WE) and 1.4 px (SP). This rechecks archived
evidence, not new screenshots. The [loader](../ring-console/ring_console/invalid_zones.py)
scales 16,384-square source coordinates to the 1,355-square map.

Of 85 observed centers inside the raster mask, 64 were more than 3 pixels
from the nearest outside pixel and 32 more than 10. Testing every global
(x,y) offset in {−3,0,+3}² yielded 81–90 flagged centers. Exact unrounded
circle membership flagged 83. Small registration or rounding errors cannot
account for most overlaps. This does not verify every individual polygon
or every historical version.

## 3. Mountains versus invalid zones

For each reveal, keep the previous center and **observed** travel distance,
then sample 360 equally spaced bearings. Sum the fraction flagged per call
to obtain the uniform-bearing reference count. This is a retrospective
control for available space, never a prediction input.

| Round | Calls | Mountain actual / reference | Invalid actual / reference |
|---|---:|---:|---:|
| R4 | 197 | 1 / 15.61 | 45 / 55.46 |
| R5 | 191 | 0 / 1.22 | 40 / 48.33 |
| Both | 388 | 1 / 16.82 | 85 / 103.79 |

Relative to uniform bearings, the mountain rate was 4.08 percentage points
lower (95% interval −5.13 to −3.07); invalid 4.84 lower (−8.66 to −0.92).
The mountain result mostly comes from R4; at R5 there were very few
mountain opportunities. The masks overlap, and uniform bearings do not
control for other directional preferences. Neither comparison identifies
a causal game mechanic or proves what else the invalid layer constrains.

## 4. Round-specific correction weights

Start with the archived quarter blend on strength switches, frozen calls
otherwise. When a prediction uses ≥90% travel and the projected full-travel
endpoint falls inside an invalid zone, find the nearest unflagged bearing
on the 360-ray sweep, preserving predicted distance. Interpolate predicted
center toward this alternative; keep radius fixed. Intermediate weights
can shorten travel. Use only pre-reveal inputs for these changes. Zero means
no **additional** correction, not removal of mask effects in the frozen calls.

| Correction | R4 mean IoU | R5 mean IoU | Both | Severe / excellent |
|---|---:|---:|---:|---:|
| 0% | 50.20 | 48.28 | 49.26 | 59 / 62 |
| 10% | 50.15 | 48.17 | 49.17 | 59 / 62 |
| 25% | 49.96 | 48.02 | 49.01 | 58 / 59 |
| 50% | 49.64 | 47.82 | 48.74 | 58 / 57 |
| 75% | 49.37 | 47.67 | 48.53 | 59 / 57 |
| 100% | 49.11 | 47.57 | 48.35 | 62 / 58 |

Only 17 R4 and 8 R5 calls changed. Full correction cost 1.09 points at R4
(−2.43 to −0.01) and 0.71 at R5 (−1.88 to +0.30). Storm Point lost 2.07
points across rounds (16 changes); World's Edge gained 0.13 (9 changes,
only one at R5). No positive weight improved pooled mean overlap in either
round. Severe means below 20% IoU; excellent means at least 80%. Intervals
use 5,000 paired whole-match resamples, exploratory and unadjusted.

Next evidence needed: a build- and mode-matched observed final point paired
with its R5, especially when R5 is fully inside a flagged disk. Keep actual
endpoints, map annotations and intermediate centers separate.
