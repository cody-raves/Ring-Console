# Origin map controls · are ending markers different?

Next: [3D connectivity, access and obstruction vs placement](origin-04.md).

**Do not add a blanket exclusion, shallowness rule or 2D obstruction
tie-breaker.** These are exploratory static-map comparisons, not predictions.
They used no match records, reserved labels or live data. No models changed.
An ending marker is a map annotation, not an observed outcome, and R5 need
not be the last placement. All results refer to the same build (26772072).

## A control across two versions of Olympus

Regular Olympus has 13 named vehicle platforms. Each has a 300-unit
exclusion at the same XY within .001 units, immediately after the prop in
the map records. Winter has none of those platforms. Exactly those 13
exclusions disappear. The other 147 exclusion records and all 69 authored
ending records are unchanged (field multisets).

Within 300 units in XY of those sites, 8/68 base map samples retained their
exact XYZ in Winter, compared with 204/266 in the adjacent 300–600 band and
1,091/1,181 at 600–1,200. Within 16 units in 3D the counts were 18, 225 and
1,116 respectively. Retention was lower inside than in the nearest band at
12/13 sites for exact coordinates and 9/13 with tolerance. Local geometry
changed. This does not prove why the exclusions were placed or enforced.

## Conflicts between layers

Across five base maps, 47/435 ending records have centers strictly inside an
ordinary exclusion disk. For **22**, a single exclusion contains the entire
authored disk: 20 on Broken Moon and two on World's Edge. Even a hypothetical
3D sphere test leaves 15 fully contained, including three where both scales
are one. Raw radii, strict comparisons, no merging variants. Count each
ending record once even when multiple exclusions cover it. No precedence,
active playlist or server behavior follows. See [earlier checks](invalid-zone-audit.md).

## Does the [depth idea](origin-disk-depth.md) distinguish markers?

After removing a duplicate XY on Broken Moon (retain first record), 401 of
434 locations matched a nearby control. Values below are **marker shallower
/ deeper / tied**. Depth = median minus minimum sample height. Same radius
for each side of a pair. Require at least ten samples on both sides.

| Map | Fixed 2,000 units | Marker’s own raw radius |
|---|---:|---:|
| World's Edge | 35 / 55 / 0 | 46 / 41 / 1 |
| Storm Point | 11 / 13 / 0 | 12 / 12 / 0 |
| Kings Canyon | 71 / 43 / 2 | 74 / 42 / 0 |
| Olympus | 36 / 30 / 1 | 36 / 23 / 1 |
| Broken Moon | 52 / 51 / 1 | 57 / 41 / 2 |
| Pooled | 205 / 192 / 4 | 225 / 159 / 4 |

At fixed radius, the median difference (control minus marker) was +2.9
world units. At authored radii it was +18.7 with 13 insufficient pairs.
Replacing minimum with fifth percentile gave 205/193/3 and 225/161/2.
The apparent advantage depends on map and radius; authored sizes,
sampling and location are not independent. It is not a universal R5 rule.

Controls come from a 512-unit grid, 2,200–6,000 from the marker and at
least 512 from any marker. Match on exclusion membership, nearest sample
distance and nine-point local height range (within 100 units each), and
2,000-disk sample count (within 25% of marker). From up to 16 closest
normalized matches also require median height within 300. Minimize the
sum of squared normalized differences greedily without control reuse,
before comparing depth. Disks may overlap. E-District has no comparable
verified marker layer and is excluded.

## Does an obstacle between two points add information?

Separate rough **2D proxy** on the same pairs, using the project's registered
terrain masks. Connect every pair of open endpoints among 128 nearest XY
samples per center. Estimate the share of lines crossing blocked pixels
by sampling at most half a pixel apart. No game collision, elevation, dynamic
objects or pathfinding. A clear line does not guarantee a playable route.

| Marker has lower / higher / equal obstruction | Original pairs | Both centers open and disk blockage within 5 percentage points |
|---|---:|---:|
| World's Edge | 16 / 1 / 73 | 1 / 0 / 53 |
| Storm Point | 5 / 1 / 18 | 0 / 0 / 17 |

The balance check was added after the original comparison. All 70 balanced
ties were clear on both sides. With 64 neighbors all 71 balanced comparisons
tied; requiring equal open endpoint counts at 128 left 70 ties in 70 pairs.
That is **too little variation to rank similar sites**, not evidence that
actual 3D obstructions never matter. A different terrain representation would
need to distinguish comparable sites before any historical prediction trial.
