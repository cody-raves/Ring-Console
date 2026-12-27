# Origin follow-up · can a flat center hide a deep drop?

Follow-up: [map controls at authored endings](origin-map-controls.md).

**Yes, in static map samples. Whether it changes where rings land is
untested.** This is a measurement check after [Origin 03](origin-03.md),
not an accuracy result. No match outcomes, live data, blind tests, model
updates or calls were involved.

The earlier [local terrain check](spl-fixed.md) used the height range of
nine nearby samples. What if a center looks flat but part of its proposed
disk sits much lower? Define disk depth as the median sample height minus
the minimum anywhere in the disk. Repeat with the fifth percentile instead
of the minimum to reduce sensitivity to single low points. Heights describe
map samples, not necessarily playable surfaces, fall distance or connectivity.

## Static comparison

For each of three base maps, draw 2,048 rows without replacement from the
checksum-matched point file (build 26772072, NumPy default RNG reset to
26772072 on each map). Use all tags. Center a closed 2,000-world-unit
XY disk on each sampled row, a nominal R5 scale. Local range uses the
nine closest samples in XY including self. Flat = bottom quarter of local
range on that map. Deep = top quarter of disk depth on that map, with
thresholds recalculated for the fifth-percentile check.

| Map | Spearman correlation, local range vs depth | Deep among 512 flat centers | Same check using fifth percentile |
|---|---:|---:|---:|
| World's Edge | 0.085 | 117 (22.9%) | 112 (21.9%) |
| Storm Point | 0.155 | 94 (18.4%) | 91 (17.8%) |
| E-District | 0.153 | 112 (21.9%) | 111 (21.7%) |

Across maps, 323 of 1,536 locally flat centers (21.0%) still had a deep
disk by the minimum measure; 314 (20.4%) did by the fifth percentile.
These are separate counts, not necessarily the same centers. Two
independent quartile classifications would yield about 25%; this is
evidence of incomplete overlap, not excess risk. Sampling rows weights
dense areas more, disks overlap and the draws are not match frequencies.
An independent full-distance scan agreed on disk counts and both depths
at 48 additional draws per map.

## What would disprove the idea?

For a future R5 comparison, use only observed earlier rings. Compare
candidate circles at identical travel with similar heading relative to
the previous move, inward alignment, map openness, point density, local
relief, median elevation and proximity to tag zero. Freeze the hypothesis
that the shallower disk wins. Check against a displaced height map, require
transfer to another map and test the fifth-percentile version separately.
Report any matched comparison apart from first-pick IoU on **all** games.
If a displaced map works just as well, or the result reverses on transfer,
do not promote the feature. This is a proposal, not a registered match test.
