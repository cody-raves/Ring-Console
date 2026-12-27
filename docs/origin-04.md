# Origin 04 · Does local 3D terrain break a directional tie?

## Plan before scoring

No fitting, promotion, live games or reserved blind tests. This reuses
historical cohorts already studied by the project. It tests a fixed
tie-breaker, not whether terrain is used in server code.

1. On the [matched map controls](origin-map-controls.md), compare authored
   ending sites with ordinary locations. Proceed to historical testing only
   if the combined score differs on at least 10% of all 401 pairs.
2. For R5 use only measured R1–R4 history, not a recursive prediction.
   Use the existing 64 directions, half the parent radius and 87.5% of
   available travel. Rank by the mean of 2D center, path and disk openness,
   then previous heading alignment, then lower index. Compare the first
   choice with the highest-ranked alternative at least 90° away. Require
   open centers, both disks at least 75% open, disk difference at most
   5 percentage points, path difference at most one of seven samples.
   Fix both before using 3D. Keep the original on ties or missing support.
3. Estimate center height from the median of nine nearest XY samples.
   Take 128 distinct nearest XYZ points. Require XY support within 256
   units, the 128th point within 2,000 and at least half of eligible
   segments supported. Score the mean of connected pair share, share
   accessible from the nearest point and one minus obstruction.
   Links require positive horizontal distance ≤256, rise ≤64 in absolute
   value and slope ≤0.5. For segments ≥256 horizontally, check all three
   interior quarter steps for a nearest XY sample within 96 units. Count
   a supported segment as obstructed if any sample exceeds the interpolated
   line by >64. These are proxies, not game collision or pathfinding.
4. Also report each component alone, relaxed limits (384, 96, 0.75 and
   obstruction >96), and a placebo scoring both locations rotated 90°
   while choosing between the original directions.
5. Primary: all-game mean IoU change on 133 E-District games, 19,999
   paired whole-game bootstrap draws, 95% interval, one-sided p ≤0.05.
   Require positive change there and on 142 tournament games, beating
   the rotated control, no net loss of first picks ≥80% IoU and positive
   relaxed change on each cohort. Other comparisons are descriptive.
   Seal calls before each historical round is revealed. Earlier rounds
   use only the 2D baseline to advance the archive, not for grading.

### Parallel exploratory check, added before historical scoring

On 240 of the same 401 map-only pairs the authored site was farther
from the nearest door or weapon-location marker (pooled XY distance).
This lead was selected after inspecting static map associations. On the
same historical candidate pairs, separately choose greater distance to
the nearest marker in this union, regardless of 3D support. Compare with
the same 90° rotation placebo and report by map. No threshold, no tuning,
no change to the primary test. These are authored locations, not active
loot or observations about players.

### Support diagnostic, added after map controls but before replay

The primary 3D measure separated 53/401 pairs (24 better at authored
sites, 29 worse); 348 lacked sufficient support. This passes the 10%
variation gate, but limits reach. Separately, test graph connectivity and
single-point access without requiring an obstruction estimate. Keep XY
and 128-point distance limits, fallback and candidate pairs unchanged.
Include a 90° rotation control for each. These are exploratory, not
replacements for the registered joint test.

### Exploratory diagnostic after the primary replay

The combined rule gained one hit and lost one. The full 64-direction
menu contained an 80% IoU option in 206/275 historical games, but the
two-site menu in just 36. Before examining the rest of the menu:

- Trace the loss of available winners through 2D openness, similar
  openness, angular separation and truncation to the two sites.
- Measure all 64 sites. At the heading closest to the observed R5
  direction, compare the score to all other headings ≥90° away with
  comparable 2D openness (same thresholds as above). Report the mean
  within-game percentile with half credit for ties; one vote per game.
  As a check compare also to the reflection across the incoming direction
  (nearest grid heading, ≥90° separation and same openness gates).
  This uses the measured direction for diagnosis, **not** prediction.
- Without any adjustment or pruning, separately report first-pick results
  for choosing the highest score among available directions, with 2D
  ordering to break ties and fallback when no site has support. Report
  availability. Test the same signals against a 90° rotation. No tuning
  or promotion based on these reused matches.
