# Origin 07 · What the end-ring name and moving terrain actually connect to

Follow-up: [Origin 08 · rejection, ranking and fallback](origin-08.md).
Further offline investigation: [Origin 12 · callers, center data and location validity](origin-12.md).

**The client can update nearby 3D terrain samples when an object moves.
We did not find a call from the end-ring suitability check to these samples.**
This is an offline follow-up to [Origin 06](origin-06.md) on the same
pinned client build. No game execution, server queries, model changes,
match data or blind tests. This is not an accuracy result.

## Where the name leads

The one direct reference found for `IsPositionGoodForAnEndRing` leads to
a 30-name performance list. The list stores numeric name keys, not
callable addresses. The indirect operation in its lookup compares keys.
Of 102 direct references identified to the list's storage, only two
outside its management read the count: both size numeric collections for
reporting slow script calls. Both share reporting machinery with other
performance counters. This does not show that the named check ever ran.

By contrast the terrain helpers have script bindings and callable
wrappers. Neither of the two terrain query names below nor the end-ring
name appeared as a token in 999 exported client scripts. Known timing
and nearest-position calls were recoverable. The neighboring ring timer
is a notification, not a call into the suitability test. The visible HUD
code follows origins of existing entities; it does not choose their centers.

## What is connected

- **Moving geometry → nearest samples → obstruction.** A client path for
  script-controlled moving objects checks transformed sample positions
  against bounds and a vertical collision trace. It associates qualifying
  points with an object, stores their local coordinates and updates
  the referenced XYZ points when the object's position or orientation
  changes. This is more than a static map file.
- The nearest search skips registered points during ordinary grid
  scans, then considers a separate list **even when the local search
  succeeds**. Points within roughly three cell widths in 3D (about
  2,953 world units) can compete for the same limited slots. This
  distance is not an end-ring radius. We did not establish which
  specific objects participate in a match or how often.
- `SPL_CountBlockedTraces` takes a position, not a ring radius. It
  requests up to 128 nearby points and returns a fraction of obstructed
  pairs, not a pass/fail decision. Fewer than two points and no blocked
  pairs both return zero. Other paths use the nearest search for
  safe placement and a breach trace. The point count does not tell us
  how many ring candidates exist.
- **Same grid, different question.** `SPL_GetMinimumHeightInCircle`
  returns the lowest sampled Z in a horizontal disk. Changing the query
  Z alone cannot change its answer. There is no separate mover pass
  or skip-set check here; a point in a visited grid cell may still
  contribute its updated height. With no qualifying samples the
  maximum finite single-precision value passes through the wrapper.
  The treatment of either helper's empty result by a selector is unknown.

## How much can the choice of height matter?

Compare every exact XY location with multiple Z values in three
checksum-verified survival point files. Keep XY and the map fixed; query
at the lowest and highest stored Z. Compare the nearest 128 XYZ rows
in the initial 3×3 cell window, including the query sample, with file
order breaking ties. Every tested window has at least 128 points.
This measures input sensitivity only. No dynamic filtering, fallback,
collision, obstruction score, or end-ring outcome is simulated.

| Map | Distinct XY | Multiple heights | Median shared out of 128 | At most 64 shared |
|---|---:|---:|---:|---:|
| World's Edge | 203,058 | 242 | 34 | 192 |
| Storm Point | 215,372 | 27 | 115 | 5 |
| E-District | 164,147 | 758 | 109 | 24 |

At 221 of 1,027 such sites at least half the neighbors changed. An
independent enumeration reproduced all three counts. Removing the two
sites with a distance tie at the cutoff did not change the 221. The
effect was concentrated on World's Edge. These are selected, uncommon
map locations (1,027 of 582,577 distinct XY), **not** 21.5% of matches.
Different neighbor sets need not produce different obstruction scores.

## Implication for Origin

Do not turn a zero obstruction score into an automatic approval, or
the empty height result into a terrain height. Keep sampling confidence
separate. Another system (portal placement) demonstrates rejection,
soft scoring including a vertical difference, and testing ranked exits.
That provides a comparison to test, not rules to copy into BR.

To establish the missing link we need a caller or equivalent evidence
showing how a candidate obtains its Z, which measurements are consumed
and whether they veto, rank or trigger retries. The client evidence
does not establish a threshold, ordering, server implementation or use
by ordinary BR. An end-ring check also need not be an R5 check.
