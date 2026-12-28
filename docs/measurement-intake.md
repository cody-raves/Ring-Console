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
