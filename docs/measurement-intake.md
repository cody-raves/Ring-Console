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
