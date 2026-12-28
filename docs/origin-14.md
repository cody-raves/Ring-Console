# Origin 14 · Which direction wins when all four centers pass?

## Protocol before fitting or scoring

[Origin 13](origin-13.md) found 246 games where the measured R5 center
and its 90°, 180° and 270° rotations around measured R4 were all open
and supported. Use **only those 246** (121 public ED, 125 tournament
WE/SP) for a new, isolated preference study. No frozen predictor
scores or parameters are features. No existing model is changed.

Reverse the historical split. Seal the new rule and calls before reading
R5 on the **other 310** public WE/SP games through the pinned prefix-only
reader. No repeated game or near-duplicate opening across the split.
These are unseen to this fit, not new to the project; earlier models
trained on them. Do not use those trained models as comparators.
No live, reserved, challenge, final, or later-round data. No tuning.

1. Fit a conditional logit to the four matched directions per game.
   Give each game one vote. Use within-set centered features, pooled RMS
   scaling with a 0.05 floor, fixed L2 penalty 0.05 on mean log loss
   (half squared norm). No intercept, map label, ID, menu index, absolute
   compass label or chosen distance feature. The actual displacement
   is used only to construct the matched sets, never for forecasting.
2. Compare the full rule with each block removed and alone. Motion:
   agreement with the last, previous and net R1–R4 movements, repeated
   turn and straight/reverse vs sideways. Position: alignment away from
   map center. Terrain: open path and disk, supported disk fraction,
   clearance from unsupported or blocked pixels, nearby height spread
   and local sample density. Report signed within-game contrasts.
3. Primary direction test: rank the real member among its three rotations
   **only** on transfer games passing all four center checks. Fractional
   top credit for ties, random reference 25%; report each map, pooled
   rank and log loss. Require one-sided p ≤ .05 vs chance (uniform
   relabeling within games), positive advantage on both maps, and pooled
   log loss below log(4). Attribute incremental information only for
   lower paired log loss vs omission (Holm across three, one-sided .05,
   positive both maps). Whole-game paired bootstrap intervals, 19,999
   draws. Secondary controls: all transfer games and narrower alternatives
   (±22.5° and ±45° pairwise, half credit on ties, no new filtering).
4. Practical check: one R4-only forecast per rule on **all 310** games.
   Rank the same 64 bearings at 87.5% travel with R5 radius half R4.
   Ties to 12 decimals use the frozen 2D order: openness, continuation,
   index. Compare with that 2D reference on identical candidates.
   Require a paired exact one-sided gain in ≥80% IoU first hits at .05
   plus more hits and nondecreasing mean IoU on both maps. Count every
   game, including those without a reachable hit. No automatic promotion.

All conclusions are associations under this sampling design. A real
direction paired with rotations is a diagnostic, not a live choice set.
No compiled-client findings will be imported into the experiment.
