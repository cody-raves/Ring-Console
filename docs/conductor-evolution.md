# Evolutionary Conductor: can a combination beat a single rule?

December 27, 2026. Two hours of search after the [baseline Conductor](https://github.com/cody-raves/Ring-Console/commit/fead593fe6c01e29c61c52cca47e17981cd07a93)
completes and replays. Waiting and preparation do not use the search budget.
The original Navigator, R4 Space, R5 Turns and baseline Conductor stay frozen.

## Before looking at results

- Repeat the same five rotations on 443 historical development matches.
  For each round and rotation, the two advisers trained on three folds.
  Use only their raw predictions from the fourth fold to develop the switch.
  Split that fold by the existing map-balanced batches: 0 and 1 for
  discovery, 2 for a single veto check. Never pool across rotations.
  The fifth fold tests the final decision. Each game counts once per round.
- Pick original Navigator or the round specialist, never a new center.
  Both travel 87.5%. Ties stay with original. R4 sees only R1–R3; R5 sees
  measured R1–R4. Test map, movement and turn history, difference between
  forecasts, obstacles, room, viable follow-ups (R4) and angle trends (R5).
- Evolve signed conditions in combinations of two to four, including
  conjunctions, exceptions and alternative paths. Mutate survivors,
  cross them and introduce fresh candidates. Expand the limit from two
  to three to four every 40 minutes. Prefer more first picks at ≥80% IoU,
  then more overlap, then simpler rules. Counts of proposals include repeats.

## Try to break each discovery

- On discovery games, require at least six genuine switches, at least two
  net hits over original, no mean decline, and no net hit loss on either
  discovery batch. Require a positive hit advantage after removing one
  rescue. Beat or tie each simpler version obtained by deleting one
  ingredient, and a single-condition control fit on discovery games only.
- Freeze one nominee per round and rotation before opening any veto batch.
  Stress it by randomly exchanging adviser outcomes within games 255 times.
  Report how often shuffled gains match or beat the nominee; this uses
  discovery data and is a diagnostic, not a significance claim.
- On the untouched veto batch, require at least two switches, a net hit
  gain over original without lower mean IoU, and no loss in hits or mean
  against the discovery-only single-rule control. No second nominee,
  feedback or retry. A veto or no qualifying rule keeps frozen baseline
  Conductor for that rotation.
- Seal all ten final decision sets before pooled scoring. Primary comparison:
  more first picks at ≥80% IoU without lower mean IoU versus frozen baseline
  Conductor per round. Show the unguarded proposal separately (if no nominee,
  use baseline). Report changed picks, rescues and losses, map and turn
  breakdowns, and paired 95% intervals with 4,096 fixed-pick match resamples.

This is development cross-validation on a previously studied archive, not
fresh blind evidence. No live or reserved data, no promotion. Publish only
aggregate notes after verification; no inputs, individual picks or weights.

## Launch after verified baseline

The three adviser replays and [frozen Conductor](navigator-conductor.md) replay passed. Ten independent populations, 28 signals each. Setup SHA-256: 1915c23d9dae4697e826d38d6d3d00f80cc97bef64487366c7af3945ef99f630. Protocol: fdfffb59dbc752949af8a9003e80c89ae584b8668d75bdfff240501669276160.

## 40-minute checkpoint · discovery only

81,800,640 proposals including repeats; 78,640,980 rejected during discovery; 6,818,281 ingredient deletion comparisons.

No veto or evaluation results used. Nominations are provisional.

Checkpoint SHA-256: dbeb5a2d3fa17f0c221799c96a2e7981d921580db45044b63ad863cc3580b574.

## 80-minute checkpoint · discovery only

160,292,160 proposals including repeats; 153,129,343 rejected during discovery; 22,234,820 ingredient deletion comparisons.

No veto or evaluation results used. Nominations are provisional.

Checkpoint SHA-256: 5c595cd130f97276807f1343a726527968b2be0f95713f328be0d7944132bb6e.
