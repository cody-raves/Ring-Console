# Conductor: when to trust a Navigator specialist

December 27, 2026 · historical development test declared before the
[specialists](navigator-specialists.md) finished. Compare the frozen
[Navigator](navigator.md) direction pick with R4 Space on R4 and R5 Turns
on R5. Both use the same 64 headings and 87.5% of available travel.
Conductor must pick one of the two circles. No blended centers, extra
candidates, hindsight choice, adapted distance or model replacement.

## A fair decision for each match

- Require all three completed runs to pass their pinned replay verifiers.
  Use the sealed raw predictions from the same rotation, never the
  advisers' fallback decisions, training predictions or scores as inputs.
- Use five identical whole-match rotations. In each, the two advisers
  trained on three folds. Their fourth-fold check picks, made before
  the advisers were scored, supply Conductor's training examples.
  The fifth fold tests that specific pairing. Never pool examples across
  rotations for training. Learn R4 and R5 independently.
- R4 sees only the map and R1–R3; R5 sees the map and measured R1–R4.
  Compare the two forecasts using pre-reveal context, including relative
  angles, turn history, map and available space. True turns are used for
  evaluation breakdowns only.
- Try simple yes/no conditions and their inverses, including switching
  on every disagreement. Rank by extra first picks with intersection
  over union (IoU) ≥80%, then mean IoU gain, then fewer switches.
  Require at least six switches, two net hits, no mean decline and
  no training batch down more than one hit. Ties between identical
  forecasts always count as original, never as a rescue.
- Inside the fourth fold, train on two of three map-balanced batches
  and predict the third, rotating through all three. Require at least
  two net hits, two improved batches, none down by more than one, and
  no mean decline. If the guard or full-fold fit fails, stay with
  original Navigator. Show the unguarded candidate separately as a
  diagnostic; it cannot be substituted after seeing results.

## Scoring

Freeze and hash all ten sets of evaluation decisions before pooled scoring.
For each round count all 443 games, exactly once, including games neither
adviser could win. The primary comparison is Conductor vs original
Navigator: more 80% first picks without losing mean IoU. Compare with
the specialist alone and straight continuation, too. Report actual
switches, gains and losses, overlap, map and turn results, including
reversals as a subset of wide turns. The union of both advisers' hits
is a hindsight ceiling, not a forecast. Paired 95% intervals use 4,096
whole-match resamples of fixed picks, not refits.

The archive has informed the design before. These are held-out predictions
within a development archive, **not fresh blind evidence**. No live,
reserved challenge, tournament or final holdout data. No auto-promotion.
Only aggregate results and verification digests are published.
