# Navigator specialists: R4 space and R5 turns

December 27, 2026. Two independent two-hour searches, declared before
launch. The [original Navigator](navigator.md) training results suggested
these questions. The specialists do not inherit its fitted rules, picks or
outcomes. Neither experiment changes an existing model.

## What to test

Use 64 directions, a radius half the parent radius and 87.5% of the
available center shift. Each model chooses one heading per match. Compare
each raw specialist against straight continuation snapped to the same grid.
The primary metric is the number of first picks at or above 80% intersection
over union (IoU), with no decline in average IoU. R4 and R5 stand alone.

- **R4 space.** Use only R1–R3 and a fixed obstruction map. For each
  proposed R4, probe 32 hypothetical nested R5s at the same travel fraction.
  A viable placement needs a clear center, eight clear inner samples and
  at least 12 of 16 clear outer samples. Learn whether a better spread of
  viable placements justifies turning, which sector to favor and where
  to aim within it. This tests a terrain proxy, not the game's actual
  constraints. Never use the observed R5.
- **R5 turns.** Use only R1–R4 and the fixed map. Learn whether to stay
  in the forward or adjacent sectors or switch to one of five wide
  sectors, including reversals. Rank sectors separately in each branch
  and select one of eight angles within the chosen sector. Use the last
  two bends and projected bearings. Give wide hits one extra point during
  training only. Protect combined forward/adjacent and wide hit counts
  separately against straight. A specialist success on wide turns also
  requires more wide hits without losing net forward/adjacent hits.

Train each complete decision on three folds per rotation. Require net gains
on at least two, no fold down more than one hit and no loss of pooled mean
IoU. Move from broad proposals to local changes at 40 and 80 minutes.
Count repeats. No checkpoint sharing, early stopping on checks or retries.

## Validation

Use five fixed whole-match rotations over the same 443 previously studied
development matches. Each game is evaluated once per specialist, excluded
from that rotation's training and checks. The design was informed by
earlier training diagnostics on this archive. This is development
cross-validation, **not a new blind test**. No reserved challenges,
tournament, final holdout or live blind games enter either run.

Freeze all five nominees before checking any of them. On a separate fold,
seal predictions before scoring. Require at least two net hits, gains
in two of three map-balanced batches, no batch or map down more than
one hit and no loss of mean overlap, wide hits or reversals. Report the
fallback to straight on failed rotations separately from raw performance.

Seal all evaluation choices before scoring. Include every game. Report
paired gains and losses, mean overlap, angle error, hits by map and turn,
and 95% intervals from 4,096 paired resamples of fixed predictions. Compare
the same rules with the extra space features disabled or the narrow branch
forced, without refitting. These diagnostics cannot replace the first pick.
Verify the stored predictions and scores by replay; never auto-promote.

## Run log (UTC)
