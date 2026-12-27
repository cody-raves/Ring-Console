# Navigator · when to turn and how far to move

December 27, 2026 · protocol declared before launch. Can a staged
direction decision and a separate estimate of travel beat continuing
straight? [Conductor V2](conductor-v2.md) and [the two specialist
tests](oracle-velocity.md) did not establish that improvement.

## Same matches, four forecasts

Each method gets only the map and measured prefix through R3 for R4,
or through R4 for R5. Use a forecast radius of half the parent radius.
Travel is the fraction of the available center shift. Snap incoming
motion to the nearest of 64 headings (east for no motion).

| First pick | Heading | Travel |
| --- | --- | --- |
| Control | Previous heading | 87.5% |
| Direction only | Navigator | 87.5% |
| Distance only | Previous heading | Navigator |
| Both | Same learned heading | Same learned travel |

**Primary test: R5, both versus control**, first-pick IoU ≥80%, with
no decrease in mean IoU. Report the four raw arms, then separately
compare each policy with its validation fallback. Also compare both
against each single change. R4 is secondary, never pooled with R5.
A better search or an isolated subgroup is not evidence of a win.

- Direction: classify continuation (the forward 45° sector) versus a
  turn. For turns choose one of the other seven sectors. Choose one of
  eight 5.625° headings within that sector. Search sparse scores using
  prefix motion, location, terrain and room. Require gains in at least
  two training folds, no fold down more than one hit and no pooled
  mean loss versus straight; keep straight if no rule qualifies.
- Distance: search simple threshold corrections to travel on a nine-bin
  grid (0% to 100% in 12.5-point steps). Favor lower travel error across
  training fold pairs, penalize extra rules and guard straight-line hit
  count, mean IoU and map travel error. The learner does not see the
  direction model's outputs. Crossing the same two decisions measures
  their interaction without fitting a third model.

## Isolation and scoring

Use the 443 previously studied development matches and five fixed
whole-match rotations. For each target and rotation, train independently
on three folds for a shared two-hour search, moving from broad to local
search at 40 and 80 minutes. No shared fitted state or historical lookup
tables. Freeze one pair of rules per rotation before any check results.
Training summaries count repeated appearances and are not evaluation.

Seal and read back all check picks. For each of the three alternatives
separately, require ≥2 net hits over control, gains in ≥2 of 3 check
batches, no batch or map down more than one hit, and no loss of mean IoU,
wide-turn hits or reversal hits. A veto falls back to the unchanged
control for that rotation. No retries. Seal all evaluation picks before
scoring. Each match is evaluated once per target, excluded from its own
training and checks. Replay the frozen predictions and verify hashes.

Report paired gains/losses, hit rates, mean overlap, map and turn results,
turn/sector and angle diagnostics, travel error, and paired 95% intervals
from 4,096 whole-match resamples of fixed predictions. Reversals are a
subset of wide turns. Keep misses even when no candidate can win.
Hindsight availability is not a prediction. This is development
cross-validation, **not fresh blind evidence**. No reserved challenges,
final games, tournaments, live tests, model replacements or automatic
promotion.

## Run log · UTC

**14:04:23 — Search started.** The two-hour window ends at 16:04:23,
followed by checks, scoring and verification. [The comparison plan](https://github.com/cody-raves/Ring-Console/commit/1b5851faea77808327eda17ff859c819ef9b98d4)
was published before launch. All 27 synthetic tests passed, including
rejection of altered predictions, prefix isolation and paired scoring.
Protocol SHA-256: `fb9c2da12abefeaa5aebe731d59f12152137f795f192862a1ae3e5969a203a5c`.

**14:04:48 — Training only.** Three checkpoints verified, 76 full
sweeps, 72,960 direction proposals and 350,133 distance proposals.
These counts include repeats. No held-out scores are available yet.

**40.0 minutes · training only.**

199 checkpoints verified; 7,633 full sweeps. Direction: 7,327,680 proposals. Distance: 35,149,916. Counts include repeats.

R4: first picks at ≥80% IoU per 1,329 training appearances: control 78, direction 307, distance 78.

R5: first picks at ≥80% IoU per 1,329 training appearances: control 102, direction 236, distance 115.

Training folds overlap. The combined pick and validation results await the freeze.

**80.0 minutes · training only.**

397 checkpoints verified; 15,073 full sweeps. Direction: 14,470,080 proposals. Distance: 65,978,846. Counts include repeats.

R4: first picks at ≥80% IoU per 1,329 training appearances: control 78, direction 310, distance 84.

R5: first picks at ≥80% IoU per 1,329 training appearances: control 102, direction 238, distance 118.

Training folds overlap. The combined pick and validation results await the freeze.
