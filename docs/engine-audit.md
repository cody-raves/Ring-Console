# Which parts of the unified preview earn their place?

December 27, 2026 · Frozen component review. No model, app, live ledger,
reserved cohort or scheduled run changes. This is an exploratory audit:
existing aggregate results were already known. Nothing here promotes a rule.

## Comparisons specified before the new component checks

- Reconcile the sealed [Navigator](navigator.md), [Oracle and Velocity](oracle-velocity.md)
  and [Conductor V2](conductor-v2.md) development evaluations. Same 443
  matches, five rotations, one evaluation per game per round. Compare each
  candidate with continuing straight at 87.5% travel. Separate raw choices
  from validation fallbacks. Count changed predictions, ≥80% IoU hits
  gained and lost, mean IoU and variation by map and fold. R4 and R5 are
  different decisions; neither is a recursive opening prediction.
- R4: does adding distance to direction help? What did the direction gate
  reject? R5: do equally scoring direction methods hit the same games?
  How much does learning distance change a straight call? Keep each
  original study's primary test and fallback distinct.
- R5 six-adviser ablation: replay the fold-specific six-choice control.
  Forbid one output slot at a time and take the next highest score,
  holding all scores and adviser signals fixed. Count unique winning offers,
  actual heading changes, gains and losses. This tests the value of an
  output slot, not the cost or effect of removing its inputs. These are
  fold-trained replicas, not deployed checkpoints.
- Separately inspect the [unified preview](unified-benchmark.md) on its own
  matched development calls. Distinguish trajectories in the pair lookup
  tables, the other 83, and late starts. Check the R4 averaging branch
  and the R5 Compass V3 fallback. Membership is an after-the-fact audit,
  never an input. This preview may have seen its own examples.
- Use paired whole-match comparisons, 4,096 fixed-pick resamples for key
  contrasts. Intervals do not cover retraining, model selection or multiple
  comparisons. A useful lead needs more first-pick hits without a lower
  mean. Retain the simpler comparison when evidence is mixed. Fresh,
  separately locked blind tests are required for promotion.
