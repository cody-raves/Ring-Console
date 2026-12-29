# Arbiter Guard 01 · when to keep the three R5 spots

**Pre-fit plan.** Is conditional replacement better than leaving
[Genesis exchange](genesis-trio-01.md) alone? Predict from measured R1–4.
A match counts once if at least one center is ≤20 nominal meters from
the actual R5 center. Three picks at least 30 m apart, same 513 possible
centers. No R6. The reference is the exact ordered Genesis triple in
the [published prior commitment](https://github.com/cody-raves/Ring-Console/commit/c0e79033392ca14f64043c8b75ed84276e235288),
not the previous unstable Arbiter and not a new fit on the test data.

## Historical partitions

- Same 7,083 historical games, four pre-existing four-fold grouped
  partitions per map. Preserve groups of similar R3–4 paths. Each game
  is tested once per partition. Compare paired results on identical
  games; average across repeats, never treat repeats as independent.
- For outer test fold O and inner training query fold J, exclude both
  from every source of supervision used to generate J's choices. Fit
  temporary Genesis blends on the other two folds only (each gets
  advisers from the other). Score J using advisers based on those
  two folds. Only then label J's candidate overrides for gate fitting.
  Never train the gate on a previous global out-of-fold table if its
  fits included O. Use the authenticated earlier Genesis picks for O.
- Separate transfer: use the first partition's historical out-of-fold
  Genesis calls for 2,893 E-District training games and their disjoint
  adviser fields. Predict both [400](evidence-513-01.md) and
  [192](evidence-513-02.md) using only those 2,893 donors. Show the
  subset without close late paths separately. No transfer outcome for
  training, method choice, or threshold selection in this experiment.
- All sets were previously studied, including the two transfer panels.
  These are withheld from the relevant fits, not fresh to the project.
  The new gate needs independent future validation. No live, blind,
  reserved, quarantined or Selection 20 internal matches.

## Decisions fixed before the run

1. Keep the three Genesis picks by default. Alternatives come from
   one-step, five-step and a 50:50 mix of one-step and local support.
   For each field offer both a full greedy triple and a one-spot
   substitution that maximizes that field's gain, preserving the lead.
   Do not offer a radial-only or local-support-only triple. Use fixed
   reduction order and tie-breaking. Ignore unordered duplicates.
2. Learn the **difference**: +1 for a rescue, −1 for losing a hit,
   0 for both/neither. Count each game's candidate rows with equal
   total weight. Fit one ridge regression per map and outer fold,
   without slot or game IDs. Use differences in covered mass across
   advisers, what would be added or lost, changes in travel and
   displacement, agreement, support, and distance to prior examples.
   Scale features by weighted training RMS with a .02 floor and
   regularize with 100 times the squared coefficient norm.
3. Override only if the highest estimated gain exceeds **0.02 plus
   one game-clustered standard error** for the proposal. This is a
   preset caution margin, not a confidence guarantee. Ties keep the
   original. Also show a no-margin rule and always taking the best
   alternative as diagnostics; do not choose a rule from the results.
   Count any-three outcomes by set, not reordering. Verify against
   single-row or chunked replay before releasing a forecast seal.
4. Primary: average paired top-three 20 m lift over exact Genesis
   exchange on the grouped histories. Also report changes, rescues,
   losses, first-spot hits, strict .80 IoU, nearest error, and results
   per repeat and transfer window. Require positive net hits in every
   grouped repeat and both transfer groups and no overall increase
   in grouped nearest error for a consistent improvement. Exact paired
   tests are descriptive only. No model promotion or production edits.

## Credit

[Faxer07](https://github.com/Faxer07/Ring-PredictV1-Apex/blob/25825ab1c9eb7752c2561dffab9257dbe02f3f4e/rings.js#L1-L28)
inspired three spots, the stage-specific distances and nominal scale.
Our implementation, not his code, weights or scores. Historical data:
[Placement.gg](https://placement.gg/rings/), Overstat, Apex Legends
Status and ALGS via [akilatrades](https://github.com/akilatrades/apex-algs-model/blob/4eb0a5cbd3afdc43afc0940dcb4836a315882dd0/data/rings/ring_sequences.txt).
Registration: [eastiro](https://github.com/eastiro/apex-ring-lab/tree/235150fd2a923b9b21ed74448441763165eebd88/data).
[Prior grouping and selection experiments](selection-20.md).
Only aggregate results, methods and verification hashes are public.

## Frozen predictions before scoring

[Registered plan](https://github.com/cody-raves/Ring-Console/commit/f73fe06b6aa60c128a25db79eed3fc6381d60d5d).
20 synthetic tests passed. All 72 temporary two-fold blends were fitted
away from their inner and outer query groups. The main evaluation
uses the old Genesis calls without changing their IDs or order.
All transfer rows replayed individually; every outer group replayed
in chunks of at most 71 with three singleton checks per fold. Checks
cover alternatives, selections, and rounded gain and uncertainty for
identical adviser inputs. This verifies batch behavior of this gate, not
of the old Arbiter, the screenshot detector or the source collection.

- Method and training receipts: `01998ccdbbcbc96ad1dc767fda2001eb62a39a647332088d2f8f3e961d3b243f`
- E-District transfer: `37ac4e537b472e19cf26055700331285e9bfe9b27efab13f7330972c48d5b443`
- All 13 forecast receipts: `8312afa6124215f420d79c382d8e1655b2fb0022b7435eca17a6b64b3afb7136`
