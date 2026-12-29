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

## Paired results · keep Genesis frozen

[Prediction commitment](https://github.com/cody-raves/Ring-Console/commit/22257d90d7a01f632ded3ecfaa8ce96494ebecd3).
Scoring receipt SHA-256: `857c844bae38b04be4cb63edc93835e6e0b57b1ed818cec9da5453c70b40eee2`.
All 16 reference reports reproduced the earlier Genesis counts and
error sums. No production change.

Arbiter kept the original three in **85.92%** of decisions. It raised
any-three coverage within 20 m from **63.77% to 64.13%** (+0.36 percentage
points, about 25 net hits per 7,083 games). First-spot coverage fell
from 34.13% to 33.85%. Any-three strict 0.80 IoU rose from 15.36% to
16.02%. Mean nearest distance was effectively unchanged, but increased
from 19.793724 to 19.793806 nominal meters. That tiny difference is
not practically meaningful. It still fails the preregistered no-increase
condition, so we cannot call this a consistent improvement.

| Historical map | Games | Genesis ≤20 m | Guard ≤20 m | Kept | Net hits per repeat |
|---|---:|---:|---:|---:|---:|
| World’s Edge | 893 | 65.43% | 65.48% | 86.37% | +0.50 |
| Storm Point | 3,297 | 68.68% | 69.20% | 81.46% | +17.00 |
| E-District | 2,893 | 57.66% | 57.92% | 90.86% | +7.75 |

| Grouped repeat | Genesis hits | Guard hits | Changed | Rescued | Lost | Net |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 4,492 | 4,498 | 872 | 74 | 68 | +6 |
| 2 | 4,513 | 4,539 | 1,019 | 101 | 75 | +26 |
| 3 | 4,537 | 4,558 | 1,267 | 121 | 100 | +21 |
| 4 | 4,525 | 4,573 | 832 | 97 | 49 | +48 |

The repeats use the **same games**. Across the four sets of decisions,
the full-triple proposal was chosen 3,324 times (354 rescues, 252 losses);
a one-backup swap was chosen 666 times (39 rescues, 40 losses). This is
a breakdown of selected actions, not a randomized comparison. A full
proposal can still share spots with Genesis. The no-margin diagnostic
hit 64.38% at 19.86 m and forced alternatives 64.17% at 19.99 m.
Neither replaces the registered rule.

### Separate E-District transfer checks

| Panel | Genesis → Guard ≤20 m | Changes | Rescued / lost | First spot | Any strict .80 | Nearest m |
|---|---|---:|---:|---|---|---|
| 400 | 309 → 310 (77.25 → 77.50%) | 55 | 4 / 3 | 47.00 → 46.25% | 24.50 → 25.00% | 15.76 → 15.65 |
| 192 | 144 → 145 (75.00 → 75.52%) | 26 | 1 / 0 | 37.50 → 38.02% | 22.40 → 22.92% | 16.18 → 15.98 |

Just one net hit per panel (descriptive exact paired p = 1 in each).
Among games without close late paths, the counts stayed at 22/38
and 9/14, with no rescues or losses. These samples do not establish
that the advantage carries over to new matches. No blind match or
screenshot is included here.
