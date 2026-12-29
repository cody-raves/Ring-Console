# Genesis + Arbiter 01 · three distinct R5 spots

**Question:** Given measured rings 1–4, is at least one of three
proposed centers within 20 nominal meters of the actual R5 center?
Every pair must be ≥30 m apart. A match can only count once. No R6.
This is a new offline research branch, not a change to any old model
or the live predictor.

## Protocol before training

- Use [Selection 20's grouped history](selection-20.md#how-much-does-the-chosen-radius-change-the-answer):
  E-District 2,893, Storm Point 3,297, World's Edge 893. Four fixed
  four-fold partitions (seeds 2026122951–54), keeping connected groups
  of similar measured R3–4 paths in one fold. Exclude the whole outer
  fold from the training pipeline. Each training game's adviser scores
  also exclude its own inner fold. Map-specific fitting. No random split.
- **Primary:** any of three within 20 m vs the prior strict lead with
  [jointly selected backups](selection-20.md#can-we-pick-the-two-backups-together)
  on identical games and folds. Compare the old two-step selector and
  distance-first greedy as well. Report cumulative first, two, three,
  paired rescues/losses, strict .80 IoU and mean nearest error.
  Average across the same games, never multiply the sample size by four.
- **Transfer check:** fit once using the first partition's out-of-fold
  E-District training fields, reconstruct adviser fields from all 2,893
  histories and project onto the 400 and 192 other E-District openings.
  Do not fit on either window. Compare with the same fixed distance-first
  greedy rule on both sets. Also show the subset with no close training
  path under the original grouping distance. Keep both windows separate.
- The grouped games are held out per fit; the two transfer sets are
  held out for this entire learner. All are historical data that other
  studies have already evaluated, not unseen to the project or a future
  event test. No qualifying new roster identified. No access to live,
  blind, reserved or quarantined matches. Publish a digest of all calls
  before this experiment's scoring. No tuning on results or automatic promotion.

## What learns

Genesis learns a nonnegative blend summing to one of eight spatial
distributions from earlier map-local signals: one- and five-step
reconstructions, local support, fixed site, translated direction, recent
path, parent and regional travel. Fit against actual 20 m hits across
all 513 candidate centers with squared loss and a fixed .00025 penalty
toward the one-step rule. Start with the strongest spot, remove its
covered mass, and repeat. Also try replacing each center once, keeping
the other two fixed, to increase the union of covered mass.

Arbiter learns which **sets** to favor. Its training options are the
eight fixed greedy triples and the two reconstruction exchange triples.
Each adviser scores each union once, with additional features for local
support and gap to historical examples. Fit a regularized conditional
logit on games where the sets disagree about a hit, sharing target
weight across successful alternatives. No arm labels or slot numbers.
At prediction time also offer both learned Genesis triples. Order
the chosen set by Genesis's incremental coverage. Compare Genesis
alone, and rotate all three Arbiter picks by 90° as a geometry check.
A hit in a backup spot is not a first-pick hit.

## Credit

[Faxer07](https://github.com/Faxer07/Ring-PredictV1-Apex/blob/25825ab1c9eb7752c2561dffab9257dbe02f3f4e/rings.js#L1-L28)
inspired the three-spot question and the distance, spacing and scale
conventions. The selectors are our own; this is not a comparison
against his model or an import of his code or weights.
Historic records: [Placement.gg](https://placement.gg/rings/) and its
upstream Overstat, Apex Legends Status and ALGS sources, identified via
[akilatrades](https://github.com/akilatrades/apex-algs-model/blob/4eb0a5cbd3afdc43afc0940dcb4836a315882dd0/data/rings/ring_sequences.txt).
Map registration checks from [eastiro](https://github.com/eastiro/apex-ring-lab/tree/235150fd2a923b9b21ed74448441763165eebd88/data).
See [Evidence 513](evidence-513-01.md) and [its replication](evidence-513-02.md)
for the prior windows, overlap screening and intake digests. Public
material is limited to methods, aggregate results and receipt hashes.

## Forecast seal

All 12 map/partition files and one separate transfer file were
written and verified against roster, split, ordering and pairwise
spacing checks before this study's score pass. All eight synthetic
checks passed. Commitments cover method, training parameters, forecasts,
prefixes and controls. These are historical replays, not live locks.

- [Protocol](https://github.com/cody-raves/Ring-Console/commit/8ec5ba45cfedc28bf84e16a14352f50899e6db17)
- Method SHA-256: `e67efed63642b84a701145a14b82021474d90c6bb3349d27dcab9e2fb008cae8`
- E-District transfer receipt: `37f1a561227703b9a77c7798e902de24571a78d1e7b855806e7c1409900896cc`
- All forecast receipts: `db1714f3e5ad245b9eb0731e0b5478523dd03197908e00e83c175097a9b14005`

## Results · prior histories only

**Do not replace the old selector.** With three distinct spots,
Genesis exchange reached 63.77% vs 63.86% for the previous joint
backups. Allowing Arbiter to choose the set reduced that to 53.86%.
The difference between one and three guesses is substantial; that
does not mean these new triples outperform the existing triples.

[Forecast commitment before scoring](https://github.com/cody-raves/Ring-Console/commit/c0e79033392ca14f64043c8b75ed84276e235288).
Scores are cumulative within 20 m, paired gains/losses **at three**,
strict any-three (disk IoU ≥ .80) and mean distance to the nearest
of three in nominal meters. Minimum center separation was 30.109 m
rounded. The same games appear in four partitions, not four new tests.

### 7,083 histories held out in groups · average per partition

| Rule | One | Any two | Any three | Rescued / lost | Strict three | Error m |
|---|---:|---:|---:|---:|---:|---:|
| Earlier two-step | 33.25% | 51.54% | 63.65% | 304 / 319.25 | 22.76% | 20.05 |
| Earlier joint backups (control) | 32.81% | 50.86% | 63.86% | 0 / 0 | 22.40% | 20.17 |
| Distance greedy | 34.15% | 51.71% | 63.78% | 354.75 / 360.75 | 17.39% | 20.38 |
| Genesis greedy | 34.11% | 50.90% | 63.00% | 524.25 / 585.5 | 14.68% | 19.98 |
| Genesis exchange | 34.13% | 51.51% | 63.77% | 514.25 / 520.75 | 15.36% | 19.79 |
| Arbiter | 28.37% | 43.56% | 53.86% | 916.5 / 1624.5 | 13.01% | 22.50 |
| Arbiter rotated | 10.29% | 23.15% | 35.62% | 961.25 / 2961.5 | 7.43% | 29.12 |

| Map | Games | Prior joint backups | Genesis exchange | Arbiter |
|---|---:|---:|---:|---:|
| E-District | 2,893 | 58.00% | 57.66% | 41.79% |
| Storm Point | 3,297 | 68.77% | 68.68% | 64.37% |
| World's Edge | 893 | 64.70% | 65.43% | 54.20% |

Against the joint control, Arbiter lost 676, 667, 669 and 820 net
hits across the four repeats. Genesis exchange changed net hits
by −29, −2, +15 and −10. The pre-existing greedy arm and its
reconstruction gave the same hit totals. Exchange slightly reduced
the mean nearest error but strict any-three coverage fell. There is
no consistent gain on the primary measure.

### Separate E-District transfer · hit count in parentheses

Neither group entered this learner's fit or retrieval. Earlier
projects had scored these games. The control here is distance greedy,
not the grouped study's joint pair. These results must not be pooled
with the grouped evaluation.

| Window · rule | One | Any two | Any three | Rescued / lost | Strict three | Error m |
|---|---:|---:|---:|---:|---:|---:|
| 400 · Distance greedy | 47.25% | 66.50% | 76.25% (305) | 0 / 0 | 30.00% | 16.10 |
| 400 · Genesis greedy | 47.25% | 66.00% | 77.00% (308) | 13 / 10 | 24.50% | 15.82 |
| 400 · Genesis exchange | 47.00% | 64.50% | 77.25% (309) | 16 / 12 | 24.50% | 15.76 |
| 400 · Arbiter | 42.00% | 56.75% | 65.25% (261) | 40 / 84 | 17.00% | 18.81 |
| 400 · Arbiter rotated | 11.00% | 22.75% | 34.00% (136) | 30 / 199 | 6.50% | 28.71 |
| 192 · Distance greedy | 39.58% | 58.85% | 73.96% (142) | 0 / 0 | 25.00% | 16.99 |
| 192 · Genesis greedy | 40.10% | 59.90% | 76.04% (146) | 7 / 3 | 20.31% | 16.49 |
| 192 · Genesis exchange | 37.50% | 59.38% | 75.00% (144) | 9 / 7 | 22.40% | 16.18 |
| 192 · Arbiter | 31.77% | 48.44% | 57.81% (111) | 20 / 51 | 15.10% | 20.48 |
| 192 · Arbiter rotated | 9.38% | 23.44% | 34.90% (67) | 18 / 93 | 6.25% | 29.20 |

The exchange rule gained four and two games over distance greedy.
But 362 of 400 and 178 of 192 had a close historical R3/R4 path.
On just the more distant ones, control / Genesis greedy / exchange /
Arbiter scored 23 / 23 / 22 / 22 of 38 and 9 / 9 / 9 / 3 of 14.
These small subsets do not demonstrate transfer to unfamiliar areas.

### Why reject the override?

In a post-score replay, Arbiter replaced the Genesis exchange set on
352/400 and 164/192 openings. Of the 592, it chose either local support
or the regional travel prior alone on 406 (first matching proposal
wins ties). The regional travel prior assigns the same weight to all
directions at each distance. It supplies a travel estimate but cannot
by itself identify the right direction. The learned selector compared
ten fixed proposals in training and also saw two new Genesis proposals
at prediction. That mismatch and its use of symmetric options merit
testing; neither is proven to account for the loss.

**Numerical caution.** Replaying the entire committed batch reproduced
the sets. With identical input fields, splitting the 592 into 400 and
192 changed 31 Arbiter triples. Running one at a time changed 194.
Only the local-support and regional-prior proposals changed; neither
Genesis variant changed in this diagnostic. Batch-dependent floating
point reductions on tied or nearly tied scores make these Arbiter
results unsuitable for deployment. An isolated diagnostic using fixed
sum order, higher precision and deterministic tie handling reproduced
all proposal sets and ordered choices across all three batch layouts.
It was **not graded** and did not replace any original predictions.

Next test: require evidence for each override relative to the existing
three spots, compare the same alternatives in training and at prediction,
and require stable choices for different batch sizes before locking.
Use independently collected games with R5 held back for confirmation.

- Original score receipt: `7b06726fdd3c10de5ba66d82ce2e53433b78198dc37061b0a68b94abdde69b46`
- Separate numerical check code: `5aa820d00d57fbcae25aeefd0717da557507f068c60d2c09861ef90c1d02e95e`
