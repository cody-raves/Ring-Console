# Origin 08 · Rejection, ranking and fallback

Follow-up: [Origin 09 · where did the R5 winners rank?](origin-09.md).

**Failed primary test.** On E-District the full selector hit 8/133 vs
12/133 for the 2D reference. Tournament play tied 11/142. Mean overlap
fell on both. This tests an isolated research selector, not the production
engine. No frozen model changed.

## Protocol before replay

**Question:** can a staged selector choose an 80% IoU winner first more
often, without relying on more guesses? These are competing hypotheses
about useful decisions, not recovered server rules. Keep predictors
unchanged. No live, reserved blind or previously fitted model inputs.

Use the pinned [Origin 02](origin-02.md) split. Fit once per round on
310 historical public WE/SP games. Withhold 133 public E-District games
(entire map) and separately 142 tournament games (73 WE, 69 SP) from
all fitting. All have been studied before by the project. Check IDs and
near-duplicate openings. Seal each round's entire held batch before
querying its targets. Use actual prefixes, not recursive paths. R5 primary;
R3 and R4 descriptive. No retuning on the transfers.

Use the identical 64 mixed-distance proposals from [Origin 05](origin-05.md)
for all arms, retaining its original 2D first pick. Test all eight
combinations of these switches, including all off and all on:

1. **Early rejection:** drop disks with fewer than 36/48 open witnesses,
   restoring all if none survive. Count any game losing all available
   winners. Earlier R4 evidence on a single radius does not settle this
   question for a mixed menu or for R5.
2. **Soft ranking:** instead of the original open-first pick, use a
   fresh, fixed ridge regression of the 80% indicator on within-game
   differences in travel, previous and inward alignment, center/path/disk
   openness and static 3D height features. Each game has the same weight.
   Use local vertical spread (nine nearest XY points), local median
   minus minimum within 2,000 world units, and support. Unsupported
   height receives training-mean imputation, not a veto. Also fit the
   same ranker without any 3D features. No map ID or future rings.
3. **Late fallback:** examine up to eight ranked survivors in order.
   Retry only on a supported local access failure: fewer than half the
   other 127 nearest XYZ points connected to the closest point by
   [Origin 04](origin-04.md) graph links. Require nearest XY within
   256 units and 128th XYZ within 2,000; use median local Z. Unknown
   means no veto. If all inspected sites fail, restore the first.
   This is a static proxy, not collision or real-time mover data.
   Give credit for only the final single choice, never best of eight.

Tie order: original 2D first, then mean openness, incoming alignment
and menu order. Report ≥80% first picks, mean IoU, winners rescued
and spoiled, menu survival, retry counts, and comparisons with the
same full pipeline minus one stage. Secondary control: rotate height
and access queries 90° around the parent at prediction time, holding
the fit and original proposals fixed.

Primary comparison: all on vs all off, paired exact one-sided test of
gains vs losses at .05 on ED; require net gains, nondecreasing mean IoU,
and more hits than the rotated control on **both** transfers. Report
paired whole-game 95% bootstrap intervals (19,999 draws). Component
contrasts are exploratory. No promotion. Even a pass needs prospective
confirmation. Publish aggregates only.

## Freeze and implementation checks

[Registered plan](https://github.com/cody-raves/Ring-Console/commit/0d260fd6709e20addeeb6e83b031948a540e3e8b).
92 Origin tests passed, including five new synthetic checks. Prior
implementation hashes and terrain mask digest matched. New/pinned
implementation manifest SHA-256 before replay:
`03d1275e2b06997886fcf6e7b896fb84dc9a3f6fc0cae7e65c90e5ade7d34ea0`.

Center both the indicator and candidate features within match. Divide
by development RMS (floor 1e-8); minimize mean squared error plus .01
times squared coefficient norm. Unsupported if nearest XY exceeds 256.
Geometry uses the existing static files, not collision traces. Access
uses global XYZ neighbors as in Origin 04, not a simulation of the
dynamic query. Only the ranking part changes in the no-height ablation.
Check all 64 scores per game using two circle intersection formulas.

## Parallel offline check

On the pinned [Origin 07](origin-07.md) client, compare five ring-state
wrappers with five terrain wrappers. Two direct call targets overlapped:
handling script values and errors. Within two direct steps, all 16
shared targets were also reachable from unrelated control wrappers.
The custom-match exclusion name also appears in action/error reporting;
that is not a standard placement test. No direct connection between
the suitability name, height, nearest points or obstruction emerged.

As a second check, 50 routines referenced the identified single-precision
full-turn constant. Only the two known disk generators matched the same
nearby power-call pattern. A potential connection to a position probe
turned out to be angle conversion, not demonstrated disk generation.
These are bounded static checks; alternate arithmetic, indirect calls,
other builds and server-only logic remain possible.

## Verified historical replay

The [implementation freeze](https://github.com/cody-raves/Ring-Console/commit/e206ba180cdbd257ff6aeda5660aeb63e70742bc)
preceded scoring. All three held batches and the final report reproduced
byte for byte. Results below use **all games**. Each cell gives number of
first picks with IoU ≥80% / mean IoU in percent. ED = 133 games;
T = 142 tournament games. These cohorts were held out of this fit,
not untouched by prior studies.

| Decision | R3 ED | R3 T | R4 ED | R4 T | R5 ED | R5 T |
|---|---:|---:|---:|---:|---:|---:|
| 2D reference | 34 / 55.98 | 41 / 58.98 | 23 / 44.59 | 12 / 35.89 | 12 / 34.65 | 11 / 35.64 |
| Reject only | 34 / 55.98 | 41 / 58.98 | 23 / 44.59 | 12 / 35.89 | 12 / 34.65 | 11 / 35.64 |
| Rank only | 36 / 59.67 | 43 / 60.46 | 23 / 48.59 | 14 / 36.55 | 6 / 34.44 | 8 / 33.04 |
| Retry only | 25 / 54.50 | 27 / 57.75 | 15 / 42.84 | 12 / 35.38 | 9 / 34.06 | 10 / 37.16 |
| Reject + rank | 36 / 59.67 | 43 / 60.29 | 23 / 48.59 | 14 / 36.55 | 6 / 34.44 | 8 / 33.04 |
| Reject + retry | 25 / 54.50 | 27 / 57.23 | 15 / 42.84 | 12 / 35.38 | 9 / 34.06 | 10 / 37.16 |
| Rank + retry | 27 / 55.62 | 30 / 58.39 | 16 / 43.88 | 14 / 35.83 | 8 / 32.68 | 11 / 34.13 |
| All three | 27 / 55.62 | 30 / 57.96 | 16 / 43.88 | 14 / 35.83 | 8 / 32.68 | 11 / 34.13 |
| All, no height in rank | 26 / 56.79 | 31 / 57.53 | 21 / 45.38 | 9 / 33.26 | 8 / 33.36 | 8 / 33.44 |
| All, rotated 3D | 22 / 54.49 | 36 / 58.92 | 12 / 42.29 | 11 / 33.14 | 6 / 31.62 | 11 / 32.66 |

### R5 primary: all three vs reference

| Cohort | Switched | Gained / lost | Hit-rate change, pp (95% interval) | Mean IoU change, pp (95% interval) | One-sided p |
|---|---:|---:|---:|---:|---:|
| ED | 112 | 5 / 9 | −3.01 (−8.27, +2.26) | −1.97 (−5.98, +2.05) | .910 |
| Tournament | 129 | 9 / 9 | 0.00 (−5.63, +5.63) | −1.51 (−5.93, +2.92) | .593 |

R5 tournament breakdown: WE 6 → 5 hits in 73 (34.36 → 32.21% mean),
SP 5 → 6 in 69 (36.99 → 36.15%). The tournament result also tied the
rotated control for hits. Intervals condition on this fit, resampling
games rather than maps or events. No demonstrated first-pick gain.

### Where the decisions changed

Survival counts games retaining at least one ≥80% option out of those
that originally had one. Retried = examined more than one site in the
full selector. Exhausted = all checked sites failed, so the original
survivor was restored. Unknown = stopped on insufficient support.
The last column compares the full selector with reject + rank, not
the 2D reference.

| Set | Survival | Mean left of 64 | Retried / exhausted / unknown | Retry gained / lost |
|---|---:|---:|---:|---:|
| R3 ED | 130/132 | 60.16 | 68 / 1 / 6 | 7 / 16 |
| R3 T | 134/141 | 46.89 | 64 / 1 / 10 | 4 / 17 |
| R4 ED | 133/133 | 59.41 | 65 / 4 / 1 | 3 / 10 |
| R4 T | 140/140 | 57.05 | 54 / 5 / 0 | 5 / 5 |
| R5 ED | 129/129 | 63.63 | 60 / 12 / 1 | 2 / 0 |
| R5 T | 136/136 | 63.24 | 71 / 9 / 2 | 7 / 4 |

- **Rejection** was too aggressive on R3, removing the last winner
  in nine games, including seven on tournament SP. One empty R3
  tournament menu was restored before counting. It never changed
  the full pipeline's R4 or R5 pick relative to rank + retry. On R5
  it removed less than one site per game on average.
- **Ranking alone** lifted mean IoU on R3 and R4 in both transfers.
  This is a follow-up lead only. On R5 it lost six hits on ED and
  three in tournaments vs the reference. Adding height to ranking
  with veto and retry fixed gained/lost 3/3 on ED and 5/2 in
  tournaments. The mean changed by −0.69 and +0.69 pp respectively.
- **Retry** hurt R3 in both transfers and did not improve R4 hit counts.
  On R5 it repaired part of a weaker ranking, not enough to beat the
  reference. A retry replacing an already strong pick is a different
  decision from rescuing a weak one. Do not ship this access veto.

**Decision:** leave the engine frozen. A next test could isolate
ranking without retries on R3/R4, and measure where the R5 winner falls
in the order before designing another veto. No claim about the actual
game's placement process follows from this replay.

### Receipt chain (SHA-256)

- Protocol: `2937a66387ba30955374ecc157b4375e14cb444894aac2de25f6dd8f6e3a0e5a`
- R3: `efb2fcb98d7cc91dbe6431d7132614f1e083ffe13c3d164784804f4ffb0b2143`
- R4: `839615b69bde70d413adf71bdcb0f074b99adb329c1fda367976d5a56c665d6e`
- R5: `4d2b055cd9399a1ea22cf87fc7cf17ff24bd24d159d56be53a1e1cb37b16f2fb`
- Report: `d78d04322e53915a1163280e962841719f78de5c38fd0695347f8cbd856da482`
