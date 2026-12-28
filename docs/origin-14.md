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

## Implementation seal before fitting

Plan: `07b71a27931bf154516472f9bda3f3d0eb94ecd4`. Implementation manifest:
`fd4aeec3188a70ddee4fde66fccffc853fa2e9e26d2fedd4354e6ebcad5f4685`.
140 Origin tests passed. The prior receipt chain, prefixes and disjoint
inventory checked out. Reader requests R5 on the original 275 for
membership only before fitting on the 246; for the separate 310 it reads
only R1–R4 until the historical calls have been sealed and read back.

Motion uses cosines (including twice the last turn-relative angle for
axial preference). Terrain uses seven path and 48 disk probes, nearest
blocked/unsupported distance clipped at one radius, log(1 + nine-neighbor
height range / 256) and log(1 + XY sample count within 512 world units).
Real and rotated alternatives use identical feature code. Zero motion
carries zero alignment. Matched ties use 12 decimals. Uniform relabel
test uses 19,999 draws with seed 140027 and plus-one correction. Confidence
intervals condition on the fitted rule, not refitting or map revisions.

## Results

**Broad preference transferred. Precise selection did not clear the
forecast test.** The 246 training games comprised 121 E-District, 70
World's Edge and 55 Storm Point. There were 282 of 310 new-to-fit games
with four passing centers. That membership uses the R5 outcome, so it
is never used for the actual forecasts below.

### Which direction was favored?

One interpretable pattern (descriptive follow-up): the R5 shift was
within 45° of the R3→R4 shift in **98/246 (39.8%)** training and
**124/310 (40.0%)** transfer games. A uniform angle gives 25% for this
90° arc. The transfer split was 74/164 WE and 50/146 SP. This leaves
60% outside the arc, so treating continuation as a hard constraint
would be costly. The open half-plane ahead of the prior movement
contained 156/246 training and 208/310 transfer shifts.

| Real minus mean of its three rotations | Training 246 | Four-pass transfer 282 | WE 160 | SP 122 |
|---|---:|---:|---:|---:|
| Cosine with last shift | +.288 | +.348 | +.395 | +.287 |
| Cosine with net opening-to-R4 movement | +.207 | +.340 | +.256 | +.451 |
| Cosine with a repeat of the prior signed turn | +.286 | +.142 | +.101 | +.195 |
| Cosine outward from map center | +.173 | +.325 | +.257 | +.413 |
| Open disk, percentage points | +.45 | +.49 | +.27 | +.77 |
| Supported disk, percentage points | +.51 | +.28 | +.21 | +.38 |

These differences compare within games. Outward motion can coincide
with earlier movement; the fitted outward coefficient even changed sign
relative to the raw association after accounting for other features.
Neither association establishes the mechanism used by the game.

### Matched-direction diagnostic, not forecast accuracy

| Set | Actual heading ranked first | Log loss (random 1.386) |
|---|---:|---:|
| WE, all four pass | 72/160 (45.0%) | 1.301 |
| SP, all four pass | 41/122 (33.6%) | 1.331 |
| Pooled, all four pass | 113/282 (40.1%) | 1.314 |
| All transfer games | 129/310 (41.6%) | 1.304 |

Against 25% chance, primary advantage +15.07 points (95% paired
interval +9.40 to +20.74; relabeling p=.00005). Mean rank 2.15 of
four. The actual angle is provided as one option at the actual travel
along with three alternatives. This makes the comparison much easier
than generating a forecast from R4. Rotations are constructed controls,
not known rejected candidates.

Against **nearby** angles in the 282 games the full rule won only
52.66% of ±22.5° pairwise tests and 52.48% of ±45° tests. Combined
593/1,128 (52.57%, game-level interval 49.29–55.76%). On all 310
games pooled it was 53.23% (50.24–56.21%). Different chance level:
50% for these pairs, not 25%.

| Inputs | First of four, /282 | Log loss | 80% first hits, /310 | Mean forecast IoU |
|---|---:|---:|---:|---:|
| All | 113 | 1.314 | 29 | 37.06% |
| Motion alone | 108 | 1.305 | 30 | 37.01% |
| Position alone | 101 | 1.341 | 16 | 33.77% |
| Terrain alone | 70 | 1.387 | 10 | 26.11% |
| Without motion | 92 | 1.345 | 18 | 32.00% |
| Without position | 115 | 1.311 | 28 | 36.79% |
| Without terrain | 112 | 1.307 | 27 | 37.33% |

Loss improvement attributable to adding motion: +.0312 nats/game
[−.0164, +.0772], adjusted p=.285. Position −.0024 [−.0066, +.0018]
and terrain −.0069 [−.0211, +.0073], adjusted p=1 each. No block passed
the independent contribution test. Motion is the strongest lead, not
an established cause. Motion-only gained 17 hits and lost 7 vs 2D
(nominal p=.032, one of several secondary comparisons, not the primary
forecast test). It is not a validated replacement.

### What the model could actually call from R4

| Test | Reference ≥80% | Full ≥80% | Reference → full mean IoU |
|---|---:|---:|---:|
| World's Edge | 7/164 | 12/164 | 37.80% → 36.82% |
| Storm Point | 13/146 | 17/146 | 34.01% → 37.33% |
| All | 20/310 (6.45%) | 29/310 (9.35%) | 36.01% → 37.06% |

278 switches; 21 rescued hits, 12 lost. Net +2.90 points [−0.65,
+6.45], paired exact p=.0814. Mean IoU +1.05 points [−1.32, +3.48].
The paired hit test failed and WE mean IoU declined. No promotion.

**Post hoc error accounting:** 62 games could not reach 80% even
aiming exactly at the measured R5 center with the fixed travel and
radius. One more could reach it with a continuous bearing but not the
64 bearings. In the remaining 247 a winner was available, but the full
rule missed it 218 times. Only 40/310 chosen bearings were within 12°;
the median absolute angular error was 57.07°. As an illustration, for
equal radii and matching travel of 0.875 child radii, 80% IoU requires
about 11.46° or less angular error. That tolerance changes with travel
and radius. This is a different menu and population from Origin 13.

## Parallel static investigation

- Two named death-field distance consumers for HUD tracking and particle
  effects use a shared calculation on the **existing** circle. It
  subtracts horizontal distance to the current center from the radius.
  All 53 corresponding enum suffixes aligned. Neither path selects a
  center, checks elevation or queries the placement samples.
- An entity safe-position fallback can accept a validated trace before
  ranking. Otherwise priority tiers dominate a bounded distance bonus;
  a secondary trace can demote a candidate, strict ties preserve the
  earlier option and retry can disable the backup. Callers point to
  entity/player placement, **not** BR ring choice. The exported Control
  spawn routine also has a visible objective priority order, not a
  survival ring rule.
- In 58,351 entities across five base maps, all 467 explicit priority
  keys found by a weight/priority/chance/probability/bias/rank scan
  belonged to loot zones or hotzones. No matching key on survival ending
  or ordinary exclusion markers. 427/435 ending markers face within 3°
  of 90°; yaw is constant on Storm Point and Kings Canyon. One Broken
  Moon exclusion appears 24 times: counting raw records as weights would
  be unsafe. Mode flags alone do not confirm runtime activation.
- Still no verified BR placement caller or body for
  `IsPositionGoodForAnEndRing`. No compiled-code observations were
  used to adapt the test. Offline same-build observations only.

## Reproduction

The read-only rerun regenerated the same sealed rule, choices and report.
Original predictors and receipts unchanged. No blind score recorded.
SHA-256 digests of local artifacts:

- Fit: `347b11810e321027d2949949ed78fe0c7f404d226d36ef371b78de1a3df64490`
- R4-only choices: `e03ccee082f81bfed9d78686ecfe4d72f31e1346efeff1d997d31ad64cd92577`
- Report: `b95c06c5bb25c473ae392cd03fdfc674399833764b5da6f9b1505cd00a1e9fa6`
- Post hoc errors: `bac05407d28bad5a856dce0d7342c8ddcea962dd1535cb96246cd2228043359c`
- Entity summary: `c2e2a2c8822d7fb3ec8621f6d3045f9c6494093160b1953747c0e7bd98a2e228`

Next discriminator: on a new non-reserved cohort, compare motion alone
with the frozen 2D baseline and test whether any additional signal
separates nearby headings before expanding the model again.

Follow-up: [Origin 15 — fine angle inside a forecast sector](origin-15.md)
