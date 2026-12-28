# Origin 15 · Fine angle inside a forecast sector

## Protocol registered before the new fit

[Origin 14](origin-14.md) separated broad directions better than nearby
ones. Can a local correction recover a more precise R5 call? Historical
research, not a live blind score. No shipped predictor changes.

- Use the same 246 four-pass games for fitting. The other 310 historical
  public WE/SP games are disjoint from the fit, **not** a new archive:
  results from earlier experiments on them are known. No reserved, live,
  challenge or final games. No new independent non-reserved set identified.
- Use the original 64 absolute headings, 87.5% travel, predicted R5 radius
  half measured R4. The frozen full Origin 14 forecast defines the center
  of a ±45° sector (17 headings including center, circular wrap). Compare
  with its original motion-only arm and frozen 2D rule. Do not supply the
  measured travel, true angle or whether it is in-sector to the predictor.
- For training sectors only, use five deterministic map-stratified folds
  of the 246 to reconstruct out-of-fold Origin 14 forecasts, so no game's
  R5 labels inform its own proposed sector. Fit one conditional softmax
  correction on the games inside those sectors (nearest target heading,
  split exact ties). Use full Origin 14 logits as fixed offsets. Fit
  correction blocks alone, together and omitting each in turn. Center
  within each set; RMS scale (floor .05); L2 penalty .10 times half
  squared norm on mean loss. No tuning. For transfer use the original
  sealed Origin 14 fit, not the fold replicas.
- Turn block: signed heading history (continuation, reversal, repeated
  or unwound turn, previous and cumulative bearings). Terrain block:
  local support and relief, lateral and forward differences in clearance
  and height. Interaction block: candidate offset within sector crossed
  with recent turn, travel and orientation to map center. Use only the
  prefix and static terrain. Break local score ties at 12 decimals by
  smallest adjustment and then original index.
- Seal and read back the rule and all forecasts before fetching the
  separate 310 outcomes. Verify prior choices and two IoU formulas.
  Primary precision test: reduce mean absolute circular error vs full
  Origin 14 on **all games**, paired one-sided bootstrap p ≤ .05 pooled
  and positive on both maps. Separately require a paired exact one-sided
  gain in ≥80% IoU first hits at .05 vs full Origin 14, more hits and
  nondecreasing mean IoU on both maps for practical success.
- Diagnose the cases with the measured bearing in the proposed sector
  separately, never for deciding whether to forecast. Compare conditional
  log loss on that subset against each omission (one-sided paired test,
  Holm across three, .05 and positive on both maps). Show hits, error,
  fraction within 11.25° and how often the sector contains any 80% call.
  19,999 whole-game bootstrap draws; intervals conditional on this fit.
  No automatic promotion. Parallel offline code work cannot tune this run.

## Before fitting

Plan commit `7586fedca9c31cf6d3730671629ed2da43c01a11`. Implementation
manifest SHA-256 `f79518456b895db4e48f3fa86cc0ee22098aefd672c1f877d5d35281a27b5aac`.
149 tests passed, including withheld-fold invariance, angular wrap, ties,
rotation, sector containment and separate all-game scoring.

Folds cycle within each map in pinned order. Terrain flank probes are
half a forecast radius from each candidate. Height differences use the
median of nine nearby samples with the previous 256-unit support test
at both ends; missing differences enter as zero. All models see the
same candidates, travel and radius. The three one-block corrections
retain the fixed full Origin 14 offset; they are not standalone models.

## Results: keep the original calls

**The local correction did not improve precision or 80% hits.** Of the
246 training games, 83 had the actual R5 direction inside the sector
proposed out of fold (ED 39, WE 24, SP 20). Only those 83 trained the
correction. That is a small effective sample for 25 features. This is a
possible source of instability, not a demonstrated explanation.

### All 310 games, measured R1–R4 only at prediction time

| Group | ≥80% hits, full 14 → 15 | Mean IoU | Mean absolute bearing error | Within 11.25° |
|---|---:|---:|---:|---:|
| World's Edge, 164 | 12 → 3 | 36.82 → 34.57% | 70.38 → 73.18° | 18 → 9 |
| Storm Point, 146 | 17 → 16 | 37.33 → 37.70% | 66.66 → 66.42° | 19 → 19 |
| Total | 29 → 19 | 37.06 → 36.04% | 68.63 → 70.00° | 37 → 28 |

The correction changed 250 picks, gained eight hits and lost 18. The
hit rate fell from 9.35% to 6.13% (−3.23 points, paired 95% interval
−6.45 to 0.00; one-sided improvement p=.9855). Mean IoU difference
−1.02 points [−2.65, +0.60]. Mean angular error reduction −1.37°
[−3.89, +1.15], p=.8560. Median absolute error barely changed
(57.07° → 57.04°). Frozen 2D and motion-only references had 20 and
30 hits respectively. No rule was promoted.

### Two distinct limitations

1. **Choosing a single sector is expensive.** The sector contained
   the measured bearing in 126/310 games (67 WE, 59 SP). At fixed
   travel, 247 games had at least one 80% option anywhere on the 64
   bearings. Only 123 had one among the 17 allowed choices. This lost
   62 reachable games on each map before ranking. Of those 123, 107
   had the true bearing inside; another 16 still had enough overlap near
   the sector boundary. Angle containment and high IoU are different.
2. **Even a correctly placed sector was not enough.** In those 126
   games, mean error grew from 20.59° to 26.69°, and mean IoU fell from
   65.01% to 59.48%. The error increase was 7.70° on WE and 4.29° on SP.
   These are after-the-fact diagnostics. A real predictor would not know
   which games belonged here.

**Post hoc side-versus-size check.** Among the 126, 25 calls were left
alone. Of 101 changes, 51 turned the wrong way. Of the 50 that turned
the correct way, 31 ended closer, 18 overshot enough to make the error
larger, and one had equal error. The correction favored decreasing the
map angle (73 vs 28 changes), whereas 70/126 targets lay on the
increasing side. Mean signed target offset shifted from −2.49° in the
83 training cases to +2.28° here. The rule moved by −9.82° on average.
Do not invert it based on these outcomes.

### Did any feature group explain the fine angle?

| Correction on top of full Origin 14 | Conditional loss, 126 (lower better) | First hits, 310 |
|---|---:|---:|
| None | 2.8295 | 29 |
| All | 2.9826 | 19 |
| Turn only | 2.9135 | 22 |
| Terrain only | 2.8530 | 15 |
| Interactions only | 2.8795 | 28 |
| Without turn | 2.9069 | 14 |
| Without terrain | 2.9560 | 24 |
| Without interactions | 2.9414 | 14 |

Uniform loss for 17 choices is 2.8332. None of the three blocks
contributed reliably. Loss reduction from adding turn history was −.0757 nats/game [−.1370, −.0176]; terrain −.0266
[−.0695, +.0162]; interactions −.0412 [−.0753, −.0084]. All three
adjusted one-sided improvement p-values were 1. These are tests of our
features and correction, not proof that the true angle is random.

### Parallel offline code and map checks

- The two native generic circle helpers retain the residual angle after
  quadrant reduction. A synthetic replay of the floating-point direction
  math kept 65,536 distinct input headings distinct; deliberate rounding
  to a 64-way grid produced 64. This is a resolution test, not evidence
  about actual random draws. The 64 choices belong to the predictor.
- Three exported center helpers allow bounded angles and different
  radial draws. No caller linking those helpers to ordinary BR placement
  was verified. The visible 12-spoke example draws landing effects;
  an eight-sector scan checks enemies. A signed ring bearing in the perk
  script starts from the player, not the preceding ring center. None
  establishes how a survival ring chooses its angle.
- Static XY samples can create an apparent compass grid. Across six maps,
  bearings to nearest distinct samples (dropping near ties) fell within
  0.1° of the 64 spokes 9.72% of the time versus 4.42% for a grid rotated
  half a step. But projecting 640 evenly spaced headings from every 200th
  sorted distinct XY site at 1,750 world units, then snapping to a sample
  only within 100 units, gave 3.58% vs 3.52% among 1,854,578 accepted
  proposals. This sensitivity control is not gameplay or an inferred
  placement algorithm. No reason here to force snapping.

### Verification and next question

Read-only replay verified the frozen Origin 14 fit, reproduced its calls
and regenerated the new receipts exactly. No new blind score
or model change. SHA-256 digests:

- Correction fit: `73d167cb6df157ea1240cf655f5c10011e394b6cf9470a7c84e20b0096a8e782`
- Forecasts: `e31e639b3609d70cd9267d3edb0515e5bfe577a3ac739dc445fc4af223af568f`
- Report: `2f5aa629f7e55faf4b8aaf53deec49d42ca5584d7c1b16fc337e115fb188c188`
- Side/size audit: `c7929769f7e57001e6ba246d9f3d3cf93dd80dc174b77b058a5f51175b1a72a1`
- Static terrain bearing control: `c43f37733ae0ee346f79824dd7ea318f33b1aeb0744fb61620b149a6e4365123`

Next test: require evidence for **which side** before estimating how
far to turn. Compare to leaving the original alone, allow abstention
from correction, and measure net rescues on independent games without
discarding every alternative outside one sector.

Follow-up: [Origin 16 — left, right or keep](origin-16.md)
