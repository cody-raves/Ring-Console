# Predictability audit · pause model development

## Scope fixed before the new calculations

No fitting, new predictor, threshold search, live or reserved data, or
deployment. Audit existing results, measure how similar the next moves
are when the available measurements resemble one another, and distinguish
client display evidence from placement logic. Report ≥80% first-pick
intersection over union (IoU) **separately** from mean IoU and availability
in hindsight. This is historical research, not a new blind test.

1. Cross-check published research claims and seal chains where available.
   Do not count reuse of one archive, inverted train/test splits, related
   models or multiple rounds as independent replications. Record what
   held up, what did not, and what has not been measured.
2. Estimate local repeatability on the pinned 443 public games and
   separately on the 142 previously studied tournaments. R3, R4 and R5
   each start from **all measured circles through the preceding round**.
   Pair games only within map and source split. Greedily take the closest
   disjoint pairs, stopping at floor(group size / 4) pairs per group, by
   maximum Euclidean (x,y,r) gap across earlier circles in 1,355-pixel
   map units. Break ties by archive order. Record sample size, actual
   gaps, and a ≤25-pixel subset; never call approximate pairs identical.
3. Primary: mean shortest angular separation of the two next pulls.
   Shuffle right members among the **same selected pairs** within each
   map/split 9,999 times. Count ties against us; correct the six lower-tail
   tests together by Holm at .05. Diagnose broad agreement (≤45°), opposing
   pulls (>90°), normalized travel gaps, and whether **one common absolute
   heading** on the 64-direction 87.5%-travel grid could hit both at 80%
   IoU when applied to each game's own parent. Keep unreachable games
   in the main denominator. An undefined bearing is omitted from angular
   statistics only. None of these comparisons establishes a ceiling for
   a model that can distinguish the games.
4. On all 142 tournament games compare the archived Origin 01 direct
   position + history + environment forecast with the expected result
   of a uniform heading at the same distance, and its probability score
   vs uniform. Report paired mean differences with 95% whole-game
   bootstrap intervals conditional on the old forecasts. No best-of-model
   selection. Count the exact best possible **menu** hit rate, not the
   best possible performance from all information.
5. Continue offline static analysis separately. Require a direct survival
   placement link before interpreting client settings, stage fields or
   consumer routines as a generator. Publish only aggregates.

## Verified result: directional similarity weakens in later rounds

No new forecast was trained. 17 historical Origin report chains (85
receipts) matched their published report SHA-256 values and all internal
links. This verifies stored outputs, not independence or correctness
of every past experiment. The selected Origin 01 calls were also
rescored against measured circles with two independent overlap formulas.
The new replay regenerated its report identically.

**Next-pull angular separation.** Smaller gaps mean closer directions.
Random re-pairs the selected right partners within map and split, not
a uniform compass. Gap is the median of the worst earlier-circle gaps
per pair. Broad is ≤45°; opposed is >90°. A shared hit means one common
absolute heading could hit both, applied from their own measured parents;
denominator is pairs individually reachable in both games.

| Archive / target | Pairs | Gap px | Observed vs random | Holm p | Broad / opposed | Shared / both reachable |
|---|---:|---:|---:|---:|---:|---:|
| Public R3 | 108 | 42.9 | 44.6° vs 89.4° | .0006 | 73 / 16 | 44 / 92 |
| Public R4 | 108 | 47.9 | 67.2° vs 86.8° | .0006 | 45 / 35 | 23 / 89 |
| Public R5 | 108 | 57.1 | 80.1° vs 88.4° | .0846 | 34 / 49 | 10 / 73 |
| Tournament R3 | 34 | 46.6 | 57.0° vs 89.5° | .0006 | 18 / 6 | 9 / 30 |
| Tournament R4 | 34 | 63.6 | 67.5° vs 92.2° | .0042 | 14 / 10 | 2 / 21 |
| Tournament R5 | 34 | 71.6 | 89.4° vs 95.2° | .2501 | 8 / 16 | 2 / 20 |

R3 and R4 similarity survived the six-test correction on both sources;
R5 did not. Mean absolute differences in travel as a fraction of actual
radius gap were 9.4, 13.0, 16.2 points public; 9.1, 16.0, 15.2 points
tournament. No undefined bearings in pairs. The public ≤25 px groups
were 20, 8 and 3 pairs (mean angles 27.1°, 66.0°, 36.9°); tournament
2, 1 and **zero**. Different horizons can pick different pairs. **Too
few close late histories to identify an intrinsic randomness floor.**
More history makes close matches harder to find. The permutation tests
address exchangeability of partners, not a causal effect of history,
nor whether the game samples randomness.

### Follow-up identified after the test, before computing exact bounds

At R5 even the best of the 64 headings at 87.5% only covered 344/443
public games and 109/142 tournaments. Check the same radius and travel
with an unrestricted continuous angle toward the observed center, then
allow any legal translation of the same predicted radius. In hindsight
only, measure how much the finite grid costs vs travel, the angular
tolerance of reachable shots, and sensitivity to a ±2 px center error.
Do not tune a distance or select a forecast using these bounds.

## Geometry: only one lost hit was due to compass resolution

R5 only. Keep predicted radius at half the measured R4 radius. For each
game solve for the largest center error allowing 80% IoU by inverting
the circle overlap formula. At travel t and true shift d the best
possible center error is |d−t|. With any geometrically nested travel,
it is max(0, d−legal travel). Use the law of cosines to convert allowable
error to an angular tolerance. The nearest-grid test reproduces every
64-way hit flag. This ignores extra terrain restrictions and **uses the
answer**. It is a geometric upper bound on this menu, not a forecast.

| R5 source | Games | Best of 64 | Perfect angle, same 87.5% | Free angle & travel | Needed shorter |
|---|---:|---:|---:|---:|---:|
| Public WE | 164 | 124 | 125 | 164 | 39 |
| Public SP | 146 | 123 | 123 | 146 | 23 |
| Public ED | 133 | 97 | 97 | 133 | 36 |
| Public total | 443 | 344 | 345 (77.88%) | 443 | 98 |
| Tournament WE | 73 | 57 | 57 | 73 | 16 |
| Tournament SP | 69 | 52 | 52 | 69 | 17 |
| Tournament total | 142 | 109 | 109 (76.76%) | 142 | 33 |

Of 132 grid misses, finer angles alone can recover **one**. In the
remaining 131 games the model overshoots, even aiming straight at
the observed answer. These 131 represent **distance failures of an
oracle heading**, not an attribution of 131 actual prediction errors.
Most games already have a possible hit and still need a way to choose it.
Adding headings cannot solve both problems. [Origin 05](origin-05.md)
already showed distance diversity can retain more options at the same
budget; it did not validate a first-pick selector.

- Among continuously reachable games, the median allowed absolute
  angular error was 9.94° public and 9.98° tournament. Interquartile
  ranges 8.59°–10.99° and 8.32°–11.14° respectively. The familiar
  5.625° grid never misses the nearest bearing by more than 2.8125°.
- The 80%-**hit-rate** ceiling is below 80% in both stored sets.
  The ceiling on **mean IoU** is different: 84.08% public and 84.11%
  tournament at the best grid heading per game, 84.53% and 84.63%
  with perfect continuous bearing. Perfect information is not available
  to a forecaster. No claim of universal impossibility or attainability.
- Sensitivity: let the measured R5 center move anywhere within two
  pixels, holding all else fixed. The number attainable at continuous
  angle ranges from 250 to 367 public and 72 to 117 tournament under
  per-game worst/best radial perturbations. This is an adversarial
  envelope, not an estimate of actual annotation error or a confidence
  interval. Confirm label precision before treating 80% as a hard
  population ceiling.

## What the archive can predict above chance

The same [Origin 01](origin.md) direct rule, trained on the 443 public
games, applied to the 142 tournaments. One frozen first pick from each
measured prefix. Uniform uses the exact mean over all 64 options per
game, not a simulated competitor. Differences are in percentage points
with paired intervals; log score gain is mean log probability assigned
to the nearest true heading minus log(1/64), in nats per game.

| Target | Hits / 142 | Hit rate vs uniform | Hit gain [95%] | Mean IoU vs uniform | Mean gain [95%] | Log gain [95%] |
|---|---:|---:|---:|---:|---:|---:|
| R3 | 32 | 22.54% vs 6.44% | +16.10 [9.63,23.09] | 60.68% vs 36.55% | +24.14 [20.11,28.18] | .760 [.609,.908] |
| R4 | 15 | 10.56% vs 4.26% | +6.31 [1.52,11.48] | 37.62% vs 26.09% | +11.53 [7.08,15.99] | .262 [.133,.387] |
| R5 | 6 | 4.23% vs 4.03% | +0.20 [−2.77,3.71] | 32.82% vs 26.33% | +6.49 [2.46,10.62] | .063 [−.026,.150] |

R5 mean overlap beats a uniform heading here, yet the gain in precise
hits is indistinguishable from zero for this rule. A uniform heading is
a weak benchmark, not the best existing predictor. This is neither
a ceiling on the information content nor a score for Hybrid V5.
