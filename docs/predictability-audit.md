# Predictability audit · pause model development

**Bottom line:** on these recorded games a perfect compass at fixed
87.5% travel still misses the R5 hit-rate goal. This does not rule
out 80% mean overlap. Similarity transfers better early; refreshing
the measured input beats chaining a forecast from the opening.
See [geometry](#geometry-only-one-lost-hit-was-due-to-compass-resolution),
[the practical baseline](#practical-reference-not-a-promoted-model),
and [the decision](#decision).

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

## Evidence ledger: what actually survived?

These are **not** pooled results. Study populations, information and
menus differ. The published aggregates below were reviewed, not every
historical search rerun. Prior challenge/final figures are cited only
as previously published; no corresponding data was opened. No live
ledger or reserved matches were used.

### Practical reference, not a promoted model

The [engine audit](https://github.com/cody-raves/Ring-Console/blob/42b63150182333acae4202ec4ad2d547cee79df6/docs/engine-audit.md)
found zero pair lookup matches on 142 WE/SP tournament games. Compare
Hybrid V5 using each new measurement to the frozen unified tracker:

| Target | V5 first hits | V5 mean IoU | Tracker hits | Tracker mean IoU |
|---|---:|---:|---:|---:|
| R3 (same route) | 50/142 | 65.56% | same | same |
| R4 | 26/142 | 50.97% | 2/142 | 37.90% |
| R5 | 22/142 | 45.93% | 7/142 | 30.29% |

The R4 hit gain was +16.90 points [10.56,23.24]; R5 +10.56
[4.23,17.34]. R5 split 17/69 SP vs 5/73 WE, so results are map-sensitive.
On 140 complete games, refreshing V5 achieved 22 R5 hits vs one
chaining from R2. Refreshing adds information. With the same R2-only
information, Relay joint vs independent was 43 vs 41 hits across 426
targets, no clear accuracy gain. The other two chains stopped after
R3; they are not silently scored as successes. **Do not use V5's 310
public results as independent evidence:** 227 trajectories match its
lookup inventory. Neither 142 nor 310 is project-untouched. V5 is not
the 87.5%-only diagnostic.

### Algorithm and mechanism audit

| Evidence | What we can say | What we cannot say |
|---|---|---|
| [Genesis / Forge](elite80-v3.md) | 46.3M search attempts yielded 39% on overlapping discovery subsets, then 15/93 held targets vs 17/93 gen128. Forge 17 vs fixed 20 on the same 40 games. | Higher search scores or more iterations establish better predictions. |
| [Arbiter / Compass](arbiter.md) | 513 vs 11: 87 vs 68 hits among 681 round targets from 227 games, but 74 for straight continuation. Compass V3's 6 vs 3 challenge lead became 3 vs 6 on the archived final 49. | Menu size was the only difference, or development rescues transferred. |
| [Conductor V2](conductor-v2.md), [Navigator specialists](navigator-specialists.md), [evolution](conductor-evolution.md) | R4 lookahead 52 vs 38 disabled on 443 development games. Raw R5 specialist 24 vs 34 straight; 0/5 R5 checks passed. V5 rescue in the engine audit tied V5 only by reverting; without veto 18 vs 22. | A replicated R5 upgrade or active selection skill from fallback parity. |
| [Axiom](https://github.com/cody-raves/Ring-Console/blob/a6189cbe48fec539a33b5b088d696c113c0d77a9/docs/axiom.md) and [Velocity](oracle-velocity.md) | 19/33 similar openings ended with disjoint aligned R5 disks. Even hindsight travel with straight continuation hit only 55/443 R5s. | R5 is random, or distance alone solves it. |
| [01](origin.md), [02](origin-02.md), [03](origin-03.md) | Mirror symmetry failed a specific control. Rejecting <36/48 open disk samples preserved at least one R4 hit in all 122 reachable ED and 115 tournament games, with no first-pick gain from that filter. Combined region preference passed a conditional test. | A hard BR veto, an identified generator, or precision among equally plausible destinations. |
| [04](origin-04.md), [05](origin-05.md), [06](origin-06.md), [07](origin-07.md) | 3D correction net zero hits. Mixed travel retained 129 vs 97 ED and 136 vs 109 tournament R5 opportunities at 64 slots. Straight-to-end and simple uniform draws fail specific tests. Few exact repeated paths; height lookup depends on inputs. | All backward generation is excluded; a small template list is necessary; local surface availability determines the winner. |
| [08](origin-08.md), [09](origin-09.md), [10](origin-10.md), [11](origin-11.md) | Staged selector failed. Learned R5 top eight retained 98 games vs 67 for 2D, but top one 14 vs 23. First override got 17 vs 23 for always taking its alternative. Short/wide pair retained 28 vs 36 prior. | Strong shortlists imply a stronger first call, or a fixed travel solution. |
| [12](origin-12.md), [13](origin-13.md), [14](origin-14.md) | In 246 games real and three rotated centers all passed. Reverse transfer ranked the real direction first in 113/282 four-way comparisons (25% reference), yet nearby-angle accuracy 52.57% [49.29,55.76]. | That 40.1% is first-hit rate: the real direction and travel were supplied to the four-way test. No direct BR validity predicate recovered. |
| [15](origin-15.md), [16](origin-16.md), [17](origin-17.md) | Same 310: full 14 hit 29, local correction 19, steering 26, repaired full-circle steering 23, learned override 22. Only 12 non-neutral training decisions taught the last gate which action changed hit status. | Independent failures on four new cohorts, or a reason to keep optimizing this gate. |

The 443 public games include the 310 WE/SP and 133 ED subsets. Origin
14–17 reverse earlier roles and fit on a selected 246 out of the
133 ED + 142 tournament pool. The 142 tournaments in different reports
are the **same** games. Count 585 distinct histories for this diagnostic,
not the sum of table rows. Repeated access can bias the research path
even with sealed calls. No current blind result is claimed.

## Offline client findings and falsifiers

Static inspection of the same staged build only. No runtime observation,
server access or conversion of these clues into model features.

1. **Two different targets can exist on the display paths.** The compiled
   interpolation binding takes a boolean flag, not candidate centers.
   Stage records inspected hold scalar timing/state. The portal preview
   distinguishes outside the current field, inside it but outside the
   stage target, and inside both. A separate Ring Expert branch caches
   a supplied position and can use its player-relative bearing when
   already inside the safe zone, otherwise pointing toward the safe-zone
   center. The two recipients of the shared prop class check different
   names; package-specific state is not evidence of a common generator.
   “Next” is ambiguous. No proof of endpoint identity, availability
   in ordinary BR, timing, or whether centers were chosen in advance.
2. **The five ordinary named schedules share 33 of 37 numeric fields.**
   Comparing small, desertlands, district, tropics and moon, only start
   radius, radii 0 and 1, and initial shrink speed differ. All explicit
   late-stage entries agree. A map block and a referenced schedule can
   disagree; effective playlist resolution matters. These fields alone
   do not identify an angle. No direct placement caller or implementation
   for `IsPositionGoodForAnEndRing` was recovered.
3. **Test of a simple fixed band.** Hypothesize that the inner and outer
   control radii are a mandatory XY band for every authored ending.
   Allow the most favorable single center per map. Use WE 30–45k,
   SP 35–45k, other three defaults 30–40k in game units. Count a hit
   even if just part of an ending disk overlaps the band. Treating each
   point as a constraint on the unknown center, enumerate crossings
   of all expanded boundaries and a representative point on each
   circle (checked separately with an arc sweep).

| Base map | Markers | Best band, centers | Best band, disk slack | Outer cap only, disk slack |
|---|---:|---:|---:|---:|
| World's Edge | 93 | 48 | 51 | 93 |
| Storm Point | 28 | 16 | 18 | 28 |
| Kings Canyon | 131 | 50 | 61 | 131 |
| Olympus | 69 | 34 | 43 | 69 |
| Broken Moon | 114 | 55 | 58 | 113 |
| Total | 435 | 203 | 231 | 434 |

A single hard band cannot describe **all those records**. This does not
establish that all records are active, what the keys control, or that
a permissive outer cap is actually implemented. It leaves moving centers,
mode subsets, soft weights and different server rules open. Literal
marker-name matches did not establish a bridge from map entities to the
survival generator.

## Decision

Keep the measured-pair V5 comparison as a historical reference; do not
promote a selector. Stop spending compute on denser compass grids or
further fitting on these same scores. The next useful investment is
**measurement**, not a new model:

- First repeat independent R4/R5 rim measurements on a fixed, non-blind
  sample to estimate center/radius disagreement. Two pixels here are
  a sensitivity scenario, not measured noise.
- Use genuinely new, deduplicated, non-lookup histories for confirmation.
  Preserve every valid game in the denominator, and compare the same
  fixed routes from the same measured prefix. Keep retrospective and
  prospective evidence separate. Do not call an opening chain an
  independent next-ring forecast.
- Reopen placement-code hypotheses when there is evidence that **creates
  or rejects** the candidate center, not another display reader.

### Reproduction

Four synthetic diagnostic checks passed, including pairing, wraparound,
undefined shifts and null ties. The original 17 research receipt chains
are unchanged. New diagnostic report SHA-256:
`f83f84e2e36b50392c79a3f7b089028c7587aaccea5242c424cbd8eb0a2e1cdf`.
Geometry check digest:
`2a5993ef60ccb245e3c1e2ae413c442106a8b76c425076fe3c5fa4610c831dcb`.

Next: [R5 measurement and fresh-data checkpoint](measurement-intake.md).
