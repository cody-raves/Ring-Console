# R3 experiments — not deployed

Use Python with NumPy and SciPy. From ring-console/tools run
`python -B -m unittest test_destination_probe`. The public checkout
does not contain the private replay archive or harness. The two scripts
with replay entry points require that harness. The standalone destination
predictor takes prior same-map history shaped (n, 5, 3), pairs (m, 2, 3)
and independent reference calls (m, 3), each circle (x, y, radius) on
the 1355 pixel panel. No query targets are required.

S31 retrospective results, mean circle IoU per measured R3. Prior-only
Public + eligible S30 tournament bank. Controls: combined field on WE,
combined plus side ranking on SP. These are exploratory comparisons on
repeatedly inspected data, not prospective validation.

| Candidate | Population | Reference | Trial |
| --- | --- | ---: | ---: |
| Multimodal expected overlap | Both, 159 | 71.25% | 68.82% |
| Reverse late bearings | Both, 159 | 71.25% | 70.36% |
| Destination ranking | WE, 79 | 74.55% | 74.49% |
| Destination ranking | SP, 80 | 67.99% | 68.50% |

Destination ranking learns which historical centers tend to recur,
excluding each training path from its own candidates. It rotates the
reference only with at least two reachable examples. More distant
centers are downweighted, not forbidden; travel and radius are preserved.
SP hits at 80% rose from 32 to 34, misses below 30% stayed at 8.
Removing the largest three improvements left +0.27 points. Both SP
hand games fell back to the reference. The private forecast harness
records this SP alternative separately on new pre-reveal trials.
No candidate changes Pages or the default predictor.

## Outward-only extension

Six forward-ray intersection variants lost ground on both maps in S31.
An alternative based on the orientation of nearby R2 and R3 centers
helped WE but not SP. The exploratory combination uses this correction
on WE and destination ranking on SP. Only for outward headings, extend
the travel by up to half the remaining room, with stronger adjustment
farther from map center and farther from known R2 examples.

| R3 cases | Reference | Heading only | Travel only | Combined | ≥80% before → after | <30% before → after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed archive (590) | 68.71% | 68.75% | 68.88% | 68.91% | 221 → 225 | 37 → 37 |
| S31 (159) | 71.25% | 71.62% | 71.37% | 71.75% | 70 → 72 | 10 → 10 |
| S31 Split 2 (36) | 74.83% | 75.55% | 74.90% | 75.63% | 17 → 20 | 1 → 1 |
| Separate gameplay (10) | 67.22% | 67.49% | 67.68% | 67.95% | 3 → 3 | 1 → 1 |

S31 is included in mixed; Split 2 is included in S31. The earlier Public
and ALGS cases use compact forecasts, with earliest Public whole-path
leave-one-out. S31 and gameplay use the combined reference described
above. All 600 forecast circles passed radius and containment checks.
The S31 paired bootstrap interval for the difference was −0.09 to
+1.05 points (5,000 draws). It does not correct for model selection.
The private replay harness is required for outward_probe.py, axes_probe.py
and fan_probe.py. These experiments do not change any blind locks.

SP sensitivity check: the R3 destination gain over side ranking remained
positive with coordinate-based 5, 10 and 30 folds and leave-one-out.
Grouping R2 centers in 20 px cells for five folds scored 67.72% before
and 68.25% after on the 80 SP S31 paths. This is not an independent test.

### Measurement noise and late-round transfer

The private harness now saves outward_r3_v1 for new blind R3 comparisons
only, alongside the older calls. It matched the experiment on 159 S31
and 10 gameplay inputs. No existing prediction was backfilled.

outward_stress.py recomputes both forecasts with each R1 and R2 center
coordinate independently shifted by a uniform −2 to +2 px, leaving radii
and answers fixed. Seed 427, five paired repeats, not new matches:
S31 71.22% → 71.73% averaged over repeats; hand 67.30% → 68.13%.
This tests coordinate sensitivity, not screenshot detection accuracy.

late_outward_probe.py transfers only the distance rule, using measured
parents and same-round historical neighbors. Across 590 mixed paths,
R4 fell 50.06% → 49.99% and R5 fell 44.53% → 44.37%. R5 severe
misses rose from 165 to 175. No late-round switch. The two probes
require the same private harness as outward_probe.py.

### R3 terrain: a subset reached 80%, not the full sample

disk_probe.py learns a lateral turn from the difference in terrain on
either side of the forecast, averaging over disks at half, full and
1.5 times nominal R3 radius. Five-fold training on historical compact
predictions only. This table shows the least regularized setting (ridge 2),
selected after comparing three settings. Brackets count calls ≥80%.

| Sample | Outward | Disk correction |
| --- | ---: | ---: |
| WE mixed (306) | 71.82% [126] | 71.54% [120] |
| WE S31 (79) | 74.97% [38] | 75.46% [36] |
| WE S31 Split 2 (20) | 79.09% [13] | 80.60% [12] |
| WE gameplay (8) | 68.15% [2] | 67.71% [2] |
| SP mixed (284) | 65.79% [99] | 65.26% [88] |
| SP S31 (80) | 68.57% [34] | 68.38% [29] |
| SP gameplay (2) | 67.16% [1] | 62.02% [1] |

Ridge 20 reached 80.10% [13] on WE Split 2 but still lost five
mixed WE hits. The independent rim_probe.py experiment avoided obstacles
on the circumference and lost 1.02 points on pooled S31. Both scripts
require the private replay harness. Keep the outward challenger unchanged.

SP risk check: a dot product below 0.5 between the forecast direction
and the Gaussian-weighted mean of historical R2→R3 unit directions
(50 px bandwidth around the measured R2) flagged seven of eight severe
S31 misses. Halving travel on such calls reduced severe misses from 28
to 19 across 284 SP paths but lowered mean overlap from 65.79% to 65.09%
and hits from 99 to 93. A warning is not necessarily a better forecast.

### Can a second direction recover the misses?

agreement_probe.py groups historical directions around the R2 center
using the same 50 px weights. Initialize two groups on the forecast and
its opposite, then reassign by cosine similarity for eight rounds.
When agreement is below 0.5 and the second group carries over 10% of
the weight, test its direction with the original travel and radius.
All cases count, including unchanged calls.

| Set | Original | Switch | Better switches | Best of two after reveal |
| --- | ---: | ---: | ---: | ---: |
| Mixed (590) | 68.91% | 60.84% | 54/213 | 71.43% |
| S31 (159) | 71.75% | 63.24% | 16/63 | 74.76% |
| Hand (10) | 67.95% | 51.50% | 2/7 | 70.93% |

The last column uses answers and limits only this pair of candidates.
S31 low agreement flagged 9 of 10 severe misses, but also 17 of 72
hits. Below/above threshold mean overlap: S31 62.48% (63) / 77.83%
(96); mixed 63.39% (216) / 72.10% (374); hand 72.36% (7) / 57.67%
(3). The signal is not a calibrated confidence score. No switch.

### Is R3 relying on near-duplicates?

Across the frozen 590 paths, no same-map pair has all five centers
within 8 px on the 1355 px panel. This does not prove the source
catalogue is exhaustive or the matches independent. In one SP pair,
R1 and R2 centers were both within 7 px but R3 centers differed by
168 px. Matching the two circles alone is not a reliable lookup.

proximity_probe.py refits the outward challenger for each affected
query, excluding prior paths when **both visible centers** are within
the stated distance. Neither later centers nor R6 determine exclusion.
Requires the private replay harness.

| Exclusion | S31 affected | S31 mean IoU | Gameplay affected | Gameplay mean IoU |
| --- | ---: | ---: | ---: | ---: |
| None | 0 | 71.75% | 0 | 67.95% |
| 4 px | 1 | 71.75% | 0 | 67.95% |
| 10 px | 5 | 71.72% | 0 | 67.95% |
| 20 px | 27 | 71.54% | 1 | 67.53% |

Hit counts were unchanged at 72/159 S31 and 3/10 gameplay.

Two previously rejected SP captures yielded unique R1–R5 sequences
after filtering extra concentric strokes. Three mask widths gave
identical snapped geometry; framing, marker and nesting checks passed.
Separate retrospective R3/R4/R5 IoUs: S30 Split 2 (compact) 43.67% /
63.48% / 92.49%; S31 Split 1 (outward R3, combined later) 22.12% /
68.16% / 43.48%. These are not prospective blind calls.

Adding only earlier-split recovered paths to training on the unchanged
80 SP S31 cases moved R3 68.57% → 68.30% (34 → 33 hits), R4 55.41% →
55.32%, R5 48.31% → 48.32%. Keep the original benchmark fixed and
retain the two cases separately. No production change.

### Does the measured approach beat a radial approximation?

The close SP pair above differs by only 1.82° in incoming direction.
Signed edge clearances are −0.38 and +0.64 px, within rounding noise.
Both appear to touch; the gap cannot distinguish these two outcomes.

Across both maps, a counter means the next center moves more than
90° away from the previous move. For R3, gaps over 2 px on the 1355 px
panel had 62/120 counters vs 88/470 for tighter pairs. On S31 alone:
11/27 vs 22/132. This association does not tell us the new heading.

approach_probe.py learns a correction from five-fold out-of-fold grid
errors in the eligible history. It contrasts observed and radial
approaches with the forecast, weighted by gap and map position.
Output order: baseline, half/full vector, half/full heading-only,
then the same four restricted to gaps over 2 px. Private replay required.
The gap restriction was explored after the unconditional runs.

| Half vector, gap >2 px | Mixed (590) | S31 (159) | Gameplay (10/10/7) |
| --- | ---: | ---: | ---: |
| R3 | 68.91 → 68.90 | 71.75 → 71.81 | 67.95 → 68.57 |
| R4 | 50.06 → 49.51 | 51.69 → 51.33 | 47.19 → 49.13 |
| R5 | 44.53 → 44.54 | 47.58 → 46.93 | 48.69 → 48.86 |

Mean IoU in percent. R3 ≥80% counts: mixed 225 → 221, S31 72 → 72,
gameplay 3 → 5. Unconditional half vector reduced S31 R3 severe misses
10 → 8 but lost four hits. No promotion: small gameplay gains do not
offset inconsistent transfer. Treat gap as a risk indicator, not a flip.

### R3 terrain by gap and heading error

sector_probe.py uses the private replay harness. Fit 24 directions on
earlier same-map examples in the same gap group. Compare geometry alone
to geometry plus terrain and validity at four distances along each ray.
Keep travel and radius fixed. Columns: outward baseline, geometry alone,
geometry with baseline prior, terrain alone (including geometry), terrain
with prior. Classify turns as forward (<60°), sideways (60–120°) or back
(>120°), distinct from the previous binary 90° counter test.

| Apply terrain with prior to | S31 correct sector | S31 mean IoU | Mixed mean IoU | Gameplay mean IoU |
| --- | ---: | ---: | ---: | ---: |
| Gap >2 px | 12 → 12 / 27 | 71.75 → 71.81 | 68.91 → 68.84 | 67.95 → 68.02 |
| Gap ≤2 px (--tight) | 105 → 104 / 132 | 71.75 → 70.97 | 68.91 → 68.73 | 67.95 → 66.06 |

Sector counts are for affected cases; IoU percentages include unchanged
forecasts. No promotion. Even replacing every large-gap S31 prediction
with a perfect circle would yield just 78.21% overall at this baseline.

Post-reveal diagnostic: of 132 tight S31 starts, 61 had heading error
below 15°, 40 at 15–30°, 18 at 30–60° and 13 at ≥60°. Rotating only the
40 moderate errors to the true angle while retaining forecast travel
and radius adds 5.29 points across 159, versus 3.99 for the 13 largest.
The error bins are not available at prediction time. This motivates
testing fine angular corrections on tight starts, not selecting cases
using observed errors.

### Tight-start fine corrections

fine_probe.py (private replay required) tests a turn toward the incoming
direction, local circular regression at 40 and 90 px, then a correction
only when both widths agree on turn sign. Each turn is capped at 10°
and preserves radius and travel. Only visible gaps ≤2 px trigger edits.

The 40 px regression increased S31 mean IoU from 71.747% to 71.795%
but gained one ≥80% hit and lost eight. Seven losses were in the group
already within 15°; none of the 40 moderate errors gained a hit.
Mixed mean 68.913% → 68.959% (11 gains, 23 losses), gameplay 67.950% →
67.651% (no hit changes). All four variants lost more S31 hits than
they gained. Keep the reference frozen for new pre-reveal calls.

### Can historical R5 circles constrain R3 and R4?

containment_probe.py and containment_rank.py use the private replay
harness. Move the baseline center the minimum distance needed to contain
a reachable historical R5. Keep the baseline as a candidate. No R6 or
assumption about actual game generation order. R5 itself is not a target
for this test since a known R5 would be the answer.

First four output columns are retrospective forecasts: baseline, weighted
correction, best historical match with weight >0.3, and a learned switch.
Train the switch on five-fold held-out compact predictions within each
training bank. Switch only for estimated overlap gain >0.03.

| Set | Reference | Weighted | Best match | Learned | ≥80% reference → learned |
| --- | ---: | ---: | ---: | ---: | ---: |
| R3 mixed 590 | 68.91 | 68.01 | 67.96 | 68.71 | 225 → 226 |
| R3 S31 159 | 71.75 | 70.16 | 70.35 | 71.50 | 72 → 73 |
| R3 hand 10 | 67.95 | 66.31 | 61.60 | 68.73 | 3 → 4 |
| R4 mixed 590 | 50.06 | 47.76 | 48.43 | 48.91 | 86 → 87 |
| R4 S31 159 | 51.69 | 49.44 | 50.42 | 50.88 | 18 → 20 |
| R4 hand 10 | 47.19 | 47.16 | 43.08 | 47.70 | 3 → 2 |

Last three columns (Atlas only) use future data and are **not forecasts**.
On S31, interpolating toward the actual R5 gave 67.07% R3 and 70.86% R4.
Constraining the baseline by actual R5 instead gave 76.01% and 70.72%.
Picking the closest historical correction or baseline after seeing the
answer gave 84.31% and 69.91% respectively (mixed: 78.71% and 61.16%).
The menu can approximate R3 on S31, but the selection rule does not
transfer. No promotion.

### Do several similar matches beat one?

quorum_probe.py (private replay) ranks prior pairs by parent position and
normalized incoming displacement. Among five neighbors require three
eligible directions within 25° of one anchor. The stricter vote requires
two canonical source categories. Output columns: baseline, nearest, vote,
nearest on strict cases, strict vote. Unchanged calls count. Both the
single and group forecasts preserve baseline travel and radius.

| S31, 159 per ring | Strict cases | Reference | Single | Group | Group ≥80% | Group <30% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R3 historical heading | 119 | 71.75 | 68.44 | 67.90 | 72 → 51 | 10 → 10 |
| R4 historical heading | 71 | 51.69 | 50.74 | 52.04 | 18 → 23 | 36 → 40 |
| R5 historical heading | 34 | 47.58 | 46.90 | 46.76 | 14 → 15 | 38 → 41 |
| R3 reachable destination | 48 | 71.75 | 70.77 | 71.40 | 72 → 69 | 10 → 12 |
| R4 reachable destination | 19 | 51.69 | 51.06 | 51.65 | 18 → 20 | 36 → 37 |
| R5 reachable destination | 1 | 47.58 | 47.75 | 47.79 | 14 → 14 | 38 → 38 |

Mean IoU percentages. With --destination, use rays from the current
parent to historical child centers within the travel budget (+2 px).
On the mixed 590, strict destination voting affected 78/33/1 cases
and gave 68.69/49.99/44.58 versus 68.91/50.06/44.53. On gameplay,
R3 gained one hit (3 → 4) but R4 lost two (3 → 1); R5 never changed.
The R4 heading gain also reversed on mixed (50.06 → 49.49). No rollout.

### Paired comparison with the Pages default

matched_probe.py uses the private replay harness. The same measured pairs
feed both models; count a win only for strictly higher overlap. Research
means outward for R3 and combined for R4–5. No chained forecasts.

| Ring | S31 default → research | Research wins | Hand default → research | Research wins |
| --- | ---: | ---: | ---: | ---: |
| R3 | 47.44 → 71.75 | 134/159 | 64.61 → 67.95 | 6/10 |
| R4 | 29.12 → 51.69 | 122/159 | 65.84 → 47.19 | 3/10 |
| R5 | 34.61 → 47.58 | 109/159 | 74.89 → 48.69 | 1/7 |

These are retrospective mean IoUs (%), not new gains over the last
experiment. Some hand games informed default tuning. Assigning three
distinct S31 controls per hand call by same-map parent location and
incoming displacement retained the research advantage in all rounds,
but matched SP parent centers were often over 150 px away.

Using the default within 200 px of WE map center after inspecting hand
games raised hand R3 to 73.30% but lowered S31 R3 to 71.38%. On 25
central WE S30 cases (including tournament and first-split leave-one-out),
default scored 52.57% vs 64.99% for the compact-based outward variant.
Do not ship the switch. Collect blind central and peripheral games.

## Input precision sensitivity

Run `precision_probe.py` with the private replay harness. Replace only
the two visible radii with typical HUD values, round only the two
visible centers to integer pixels, then combine both changes. Keep
answers and training banks fixed. Mean IoU (%) on both maps:

| Sample / model | Ring | Raw | Radii | Centers | Both | Large shifts (both) |
|---|---|---:|---:|---:|---:|---:|
| S31 default | 3 |47.441|47.052|47.486|47.322|2|
| S31 research | 3 |71.747|71.660|71.762|71.677|0|
| S31 default | 4 |29.124|28.939|29.131|29.188|3|
| S31 research | 4 |51.685|51.559|51.638|51.513|0|
| S31 default | 5 |34.611|34.739|34.502|34.630|9|
| S31 research | 5 |47.585|47.442|47.496|47.362|0|
| Gameplay default | 3 |64.607|64.605|64.648|64.645|0|
| Gameplay research | 3 |67.950|67.939|68.056|68.044|0|
| Gameplay default | 4 |65.845|61.051|61.161|61.172|1|
| Gameplay research | 4 |47.194|47.201|47.469|47.476|0|
| Gameplay default | 5 |74.892|74.809|74.498|74.507|0|
| Gameplay research | 5 |48.692|48.763|48.862|48.939|0|

Large shifts count forecast centers moving more than 25% of the
revealed radius relative to raw. S31 n=159 per round; gameplay
n=10/10/7. The late gameplay reversal persists. These perturbations
do not cover systematic registration errors or wrong ring detection.
Keep raw precision; no change to the live predictor.

## R3: heading disagreement near the observed R2 center

`coherence_probe.py` weights historical unit R2→R3 movements by a
Gaussian around the observed R2 center. When the resultant length is
below 0.5, shorten the outward forecast by up to half, preserving its
direction and radius. No reveals enter that adjustment.

| 50 px width | n | Mean IoU % before → after | ≥80% | <30% |
|---|---:|---:|---:|---:|
| SP mixed archive |284|65.79 → 65.88|99 → 99|28 → 26|
| SP S31 |80|68.57 → 68.67|34 → 34|8 → 6|
| WE mixed archive |306|71.82 → 71.13|126 → 112|9 → 6|
| WE S31 |79|74.97 → 73.96|38 → 33|2 → 1|

S31 is included in mixed. A 100 px width reduced SP S31 misses to 5
but lost one hit and lowered SP mixed mean to 65.69%. The 50 px
variant did not change either SP hand score. Keep SP-only 50 px as
an exploratory risk control, not a release. No reliable gain established.

Diagnostic only: substituting revealed distance on S31 raised the
two-map reference from 71.75% to 72.95%; substituting revealed direction
instead gave 90.76%. Neither is a forecast or a bound. Distance alone
increased severe misses from 10 to 11. Prioritize choosing direction.

## Opposing historical headings as a warning

`conflict_probe.py` finds the nearest historical parent and the nearest
parent whose next move points over 90 degrees away from that example.
Flag when their distances to the observed parent differ by less than
40 px on the 1355 px panel. This is a distance difference, not the
gap between two ring rims. Threshold explored on replay, not blind.

| Map / ring | Mixed flagged n / IoU | Mixed other n / IoU | S31 flagged n / IoU | S31 other n / IoU |
|---|---:|---:|---:|---:|
| WE R3 |138 / 65.55%|168 / 76.96%|32 / 66.27%|47 / 80.89%|
| SP R3 |74 / 61.27%|210 / 67.38%|24 / 62.16%|56 / 71.32%|
| WE R4 |187 / 41.70%|119 / 53.44%|66 / 45.04%|13 / 62.49%|
| SP R4 |124 / 48.12%|160 / 58.81%|42 / 51.53%|38 / 59.70%|
| WE R5 |154 / 43.20%|152 / 43.27%|61 / 46.80%|18 / 46.99%|
| SP R5 |113 / 40.25%|171 / 49.67%|43 / 43.97%|37 / 53.36%|

S31 is part of mixed. Flagged S31 R3 cases contain 7/10 severe
misses but also 18/72 hits. WE's 80.89% is a subgroup mean, not a
model gain. Shortening travel by up to 25% based on this margin lost
12 S31 R3 hits (72 → 60) and 33 mixed hits (225 → 192). Reject that
correction. WE gameplay R3 had only five flagged and three other cases
(67.56% vs 69.12%); neither SP gameplay R3 case was flagged.
Use for error analysis, not to discard hard cases or claim confidence.

## Choosing a direction when neighbors disagree

`ellipse_probe.py` compares the research call with copying the nearest
heading or choosing between it and its nearest opponent by incoming
displacement similarity. Travel and radius are held fixed. On flagged
S31 R3 cases the three means were WE 66.27 / 62.54 / 54.26% (32),
SP 62.16 / 55.96 / 49.70% (24). The approach rule scored 71.11%
vs 67.56% on five flagged WE gameplay calls. Reject: the mixed archive
also favored the reference (65.55 vs 52.29% WE, 61.27 vs 42.49% SP).

Also compare circular historical weights to ellipses aligned with
each historical pull. Shift the forecast direction by half the
difference between the weighted heading vectors. Exploratory choices
after a width/ratio sweep, not independent validation:

| S31 test | IoU before → after | ≥80% | <30% | Mixed archive IoU |
|---|---:|---:|---:|---:|
| WE R3 along 50 px / across 25 px |74.97 → 75.17|38 → 35|2 → 2|71.82 → 71.96|
| SP R3 along 50 px / across 25 px |68.57 → 68.28|34 → 31|8 → 8|65.79 → 65.77|
| SP R4 along 25 px / across 50 px |55.41 → 55.74|12 → 17|14 → 12|54.14 → 53.96|
| WE R5 along 25 px / across 50 px |46.85 → 47.07|6 → 6|20 → 19|43.23 → 43.38|

All five extra SP R4 hits came from S31 split 1 (64 cases); split 2
kept one hit out of 16 and fell from 49.88 to 49.22% mean. Mixed SP R4
netted one extra hit in 284. Neither gameplay SP R4 call changed hit
status. No deployment.

## How much can resolving opposing headings recover?

`coverage_probe.py` compares (1) the reference, (2) a hindsight menu
retaining that reference or copying the nearest or opposing heading
only on flagged cases and (3) a real forecast reweighting each local
pull by support from its other historical neighbors at 30 px. Radius
and travel stay fixed throughout. The middle column is not a forecast.

| Sample | Flagged | Reference IoU % | Hindsight % | Support IoU % | Hits before → support |
|---|---:|---:|---:|---:|---:|
| Mixed R3 |212/590|68.913|72.167|68.931|225 → 222|
| Mixed R4 |311/590|50.055|58.123|49.837|86 → 89|
| Mixed R5 |267/590|44.528|49.697|44.451|47 → 49|
| S31 R3 |56/159|71.747|75.516|71.792|72 → 69|
| S31 R4 |108/159|51.685|60.466|51.504|18 → 18|
| S31 R5 |104/159|47.585|54.212|47.229|14 → 14|

S31 is included in mixed. All seven flagged severe S31 R3 misses
could escape the <30% bucket with hindsight, but even perfect choice
within this menu cannot reach 80% mean. Support left all ten severe
misses by count. Gameplay support means changed from 67.95 to 68.22
(R3, n=10), 47.19 to 46.61 (R4, n=10), 48.69 to 48.58 (R5, n=7).
Reject the adjustment; changes must also address unflagged cases or
generate directions beyond these two historical examples.

## Local curvature across all parent centers

`curve_probe.py` fits a weighted quadratic to historical unit headings
around each observed parent. Add half its difference from a linear fit
to the reference heading, then normalize without changing distance or
radius. Tested Gaussian widths 50 and 100 px on the same data.

| S31 | Reference mean | 50 px | 100 px | Hits reference → 100 px |
|---|---:|---:|---:|---:|
| R3 |71.747|71.677|71.664|72 → 69|
| R4 |51.685|51.940|52.281|18 → 20|
| R5 |47.585|47.700|47.576|14 → 15|

The 103 unflagged R3 cases barely moved (75.684 → 75.686% at 100 px).
R4 at 100 px improved both S31 splits on both maps (WE +0.16/+0.60,
SP +1.03/+0.47 pp). Mixed R4 n=590 moved 50.055 → 50.183%, 86 → 91
hits and 161 → 159 severe misses. Gameplay R4 n=10 slipped 47.194 →
47.083%, with three hits and four severe misses unchanged by count.
Keep as R4 research only. No evidence for switching R3.

## Pivoting historical headings around later centers

`pivot_probe.py` rotates each historical move by the change in bearing
from the historical vs observed parent to a fixed historical anchor.
Weight by parent proximity, similar distance to anchor and reachability.
Use the historical target or historical R5, never the query's reveal.
Preserve forecast radius and travel. Exploratory 25 px neighborhood,
10 px distance tolerance after comparing widths and correction signs.

| Set | Reference IoU % | Target pivot | R5 pivot | ≥80% hits in same order |
|---|---:|---:|---:|---:|
| Mixed R3 (590) |68.913|68.770|68.871|225 / 218 / 215|
| S31 R3 (159) |71.747|71.567|71.532|72 / 67 / 65|
| Hand R3 (10) |67.950|68.494|68.184|3 / 5 / 5|
| Mixed R4 (590) |50.055|49.760|49.763|86 / 87 / 87|
| S31 R4 (159) |51.685|51.540|51.601|18 / 20 / 21|
| Hand R4 (10) |47.194|47.179|47.208|3 / 2 / 2|
| Mixed R5 (590) |44.528|44.300|44.300|47 / 47 / 47|
| S31 R5 (159) |47.585|47.628|47.628|14 / 14 / 14|
| Hand R5 (7) |48.692|47.811|47.811|0 / 0 / 0|

Both extra hand R3 hits started just below threshold on WE (78.43%,
79.42%). Target pivot moved them to 83.71% and 81.12%, but the lone
severe hand miss remained below 28%. S31 is included in mixed; R5
anchors coincide for R5. Reject as a general correction.

## Close input pairs and underpredicted movement

`close_pair_probe.py` compares all unordered same-map pairs among 590
paths where both preceding centers differ by at most 20 px each.
Mean overlap between actual next circles (number of pairs):

| Map | R3 | R4 | R5 |
|---|---:|---:|---:|
| WE |71.76% (44)|36.32% (116)|40.34% (110)|
| SP |60.80% (29)|50.55% (57)|38.98% (154)|

Pairs share games. The same pixel threshold is proportionally larger
in late rings. This is neither a forecast nor a ceiling.

After an underpredicted live R3 pull, test replacing travel with the
weighted average of historical fractions and one reference pseudo-vote.
Weights use parent distance (40 px) and heading chord distance (0.5),
chosen exploratorily. Among S31 forecasts using <70% available travel,
SP dropped 62.50 → 59.20% (13); WE rose 67.41 → 67.48% (34) but added
a severe miss. All S31 SP 68.57 → 68.05%, WE 74.97 → 75.01%.
Earlier hand WE 68.15 → 64.75% (8), SP 67.16 → 68.69% (2). Reject.
Do not include the motivating reveal in the historical benchmark.

## Does leaving out groups of examples stabilize headings?

`omit_probe.py` refits compact headings five times, omitting a fifth of
eligible history each time. Add twice the difference of the componentwise
median unit heading and the full compact heading to the research unit
heading, then renormalize. Preserve travel and radius. The gain was
explored on the original grouping. Repeat with five shuffled partitions
(seed 204), then average those five corrections before renormalization.

| Sample | Reference IoU % | Original grouping | Shuffled ensemble |
|---|---:|---:|---:|
| S31 R3 (159) |71.747|72.379|71.695|
| S31 R4 (159) |51.685|51.759|51.253|
| S31 R5 (159) |47.585|47.615|47.502|
| Hand R3 (10) |67.950|69.678|68.522|
| Hand R4 (10) |47.194|47.932|49.013|
| Hand R5 (7) |48.692|48.566|48.641|

Only one of five shuffled partitions beat the S31 R3 mean. All five
lost R3 hits. On earlier S30 split 2 plus tournament transfer (310),
R3 moved from 68.662% to 68.448% with shuffled corrections. No switch.
These runs exclude first-split leave-one-out and new manual scans.

## Can a forecast error predict the next pull?

`lateral_probe.py` compares the measured incoming movement to the prior
one-step reference forecast (R2 estimated from earlier R1 neighbors at
100 px). Carry one quarter of the perpendicular error fraction into the
next move, clipped for containment. Consecutive cases joined by game
name or ID. Exploratory after comparing both signs and axial errors.

| S31 | Mean IoU % before → after | Hits | Severe |
|---|---:|---:|---:|
| WE R3 |74.966 → 74.890|38 → 40|2 → 2|
| SP R3 |68.569 → 68.473|34 → 29|8 → 8|
| WE R4 |47.913 → 48.030|6 → 6|22 → 21|
| SP R4 |55.411 → 55.525|12 → 16|14 → 13|
| WE R5 |46.846 → 46.829|6 → 7|20 → 21|
| SP R5 |48.314 → 48.606|8 → 11|18 → 16|

SP R5 improved 0.08 and 1.15 pp on the two S31 splits. S30 split 2
and playoffs also improved but PL lost 0.24 pp and the sole older SP
gameplay case fell from 47.88 to 35.14%. No deployment.

Separately, require incoming travel >85% of room, predicted vs measured
cosine >0.8 and travel beyond the forecast projected onto the incoming
heading >20% of room. Only 2/80 SP S31 R4 cases qualified; neither
reversed. S30 split 2 and tournaments: 2 reversals in 6 qualifying
cases. This pattern alone does not justify a reversal rule.

## Is gap informative at similar locations and approach angles?

`gap_control_probe.py` pairs large gaps (≥25% of the possible center
movement unused) with tight rings (≤3%). Match within map, parent
center distance ≤80 px and incoming angle difference ≤30°, minimizing
normalized distance plus angle without reuse. For descriptive counts
exclude moves ≤3 px either side; a reversal means a turn over 90°.
This pooled retrospective comparison does not control for season.

| Round | Matched pairs across maps | Large-gap reversals | Tight reversals |
|---|---:|---:|---:|
| R3 |2|2|1|
| R4 |12|7|7|
| R5 |19|13|6|

R5: all seven discordant pairs reversed only on the large-gap side.
At 60 px/20° counts were 10 vs 4 in 15; at 120 px/45° they were
21 vs 11 in 33. Exploratory, few pairs. SP R3 had 4/11 vs 32/241
before matching, but only one comparable pair. Do not infer causality.

Separate replay uses no reveal filters: nudge 15% of available travel
against incoming direction on large gaps, clamp to fit. On 590 paths
R3 hits fell 225 → 221. R5 severe misses rose 165 → 172 although S31
WE R5 IoU rose 46.85 → 47.34%. Requiring a similar tight example in
eligible history changed only 14 mixed R5 forecasts and lost one hit.
No deployment. R5 association does not imply a better center estimate.

## Does gap improve estimated travel?

`gap_distance_probe.py` fits two ridge models on eligible history.
Predict travel as a fraction of available movement using map-center
distance and incoming radial alignment, then add four gap terms.
Compare absolute errors after clipping. Apply the difference between
raw estimates to the reference travel while preserving heading and
radius and clamping for containment. This tests an incremental change;
the reference itself may already use gap information.

| Mixed n=590 | Travel MAE % without → with | Mean IoU % reference → adjusted | Hits |
|---|---:|---:|---:|
| R3 |10.671 → 10.563|68.913 → 68.878|225 → 218|
| R4 |11.219 → 11.221|50.055 → 49.953|86 → 91|
| R5 |13.360 → 13.252|44.528 → 44.500|47 → 52|

S31 mean overlap fell in all rounds by 0.02, 0.12 and 0.05 pp.
Earlier gameplay R3 improved 67.95 → 68.47% (3 → 4 hits out of 10)
but R5 fell 48.69 → 48.35% (7). No deployment. Fresh manual calls
are separate and did not contribute to any of these figures.

## Near-reversal alignment

`reverse_axis_probe.py` checks forecasts within 30° of a full reversal
after exploring 30° and 60°. Compare retaining forecast travel along
the reverse axis, projecting the movement onto that axis (dropping
sideways travel), and projecting only when ≥25% incoming travel was
unused. Ignore incoming displacements ≤3 px. No reveal informs the
choice on an individual archive case.

| Set | Reference IoU % | Keep travel | Project | Project with gap |
|---|---:|---:|---:|---:|
| Mixed R3 (590) |68.913|68.683|68.688|68.916|
| S31 R3 (159) |71.747|71.564|71.576|71.747|
| S31 R4 (159) |51.685|51.610|51.631|51.794|
| S31 R5 (159) |47.585|48.015|48.025|47.585|

Projection improved the earlier ten gameplay R3 mean from 67.95% to
69.32%, but mixed R3 hits fell from 225 to 217. The gap restriction
changed just one mixed R3 case and none on S31. Projection changed
eight S31 R5 calls with no net hit gain; across all 590 it lost one
R5 hit and added a severe miss. No deployment.

## Spatial potential by map and phase

potential_probe.py estimates a direction from gradients of a Gaussian
field (65 px scale). Compare reference, blend (0.6 weight added to the
reference unit heading), replacement, then the same two with 0.5
coupling between rounds. Preserve predicted travel and radius.

| S31 mean overlap, reference → same-phase blend | WE (79) | SP (80) |
|---|---:|---:|
| R3 |74.97 → 74.72|68.57 → 67.48|
| R4 |47.91 → 48.22|55.41 → 55.95|
| R5 |46.85 → 47.39|48.31 → 48.01|

Mixed 590 R3 hits fell 225 → 205. R5 severe misses fell 165 → 158,
but the paired bootstrap interval for mean change includes zero
(-0.03 to +0.83 pp). Gameplay R5 48.69 → 50.84 has only seven cases.
No deployment. Intervals are descriptive, not adjusted for model selection.

Last two R3 columns use the answer for diagnosis only. Substituting
actual travel on S31 gives WE 75.24 / SP 70.68%, while substituting
actual heading gives 89.89 / 91.63%. Prioritize heading over distance.
These are not attainable forecast scores or upper bounds.

## Six one-step profiles

phase_profiles.py chooses unchanged or 25/65/140 px smoothing per map
and phase by mean overlap on S30S2 + PL + Playoffs. R1 and R2
are observations only. R3–5
use observed pairs, never the previous prediction. A shared 65 px
blend would lose eight S31 R3 hits; independent selection retains both
R3 references (72/159). Reject losses in mean, ≥80 hits or <30 misses
on either pooled S31 or prior gameplay. This retrospective screen was
designed after inspecting results, not independent confirmation.

WE R4 rejected (22 → 23 severe S31 misses), SP R5 rejected (48.31 →
47.95% S31). SP R4 unchanged. WE R5 25 px merits blind review:
46.85 → 48.26% (79), 6 → 7 hits, 20 severe both; gameplay 48.83 →
49.29% (6). No changes to live or pending calls.

profile_ladder.py pins these six research controls (including the WE5
challenger). profile-baselines.json reports [sample count, mean IoU %,
hits ≥80%, misses <30%] per cohort. S31 pools its two listed splits.
Hand is the historical replay set, not the pending blind predictions.

First priority WE R3: compare terrain clearance on either side of the
forecast path. S30 development chose variant 6 (121 px smoothing,
mean contrast, +0.25). S31 74.9659 → 74.9869%, hits 38 → 37; hand
68.1485 → 68.3187%. Reject on lost hit. No other profile modified.

## Local reliability across all six profiles

local_reliability.py estimates local heading from R2, R3 or R4 centers
and historical moves. Deleted residuals measure how consistently the
neighbors predict one another. Compare 25/50/85 px widths and ±(.35,
confidence, confidence squared), plus unchanged. Pick highest mean on
S30S2 + PL + Playoffs independently; no S31 or gameplay selection.
Initial WE3 positive weights were inspected before adding negative
weights. This is exploratory replay, not a fresh holdout.

| Profile | Choice | Mixed mean % | S31 mean % | Prior hand mean % |
|---|---|---|---|---|
| WE3 |25 confidence²|71.82 → 71.81|74.97 → 74.73|68.15 → 68.27|
| SP3 |unchanged|65.79|68.57|67.16|
| WE4 |25 confidence²|46.26 → 46.36|47.91 → 48.16|44.80 → 44.93|
| SP4 |25 negative confidence²|54.14 → 54.04|55.41 → 55.02|56.77 → 56.73|
| WE5 |85 confidence²|43.95 → 43.95|48.26 → 48.07|49.29 → 49.34|
| SP5 |25 fixed|45.92 → 46.02|48.31 → 47.99|47.88 → 47.88|

Mixed includes development and S30S1 leave-one-out, 306 WE + 284 SP.
Prior hand n=8/8/6 WE, 2/2/1 SP. Two newer SP games scored separately:
R3 unchanged, R4 32.27 → 31.36% replay, R5 unrevealed. Only WE4
qualifies for further review: mixed hits 30 → 32, severe 96 unchanged;
S31 hits 6 unchanged, severe 22 → 21. Paired S31 bootstrap (seed 62,
10k samples) 95% interval -0.06 to +0.54 pp includes zero. No deployment.

## Earlier observed movements

prefix_vote.py adjusts the reference heading by the difference between
local votes with and without earlier normalized displacements. At R3
this adds R1→R2 conditioning to a location vote; at R4/R5 compare the
full visible sequence with the last step. References may already use
movement. Use the same development splits and retain each phase radius.

S31 WE R3 74.9659 → 75.0152%, but hand 68.1485 → 68.0035%. SP R3
68.57 → 68.17%. WE R4 gained five mixed hits but added a severe miss.
SP R4 merits review: mixed 54.14 → 54.35%, S31 55.41 → 55.58%
(12 → 13 hits, 14 → 13 severe); hand 56.77 → 57.75% on only two
games. WE R5 fell 48.26 → 47.45% S31; SP R5 selected unchanged.
New manual calls are separate. No deployment.

## Source mix by map and phase

source_mix.py refits all components using eligible public history plus
both S30 tournament categories, neither, league alone or playoffs alone.
Also move 25% toward/away from the public-only call, preserving radius
and containment. No variant passed both S31 splits and prior gameplay.
Only S31 and hand are scored because S30 tournaments supply training.

| Profile | S31 public only | S31 full | Equal-size mix minus public (pp) |
|---|---:|---:|---:|
| WE3 |74.34|74.97|-0.62|
| SP3 |67.30|68.57|-0.72|
| WE4 |47.22|47.91|-0.99|
| SP4 |51.05|55.41|+1.67|
| WE5 |45.63|48.26|+0.57|
| SP5 |46.42|48.31|-0.38|

Equal-size uses 12 deterministic subsamples per split at the full
mixture proportion, replacing some public rows instead of adding
tournament examples. These are not independent tests. For R3 retain
public coverage and add tournament data; no evidence here to replace
public examples. SP4 improved in 10/12 equal-size comparisons. No live change.

## Direct point inference

point_inference.py compares the grid with direct R2–R4 center lookup
(retaining synthetic radial approach and quantization), then full
measured pairs without quantization. Test replacement, halfway blend,
and exploratory halfway blend only within 10% of predicted radius.
No R3 variant passed. SP3 measured halfway improved S31 68.57 → 68.76%
but split 2 lost one hit. In two recent manual replays, unrounded IoU
changed 69.05 → 41.28% and 76.99 → 79.52%. These were not blind calls.

On WE4 only, applying the earlier 25 px confidence-squared correction
after the 10% measured blend passed the baseline checks:

| Set | Reference → combined mean | Hits | Severe |
|---|---:|---:|---:|
| Mixed 306 |46.26 → 46.34|30 → 33|96 → 96|
| S31 79 |47.91 → 48.24|6 → 6|22 → 21|
| Hand 8 |44.80 → 45.08|2 → 2|3 → 3|

Both public splits improved vs reference. Mixed mean is slightly below
the local-only adjustment (46.36%). Retrospective selection; needs
fresh scoring. No changes to live or pending calls.

## Fresh-first R3 iteration

fresh_loop.py fits only scored manual R3 errors, normalized by available
travel and rotated into incoming coordinates, with four zero-error
pseudo-observations per map. Freeze before scoring history. Fit scores
use unrounded forecasts, never replace blind results. One WE and two SP
games improved in-sample (64.35 → 70.38; 69.05 → 71.53, 76.99 → 77.25).

| Archive | Reference | Map-wide | Local within 55 px |
|---|---:|---:|---:|
| WE 306 |71.82 / 126 / 9|71.27 / 120 / 11|71.83 / 126 / 9|
| SP 284 |65.79 / 99 / 28|65.73 / 92 / 29|65.77 / 99 / 28|

Mean % / hits / severe. Local follow-up changed 4 WE and 16 SP calls,
no meaningful gain. The archive is reused, not an untouched test set.
reach_check.py also tested extending short R3 forecasts after R2 used
≥95% of available movement. Adding 10% of room gained five WE hits but
added three severe misses. Keep both changes offline.

## Adding fresh R3 triples directly

manual_training.py adds each scored manual R1–R3 triple once to the
same-map training bank. Keep SP side ranking on its original complete
paths because it needs historical R5. Assert empty additions reproduce
the reference and check for near duplicates on both input centers.
This is retrospective; these fresh games postdate the archive.

| Set | Reference mean / hits / severe | Full refit | Local taper |
|---|---:|---:|---:|
| WE 306 |71.82 / 126 / 9|71.80 / 122 / 8|71.86 / 125 / 9|
| SP 284 |65.79 / 99 / 28|65.89 / 97 / 28|65.89 / 98 / 28|
| WE S31 79 |74.97 / 38 / 2|74.75 / 35 / 2|74.94 / 37 / 2|
| SP S31 80 |68.57 / 34 / 8|68.46 / 32 / 7|68.49 / 33 / 8|

One WE and two SP training games. SP within 100px of a new R2 center
improved 64.55 → 65.80% (29 games) with the full refit. A linear taper
to zero at 100px was explored after inspection. Both versions lost S31
hits on both maps. No change to the live predictor or prior blind calls.

## Matching the incoming approach

manual_training.py now also restricts the 100 px taper to fresh
examples within 45° of the visible R1→R2 approach, fitting just those
examples. WE changed 15/306 calls (71.815 → 71.857%, 126 → 125 hits),
SP 6/284 (65.786 → 65.798%, 99 hits unchanged). S31 WE lost one hit,
SP unchanged. Neither the coverage nor the gains justify switching.

matched_approach.py compares historical R2 neighbors within 100 px
whose distances to the query differ by ≤5 px. Pair without replacement
per query and average within query. Only 8 WE and 17 SP queries had
both a similar (≤45°) and opposing (>90°) example. Expanding controls
to >45° yielded WE 100 and SP 65. Mean R3 displacement error as a
fraction of available travel, similar vs control: WE .883 vs .858,
SP .748 vs .757. Both descriptive paired bootstrap intervals include
zero; shared historical neighbors limit independence. No strong evidence
to filter by incoming direction alone at this distance.

## Terrain matching for R3

terrain_match.py samples valid, non-mountain coverage along 24 bearings
around R2. Compare location-only votes to matching inner or full terrain
profiles. Direct terrain matching hurt all three new examples. After
inspection we also tested subtracting the terrain vote from the location
vote. This exploratory inner-profile contrast ranked first among terrain
variants on each map. Unrounded fresh replays improved 64.35 → 65.97%
WE, 69.05 → 69.21% and 76.99 → 77.45% SP. Not blind improvements.

| Set | Reference mean / hits | Location only | Inner contrast |
|---|---:|---:|---:|
| WE 306 |71.82 / 126|71.66 / 123|71.89 / 127|
| WE S31 79 |74.97 / 38|75.03 / 36|75.22 / 37|
| SP 284 |65.79 / 99|65.55 / 89|65.44 / 89|
| SP S31 80 |68.57 / 34|67.59 / 28|68.00 / 28|

WE S31 paired 95% bootstrap interval for mean change -0.16 to +0.68 pp.
Split 2 (20) improved 79.09 → 79.64%, but one hit fell 80.11 → 78.99%.
Quarter, half and three-quarter blends also lost a hit. SP mixed severe
misses increased from 28 to 31. Neither profile promoted.

## Short forecasts after near-edge pulls

short_terrain.py restricts the inner contrast to WE R3 forecasts using
≤65% of available movement. This lost mean on archive and prior hand.
Also requiring R1→R2 travel ≥95% changed 90/306 calls: 71.8153 →
71.8248% mixed, 74.9659 → 74.9898% S31, 68.1485 → 68.1614% hand.
All three hit and severe counts unchanged. S31 split 1 slipped 0.011 pp.
S31 paired bootstrap interval -0.146 to +0.175 pp. Not promoted.

Instead, near-edge incoming with forecast travel >65% covers 52/79 WE
and 64/80 SP in S31 (178/306 and 228/284 mixed). Replacing only the
heading with the revealed direction for that group adds 10.56 and 17.01
points respectively to whole-map S31 means, versus 14.91 and 23.06
for correcting all headings. Diagnostic only, not an expected gain.

## Long R3 heading replay

long_arc.py tests predicted travel >65% after incoming travel ≥95%.
All three recent R3 calls were short; no fresh validation. Three prior
WE and two SP gameplay examples selected among local weighted median
headings relative to compass, map radius or incoming direction. WE
favored incoming; SP favored radial. Travel and radius stay fixed.

| Set | Baseline mean / hits | Selected | Require consensus |
|---|---:|---:|---:|
| WE 306 |71.82 / 126|71.59 / 123|71.77 / 123|
| WE S31 79 |74.97 / 38|75.36 / 38|75.00 / 37|
| SP 284 |65.79 / 99|65.69 / 95|65.50 / 95|
| SP S31 80 |68.57 / 34|67.63 / 28|67.95 / 32|

WE S31 selected mean delta paired bootstrap interval -0.47 to +1.23 pp.
One hit gained on split 1, one lost on split 2. Exploratory requirement
of three effective neighbors and 75% weighted agreement on turn side
did not recover lost archive hits. Do not deploy.

## Hit sensitivity and WE R3 agreement

hit_bounds.py varies only the revealed center within a disk of radius
sqrt(2) × 1355/2048 panel pixels (stress scale, not estimated error);
hand radius one pixel. Keep official scores unchanged. All six S31 SP
long-turn hit losses persist even under favorable shifts.

WE R3 shadow: on eligible long pulls when incoming-frame median and
inner terrain contrast turn the same way, choose the smaller turn.

| Set | Mean % | Hits / severe before and after |
|---|---:|---:|
| WE 306 |71.815 → 71.849|126 / 9|
| S31 79 |74.966 → 75.152|38 / 2|
| S31 split 1 (59) |73.568 → 73.691|25 / 2|
| S31 split 2 (20) |79.091 → 79.461|13 / 0|
| Prior hand 8 |68.149 → 68.410|2 / 1|

S31 changed 34 calls including one lost and one gained hit. Descriptive
paired interval -0.104 to +0.489 pp. Pro League fell 0.152 pp. None
of the three newest R3 cases qualifies. Blind review only, not deployed.

## R3 input-center stress

center_stress.py shifts each measured R1 and R2 center independently by
up to one panel pixel per axis, keeping radii and reveals fixed. Eight
seeded draws plus their opposites; paired baseline and challenger on
identical inputs. These are sensitivity checks, not 16 new cohorts.

WE S31 baseline → agreement averaged 74.942 → 75.119%, with mean changes
of +0.163 to +0.190 pp across runs. Average hits slipped 37.25 → 37.19,
severe misses stayed at two. Separately averaging the predicted centers
before scoring lost a split 2 hit for both rules (13 → 12); reject.

SP uses the radial median instead of WE incoming median. Clean archive
65.79 → 65.72%, 99 → 95 hits, 28 → 29 severe. S31 clean 68.57 → 68.25%,
34 → 31 hits, 8 → 9 severe. Stress mean changes -0.390 to -0.302 pp
despite gains on the two prior hand cases on average. Reject SP variant.
WE agreement remains a shadow only; no fresh eligible reveal yet.

## R3 error budget and severe-miss warning

error_budget.py asks what happens if every sub-30% call alone becomes
perfect. S31 WE reaches 76.91%, SP 76.71%, so fixing only the worst
misses cannot achieve 80%. Hindsight replacement of only the heading
for WE's 29 calls in the 60–80% band would add 6.07 pp; for SP's 14
calls in the 30–60% band it would add 7.30 pp. These are diagnostics.

Use disagreement with nearby historical headings (50 px Gaussian) as
a warning. Set a per-map cutoff at the 80th percentile of S30 split 2,
PL and Playoffs pooled, then score S31. WE flags 3/79, neither severe
miss. SP flags 21/80, catching 7/8 severe misses (7/21 precision).
Halving flagged SP travel gives 68.57 → 68.82% S31, 34 hits unchanged,
8 → 4 severe. But mixed SP falls 65.79 → 64.93%, 99 → 92 hits, and
prior hand falls 67.16 → 64.98% (2). A 65% travel cap still costs
three mixed hits. Do not change the live forecast.

## Mid-band heading estimates

band_gate.py uses older errors to estimate membership in the WE 60–80%
or SP 30–60% overlap band, then estimates a signed heading adjustment
from older cases in that band. Only R1/R2 and forecast features at
inference. S31/hand use S30S2 + ALGS replay errors. Older tests use
five-fold errors inside the eligible bank, excluding the evaluated path.
These repeatedly inspected cohorts are not new blind validation.

WE flagged 12/29 S31 near-misses among 26 flags; no net S31 hits gained.
SP flagged 1/14 among 23 flags, losing three net S31 hits; reject SP.
WE follow-up retains the frozen agreement correction where active
and applies the band rule elsewhere. Reference → agreement → combined:

| WE | Mean overlap % | Hits | Severe |
|---|---|---|---|
| Mixed 306 |71.815 → 71.849 → 71.902|126 → 126 → 127|9 unchanged|
| S31 79 |74.966 → 75.152 → 75.218|38 unchanged|2 unchanged|
| Latest 20 |79.091 → 79.461 → 79.590|13 unchanged|0 unchanged|
| Hand 8 |68.149 → 68.410 → 68.295|2 unchanged|1 unchanged|

Fresh Sorting Factory unrounded replay 64.35 → 64.85% with the band
rule. Blind result remains 64.64%. No change to production.

## Whole-pixel WE R3 replay

`pixel_replay.py` rounds each forecast center and radius, not the observed
inputs or answer. All rounded calls stayed inside R2. Research reference
→ agreement → combination, mean IoU in percent; wins/losses compare the
combination with the reference, excluding ties.

| Cohort | Rounded means | ≥80% hits | W/L | <30% all three |
|---|---|---|---|---|
| Mixed archive 306 |71.787 → 71.813 → 71.866|124 → 124 → 125|87/86|9|
| S31 79 |74.963 → 75.090 → 75.145|36 unchanged|24/17|2|
| Latest 20 |79.076 → 79.376 → 79.512|11 unchanged|7/4|0|
| Hand 8 |68.136 → 68.409 → 68.408|2 unchanged|5/1|1|

The last split is inside S31, itself inside the archive. Rounding alone
cost two threshold hits there for each model. The combination gained four
archive hits but lost three vs reference. Paired match bootstrap (10,000
draws, descriptive only, ignores repeated model selection and shared
training) gives a 95% interval of −0.075 to +0.232 points for the +0.079
archive change. Versus agreement alone: 41 wins, 46 losses, 219 ties.
No clear improvement and no promotion.

## Transverse vs radial movement

spin_probe.py fits two historical heading fields per phase: gradients
and rotated gradients (90° rotation before and after fitting). Test the
rotated field and both signed differences at widths 30/65/140 px. Keep
travel and radius fixed. Gain .4 alone selected neither R3 correction;
added .1 and .025, choosing by mean IoU on S30S2 + PL + Playoffs.
Each profile uses two observed rings and its pinned research control.

| Profile | Index | Archive mean % | S31 mean % | Hand mean % |
|---|---:|---|---|---|
| WE3 |5|71.82 → 71.86|74.97 → 75.02|68.15 → 68.34|
| SP3 |9|65.79 → 65.78|68.57 → 68.53|67.16 → 66.91|
| WE4 |25|46.26 → 46.43|47.91 → 48.14|44.80 → 44.42|
| SP4 |25|54.14 → 54.21|55.41 → 55.01|56.77 → 50.85|
| WE5 |25|43.95 → 44.26|48.26 → 47.60|49.29 → 48.57|
| SP5 |10|45.92 → 46.08|48.31 → 47.94|47.88 → 46.82|

WE3 lost eight archive hits including four in the latest 20. Separate
Sorting Factory replay improved 64.35 → 65.72% R3 and 80.18 → 80.97%
R4. Both were short calls, so retest only when forecast travel ≤ half
the allowable distance. WE3 drops to 71.80% archive. WE4 reaches 46.36%
but one hand hit drops from 80.65 to 79.32%. Reducing WE4 gain to .1
(index 26) after looking at that miss preserves hit counts, eliminates
two severe archive misses (96 → 94 of 306), and gives 46.29% archive,
47.94% S31 and 44.95% hand (8). Exploratory only: the hand set influenced
the rule, and the gains are too small to warrant a live change.

## Is the previous movement surprising for this location?

innovation_probe.py fits normalized incoming and outgoing displacement
from parent center using kernel ridge regression. Delete each training
row from its own fit using the inverse diagonal (checked against 216
explicit refits). Regress the outgoing residual on the incoming residual
using a shared scalar or 2×2 matrix, globally or within 120 px. Use
40/100 px kernels and half/full gains. Query answers are for scoring only.

With a simpler location-only control at 40 px, adding the global scalar
raised S31 R3 mean 70.203 → 70.220% WE and 62.471 → 62.838% SP.
At 100 px the SP change reversed. This does not rule out other R1 signals.
Selecting by S30 split 2 + tournaments, then adjusting the stronger
research controls, gave the following S31 means (WE 79, SP 80):

| Target | WE | SP |
|---|---|---|
| R3 |74.966 → 74.659|68.569 unchanged|
| R4 |47.913 → 47.827|55.411 → 55.203|
| R5 |48.255 → 48.382|48.314 → 48.472|

The selected WE5 correction added two severe archive misses; SP5 added
one severe S31 miss. Exploratory half-strength retest after seeing these
regressions: WE5 index 1 halfway from the pinned forecast (clip before
blending) improved S31 to 48.320%, hand 49.293 → 49.816% (6), mixed
43.947 → 43.950% (306), hits 17 → 18, severe 82 unchanged. Rounded
mixed 43.909 → 43.966%, hits 18 → 20, severe 82 unchanged. SP5 half
strength lost ground on the single hand game and added a rounded severe
miss in S31 split 1. Keep WE5 for offline comparison only. No change
to locked calls, reference profiles, or production.

## Return to the map origin

Reference: [ccamfpsApex, Endzone & Ring Prediction (2022)](https://github.com/ccamfpsApex/ApexLegendsGuide/wiki/Endzone-%26-Ring-Prediction).
The guide describes a first-pass endzone estimate plus contextual judgment.
Its approximate 75 m tolerance is not next-circle IoU. We have measured
R1–R5, not verified R6 endpoints or an independent metre calibration.

guide_audit.py: median R2/R1 radius ratios are 0.490 WE and 0.484 SP,
not the guide's 0.65. R1 center lies outside R2 in 261/306 and 255/284.
With edge separation within ±2 panel pixels, median R3 travel used
95.0% WE (233) and 99.7% SP (229) of available room; with >3 px gap,
68.4% (63) and 67.4% (45). Borderline observations excluded here only.
These are associations, not proof of how the game generates rings.

origin_probe.py: panel center (677.5,677.5) is coordinate zero. Set V1
along origin → C1. Use the shorter of the first forward intersection
distance to R2 and the nearest R1 edge distance (edge alone if missed).
This is one interpretation. V2 = C2 − C1. C1 + V2 ± V1 = C2 ± V1.
Clamp to fit R3, estimating its radius ratio from eligible history.
Fit the sign or signed travel from historical projections. For a separate
unrestricted comparison add geometry to a location kernel, then add half
the resulting difference to the pinned research forecast.

| R3 mean IoU % | Add | Subtract | Learned sign | Learned travel | Location → +geometry | Reference → adjusted |
|---|---:|---:|---:|---:|---|---|
| WE 306 |53.27|32.48|53.98|60.31|65.81 → 64.94|71.82 → 71.33|
| SP 284 |49.78|13.77|49.31|49.80|57.64 → 56.89|65.79 → 65.28|
| WE S31 79 |50.59|31.88|55.29|61.42|70.37 → 69.10|74.97 → 74.50|
| SP S31 80 |44.71|14.64|43.70|49.81|63.25 → 62.59|68.57 → 68.10|

Even choosing the closest legal point on the C2 ± V1 line with known
R3 radius after reveal scored 69.74% WE / 62.08% SP archive. This only
constrains the fixed-axis interpretation. Separately extend rays from
C1 along V2 ± V1: either ray crossed the R5 disk in 105/306 WE and
61/284 SP, versus V2 alone 115/306 and 87/284. These are intersection
counts, not endzone accuracy. No production change.

Earlier ridge_probe.py: importer snaps coordinates to two export pixels.
Moving forecasts across narrow bands of historical destinations (25 px
width, unit gain selected on S30 development) changed mixed R3 mean
71.82 → 71.83 WE and 65.79 → 65.74 SP, adding a severe miss on each.
No promotion.

## Contact sets distance, history sets direction?

contact_probe.py preserves the pinned heading and radius. Fit median
travel separately for gaps >3 px and near-contact (±2 px), using eligible
history only and retaining the reference elsewhere. R3 archive means:
WE 71.815 → 70.056%, SP 65.786 → 64.548%. Full replacement also reduced
both archive R4 and R5 means. A quarter blend gained seven WE R3 hits
but added four severe misses. Narrow gaps (3,15] chosen after reviewing
fresh calls improved SP R3 by 0.105 points (16 changes, only three S31)
but hurt WE by 0.307. No promotion.

R3 tests below hold radius fixed. Hindsight numbers select after reveal,
not forecasts. Continuous travel uses closest point along each legal ray.
The five rays are reference, ± origin-to-C1, C1→C2 and origin→C2, all
starting at C2. Eleven options = 50% and 95% travel on each plus reference.
Selector weights historical normalized moves by R2 proximity, contact gap
and incoming similarity; switch for expected IoU margins 0/.05/.10.
Even the best tested margin (.10) regressed.

| Cohort | Reference | Selector | Hindsight reference ray | Hindsight five rays | Hindsight eleven options |
|---|---:|---:|---:|---:|---:|
| WE 306 |71.82|69.29|77.35|84.78|83.02|
| SP 284 |65.79|64.41|70.75|83.34|80.99|
| WE S31 79 |74.97|73.81|78.10|82.99|81.43|
| SP S31 80 |68.57|67.36|73.78|83.85|81.45|

These limits apply only to the tested direction sets. Repeated replay,
not prospective validation. No production changes.

Equal-budget control: replace the five directions with evenly spaced
72° turns starting on the reference ray, same two lengths and fallback.
Hindsight mean WE 83.16% (S31 81.96%), SP 76.94% (S31 78.33%).
Guide-derived directions improved SP coverage by 4.05 pp but WE by
−0.14 pp. This does not demonstrate pre-reveal selection ability.

## Can terrain and prior endings select a vector?

guide_rank.py learns differences in IoU relative to the research call
from eligible S30 split 2 and tournament replays, fitting each map
separately. Features compare bearings, contact, travel, terrain clearance,
validity and historical R3/R5 density. No R6 labels. Compare replacement
at predicted gain thresholds of 0, 2.5 and 5 points. Listed below: the
strictest threshold. Direction-only refits the ranker on four alternatives
with the reference travel locked and checked.

| S31 R3 | Reference | All 11 | Direction only | 95% travel on original ray only |
|---|---:|---:|---:|---:|
| SP 80 |68.569|68.405|67.807|68.569|
| WE 79 |74.966|75.119|74.966|74.646|

Full selection added a severe miss on each map. WE latest 20 fell
79.091 → 77.828%. One separate SP replay went from 69.05 to 93.7%
by selecting the 95% travel option, motivating a restricted retest.
Require that option to win the full ranking. For older games fit on
five-fold out-of-fold predictions within each eligible bank. Mixed SP
284: 65.786 → 65.788%, 99 → 100 hits, 28 → 29 severe. Mixed WE 306:
71.815 → 71.784%, 126 → 127 hits, 9 → 10 severe. Reject all three;
fresh result is retrospective, not a blind gain.

## Storm Point R3 near the origin

central_band.py: S31 mean IoU was 42.78% on eight SP matches with
R2 center within 100 panel px of map center versus 88.99% on eleven
at least 400 px away. The same bands on WE had just one and twelve
matches. No claim about population rates.

For parents inside 200 px, S30 split 2 + tournament development picked
SP option 5: estimate radial movement at similar distances from map
center (Gaussian width 30 px), adjust the radial component halfway,
preserve the transverse component before clamping. This lost one S31
hit. WE option 3 regressed S31 by 0.32 points. Reject both broad rules.

Freeze SP R3 core() as a shadow only: option 5 when distance to origin
is less than the forecast R3 radius. This narrower boundary is post hoc:
two fresh SP replays had already shown 69.05 → 45.90 at 159.5 px and
76.99 → 94.65 at 102.0 px with the broad rule. The former now stays
unchanged. Neither is a blind win. No use of the actual R3 radius.

| Cohort | Mean IoU % | Hits ≥80% | Misses <30% | Improved / worse |
|---|---|---|---|---|
| Archive 284 |65.786 → 66.064|99 → 101|28 → 27|14 / 7|
| S31 80 |68.569 → 68.777|34 → 34|8 → 8|4 / 4|
| Latest 16 |71.309 → 72.323|7 → 7|1 → 1|2 / 0|
| Hand 2 |67.158 unchanged|1|0|0 / 0|

S30 split 1 regressed 64.347 → 64.169%. Removing three largest gains
still leaves +0.14 pp across remaining archive cases. Rounded archive
65.820 → 66.100%, hits 97 → 99, severe 28 → 27. Tested containment
and agreement with the development formula on every case. Keep the
original forecast as primary; record both on new eligible screenshots.

## Does the map origin matter?

polar_probe.py checks the frozen SP R3 correction at 0.8, 0.9, 1,
1.1, 1.2 and 1.4 forecast radii. All six improve archive mean by
0.14–0.38 points and S31 by 0.10–0.22 points. Do not reselect on
these overlapping samples. The frozen default remains one radius.

Move the origin in eight directions at 50, 100 and 200 px. On 284
archive cases the true map center beats all 24 alternatives, with
eligibility either following the shift or fixed to the same 21 rows.
On S31 (80), three moving and nine fixed-cohort shifts do better.
Simply halving the radial component on the same cases scores 68.792%
S31 vs 68.777% for the learned correction, but only 65.738% vs 66.064%
archive. The S31 change alone does not establish a unique origin effect.

Also compare nearby moves in their own radial/tangential frames vs
unchanged coordinates, same weights. S30 development retains the SP
shadow unchanged. WE option 2 (25 px, 12°, negative half correction)
raises S31 74.966 → 75.254%, but drops archive hits from 126 to 121
and hand mean from 68.149 to 67.751%. Reject. No live change.

## Origin ray misses

chord_probe.py fits clockwise vs counterclockwise R3 displacement around
map center from R1 and R2 centers using logistic regression with a Gaussian
kernel. Adding intersection, chord and edge geometry dropped correct calls
153 → 142 of 284 SP and 162 → 157 of 306 WE. Neither side model should
be used globally. The origin ray through R1 missed R2 in 26 SP and 16 WE
matches. Post hoc, use the centers-only probability to turn the reference
only for misses. Preserve travel and radius. Ignore cases whose hit/miss
classification changes under any ±2 px cardinal shift of either center.
This is a gate sensitivity check, not a full perturbation replay.

| R3 mean % | Reference | Stable miss rule | SP core + stable miss |
|---|---:|---:|---:|
| SP mixed 284 |65.786|65.867|66.145|
| SP S31 80 |68.569|68.835|69.043|
| WE mixed 306 |71.815|71.854|—|
| WE S31 79 |74.966|75.110|—|

Stable miss rule alone added one archive hit per map, no net severe
change, also after rounding. The SP core has priority; there were zero
overlapping score changes. Combined SP archive hits 99 → 102 and
severe 28 → 27; latest 16 mean 71.309 → 72.342. Neither map's hand set
nor the three new manual R3 cases triggered the miss rule. Exploratory
only; no independent validation or replacement of the frozen reference.

## Storm Point R3 blind comparison entry point

In the private harness call sp_shadow.forecast(pairs) with shape (n,2,3)
on the 1355 px panel before reveal. Record the three outputs in order:
original research forecast, central correction, combined correction.
The function rejects extra rings and checks containment. Both earlier
manual SP research forecasts reproduced to 1e-6 px; neither is a new
blind test. Keep the original as the announced primary.

Full reruns with independent R1 and R2 center offsets uniform ±2 px per
coordinate (eight draws plus their negatives, radii and reveals fixed)
improved the combined S31 mean over the original on 16/16 runs. Across
the same 80 cases, 68.576 → 69.074% on average (+0.447 to +0.618 pp);
the latest 16 averaged 71.259 → 72.291%. Two hand cases unchanged
between models. These runs test sensitivity, not 16 independent cohorts.

Excluding S30 tournament history across all components: S31 67.298 →
67.522% (30 hits and 10 severe either way), below full history 68.569
→ 69.043% (34 → 35 hits, eight severe). Public-only combined won on
the latest 16 (73.556 vs 72.342%) but lost on the preceding 64 (66.013
vs 68.218%). Keep the source mix fixed for blind calls.

## Does the origin advance with each round?

rolling_origin.py compares map center against the preceding measured
center (R1 for predicting R4, R2 for R5). R3 starts at map center in
both tests, with equality checked. Compare normalized pulls in the
rotated frame and their mirror images, using visible centers and whether
the origin ray intersects the parent. Fit only on eligible paths.
Choose the best nonbaseline option per frame on S30 split 2 and
tournaments for comparison, even when all options lose in development.

| S31 phase | Research reference | Fixed origin | Moving origin |
|---|---:|---:|---:|
| WE R3 |74.966|74.217|74.217|
| SP R3 |68.569|67.199|67.199|
| WE R4 |47.913|47.905|47.670|
| SP R4 |55.411|52.527|51.630|
| WE R5 |48.255|46.435|47.419|
| SP R5 |48.314|48.013|47.474|

Moving-origin WE R4 reduced mixed severe misses 96 → 87 but reduced
mean 46.263 → 45.315% and hits 30 → 28. After reviewing manual
replays, restricting to forward incoming pulls using ≥90% of available
travel gave 45.864%, 29 hits and 92 severe. SP R4 restricted mean
54.141 → 51.850%. Reject. These variants test analogies in the
guide's coordinate frame, not all its contextual decision rules.

## Were the R4 rescues meaningful?

rescue_probe.py: all 17 upward crossings of 30% still finished below
35%. Median gain among those crossings was 2.95 points WE and 4.60 SP.
At 35% the net count improved by zero WE and one SP. Gating changes by
nearby history agreement selected on S30 development lowered S31 mean
47.913 → 47.889% WE and 55.411 → 55.128% SP. Reject.

## Season priority at fixed training size

recency_swap.py holds eligible S30 tournament history constant. Score
S31 split 2 using S30 public history alone, adding S31 split 1, or
replacing the same number of old games with split 1 and averaging the
12 resulting forecasts (seed 921). Test sets are 20 WE and 16 SP.

| Mean IoU % | S30 | Add latest | Average replacements |
|---|---:|---:|---:|
| WE R3 |78.877|79.091|78.165|
| SP R3 |68.761|71.309|71.423|
| WE R4 |49.029|51.809|53.049|
| SP R4 |52.958|49.877|51.384|
| WE R5 |42.494|42.067|40.390|
| SP R5 |50.609|52.079|50.882|

Adding 59 WE and 64 SP games raised R3 hits from 9 to 13 and 6 to 7.
Replacing older rows beat S30 alone in just 1/12 WE vs 11/12 SP R3
draws. These are correlated replays, not independent tests.

WE4 follow-up: seeds 921–923 beat full history on split 2 by 1.21–1.97
points and on eight hand games by 5.03–6.46 points. For hand tests the
full reference also includes split 2, while the ensemble stops at split 1.
On the separate Sorting Factory replay, all seeds lost an 80% hit
(80.18 → 79.28 / 77.82 / 76.16). For the earlier split 1 check use
S30 split 2 as recent with 25% of split 1 retained; change ranges
−0.36 to +0.04 points, two seeds add severe misses. Not a consistent
gain. No new production settings.

## Map zero and the full turn history

origin_turns.py, private replay. Start at panel center, then use only
measured centers through the parent. Compare the local 55 px heading vote
with one reweighted by signed turns, with or without softened log length
ratios. Apply half the vote difference to the pinned heading, preserving
travel and radius. Choose between challengers on S30S2/PL/Playoffs
(turns only except WE3). Mixed archive includes development and S30S1
leave-one-out, not a blind test. Last two columns substitute one true
component AFTER reveal, never used to select predictions.

| Phase | Mixed n | Reference IoU % | Adjusted | S31 before → after | True heading | True length |
|---|---:|---:|---:|---:|---:|---:|
| WE3 |306|71.815|71.785|74.97 → 74.98|88.49|73.14|
| SP3 |284|65.786|65.697|68.57 → 68.89|90.67|67.91|
| WE4 |306|46.263|46.151|47.91 → 47.75|77.79|47.57|
| SP4 |284|54.141|54.036|55.41 → 55.36|81.41|56.44|
| WE5 |306|43.947|43.877|48.26 → 47.82|72.18|46.43|
| SP5 |284|45.925|45.906|48.31 → 48.11|79.41|47.21|

Reject all six. S31 R3 ≥80 hits fell 38 → 37 WE and 34 → 31 SP.
Hand R3 WE 68.15 → 67.37 (8), SP 67.16 → 67.67 (2).
Direction is the larger R3 opportunity; matching turn histories
locally did not recover it. This does not test removing map center
from the reference or establish the game's generation mechanism.

## R3: is counterpull recognition sufficient?

mirror_pull.py. Project the pinned move onto the incoming R1→R2
axis and its perpendicular. Independently reverse each component
if a local historical vote strongly opposes its sign. Match on
R2 location, incoming heading, travel fraction and unsigned forecast
projection. Keep radius and travel fixed. The backward sign is a
geometric proxy, not proof of the guide's vector subtraction rule.

| Mixed archive | Reference | Forward/back | Left/right | Both | Both hits ≥80 | Both misses <30 |
|---|---:|---:|---:|---:|---:|---:|
| WE 306 |71.82|71.76|71.10|71.04|126 → 122|9 → 10|
| SP 284 |65.79|65.09|64.11|63.49|99 → 91|28 → 35|

Both on S31: WE 74.97 → 74.55 (79); SP 68.57 → 67.03 (80).
No flips on 8 WE or 2 SP hand cases. Reject. The backward vote
alone helped just 2/6 switches WE and 1/7 SP.

Post-reveal only: best of original and backward reflection averaged
74.71 WE / 68.72 SP; best of original and lateral reflection 75.61 /
71.09. Best of all four including full reversal reached 79.17 / 74.26
and left 0 / 3 severe misses. Even perfect selection among these four
headings cannot reach 80 on either archive. Test continuous angles
rather than tuning this switch threshold.

Hindsight check: remove up to 20° of actual heading error per case
without overshooting. Mean IoU reaches 79.38 WE and 78.95 SP. At 30°
it reaches 81.07 and 82.04. These are upper bounds for capped heading
corrections at fixed travel and radius, not forecast results.

## R3 continuous angle calibration

angle_loss.py fits signed turns up to 60° by optimizing smoothed
equal-radius overlap with a coefficient penalty. Features compare
the reference to map-center bearings and R1→R2 movement, interacting
with travel, gap and radial distance. Preserve predicted radius and
travel. Score with exact circle IoU. Use earlier replay errors only,
excluding mixed aliases; S30S1 is unchanged for lack of calibration
history. Double the newest public split in a separate comparison.

| Sample | Reference mean / ≥80 / <30 | Equal | Recent ×2 |
|---|---|---|---|
| WE 306 |71.82 / 126 / 9|71.73 / 126 / 9|71.72 / 123 / 9|
| SP 284 |65.79 / 99 / 28|64.88 / 81 / 25|64.75 / 78 / 26|

Older calls use a compact model. To check this mismatch, rebuild
the S31 reference in five folds of the eligible prior bank for each
target cohort, train on out-of-fold errors, verify the full fit matches
the control. S31 WE 74.97 → 74.57 (38 → 37 hits of 79); SP
68.57 → 68.09 (34 → 32 of 80). Severe counts unchanged.
Hand WE 68.15 → 69.34 (2 → 4 hits of 8), SP 67.16 → 67.00 (1/2).
Separate screenshot replays with unrounded reference calls, not blind:
Sorting Factory 64.35 → 65.47, Storm Point 69.05 → 68.47 and
76.99 → 77.86. Reject global calibration; matching the predictor
does not eliminate regression. No R4/R5 or live changes.

## Pages defaults versus profile ladder

pages_pair.py uses the default first prediction from two measured
circles at 1355 px, not screenshot detection or recursive forecasting.
Checked local engine sources and data against gh-pages d7214b8 engine.zip
after newline normalization. WE tuned; SP Classic. Research is the
profile ladder, not the optional compact grid. Choose among 12.5%, 25%
and 50% Pages weight on S30S2 and tournaments. All chose 12.5%.
Mixed includes development and earliest split leave-one-out. Best of
two uses revealed answers, not a forecast.

| Mixed | Pages | Research | Blend | Best of two | Hand n: Pages → research |
|---|---:|---:|---:|---:|---|
| WE3 306 |53.48|71.82|70.94|75.34|8: 67.90 → 68.15|
| SP3 284 |39.24|65.79|64.76|68.85|2: 51.45 → 67.16|
| WE4 306 |36.09|46.26|45.92|53.55|8: 71.03 → 44.80|
| SP4 284 |28.96|54.14|52.48|59.05|2: 45.10 → 56.77|
| WE5 306 |35.53|43.95|43.89|50.66|6: 86.20 → 49.29|
| SP5 284 |33.86|45.92|46.24|53.14|1: 7.04 → 47.88|

Not incremental gains. Pages rules were tuned on some hand games.
SP3 Classic uses 400/650 vs measured maximum 0.54, so even at the
correct center IoU cannot exceed 77.01% across this archive. Neither
default turned any R3 research miss below 30 into an 80 hit. Blending
lost 11 WE and 15 SP R3 hits. SP5 lost two hits and declined on S31
48.31 → 47.95 despite its mixed gain. Reject all blends. Prioritize
testing a compact rendering of the SP3 research model against the
optional grid, keeping WE late defaults separate.

## SP R3 compact challenger

sp_compact.py distills a synthetic radial approach into 64×64 int8
vectors using the existing Pages loader. Add prior S30 tournament paths
for S31 and gameplay only, terrain rotation, side ranking, reachable
destination adjustment and outward extension before quantization.
Unlike the research reference this has no fine grid or actual R1
direction at inference. Only SP3 vectors changed in the branch bundle.
Rebuild via verify("gameplay") in the private harness. Never evaluate
the shipped all-history grid on its own training games.

| Replay | Public grid → challenger mean IoU % | ≥80 | <30 |
|---|---:|---:|---:|
| Mixed 284 |65.18 → 66.17|91 → 100|29 → 26|
| S31 split 1 (64) |65.30 → 67.19|23 → 27|8 → 7|
| S31 split 2 (16) |69.98 → 70.33|5 → 6|1 → 1|
| S31 both (80) |66.24 → 67.82|28 → 33|9 → 8|
| Hand (2) |58.77 → 67.52|0 → 1|0 → 0|

Mixed includes S30S1 leave-one-out, forward Public and tournament
transfer. S31 means after adding tournaments alone 66.27, terrain
66.78, side ranking 67.50. Separate screenshot replays 19.40 → 54.90
and 73.93 → 76.81. Not blind. Verified full vs sparse calls on S31
and hand; public-only gameplay grid exactly matches the prior bundle.
16 paired R2 center perturbations (2 px SD per axis) gave split 1
+1.59 to +2.28 points, split 2 −0.08 to +1.11. Keep experimental:
small split 2 gain is fragile and the research S31 baseline is 68.57.

## R3 grid resolution on both maps

sp_compact.py now supports WE as well. Existing terrain grid plus
eligible tournament history for S31 and gameplay, axis rotation and
outward extension before quantization. WE public grid → distilled 64:
71.21 → 71.72 mixed (121 → 122 hits, 9 severe), 73.30 → 74.63 S31
(33 → 35 hits), 63.81 → 68.18 hand (2 → 3 hits). Outward alone
averaged 71.70 with 126 hits mixed. WE split 2 dropped 12 → 11 hits
and paired 2 px center noise changed the gain to −0.25 to +0.54 pp.
SP results reproduced. No bundle changes here.

compact_resolution.py evaluates the same distilled model at 64 and
128 cells per side. Adaptive uses 128 when coarse base vector spread
exceeds 0.2 WE or 0.4 SP (existing research thresholds); average
combines the two centers equally. Only queried cells fitted offline.

| Mean IoU % / ≥80 / <30 | 64 | Adaptive | 128 | Average |
|---|---|---|---|---|
| WE 306 |71.72/122/9|71.97/127/10|71.96/129/10|71.85/124/10|
| WE S31 79 |74.63/35/2|74.98/36/2|74.85/37/2|74.74/34/2|
| WE latest 20 |78.26/11/0|79.05/12/0|79.03/13/0|78.64/11/0|
| SP 284 |66.17/100/26|66.30/99/24|66.31/100/24|66.26/101/24|
| SP S31 80 |67.82/33/8|68.22/33/8|68.51/34/8|68.16/34/8|

At 128 the separate Sorting Factory replay improves 62.14 → 64.44,
SP replays 54.90 → 62.96 and 76.81 → 77.56. Hand cohort: WE eight
68.18 → 68.57 loses one hit; SP two 67.52 → 67.38. No blind claims.
All finer WE variants add one severe miss on S30S1. SP 128 is a
candidate for further validation; the present loader accepts only 64.

## Storm Point R3: stability of the two successive changes

sp_stability.py compares the public-only grid recipe to the experimental
64 grid, then 64 to 128. All refit on eligible training history; mixed
includes earliest-split leave-one-out and tournament transfer. Positive
deltas are mean IoU percentage points. Intervals resample paired rows
5,000 times with fixed forecasts, not retraining or accounting for model
selection. These are exploratory, not independent confirmation.

| Change / sample | Better : worse | ≥80 gained : lost | Mean delta [95% interval] | Without 3 biggest gains |
|---|---:|---:|---:|---:|
| Public → 64 mixed 284 |168:116|19:10|+0.99 [0.16,1.87]|+0.65|
| Public → 64 forward 156 |91:65|11:6|+0.96 [−0.31,2.28]|+0.34|
| Public → 64 S31 80 |48:32|6:1|+1.58 [−0.28,3.64]|+0.36|
| 64 → 128 mixed 284 |134:150|6:6|+0.14 [−0.33,0.63]|−0.14|
| 64 → 128 forward 156 |73:83|2:3|+0.24 [−0.17,0.72]|−0.03|
| 64 → 128 S31 80 |42:38|1:0|+0.70 [0.05,1.50]|+0.19|

Paired synthetic Gaussian R2 errors (2 px SD per coordinate, 1 px radius,
32 repeats, no new games): both changes won 32/32 S31 overall, but only
25 and 20 times on split 2, and 32 and 13 times on two hand cases.
Averaging 128 forecasts at center and four 3 px offsets reduced mixed
severe misses 26 → 23 but still lost 150 comparisons. Keep the 64
candidate for blind testing; no loader or live model changes.

## Local movement slope and directional agreement

local_slope.py fits an affine move from nearby parent centers with
ridge on the two slopes, weighted by distance. Compare a slope-only
correction with steering toward the fitted displacement, either allowing
travel to change or holding it fixed. Choose among eight alternatives
on S30S2 + tournaments by mean IoU, then compare against the research
control. The alternative is shown even when worse on development.

| Mixed | Reference → challenger | ≥80 | <30 |
|---|---:|---:|---:|
| WE3 |71.82 → 71.73|126 → 123|9 → 9|
| SP3 |65.79 → 65.78|99 → 96|28 → 28|
| WE4 |46.26 → 46.44|30 → 29|96 → 93|
| SP4 |54.14 → 54.34|56 → 60|65 → 64|
| WE5 |43.95 → 43.93|17 → 20|82 → 81|
| SP5 |45.92 → 46.01|30 → 33|84 → 82|

SP4: S31 55.41 → 55.97, 12 → 16 hits in 80, 14 severe unchanged.
All 16 paired perturbations (2 px center, 1 px radius SD) improved
mean, but paired row bootstrap interval −0.08 to +1.17 pp includes
zero. Hand n=2 56.77 → 56.22 and separate replays 11.66 → 11.73,
52.87 → 51.77. Do not promote any profile.

Diagnostic only: group the unchanged R3 calls by eligible historical
R2 centers within 40 panel pixels. With ≥3 neighbors, aligned means
length of mean unit R2→R3 direction ≥0.8. This is not a probability.

| Mixed n / mean % / ≥80 / <30 | <3 neighbors | ≥3 divergent | ≥3 aligned |
|---|---|---|---|
| WE |202/69.68/68/5|33/59.86/8/4|71/83.44/50/0|
| SP |223/64.42/71/25|12/52.28/0/2|49/75.30/28/1|

Aligned WE averaged 84.30 on 40 earlier games, 82.34 on 31 S31
games and 79.20 on the 10 latest within S31. Just one of eight WE
hand games qualified and neither SP hand game qualified. Only 120 of
590 archive games aligned. This is a coverage diagnostic, not a new
accuracy result. Most calls lack three nearby examples.

## Sparse R3: distant lines versus regional coverage

passing_rays.py only adjusts calls with fewer than three eligible R2
centers within 40 px. Weight historical pulls 40–140 px away by distance
along and across their heading. Choose incoming/outgoing line, transverse
width and vote sign on S30S2 + tournaments; preserve radius and travel.
WE option 8 / SP option 2 both improved development, but failed overall.

| Mixed | Changed / improved | Sparse mean | All mean | ≥80 | <30 |
|---|---:|---:|---:|---:|---:|
| WE 306 |153/78|69.68 → 69.55|71.82 → 71.73|126 → 125|9 → 9|
| SP 284 |77/40|64.42 → 64.26|65.79 → 65.66|99 → 98|28 → 28|

Latest split WE 79.09 → 79.31 (5 active), SP 71.31 → 71.73 (3).
S31 pooled by map instead fell 74.97 → 74.77 and 68.57 → 68.00.
Hand WE 68.15 → 69.22, SP unchanged. Only one of three additional
screenshot replays changed (69.05 → 69.11). No deployment.

Refit the original research model on earlier history, keeping public
and tournament pools separate. Half and 75% use eight nested random
subsamples each. Independently remove all historical R2 centers in
the query R2 quadrant or remove equal counts outside it per pool
(four random draws). Each query still scored once per condition.

| S31 | Half | 75% | Full | Omit same quadrant | Omit other quadrants range |
|---|---:|---:|---:|---:|---:|
| WE split 1 (59) |72.50|72.78|73.57|54.44|72.51–74.09|
| WE split 2 (20) |76.15|78.07|79.09|57.17|78.61–79.39|
| SP split 1 (64) |63.46|66.79|67.88|50.74|66.24–67.69|
| SP split 2 (16) |71.05|70.62|71.31|45.68|69.20–71.92|

This stress test shows strong dependence on regional examples, not
the expected gain from adding new games. The quadrant boundary is
arbitrary; test finer distances before prioritizing collection areas.

## Where to collect R3 evidence

coverage_radius.py refits the compact grid on the eligible public and
tournament bank, not the full research model. Each S31 query loses one
distance band around its R2 center. Control removes equal counts per
pool at random beyond max(160, upper edge). One seeded control per
query and band. Positive values are mean overlap points lost across
the split pair, including cases with no examples removed.

| R2 distance on 1355 panel | WE loss / control | SP loss / control |
|---|---:|---:|
| [0,40) |4.51 / 0.06|3.76 / 0.03|
| [40,80) |0.75 / 0.19|0.59 / −0.02|
| [80,160) |0.49 / 0.07|−0.19 / 0.04|
| [160,320) |−0.10 / 0.14|−0.13 / 0.30|

First three bands: 79 WE and 80 SP. Last: 78 each due to insufficient
remote controls. Removing examples is not a forecast of future gains.

Current coverage including the recent examples themselves: 7 of 79 WE
and 21 of 80 SP recent centers have fewer than three eligible archive
centers within 40 px. For future collection use the R2 center, not
player location. Approximate landmarks from gameplay screenshots:

| Map | Thin coverage | Multiple conflicting directions |
|---|---|---|
| WE | southwest of Overlook, north of Harvester | south of Countdown, west side of Sorting Factory |
| SP | south of Checkpoint, southwest of Lightning Rod | The Pylon, southwest of Ceto Station |

These are descriptive prompts, not a reason to discard other matches.
Keep every blind result, including losses. On conflicting neighborhoods
(≥3 examples, mean unit heading length below 0.8), removing them all
reduced mixed WE 71.45 → 71.29 and SP 65.19 → 65.08. Removing only
opposite approaches barely changed scores. Retaining the closer half
by approach angle improved S31 WE 74.25 → 74.40 and hand 67.92 → 68.21
but lost one mixed hit. SP hand fell 56.48 → 38.73 on two games.
No production change.

## Incorporating measured R1–R3 triples

hand_increment.py applies the normalized change from adding triples to
a compact fit to the existing R3 reference, either globally or only
within 40 px of an added R2. Never extend partial records to R4/R5.

| Replay | Control | Global | Local | Local active |
|---|---:|---:|---:|---:|
| WE hand, leave one out |68.15|69.53|69.64|2/8|
| SP hand, leave one out |67.16|67.47|67.16|0/2|
| WE archive, retrospective only |71.82|72.18|71.88|34/306|
| SP archive, retrospective only |65.79|65.50|65.67|5/284|

Hand games postdate archive outcomes, so archive rows test sensitivity,
not forward performance. Local WE preserved 126 hits and reduced severe
misses 9 → 8. Global WE lost one hit. On later screenshot replays
global WE 64.35 → 65.14, SP 69.05 → 61.87 and 76.99 → 77.43;
none triggered the local rule. All are replays, not new blind calls.

Forward compact test: adding public S31 split 1 to S30 history for
split 2 improved SP 65.22 → 68.43 (3 → 4 hits of 16), WE fell
78.79 → 78.17 (10 → 11 hits of 20). Local-only 68.29 SP, 77.73 WE.
Same-split five-fold local updates also reverse by split: WE +0.08
then −0.67 pp, SP −1.09 then +0.63. No promotion.

Collection simulation: reserve 32 prior public games, add eight
according to third-nearest historical R2 distance, then score S31.
16 draws per split; same games scored repeatedly, not new evidence.

| Compact S31 | No additions | Random | Sparse first | Dense first |
|---|---:|---:|---:|---:|
| WE 79 |74.24|74.18|74.17|74.29|
| SP 80 |65.69|65.87|66.04|65.81|

Sparse-first SP reduced average severe misses 8.19 → 7.69 but gained
fewer hits than random. Continue collecting all outcomes.

## Late-ring likelihood

late_likelihood.py learns the radial distribution of historical R3→R4,
R3→R5 or R4→R5 displacement relative to available travel. Score 19
bearings within ±90° of the reference according to reachable historical
late centers, with or without normalizing their exposure across the arc.
Keep travel and radius fixed. Choose a challenger per profile on S30S2
and tournament replays. R5 has no later measured circle in this bank.

| Mixed archive | Mean IoU % | ≥80 | <30 |
|---|---|---|---|
| WE3 306 |71.82 → 71.87|126 → 124|9 → 9|
| SP3 284 |65.79 → 65.75|99 → 100|28 → 29|
| WE4 306 |46.26 → 46.20|30 → 33|96 → 96|
| SP4 284 |54.14 → 53.94|56 → 56|65 → 64|

Separate later R3 screenshots (unrounded replays): WE 64.35 → 64.52,
SP 69.05 → 69.19 and 76.99 → 78.01. Earlier hand R3 mean fell
68.15 → 68.05 WE and 67.16 → 66.94 SP. No deployment.

Hindsight only: replace the historical locations with the true later
center, square the fitted likelihood without a uniform fallback, and use
a 20° prior. Knowing R5 gives R3 74.59 on both maps; knowing R4 gives
76.18 WE and 76.85 SP. R4 from known R5 gives 57.26 WE and 64.02 SP.
These are sensitivity tests of this rule, not mathematical ceilings,
blind gains, or evidence for a specific game generation order.

## Can nearby matches distinguish competing pull directions?

pull_boundary.py (private replay harness). Count unordered archive pairs
with both observed centers within 10 panel pixels of their counterparts.
Of 3 WE and 4 SP opening pairs, 0 and 2 respectively differed by over
30 px at R3. One SP pair differed by 168 px. At 20 px tolerance the
counts over 30 px were 20/44 WE and 17/29 SP. These are not independent
samples or evidence of an accuracy ceiling.

Split local headings into two groups and compare voting with a fitted
boundary. Development choices on S30S2, PL and Playoffs; mixed replay
includes development. Values are mean IoU %, ≥80% hits, <30% misses.

| Phase | Option | Reference | Challenger |
|---|---:|---:|---:|
| WE3 (306) |5|71.82/126/9|71.84/124/10|
| SP3 (284) |3|65.79/99/28|65.73/97/28|
| WE4 (306) |5|46.26/30/96|46.52/31/96|
| SP4 (284) |5|54.14/56/65|53.99/55/63|
| WE5 (306) |5|43.95/17/82|43.91/16/82|
| SP5 (284) |3|45.92/30/84|46.06/32/83|

No promotion. WE4 S31 +0.46 pp (paired bootstrap interval −0.29 to
+1.26), hand 44.80 → 47.16 (8), but a separate Sorting Factory replay
fell 80.18 → 76.61. SP5 simpler majority option 1 scored 46.07/33/83
mixed, S31 48.31 → 48.77 (interval on change −0.03 to +1.22 pp);
only 10/16 noisy runs avoided extra severe misses. Neither R3 change
moved the three separate manual replays. See origin_probe and origin_turns
above for the map-center → R1 → R2 tests; this local vote is separate.

## Transfer the rule instead of the compass bearing

rule_transfer.py (private replay). From panel zero to the earlier center,
clip V1 at the nearer edge as in origin_probe. V2 is the measured move.
Use ±V1, ±V2 and ±(V2 ± V1) as eight directions from the parent,
keeping the reference travel and radius. These are adapted directions,
not literal endzone predictions. Use the last two observations only,
restarting from panel zero in each later phase. Score each rule in past
matches by exp(2 × (cosine − 1)). Select neighborhood by older development
IoU separately for replacement and 25% unit-vector blending: position,
turn and relative lengths, or both. Same-weight compass vote shown for
replacement. Mixed includes development and earliest leave-one-out.

| Mixed | Research | Rule | Compass | Rule blend | Best of 8 after reveal |
|---|---:|---:|---:|---:|---:|
| WE3 (306) |71.82|60.16|64.98|71.51|78.85|
| SP3 (284) |65.79|57.33|60.78|65.45|76.53|
| WE4 |46.26|38.71|43.14|45.68|58.41|
| SP4 |54.14|41.00|47.68|53.07|62.57|
| WE5 |43.95|39.75|39.38|43.61|57.42|
| SP5 |45.92|41.18|41.45|45.69|60.47|

Reject all six. S31 R3 blends: WE 74.97 → 74.62 (38 → 36 hits),
SP 68.57 → 67.66 (34 → 27). Hand: WE 68.15 → 67.38 (8),
SP 67.16 → 67.70 (2).

Add perpendiculars: perfect hindsight choice among 16 directions yields
83.28 WE / 82.06 SP mixed R3, below 16 equally spaced directions at
85.96 / 85.15. These are coverage checks, not forecasts. Moving 25%
toward the nearest expanded rule improved hand WE to 68.37 and SP to
67.54 but lost archive hits (126 → 125 and 99 → 93) and lowered both
S31 means. Extra headings alone do not solve selection.

## Can a large heading error be anticipated?

angle_alert.py fits two ridge regressions on five-fold compact forecasts
inside each eligible history: >30° error and signed sine residual on
those errors (zero otherwise). A development upper quartile cutoff
defines alerts. Separately select a soft risk gate and turn, shorten
or both on S30S2/PL/Playoffs. Test one step at a time. Mixed includes
development and S30S1 leave-one-out. No calibrated probability claim.

| Profile | Mixed mean % before → after | S31 before → after | S31 caught / alerts / total errors |
|---|---:|---:|---:|
| WE3 |71.82 → 71.76|74.97 → 74.89|5/10/25|
| SP3 |65.79 → 66.01|68.57 → 68.51|6/14/19|
| WE4 |46.26 → 46.32|47.91 → 47.41|27/39/49|
| SP4 |54.141 → 54.145|55.41 → 55.38|5/10/32|
| WE5 |43.95 → 43.97|48.26 → 48.19|2/3/44|
| SP5 |45.92 → 46.01|48.31 → 48.17|9/12/49|

All six lost S31 mean. R3 flagged 11/44 errors on 24 alerts. Hand SP3
67.16 → 76.15 on only two games; separate manual SP3 replays went
69.05 → 69.10 and 76.99 → 75.86. No promotion.

## R3: adjust distance when local headings support the forecast

supported_travel.py. Require weighted mean cosine ≥0.5 within a 75 px
Gaussian. Move halfway toward historical travel fractions with a 35 px
Gaussian and exp(5 × (cosine − 1)), reducing the change for low mass.
Exploratory: compared 35/75 px, exponents 0/2/5, high vs low agreement
on development. Low-agreement WE leader added six mixed severe misses.

| Map | Mixed mean %, hits ≥80, severe <30 | S31 mean % | Latest | Hand |
|---|---|---|---|---|
| WE |71.815/126/9 → 71.902/126/9|74.97 → 75.04|79.09 → 79.07|68.15 unchanged (8)|
| SP |65.786/99/28 → 65.826/100/28|68.57 → 68.62|71.31 → 71.49|67.16 → 68.41 (2)|

S31 paired bootstrap intervals on change (pp): WE −0.005 to +0.158,
SP −0.024 to +0.124. Three separate manual R3 replays unchanged.
After band_gate combined WE3, S31 75.22 → 75.29 (38 hits); after
sp_shadow combined SP3, 69.04 → 69.09 (35 → 34 hits). No promotion.

## Do examples clustered to one side distort the local vote?

sector_vote.py (private harness). Of the 33 unflagged S31 R3 errors over
30°, 11/20 WE and 8/13 SP had at least one earlier example with R2
within 40 panel pixels and direction within 30° of the reveal. Nine WE
and four SP had neighbors but none aligned. One SP had no neighbor.
These counts are retrospective, not selection features.

Insert the observed parent center among prior parent centers. For each
of 128 rays credit the first neighbor whose perpendicular bisector is
reached within 80 px. Compare angular vs sector area weights, direct
vote vs difference from a 40 px Gaussian, gains .25 and .75, keeping
travel and radius. Select by S30S2/PL/Playoffs mean per profile.
Mixed includes development and earliest split leave-one-out.

| Phase | Option | Mixed IoU % / ≥80 / <30 before → after | S31 mean % | Hand mean % |
|---|---:|---|---|---|
| WE3 |1|71.815/126/9 → 71.812/123/9|74.97 → 75.09|68.15 → 68.01|
| SP3 |3|65.79/99/28 → 65.78/95/25|68.57 → 68.74|67.16 → 66.73|
| WE4 |7|46.26/30/96 → 46.26/35/97|47.91 → 47.68|44.80 → 44.97|
| SP4 |3|54.14/56/65 → 54.43/60/62|55.41 → 55.96|56.77 → 58.67|
| WE5 |3|43.95/17/82 → 44.06/21/81|48.26 → 48.61|49.29 → 48.70|
| SP5 |2|45.92/30/84 → 45.89/32/82|48.31 → 48.04|47.88 → 43.92|

Only one of 33 returned within 30°. Reject both R3 changes.
SP4 option 3 (angular difference ×.25) is a shadow only. S31 80
games: 12 → 15 hits, 14 severe unchanged. Paired row bootstrap
95% interval +0.023 to +1.076 pp, exploratory given repeated tests.
Mean improved in 16/16 perturbed replays, hits non-decreasing in 14,
severe non-increasing in 16 (center SD 2, radius SD 1). Two hand
games; two separate manual replays mixed, 11.66 → 11.93 and
52.87 → 52.41. Use shadow_sp4 with measured R2/R3 before future
reveals, not as the primary call. No production change.

## Do terrain barriers separate useful neighbors?

terrain_cut.py, private harness. Cut: discount historical parent centers
across marked terrain (15 interior samples, skip if either end marked),
with or without incoming-direction matching. Path: compare eight terrain
samples on parallel rays from the two centers along the historical or
predicted heading, testing both signs. Use 35 or 70 px Gaussian widths.
Pick by S30S2/PL/Playoffs mean per method and phase. Mixed includes
development and S30S1 leave-one-out.

| Phase | Mixed reference / cut / path IoU % | S31 reference / cut / path |
|---|---|---|
| WE3 |71.82 / 71.78 / 71.80|74.97 / 74.97 / 74.83|
| SP3 |65.79 / 65.82 / 65.70|68.57 / 68.51 / 68.46|
| WE4 |46.26 / 46.25 / 46.32|47.91 / 47.90 / 47.92|
| SP4 |54.14 / 54.17 / 54.21|55.41 / 55.45 / 55.52|
| WE5 |43.95 / 43.92 / 43.96|48.26 / 48.29 / 48.25|
| SP5 |45.92 / 46.12 / 45.93|48.31 / 48.34 / 48.31|

Only 2/79 WE and 1/80 SP S31 R3 queries had both discounted and
undiscounted neighbors within 40 px. Cut lost one mixed R3 hit on
each map. SP5 cut gained two mixed hits but only +0.030 pp on S31
vs +0.194 with a deliberately misregistered 270° mask. SP4 path added
a severe miss on mixed and lost 1.89 pp on two hand games. No promotion;
these results concern the neighbor weights, not terrain in general.

## Can approach break a tie between opposing pulls?

approach_contrast.py: nearest historical parent within 80 px, second
candidate pointing over 90° away and under 40 px farther. Preserve
travel and radius. Compare nearest with choosing by incoming cosine
and with learning preference from leave-one-out historical contrasts.
Swap the incoming descriptors as a control. Mixed includes development
and S30S1 leave-one-out; ties here are approximate, not exact.

| R3 conflict cases | Research | Nearest | Approach | Learned pick | Soft turn | Swapped soft |
|---|---:|---:|---:|---:|---:|---:|
| WE 129 |66.10|58.50|52.68|59.93|65.73|65.71|
| SP 68 |63.19|54.57|43.51|51.94|62.57|62.00|

On disagreements approach won 21/61 WE and 8/29 SP. Even with
distance differences under 10 px it won just 13/22 and 2/5. Across
all matches the soft correction reduced WE3 71.82 → 71.66 and SP3
65.79 → 65.64. WE4 added three severe misses; SP4 lost a hit; WE5
lost a S31 hit; SP5 mixed mean fell. Reject.

Exploratory SP5 follow-up after inspecting results: nearest alone
raised mixed hits 30 → 34 but severe misses 84 → 88. After exploring
distance caps, angle gates and blend strengths, bisect the reference
and nearest headings only when separated by more than 90°. Keep the
reference for tied nearest distances or undefined bisectors.

| SP5 mean / hits / severe | Reference | >30° | >60° | >90° |
|---|---|---|---|---|
| Mixed 284 |45.92/30/84|46.93/32/78|46.80/32/79|46.93/31/77|
| S31 80 |48.31/8/18|48.39/8/17|48.79/8/17|48.68/8/17|
| Latest 16 |52.08/2/2|52.74/2/3|53.40/2/3|53.47/2/2|

90° S31 paired bootstrap change −0.49 to +1.51 pp (95%). Mean won
28/32 noisy replays (center SD 2 px, radius SD 1); hits non-decreasing
32/32, severe non-increasing 31/32. Lone hand example unchanged.
Use shadow_sp5 for future comparisons only. Not blind or promoted.

## Are we missing because the map frames disagree?

frame_shift.py rechecks the stored pilot alignment (eight landmarks per
map, max 1 px). Separate spot check: first and last sorted Public S31S2
exports per map versus two supplied HUDs per map, using the 2048 map
region scaled to 1355 and edge correlation at the same landmarks.
After accounting for each recorded crop left (602 or 603), offsets
were −1 px horizontally and −1 or 0 vertically. Not a corpus-wide
calibration. No coordinate corrections applied to saved forecasts.

Translate both measured inputs by (+1,+0.5) and undo on output;
also test opposite and double offsets. S31 overlap % below. Last
column substitutes revealed radius only, a diagnostic not a forecast.

| Phase | Reference | +offset | −offset | Max center shift (+offset, px) | Known radius |
|---|---:|---:|---:|---:|---:|
| WE3 |74.966|75.006|74.863|2.43|74.986|
| SP3 |68.569|68.507|68.683|12.56|68.599|
| WE4 |47.913|48.146|47.681|3.20|47.910|
| SP4 |55.411|55.473|55.346|6.30|55.417|
| WE5 |48.255|48.238|48.215|1.55|48.314|
| SP5 |48.314|48.122|48.474|2.82|48.320|

Averaging center plus four axial offsets of 2 px lost one R3 hit on
each map. SP3 max shift remained 11.19 px. The largest shift did not
switch grid resolutions. A different SP3 call crossed the threshold
of two reachable historical destinations. destination_fade.py ramps the
vote from zero as the second destination moves inside reach. Widths
2/5/10 px explored after seeing S31. At 10 px, mixed mean 65.786 →
65.840 on 284, S31 68.569 → 68.647 on 80, latest 71.309 → 71.204 on
16. No net hits or severe count changes. Two hand and two separate
manual SP3 cases unchanged. No promotion.

## What did the latest public batch buy us?

fresh_local.py, private replay. Use the 10 hand R3 cases plus three
separately scored manual matches. Hold out the query when adding other
hand triples. Reuse only measured observations for each target, including
R4 replay labels; no R5 imputation. Pending calls excluded. No change
to the original blind ledger. Weights 1 or 4 within 40 or 80 panel px,
tapering to zero, applied to the change in local heading. One WE R3 pair
within 80 px and none on SP. At 40 px ×4 WE hand LOO 67.73 → 68.27
on nine calls, 2 → 3 hits. None of the three later R3 replays changed
from adding the earlier hand triples. Adding all fresh triples back to
older games is retrospective only: 40 px ×4 mixed WE 71.82 → 71.87
(126 → 125 hits), SP 65.79 → 65.74. No local override.

Forward ablation: withhold the latest eligible public split, then refit
the research pipeline including it. Same tournament pool. Whole paths
with mixed source aliases excluded unless all sources eligible. Near
input pairs can represent distinct paths; verify split and exact path
disjointness, not just center proximity. Means are next-circle IoU %.

| Phase | S31S1: add S30S2 | S31S2: add S31S1 | Hand: add S31S2 |
|---|---:|---:|---:|
| WE3 |69.54 → 73.57|78.88 → 79.09|66.79 → 67.73|
| SP3 |65.10 → 67.88|68.76 → 71.31|69.01 → 70.09|
| WE4 |41.78 → 46.59|49.03 → 51.81|50.07 → 48.73|
| SP4 |49.45 → 56.79|52.96 → 49.88|43.70 → 44.52|
| WE5 |47.23 → 50.35|42.49 → 42.07|49.46 → 49.29|
| SP5 |43.53 → 47.37|50.61 → 52.08|46.02 → 47.88|

Test sizes WE 59/20/9 (hand R5 6), SP 64/16/4 (hand R5 1).
R3 hits WE 21 → 25, 9 → 13, 3 → 2; SP 22 → 27, 6 → 7,
1 → 1. WE S31S1 severe 1 → 2. This measures the contribution of
history already in the research baseline, not a gain over that model
or proof that newer games deserve more weight than older ones.

## Newer or just more? Match the parent location first

matched_split.py: for each eligible training pool, match latest public
paths one-to-one with older public paths by minimum total parent distance
after maximizing matches within 40 px. Use only the observed parent
coordinates for pairing. Keep unmatched examples and tournament training
fixed. Drop either the newer or older member of every pair and refit.
The full research model retains both and has more examples. Matched
counts are per test split; the two trials reuse some history.

| S31 mean IoU % | Pairs S1 / S2 | Keep older | Keep newer | Keep all |
|---|---:|---:|---:|---:|
| WE3 |45 / 47|74.73|74.79|74.97|
| SP3 |28 / 46|68.97|69.17|68.57|
| WE4 |52 / 57|44.57|47.57|47.91|
| SP4 |31 / 47|54.65|56.34|55.41|
| WE5 |46 / 47|47.75|45.94|48.26|
| SP5 |30 / 42|48.27|46.92|48.31|

R3 matched newer vs older added three hits and one severe miss per map.
SP3 averaging both fits reached 69.18 but fell from 70.09 to 67.50
across four hand replays. No universal recency rule.

SP4 follow-up: apply the sector vote to the newer fit. S31 80 cases
55.41 → 56.76 (12 → 15 hits, 14 → 12 severe), latest 16 49.88 →
51.62, four hand 44.52 → 46.19. Paired bootstrap change −0.46 to
+3.27 pp (95%); mean won 32/32 noisy repeats, hits non-decreasing
30/32, severe non-increasing 32/32. But on 74 S30 tournament games
with only public history 57.90 → 56.19 and severe 14 → 17. Mixed
284 including early single-pool cases (no pruning) and development:
54.14/56/65 → 54.19/57/63, behind sector alone at 54.43/60/62.
Keep sector alone for prospective comparison. No production change.

## Can earlier matches identify misleading examples?

pull_value.py, private replay. Predict each training move from neighboring
examples excluding itself. Remove each contributor in turn and measure
the lost overlap in a fixed-radius local proxy. Use the resulting gains
to reweight a local heading correction. Choose negative-only or signed
weighting and width 25 or 55 px on S30S2/PL/Playoffs independently.
Mixed includes development and S30S1 leave-one-out. No matches removed
from the archive. Hand includes scored manual replays, not blind gains.

| Target | Mixed mean % / ≥80 / <30 before → after | S31 mean % | Hand mean % |
|---|---|---|---|
| WE3 |71.82/126/9 → 71.83/125/9|74.97 → 74.93|67.73 → 67.89|
| SP3 |65.79/99/28 → 65.78/99/29|68.57 → 68.43|70.09 → 69.95|
| WE4 |46.26/30/96 → 46.26/30/93|47.91 → 47.95|48.73 → 48.74|
| SP4 |54.14/56/65 → 54.06/56/65|55.41 → 55.42|44.52 → 44.31|
| WE5 |43.95/17/82 → 44.03/20/81|48.26 → 48.22|49.29 → 48.87|
| SP5 |45.92/30/84 → 45.86/29/84|48.31 → 48.08|47.88 unchanged|

S31 R3 loses one hit on each map. At 25 px width, among contributions
with kernel weight above .25, examples with negative prior value hurt
44.8% WE / 48.4% SP of later proxy predictions versus 42.8% / 42.3%
for other examples. Removing all negative-value examples lowered SP3
proxy mean from 63.32 to 62.20. These are correlated contributions,
not independent games. No production change.

Directional follow-up weights gains by the bearing from the contributor
to historical queries and projects them onto the new query bearing.
S31 WE3 74.97 → 74.98 (38 hits unchanged); SP3 68.57 → 68.61
(34 → 32 hits). Mixed WE3 slipped to 71.80. Reject both.

## Contact, predicted turn and the fixed origin

contact_turn.py (private replay) estimates travel from historical median
movement as a fraction of available room. Match clearance class (signed
gap <=2 px vs wider), weight historical turns by proximity to the
forecast turn, optionally also weight by the angle between map center
→ older measured center and the incoming pull (30° bandwidth). Only
historical examples use actual outgoing angles. The R3 radial vector
starts at (677.5,677.5) in panel pixels. R4/R5 keep that same origin
but use the latest measured pair, not a recursive prediction.

WE3 unrestricted development-selected turn setting plus radial weighting
raises mixed mean 71.82 → 72.00 but severe misses rise 9 → 15 and
hand mean falls 67.73 → 66.06. Reject.

Exploratory guard: only close pairs with predicted travel above 65%
for R3 or 45% later; quarter blend, 20° R3 or 45° later. Mean IoU %,
reference → guarded → guarded with extra origin weighting:

| Profile | Mixed archive | S31 | Hand |
|---|---|---|---|
| WE3 |71.82 → 71.89 → 71.89|74.97 → 74.99 → 74.97|67.73 → 67.81 → 67.79 (9)|
| SP3 |65.79 → 65.75 → 65.75|68.57 → 68.52 → 68.54|70.09 → 70.43 → 70.43 (4)|
| WE4 |46.26 → 46.23 → 46.23|47.91 → 47.96 → 48.00|48.73 unchanged (9)|
| SP4 |54.14 → 54.18 → 54.16|55.41 → 55.58 → 55.58|44.52 → 44.66 → 44.67 (4)|
| WE5 |43.95 → 44.10 → 44.07|48.26 → 48.55 → 48.52|49.29 → 49.69 → 49.91 (6)|
| SP5 |45.92 → 45.92 → 45.94|48.31 → 48.29 → 48.29|47.88 → 51.69 → 51.77 (1)|

Paired S31 bootstrap (5000 resamples) includes zero for both R3
variants on both maps. WE5 guard without extra radial weighting:
+0.30 pp [0.07,0.60], 7 hits and 20 severe unchanged, +0.11 pp
average across eight input perturbations (2 px center, 1 px radius
standard deviation). Exploratory intervals ignore repeated selection.
Not blind. Keep WE5 for prospective comparison only. No live change.

## R3 forward or backward: error accounting

axis_quantile.py in private replay. Negative projection of the R2→R3
step onto R1→R2 means backward; zero counts as forward. Mixed archive
includes development rows, not a blind test. Confusion counts for the
pinned forecast, and mean IoU split by correctness of this binary sign:

| Map | Correct forward | False reversal | Missed reversal | Correct reversal | Right sign | Wrong sign | Wrong sign among <30% |
|---|---:|---:|---:|---:|---:|---:|---:|
| WE |185|25|33|63|77.44|47.77|9/9|
| SP |218|12|20|34|70.07|32.02|18/28|

On S31 the imbalance flips: 13 false reversals and 8 missed reversals.
These are retrospective labels, not an alert available before the reveal.
The sign alone ignores lateral error, especially on SP.

Keep lateral travel fixed; estimate forward travel from the weighted
median of past moves in the query frame, shrinking to the reference
with three units of prior weight. Choose by S30S2/PL/Playoffs mean:
both choose 40 px spatial width, 0.3 lateral width in units of available
travel, only on sign conflict. Mixed sign errors remain 58 WE / 32 SP.
WE mixed 71.82 → 71.40; S31 74.97 → 74.25; hand 67.73 → 65.43 (9).
SP mixed 65.786 → 65.787; S31 68.569 → 68.575; hand 70.09 → 69.96 (4).
Reject. Keep the observed pair as inputs; do not hard-code reversal bias.

## R3 lateral error: side vs distance

lateral_risk.py (private replay). Relative to the R1→R2 axis, substitute
one revealed component into the reference, keep predicted radius and
project back inside R2 if necessary (this can rescale both components).
These are hindsight diagnostics, not predictions or additive gains.

| Mixed archive | Reference | Forward component | Lateral component | Lateral sign only | Lateral magnitude only |
|---|---:|---:|---:|---:|---:|
| WE 306 |71.82|80.68|82.57|75.61|76.64|
| SP 284 |65.79|74.53|81.54|71.09|73.75|

Pre-reveal experiment: shrink lateral distance by opposing historical
travel divided by total absolute lateral travel plus 0.5. Weight moves
by R2 proximity. Also try subtracting support before shrinking (floor
zero). Select width 35/75 px and strength half/full separately per map
and rule on S30S2/PL/Playoffs; keep forward component unchanged.

| R3 mean / ≥80 / <30 | Reference | All opposition | Excess opposition |
|---|---|---|---|
| WE mixed |71.82/126/9|71.65/123/7|71.76/126/9|
| SP mixed |65.79/99/28|65.80/94/27|65.75/96/28|
| WE S31 |74.97/38/2|74.69/38/2|74.89/38/2|
| SP S31 |68.57/34/8|68.47/31/8|68.27/32/8|
| WE hand 9 |67.73/2/1|67.42/4/1|67.74/2/1|
| SP hand 4 |70.09/1/0|69.08/1/0|70.09/1/0|

Reject both: all opposition trades eight archive hits for three fewer
severe misses; excess opposition loses four hits with no net severe
reduction. Test whether lateral distance is underestimated conditional
on available forward travel instead of always shrinking it.

## Expanding sideways into available room

lateral_room.py fixes forward travel and adds 15% or 40% of the
smaller of current lateral length and unused lateral room. Select on
S30S2/PL/Playoffs separately with no gate, incoming gap ≤2 px, or
that gap plus positive historical side support. No recursive inputs.

| Phase | Hand mean % | S31 mean % | Mixed mean % | Mixed ≥80 / <30 |
|---|---|---|---|---|
| WE3 |67.73 → 67.88|74.97 → 74.76|71.82 → 71.86|126/9 → 128/12|
| SP3 |70.09 → 70.47|68.57 → 68.49|65.79 → 65.76|99/28 → 98/28|
| WE4 |48.73 → 49.38|47.91 → 47.95|46.26 → 46.37|30/96 → 32/98|
| SP4 |44.52 → 44.63|55.41 → 55.81|54.14 → 54.21|56/65 → 60/64|
| WE5 |49.29 → 49.55|48.26 → 48.26|43.95 → 43.92|17/82 → 17/82|
| SP5 |47.88 → 53.11|48.31 → 47.86|45.92 → 45.81|30/84 → 32/83|

Hand WE 9/9/6, SP 4/4/1: all six improve there but only SP4
survives archive and S31 checks without a hit or severe regression.
Among close R1/R2 pairs, R3 moved further on the predicted side only
49.4% WE and 43.5% SP, despite larger absolute lateral moves on average.

SP4 ungated 15% after sector_vote #3: mixed 54.48/59/62, S31
56.34/14/14, hand 45.55/1/2. Sector alone: 54.43/60/62, 55.96/15/14,
45.42/1/2. Versus reference the combination gained 0.93 pp S31
(paired 5000-draw bootstrap 0.28 to 1.63 pp, exploratory, no selection
adjustment), positive in both splits and all eight noise replicas
(2 px center, 1 px radius SD; mean +0.97 pp). One fewer hit than
sector alone, so keep both for blind comparison. No live change.

## Learning which past moves transfer

44 WE and 29 SP unordered match pairs have both R1 and R2 centers
within 20 panel px of their counterparts. Median R3 separation is
23.9 and 38.2 px respectively (max 139.0 and 182.9). Pairs share games.

transfer_overlap.py trains ridge on historical pairs within 150 px of
each other at the parent. Target: equal-radius overlap after transferring
normalized motion. Compare a spatial vote to the same vote including
approach, separation and orientation features. Add a fraction of their
difference to the pinned call. Select temperature and fraction only on
S30S2/PL/Playoffs. Mixed archive includes development, not blind.

| Mean IoU % | Hand | S31 | Mixed |
|---|---|---|---|
| WE3 |67.73 → 67.73|74.97 → 75.03|71.82 → 71.81|
| SP3 |70.09 → 70.50|68.57 → 68.69|65.79 → 65.75|
| WE4 |48.73 → 48.87|47.91 → 47.99|46.26 → 46.24|
| SP4 |44.52 → 44.98|55.41 → 55.62|54.14 → 54.16|
| WE5 |49.29 → 47.72|48.26 → 48.43|43.95 → 44.02|
| SP5 |47.88 → 49.91|48.31 → 47.74|45.92 → 45.77|

R3 lost two S31 hits per map. Exploratory alternative: only apply
one quarter of the difference between the two top-ranked moves
(temperature .15). Top choice changed in 4/79 WE and 12/80 SP on S31.
Hand WE 69.50 (9) and SP 71.17 (4); S31 WE 75.27 and SP 68.77;
mixed WE 71.72 and SP 65.51. Neither R3 method passes. SP4 mixed
hits 56 → 58 and severe 65 → 63 but gain only .015 pp. No live change.

## Do the conflicting inputs come from bad circle fits?

input_pair_audit.py takes a local Downloads root. Rechecked all 124
unique captures in the 73 pairs above against snapshot SHA-256.
On each of 372 R1–3 outlines, sample 720 rays ±10 raw px around
the recorded radius. Check near-stroke support on ≥95% of rays and
estimate center/radius corrections by trimmed first-harmonic fit to
white-stroke midpoints. The initial 540 usable-ray check flagged 533
on one WE outline with overlapping ink. Require ≥360 usable rays plus
the near-stroke check; minimum retained after trimming was 533 WE,
565 SP. Largest center corrections 0.94/0.96 raw px; radius corrections
0.23/0.21. This confirms local stroke alignment, not metadata accuracy,
independence or identical game inputs. No exclusions or raw uploads.

R3 center separations above 100 panel px: WE 3/44 (0/9 same primary
category); SP 5/29 (3/10 same category). Thus category mixing alone
cannot explain them. Pairs may share matches.

fork_probe.py tests whether previous disagreements should temper a new
forecast. Find historical pairs with both visible centers within 20 or
40 px and R3 displacement vectors differing by >100 px (not absolute
center separation). Use the closest pair midpoint in input space,
ease toward its mean move only on the axis of disagreement, with 50 px
Gaussian falloff. Choose strength .3/.7 and width on S30S2/PL/Playoffs.
Exploratory after catalogue inspection; targets excluded from their
own forecast history. Reject both:

| R3 | Hand | S31 | Mixed | Mixed ≥80 / <30 |
|---|---|---|---|---|
| WE |67.73 → 67.41|74.97 → 74.92|71.82 → 71.77|126/9 → 126/9|
| SP |70.09 → 70.00|68.57 → 67.01|65.79 → 65.37|99/28 → 93/27|

## Position along the axis of competing moves

branch_axis.py uses historical pairs within 100 panel px at the current
center with displacement differences exceeding 1.4 times mean travel.
Project current center relative to their midpoint onto the difference
axis. Select the corresponding move, optionally reversing the mapping
when historical parent ordering disagrees. Weight the shift along that
axis by proximity and separation. Choose 25/50 px, ordering and .25/.75
strength on S30S2/PL/Playoffs per profile. No target used in its own
prediction. Mixed includes development. Mean circle IoU %, counts:

| Target | Hand | S31 | Mixed | Mixed ≥80 / <30 |
|---|---|---|---|---|
| WE3 |67.73 → 67.08|74.97 → 74.83|71.82 → 71.75|126/9 → 121/7|
| SP3 |70.09 → 68.19|68.57 → 67.61|65.79 → 65.61|99/28 → 95/25|
| WE4 |48.73 → 51.27|47.91 → 48.05|46.26 → 46.53|30/96 → 34/93|
| SP4 |44.52 → 45.03|55.41 → 55.99|54.14 → 54.56|56/65 → 60/61|
| WE5 |49.29 → 47.27|48.26 → 47.65|43.95 → 44.25|17/82 → 15/76|
| SP5 |47.88 unchanged|48.31 → 48.56|45.92 → 46.08|30/84 → 30/83|

Reject R3 and R5. WE4 S31 split 2 regresses 51.81 → 50.56.
SP4 option 5 (50 px, direct, .25) after sector and lateral expansion
reaches mixed 54.80/61/60, S31 56.80/15/13, hand 45.38/1/2.
Prior combination 54.48/59/62, 56.34/14/14 and 45.55/1/2.
S31 gain vs pinned control +1.39 pp (paired row bootstrap 5000 draws
+0.27 to +2.48); incremental gain vs prior combination +0.47 pp
(-0.50 to +1.38). Both positive in eight noisy input runs (2 px center,
1 px radius SD). Exploratory intervals ignore repeated testing. Retain
shadow_sp4 for prospective comparison; no live change.

## R3 option coverage vs selection

r3_pool.py compares the pinned research forecast, two map-specific
shadows, grid retrained on eligible history, and top-donor switch.
diverse_pool.py instead adds up to four historical moves from R2 centers
within 120 px, nearest first, each at least .45 available travel units
away from previous normalized moves. Pad with primary. No R3 reveal
enters proposal generation. Both use a local expected overlap vote with
distance penalty from primary, tuning width and penalty on S30S2 and
tournaments. Mixed includes development and earliest leave-one-out.

**Best of five requires the answer.** The last two columns are option
coverage diagnostics, not predictions. Mean IoU percentages:

| Sample | Primary | Model vote | Diverse vote | Best model | Best diverse |
|---|---:|---:|---:|---:|---:|
| WE hand 9 |67.73|69.54|63.17|70.00|85.22|
| SP hand 4 |70.09|70.77|57.86|74.51|70.09|
| WE S31 79 |74.97|74.55|75.25|77.23|81.90|
| SP S31 80 |68.57|68.14|68.57|70.45|80.23|
| WE mixed 306 |71.82|71.58|71.39|73.23|79.54|
| SP mixed 284 |65.79|65.74|65.66|67.28|75.30|

Model options leave 36/37 severe archive misses even in hindsight;
diverse options leave six. Limiting diverse donors to 40/80 px gives
best WE mixed 74.65/78.48 and SP 68.32/73.30. The first alternative
alone plus primary gives 75.57/71.97 WE/SP. The selected diverse vote
instead raises severe counts to 12/29. Reject both votes. A narrower
25 px model vote on WE improved mixed 71.95 and S31 75.53, but lost
one S31 hit and was not the development winner. No production change.

## R3: separate the switch decision from ranking alternatives

paired_gain.py rebuilds a compact outward primary and diverse proposals
in five folds within each eligible bank. Fit ridge to IoU gain over
primary using movement, map-relative projections, donor distance,
incoming clearance and local agreement. Compare a separate ridge on
pairwise differences between valid alternatives. The compact training
proxy differs from the S31 research primary. Choose switch threshold
(0/.05) and correction fraction (.35/1) on S30S2/PL/Playoffs using
the gain model; compare both rankers with the same switch gate.

| Mixed R3, mean / ≥80 / <30 | Reference | Gain only | Separate ranking mean |
|---|---|---|---|
| WE 306 |71.82/126/9|71.61/126/9|71.79|
| SP 284 |65.79/99/28|65.80/100/28|65.77|

Neither selected policy changes any of 159 S31 or 13 hand calls.
Gain-only improves 3 and worsens 7 WE archive matches, improving
one SP match. No severe rescues. Switching at zero with full weight
instead improves two WE S31 calls (74.97 → 75.78) but loses on WE
hand (67.73 → 66.69) and mixed (71.82 → 70.46).

Forced top alternative where available (diagnostic): gain-only rescues
3 WE and 4 SP severe misses, pairwise 3 and 7. That is at most 10 of
31 available rescues for either ranker, even before the switch gate.
Forced pairwise means drop to 54.32 WE and 47.65 SP. Reject both.
This is a ranking limitation, not only an overly conservative gate.

## Relative playable terrain in the R3 selector

terrain_gain.py passes the previous paired_gain replay an augmented
feature extractor, retaining the same proposal bank and folds. Compare
each candidate to primary on 32 bearings × six equal-area radial bands:
valid and non-mountain area, angular variability, inner and forward
coverage, clear sectors and clearance. These masks are proxies only.
Rechecked identical primary scores on S31 and hand with and without
these features. Choose switch settings on older development splits.

| Mixed archive | Primary | Previous selector | Terrain selector |
|---|---|---|---|
| WE 306 |71.82/126/9|71.61/126/9|71.73/125/9|
| SP 284 |65.79/99/28|65.80/100/28|66.02/100/28|

WE selected .05 threshold and .35 blend; no S31 or hand changes.
SP selected zero threshold and full replacement. Its one S31 change
was in split 1 and reduced S31 68.57 → 67.90, severe 8 → 9. Same
setting without terrain made no S31 changes. None on four SP hand
games either. Forced pairwise alternative rescued 12/31 possible
severe misses vs 10/31 previously but lowered mean to 55.39 WE and
48.58 SP. Reject. No production change.

## Minimum adjustment to contain a historical later ring

lens_projection.py projects the reference center into the intersection
of the disk allowed by the observed parent and the disk required to
contain a historical R4 or R5. Ignore disjoint disks. Average corrections
by parent proximity and shrink toward zero. All four development cohorts
selected the nearest later round, 30 px width and quarter blend among
positive corrections on S30S2/PL/Playoffs. Mixed includes development.
R5 has no later measured circle in these paths; no endpoint substitution.

| Mean IoU % | Hand | S31 | Mixed | Mixed ≥80 / <30 |
|---|---|---|---|---|
| WE3 |67.73 → 67.43|74.97 → 74.74|71.82 → 71.77|126/9 → 126/8|
| SP3 |70.09 → 68.74|68.57 → 68.25|65.79 → 65.67|99/28 → 99/27|
| WE4 |48.73 → 49.66|47.91 → 47.66|46.26 → 46.02|30/96 → 28/93|
| SP4 |44.52 → 43.79|55.41 → 55.07|54.14 → 53.76|56/65 → 58/63|

Exploratory negative quarter correction: S31 R3 WE 75.14, SP 68.68,
but WE loses mixed mean and SP loses one mixed hit. No promotion.

Hindsight diagnostic only, using the query's true later center and
radius with full projection. Matching verified by IDs and visible pairs.
On S31, R3 with true R4 reaches 84.27 WE / 78.52 SP; with true R5
79.13 / 73.54. R4 with true R5 reaches 70.66 / 72.14. These results
cannot be used as forecasts and are not bounds on other methods.

## Estimate the R5 region before R3 or R4

region_first.py uses only the measured pair plus historical paths.
Weight normalized displacements to measured R5 by parent proximity,
incoming direction and travel. Find the densest group of displacements,
then project the primary toward the closest center that can contain
that predicted R5. This is not an R6 endpoint. Select 35/75 px width
and .35/full blend per map and target on S30S2, PL and Playoffs.

| Mean IoU % | Hand | S31 | Mixed | Mixed ≥80 / <30 |
|---|---|---|---|---|
| WE3 |67.73 unchanged|74.97 → 74.94|71.82 → 71.69|126/9 → 124/9|
| SP3 |70.09 → 70.34|68.57 → 68.55|65.79 → 65.90|99/28 → 99/29|
| WE4 |48.73 → 50.94|47.91 → 47.94|46.26 → 46.29|30/96 → 29/95|
| SP4 |44.52 → 39.07|55.41 → 52.79|54.14 → 52.95|56/65 → 50/63|

S31 R5 median center error using R1/R2 and 35 px width: WE 65.0 px,
SP 59.2 px vs 82.7/74.7 using the research R3 center as a proxy.
Within 60 px: 35/79 and 40/80. Region accuracy is not R3 overlap.

Exploratory SP3: if the two regions agree within 30 px, project the
combined chord shadow toward the narrow estimate. Full projection
raises hand 74.51 → 78.77 entirely from one of four matches. S31
69.04 → 68.96 (7 changes in 80), mixed 66.14 → 66.14 with 102 → 99
hits. The .35 blend reaches 76.00 hand, 69.02 S31 and 66.26 mixed.
Eight noise trials (2 px center, 1 px radius SD) show positive S31
mean deltas in 2/8 full and 3/8 partial runs vs chord alone. Reject.
No new blind cases or live changes.

## R3 destinations: contact intersections and fixed centers

contact_locus.py, private replay. No exact R3 center repeats within
either map. At ≤10 panel px separation there are 143 WE and 130 SP
unordered pairs (not independent). For tight incoming pairs and
predicted travel over 60% of available room, intersect the current and
historical contact circles for R3 centers. Weight the intersection
nearest the historical R3 by distance to that R3 and to the forecast.
Compare requiring another historical destination within 15 px.
Separately rank historical R3 centers inside reach plus 2 px rounding
tolerance by distance to the forecast, parent similarity, or both.
Clip to reach before blending. Choose variants on S30S2/PL/Playoffs.

| R3 mean % | Reference | Intersections | Repeat required | Fixed location |
|---|---:|---:|---:|---:|
| WE hand 9 |67.73|68.00|67.95|67.49|
| SP hand 4 |70.09|70.09|70.09|62.30|
| WE S31 79 |74.97|74.46|74.46|74.48|
| SP S31 80 |68.57|68.42|68.53|68.53|
| WE mixed 306 |71.82|71.68|71.71|71.84|
| SP mixed 284 |65.79|65.66|65.75|65.68|

Fixed location trades 3 archive hits for 4 fewer severe misses across
maps. All three approaches lose S31 mean on both maps. Reject.

Hindsight only: 6/9 WE and 11/28 SP severe calls had a reachable
historical center within 15 px of the reveal. Add the reachable center
nearest the **reveal** to the diverse movement pool and score the best
option afterward. Mixed WE 79.54 → 85.40; SP 75.30 → 81.76. Severe
misses remaining: 0 WE and 2 SP. Neither the location lookup nor the
best-option selection in this diagnostic is available before reveal.
No live change.

## R3: independent support from destinations and movements

distinct_support.py builds all reachable R3 centers and the diverse
motion options **before** scoring. Rank by joint support from nearby
historical destinations and transferred moves, penalizing distance from
primary. Remove same-match products to require distinct support.
Unrestricted development choices on WE raised severe misses 9 → 12
with distinct support; SP hand fell 70.09 → 67.18. Reject.

Exploratory bounded version: 15 px bandwidth, move one quarter toward
the winner only within 40 px. support_shadow.py adds this correction
to the earlier map shadow and enforces containment. Older WE fits
cross-fit inside eligible banks. Primary → combined distinct support,
mean IoU % / ≥80 hits / <30 severe:

| R3 | Primary | Combined |
|---|---|---|
| WE hand 9 |67.73/2/1|69.44/4/1|
| WE S31 split 2, 20 |79.09/13/0|80.07/12/0|
| WE S31 79 |74.97/38/2|75.47/37/2|
| WE mixed 306 |71.82/126/9|72.03/128/9|
| SP hand 4 |70.09/1/0|74.91/2/0|
| SP S31 split 2, 16 |71.31/7/1|72.20/7/1|
| SP S31 80 |68.57/34/8|69.15/36/8|
| SP mixed 284 |65.79/99/28|66.19/104/27|

On WE latest 20 the prior shadow scored 79.59/13/0. Combined beat it
in 8/8 noise trials (2 px center, 1 px radius SD) but averaged 79.84
and reached 80 in only two. Paired bootstrap incremental gain interval
−0.48 to +1.52 pp (5000 draws); full S31 intervals include zero on
both maps. SP latest beat the earlier shadow in only 1/8 noisy trials.
Repeated retrospective exploration, not blind validation. Keep primary
unchanged. blind() returns primary, previous, bounded allowing same
match, bounded distinct, in that order.
