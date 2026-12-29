# Selection 20 · autonomous R5 selection

Research only. Window: Dec 28, 2026 21:39:42 to Dec 29 05:39:42 UTC at
the latest. No edits to deployed predictors, prior models or scores.

### Run report · historical data only

**The 20% first-pick milestone is unverified.** No independent fresh
batch qualified. There was no one-shot grade, promotion or change to
the existing models, live application or blind results. The binding
constraint is choosing one R5 center, not finding a good one among 513.

| Historical comparison from measured R1–4 | First ≥.80 IoU | Mean IoU | First ≤20 m | Any three ≤20 m | Hit in 45 |
|---|---:|---:|---:|---:|---:|
| 937 · frozen always-double | 10.99% | .4353 | 27.64% | — | — |
| 937 · compact site + one-step area backups | 15.23% | .5005 | 32.59% | 65.42% | 98.69% |
| 7,083 · grouped direct strict | 14.90% | .4294 | 32.61% | 63.54% | 98.14% |
| 7,083 · grouped near × conditional | 15.05% | .4310 | 33.25% | 63.65% | 98.16% |

Compare rows **within each pair**. Dashes are omitted comparisons,
not misses. “Site” is a research model of ending locations, not the
deployed website. The balanced 45 and the three spots are separate
outputs. [Faxer07's distance convention and data credits](#three-spots-from-ring-2):
20 m after R4 is wider than the roughly 8.88 m allowed for .80 IoU
with equal 50.8 m circles. Both scores matter; they are not interchangeable.

- **937 games, eight splits:** 103 strict hits versus 134–152, averaging
  142.75. On average 82 misses became hits and 42.25 hits became misses:
  +4.24 percentage points (38.6% relative). The same first picks reduced
  average center error from 36.46 to 29.96 nominal meters. At 20 m the
  baseline hit 259 vs 298–311 on each split. Of the 937, 78 were strict hits on
  all eight splits, 127 on some and 732 on none. These are repeated
  measurements of the same games.
- **7,083 games, four grouped splits:** the two-step rule scored
  1,056–1,082 strict hits. 346 games were hits on all four splits,
  1,607 on some and 5,130 on none. Its 26.22% on random splits dropped
  to 15.05% when similar paths stayed together. The gain over direct
  ranking was small and inconsistent. No clean always-double comparison
  on this training history.
- **Decision:** keep separate precision and three-spot scores. A
  [small turn](#hindsight-what-could-a-small-turn-fix) could have fixed
  many near misses in hindsight, but learning the turn rescued only
  4.5 net hits per 7,083 on average and lowered mean IoU. Reject that
  change. Next step: [independently held R5 outcomes](#independent-r5-comparison)
  with a registered comparison before the answers are released.

Closing audit: 356 tests passed. Verified 159 prior result digests and
the linked checkpoint indexes 04–39. Recomputed strict outcomes and
shortlist retention for both highlighted research rules from saved
picks, including grouped distance counts. No new fit or enrollment.
Audit receipt `56714fad49e3814ba53bbbd51a0e191e580131ebce4a16d724c866e93cdee928`.

### Original objective

**Goal:** on independently screened, previously unused games, make one
R5 call from the measured R1–4. At least 20% of all games must reach
disk intersection over union ≥ 0.80 on that first call. Compare against
the frozen [always-double rule](genesis-timing-01.md) on exactly the same
games. Require more hits, a two-sided exact paired McNemar p < .05, and
no decrease in mean IoU. A separate engineering aim is ≥95% of games
retaining a winner in 45 choices. Retention is not first-pick accuracy.

### Development, not confirmation

- Reuse only already graded historical cohorts for discovery. Start
  with [Tilt 01](genesis-arbiter-tilt-01.md) (460 WE),
  [Tilt 02](genesis-arbiter-tilt-02.md) (383 WE), and
  [Finalists](arbiter-finalists-01.md) (339 SP). The 438 Switch matches
  trained the comparator and are excluded. Check keys and joint R1–2
  center proximity, whole games only. Do not access live, reserved,
  blind or quarantined cases.
- Use the same 513 disks: stay plus 64 headings at each of eight
  distances. Learn angle preferences within distances and compare
  their nominees. Challenge pooled vs specialized directions, distance
  predictions and the existing advisers. Diagnose pruning separately.
- Assign games to five deterministic development folds by SHA-256 of
  `Selection20:v1:` plus the original key modulo 5. Search by holding
  out each of folds 0–3 against the other three. Freeze one challenger
  before a single internal check on fold 4. All five folds are spent
  historical data; adaptive search results are optimistic.
- Track changed choices, rescued and lost hits, map splits, overlap,
  distance and angle mistakes. Keep a checkpoint for each experiment.
  Change strategies on plateaus; do not run fresh grades in the loop.

**Fresh validation is pending.** Require independent provenance, alias
and opening checks, a prespecified roster and analysis, and published
forecast digest before grading. No repeated peeks or replacement of
losses. If the only records available are previously evaluated, report
development results and leave the milestone unverified.

### Credit

Historical matches: [BoYanZh / Apex-Ring-Searcher](https://github.com/BoYanZh/Apex-Ring-Searcher/tree/dd02fb44a6306c9415e9cc3e78860b689b0161f6/src/lib/assets);
opening controls: [ichang22](https://github.com/ichang22/Apex-Ring-Prediction).
Earlier reverse geometry inspired by
[Faxer07](https://github.com/Faxer07/Ring-PredictV1-Apex).
Frozen advisers build on [Evidence 513](evidence-513-01.md) and
[Genesis Diverse](genesis-diverse-01.md); see [upstream credits](genesis-motion-01.md#credit-and-sources)
for Placement.gg, Overstat, Apex Legends Status, ALGS, akilatrades,
eastiro and additional screening sources. Only aggregate findings
and verification digests are published.

### First development cycle · not a fresh grade

Archive receipt `eff16d3508c4ddbae5e095afa2bb4c634c6e5f3c0c7eaea85ef896d127ee2ad4`.
The original rankings, source chain and disk IoUs reproduced for 1,182
historical matches. The four search folds contain 234/201/255/247 games;
the 245-game internal check is not part of the following figures.

| First pick | Hits / 937 | WE / 658 | SP / 279 | Mean IoU |
| --- | ---: | ---: | ---: | ---: |
| Frozen always-double | 103 (10.99%) | 60 | 43 | 43.53% |
| Discovery leader, step 19 | 141 (15.05%) | 77 | 64 | 48.15% |

36 specialist fits per fold × 32 distance/adviser combinations produced
904 distinct out-of-fold prediction sequences. Selection favored positive
net wins without mean loss, discounting high disagreement counts and
losses on individual folds or maps. The leader rescued 77, lost 39
and changed 893 picks. Fold hit deltas were +12/+8/+7/+11. The winner
of an adaptive search can be optimistic even when every individual
prediction was scored out of fold. No significance claim.

The leader shares a direction score across distances plus a separate
correction per distance. Each game's training mass is split across its
eligible distances and then across angles using squared positive IoU
excess above .55. Within-distance log scores are normalized to mean
density one before adding the predicted log fraction of winning sites
at that distance. Angle ridge 1, distance ridge 8; no adviser score
blend. The original frozen movement prior remains an input.

- Removing the eight extra geography features reduced hits to 129.
  This is a matched exploratory ablation, not evidence of a game rule.
- The top simple previous-travel cutoff scored 118. For the same .97
  cutoff, turning the forward prediction 90° or 180° scored 67 or 66.
- Six empirical historical-neighborhood rules scored 82–105.
  The best added two hits; the fixed blend tied the comparator.
- No new WE/SP games were identified in the [Placement index](https://placement.gg/data/zones/index.json);
  the metadata hash matched Timing 01. No reused histories count as new.

Search finish SHA-256:
`17d92e2ed5f7552b859ac283ee8a6e4d68f9ccf53cb07a60a10cf02a4acf1857`.

### What actually changed on the 937 discovery games

| Measured final travel / available room | Games | Always-double | Step 19 | Rescued / lost |
|---|---:|---:|---:|---:|
| Exactly zero as recorded | 50 | 18 | 32 | 15 / 1 |
| Above zero, below 25% | 69 | 19 | 35 | 19 / 3 |
| 25% to below 75% | 273 | 2 | 2 | 1 / 1 |
| 75% or more | 545 | 64 | 72 | 42 / 34 |

Actual movement is an after-the-fact breakdown, **not an input**.
Excluding all 50 exact stays (which may include recording artifacts)
still leaves 109 vs 85 hits on 887 games. The 273 medium pulls are
particularly hard: Step 19 called a medium distance only six times in
that subset. A higher mean overlap alone does not solve first place.

The intact angle rule reproduced 141. Removing its inward-related terms
gave 129; removing its extra coordinate and radial-position terms gave
128. Removing its movement-prior feature gave 142. The last difference
is too small to support claims of a better model. Removal groups overlap
and distance inputs stay unchanged.

**45 slots, unchanged first pick.** Original slate 870/937. Forcing
Step 19 first and adding 44 sites by uncovered map-prior mass gave
892. Optimizing a staggered geometric layout with single-site swaps
gave 919 (disk area), **924 (balanced)** and 912 (rim-heavy). Balanced
kept 649/658 WE and 275/279 SP while still scoring 141 first. Forcing
the original first instead, balanced kept 923/937 with 103 first. All
layouts use existing grid IDs. With equal radii, a center separation
≤0.1747555534 R5 radii corresponds to IoU ≥.8; the geometric check
reproduced all grid hit labels. No claim of guaranteed coverage.

**Simple control:** when R3→4 has at most two raw units of slack,
call full travel; otherwise call 12.5%. Aiming away from panel center
scored 49/180 on the tight subset vs 40 for continuing the last heading.
Using outward on all other games, totals were 126 vs 117. With both
R3 and R4 centers perturbed independently by uniform ±1 panel px per
axis, rebuilding the R5 menu at the perturbed R4, these averaged
114.45 vs 109.06 (64 draws, seed 20261228, fixed radii). This is a
sensitivity test, not live screenshot validation or a server rule.

Development-only SHA-256: feature removals
`4f8682e3b3c81e845da795489b1f5736a37fafa9db9c277d7eb58550ac286016`;
packing `d610032e47572d8b398e27cc23003887f277655a85523bb2f54ba8b71ed4a9ea`;
stress `0ff8c3d5b9557dc4bb83d040f8cf61ac8f193b857645dda70d2cc9e89e53061f`.

### Second cycle · combine full fields, not just first picks

**146/937 (15.58%), mean IoU 49.46%, 82 rescues and 39 losses vs
always-double.** This is a development lead, not a new validation.
The four fold deltas were +13/+6/+9/+15. WE 78/658, SP 68/279.
Balanced packing conditioned on this first choice retained 925/937.

We tested 33 empirical angular distributions after [Backchain](genesis-backchain-01.md),
which was inspired by [Faxer07](https://github.com/Faxer07/Ring-PredictV1-Apex).
Each proposed R5 endpoint defines an axis from map center. From training
games estimate the distribution of travel and absolute deviation from
that axis, smoothed by radius from map center. Allow recorded stays and
near-tangent moves separately. Integrate hit mass for each of the same
513 decisions, with soft R3→4 contact weighting. This is a heuristic,
not a claim that the game constructs rings backward. The lead variant
(31, panel midpoint, separate maps, 85 px radial and 1.6-bin angular
smoothing) scored 136. A model using only the first choices of that
variant and Step 19 could at best have hit 184 on this sample, below
the 188 required for 20%, even given the correct choice in hindsight.

Averaging Step 19 scores and the log of variant 31's probabilities
(floor 1e-8) across **all** disks chose neither adviser's leader in
414 games and hit in five games where both leaders missed. Hits by
actual travel were 33 / 35 / 1 / 77 in the four groups above.

**Rejected approaches.** Predicting 25–75% travel as a separate event
improved its probability score (best out-of-fold Brier .184 vs .205
for map only). Yet the best mixture hit only 136 overall and just
1/273 medium moves. Switching to its medium branch with knowledge of
actual band hit 27/273. That is a diagnostic, not a forecast.

We also projected 893 WE and 1,849 SP spent training endpoints from
[Evidence 513](evidence-513-01.md) onto each proposed location, with
same-map opening separation and key checks. This older Placement.gg
source differs in radius schedule and final movement. The best aligned
adjustment reduced 146 to 141. Holding that setting constant and shifting
the training locations 65 px east/west/north/south gave 148/148/146/140;
using R4 instead gave 143. No evidence to adopt the spatial correction.
Credit [Placement.gg](https://placement.gg/rings/) (Overstat, ALS, ALGS),
[akilatrades](https://github.com/akilatrades/apex-algs-model) and
[eastiro](https://github.com/eastiro/apex-ring-lab).

SHA-256: cone `0e63445600a46ff128098296da3f7df55dbedb4c4e51a1379d0d124814dc6751`;
distance diagnosis `5754f022cd4a977804bc2a86034f8aa83193b0eb6600be348a851a393cb14340`;
spatial controls `5a9a76aa0335de3d0c4576d124354e99b79bebba8e927502a869c7c306060ffb`.

### Third cycle · which nearby locations repeat?

The **development-only** best rose to 158/937 (16.86%) with mean
IoU 50.58%. Against the frozen 103: rescued 92, lost 37. Against the
146 blend: rescued 38, lost 26. The fixed 45-site packing retained
922 (98.40%), down three. Movement bins: 35/34/1/88 hits; medium
pulls are still almost entirely missed.

- Comparing each held game's true endpoint with other-fold training
  endpoints from the same map and archive, 108 had a neighbor within
  the 80% hit tolerance. Reflect the held displacement around the
  outward axis through its R4: 66. This is a diagnostic only.
- Prediction: estimate same-map endpoint density on the training folds
  only. At every candidate add half the log ratio of 16 px to 64 px
  Gaussian densities to the equal blend (normalized 1,355 px panel;
  add .35 to each density relative to uniform). Chosen from 20 aligned
  settings; also tried contrasting against rotations and reflections.
  Moving the aligned field east/west/north/south 65 px at fixed settings
  gave 137/125/128/139 hits. Substituting R4 gave 139.
- SP 68→71, WE 78→87 (42→47 and 36→40). Restrict the WE density to
  *only the other* WE cohort and WE returns to 78 (43 and 35).
  Pooling may help because of sample size or source dependence.
  These are not independent replications; no fixed-location claim.
- A separate nested Arbiter fit corrections to 96 training candidates
  per game, then ranked all 513. Six feature families × three losses
  × three penalties did not beat the unmodified 146 (leader: 138).
  Inner coefficients exclude both evaluation folds; the chosen adviser
  recipes themselves were tuned on these discovery games.

Same BoYanZh archive and upstream credits as above. No grade on new
games. SHA-256: Arbiter
`8fb0ee29316224ab961ea9d91d7ae6e5da98277afa3bf3a871ee6b1b1346276e`;
site search `f626b6eef6d30ea2e18a4a5cf2399310001cc71e09dd6e191cd220e58b69e4d2`;
controls `e94d1c16576b4704741b44a22ab20d73ce13cfd8b6ea33cd94a2a57c0ede363b`.

### Fourth cycle · correct left vs right, without moving farther

**163/937 (17.40%) on development**, averaging 50.67% IoU. WE 90/658,
SP 73/279. Compared with 103 always-double hits, 99 were rescued
and 39 lost; fold deltas +19/+9/+13/+19. The 45-site layout retained
922 (98.40%). This result is from adaptive search; **no validation of
20%**. No earlier result is overwritten.

- For the 158-hit selector there was at least one winning direction
  at its selected distance in 409 games. A winning direction was
  within one 5.625° step in 191 cases, two steps in 230. Those are
  hindsight bounds, including the original hits.
- A selector comparing the nine distance leaders had a possible hit
  on 307. Best of 72 learned calibration rules: 154. Training includes
  games with no winning nominee. No support for adding this chooser.
- Instead compare opposite turns of 1, 2, 4 or 7 steps **at the
  selected distance**. Predict half the difference of the two smoothed
  hit utilities (sigmoid with slope parameter 22 around .80) using
  antisymmetric feature differences. Inputs: earlier headings, travel,
  turn size, map, radial direction and R4 location. Ridge 10 after
  scaling; require twice the estimated cost of leaving center.
  Cross-fit both adviser predictions and endpoint density inside each
  training fold. The 163 was selected across 270 configurations.
  The rule changed 71 picks for seven gains and two losses. Mirroring
  its correction gave three gains and three losses. All five net gains
  were on ≥75% moves. Only 1/273 medium pulls was hit.
- Rebuilding the features and all candidate disks with independent
  uniform noise in both axes on each measured R1–4 center (fixed
  radii, 12 draws per width, seeds 281230–281241) yielded average
  hits of 158.5→162.4 at ±.25 px, 158.8→161.8 at ±1 px. This does not
  simulate map recognition failures or archive-to-live distribution shift.
- Separate static-map comparisons used existing obstruction coverage and
  [ALS](https://apexlegendsstatus.com/interactive-map) invalid/end markers,
  with rotations and reflections of training displacements as controls.
  Best aligned setting scored 160; shifting its map layers 65 px
  east/west/north/south yielded 161/156/160/154. No adoption.

SHA-256: surfaces `de22cf58b5045808eaf718baa22e562542a40462e0038f70262e1084faca2e02`;
nine `c260da1a26f9055fbe57d986f2453fc80b59708e3b925790980a53b696602507`;
angular `7977cce923757bed3f304953458bc7f59d838507ee23fb942e37e245da7ecce3`;
stress `d77b1d81c6998223ce32961082e94f6f357d6299a9374ac6fd39c02c4e44fe94`.

### Transfer challenge · previously scored, never fresh

Freeze the current directional rule from the fourth cycle. Refit only
on the 937 discovery games; use out-of-fold nominees for the correction.
Reproduce in reverse row order. Compare always-double, Step 19, equal
blend, local density, turn correction and opposite turn. Keep every
game including uncovered ones. Check keys and joint R1–2 proximity
against discovery and between panels. No refit to transfer outcomes.

- [Short Pull](genesis-shortpull-01.md): 203 repeated historical paths,
  one per accepted group. Credit BoYanZh, registration controls above.
- [Timing](genesis-timing-01.md): 155 anonymous historical games via
  [243002142](https://github.com/243002142/apex-ring-predictor) and
  apex.xiaoshuiguai.cn / ALGS, 42 Placement peer representatives and
  225 Placement stress cases with possible previous R3 exposure.
  Credit Placement.gg, Overstat, ALS, ALGS, akilatrades, eastiro and
  [WintryWind7](https://github.com/WintryWind7/ApexRingLab).
  See linked studies for roster limitations and full attribution.

Historical forecast receipt before regrading:
`1279d6581e22cfdade47476389a08a254a0d126b5d6815835648c587f59de8ef`.

### Transfer results · no consistent improvement

The [published receipt](https://github.com/cody-raves/Ring-Console/commit/35e7491b4ae9a8c9da3334fc2ea18ac327fd0875)
reproduced. Every entry counts. Columns are first-pick hits except the
last, which counts menus with at least one hit. Always-double uses
twice the travel bonus, **not** Short Pull's original single bonus.

| Spent group | n | Always-double | Step 19 | Blend | Site | Turn | Opposite | Turn menu / 45 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Short Pull | 203 | 27 | 32 | 35 | 36 | 36 | 37 | 201 |
| Timing bank | 155 | 21 | 15 | 12 | 17 | 17 | 18 | 153 |
| Timing peers | 42 | 4 | 1 | 2 | 2 | 2 | 2 | 41 |
| Timing stress | 225 | 22 | 12 | 7 | 9 | 9 | 11 | 221 |

Turn vs always-double, in row order: +17/−8, +8/−12, +0/−2,
+4/−17 rescues/losses. Mean IoU changed from 43.87%→50.15%,
42.97%→46.32%, 36.56%→37.18%, and 38.42%→37.88%. The correction
added no net hits to the site model in **any** group. Its opposite
tied or did better. These groups differ in acquisition and map mix;
do not pool them or treat the 17.40% search result as a forecast.
No promotion. Independent scalar and vector disk checks agreed within
1e-9 and on every hit. All four panels remain spent.

Transfer grade SHA-256:
`caddea561f9b3a275aed39d8c9af1efd26fe4dde264263039c68663c956a32b7`.

### After the transfer grade · why test radius schedules?

One important difference is visible **before** R5. The discovery SP
games had R1 radius 371.6 px. The 217 SP stress games had 403.7 or
410.4 px (same 1,355 panel). R4 was similar: 53.1 vs 52.9. Short
travel (<25% of room) occurred in 38/279 vs **3/217**. Recorded exact
stays: 24 vs zero. The site model chose stay or 12.5% in 116 vs
124 games. A call in those two bands can also hit slightly longer
moves. This is a distribution comparison, not a causal game mechanic.

After seeing the results, try a guard: for R1/R4 radii ratios above
6.30 WE or 7.30 SP revert to always-double, else use the site rule.
Hits in table order: **36, 23, 4, 22**. In the mixed bank the cutoff
routes 135 games to the comparator, 20 to site. It cannot change any
peer/stress pick, by design. In the 937 discovery games and the
203 Short Pull paths it never chooses the comparator. These counts
are **post-hoc**, not a new grade. No proof of a profile effect:
source, map, competitive setting, date and radius mix may coincide.

Separately train the same angular distribution plus location field
using either discovery or the earlier 2,742 Placement training games.
Between those two fits the stress hits rose 9→32, but bank fell
16→12 and Short Pull fell 33→21. The Placement fit never chose the
two shortest bands on these panels. Per-source tuning is risky.
Keys and 6 px opening vetoes rechecked across both training archives
and the spent panels. Same sources and credits as above.

Diagnostics `edc84834333b2259716c8186aa44d8a77d5efca8822017d0ab6886ea51322026`;
profile exploration `87666129e70d4797148d897e7cd8197204d47a9b45c699a16588fa9b78dc401a`.

### Historical analogs · a large difference between archives

**Development only.** Evidence was trained on Placement, so exclude
it, its derivatives and the frozen comparator from this exercise.
Compare simple geometry rules trained out of fold on the **spent**
937 BoYanZh games and separately on 2,742 historical Placement
examples (893 WE, 1,849 SP; [upstream attribution](genesis-motion-01.md#credit-and-sources)).
Placement fold: SHA-256 of `Selection20:atlas:` plus key, modulo 4.
Check all keys and joint R1–2 openings for proximity ≤6 px. No
interactions with the 245 internal or any live or blind games.

| Training source for cone + location | Smaller opening / 937 | Larger opening / 2,742 |
|---|---:|---:|
| Matching | 144 | 330 |
| Opposite | 70 | 132 |
| Both, excluding evaluation fold | 131 | 256 |

**Nearby R3 and R4:** using only same-map, same-profile training folds,
find three games minimizing 0.16 × squared R3 center separation + squared
R4 center separation (d²). Transfer each old R5 center by half the
R4 displacement toward the query. Weight by exp(−0.5 × (d/s)²),
s = max(2 px, third neighbor d). Choose one of 513 disks maximizing
weighted sigmoid((0.17475555 − normalized center gap)/.035).
Searched 5 prefix metrics × 3 transport fractions × 5 neighbor counts.
No true query R5 in retrieval. Selection across folds remains optimistic.

- Larger openings: **653/2,742 (23.81%)**, mean IoU 52.62%, 2,696
  winners retained in 45 (98.32%). WE 134/893, SP 519/1,849. Independent
  brute-force neighbors, predictions and scalar IoU reproduced all
  picks and wins. Smaller openings, same rule: **56/937 (5.98%)**.
  No verification of the 20% target or a paired advantage vs always-double.
- Veto training peers within 6/12/24 joint R3–4 pixels (unweighted):
  595/442/257 hits. Veto openings within 40 px instead: 601.
  Shuffle training movement vectors: 80. **Do not infer a universal
  mechanism.** Nearby later rings are doing much of the work.
- At weighted nearest distance <10 px the rule hit 507/1,670;
  at ≥20 px it hit 18/222. No exact R5 center repeats within the four
  map × schedule groups. Similar sites are not identical matches.

Receipts: profile folds
`b812fd1d8e08205328e45ff5106fa9876bcba52760bf23113bf67f1de7a725f8`,
analogs `86413d720a99445c50f007a7316d42bddf970e1d2ab79ba91ba3006a44056432`,
vetoes `d6e4ee6cd368e376430765025b445249e516a5367326956c199c4738e04fc01c`.
Post-hoc four spent-panel replays: compare matching vs opposite
profiles, a hybrid (analog for larger profiles, site otherwise), and
a guard reverting the larger-profile arm to always-double when d ≥10.
Reforecast receipt:
`23c1ddfb1040def88f9301d7c0b9f79cfa049da8899c4f088176f1b5ca947178`.

### Historical fallback results · promising but not verified

[Reforecast receipt](https://github.com/cody-raves/Ring-Console/commit/0e5921c5614f415df79c072d1fd14bf6d62b95ab).
Use site for smaller openings; for larger ones, use three nearby
R3–R4 pairs only when the nearest weighted distance is <10 px,
otherwise retain the frozen always-double call. Only the first
choice is inherited; the 45-site layout is always balanced packing.
No game is skipped. Hybrid omits the distance guard.

| Spent group | Always-double | Hybrid | Guarded | Rescued/lost | Mean IoU baseline → guarded | Guarded menu |
|---|---:|---:|---:|---:|---:|---:|
| Short Pull | 27 | 36 | 36/203 (17.73%) | 17/8 | 43.87% → 50.21% | 201 |
| Timing bank | 21 | 19 | 28/155 (18.06%) | 8/1 | 42.97% → 45.45% | 151 |
| Timing peers | 4 | 10 | 8/42 (19.05%) | 6/2 | 36.56% → 43.75% | 42 |
| Timing stress | 22 | 44 | 44/225 (19.56%) | 32/10 | 38.42% → 47.18% | 218 |

The guard helped the mixed bank, cost two hits on the peers, and
tied elsewhere. In the bank, site scored 3 vs 1 on 20 smaller
openings, near analogs scored 10 vs 5 on 39 larger ones, and
96 reverted to always-double, retaining 15 hits. Matching the
wrong opening size for every analog gave only 6/7/1/6 hits,
respectively. As the rule was inspired by the same panels' previous
losses and an exploratory distance diagnostic, **all four results are
development**, not confirmatory. Below 20% in every group. No pooling,
no significance claim, no production or blind changes.

Regrade `e6b79b587446288946155e5eaea92d1da784823d45479d67f381d32331854727`;
guard details `d4482a68fd69dd8851903e47156570e5af3623ceed545d122202788250dc888f`.

### Is neighbor agreement informative?

Keep the same three neighbors, half transport, R3–R4 weighted distance
and first pick. Count how many transferred centers are within the
IoU ≥.80 threshold of this pick, **without** looking at the actual
query R5. No receipt or pick changed. All cases in this table have
the larger opening and nearest distance below 10 px.

| Archive | Support 0–1 | Support 2 | Support 3 |
|---|---:|---:|---:|
| Placement, out of fold | 147/699 | 267/799 | 93/172 |
| Timing bank | 2/14 | 6/20 | 2/5 |
| Timing peers | 4/15 | 1/14 | 1/1 |
| Timing stress | 10/77 | 25/84 | 4/13 |

Unanimity is rare (164 of 172 development examples were SP).
Even in the development group with 0–1 supporters, the lookup
beat the simpler cone + location control 147 to 60; confidence
alone does not imply a better replacement exists. No agreement veto.
All sets here were previously used; none was a new confirmation.

Development `e46a289b076af37e40e72fac1540776a3fbc3244c9bacee1f0e9979b19d25ea7`;
transfer `db3a7fca737ff45ae6241fd01730aed7352010b6f9d4f1fad606792456728b88`.

### How much is sample size, and how much is precision?

Fixed late lookup, **same evaluation games**, 16 uniform training
subsets per fold, map and archive. Match to the smaller training count
(WE 478–518; SP 202–218 depending on fold). The 16 draws are not 16
new tests. Measure first-pick hits at disk IoU ≥.80.

| Map | Smaller profile, full | Larger profile, equal size | Larger profile, full | Larger profile with d <10 px, equal → full |
|---|---:|---:|---:|---:|
| WE | 4.26% | 13.00% | 15.01% | 31.9% → 38.2% |
| SP | 10.04% | 11.16% | 28.07% | 24.9% → 71.9% |

On SP the median nearest distance grows from 7.1 to 17.5 px after
thinning. WE still shows a difference at matched size. Separately,
weighting the original larger-profile rates by the smaller profile's
658:279 WE:SP mix gives **18.90%**, not 23.81%. Source and schedule
are confounded and the approved roster has no event or date partition.
These are sensitivity checks, not a causal claim about either game mode.

64 paired simulations on the larger profile perturb the visible R1–R4
center coordinates uniformly and independently, keeping radii and true
R5 fixed. At ±0.25 px on queries alone: 23.67%; ±1 px on queries:
22.94%; ±1 px on references: 23.18%; ±1 px on both: **22.74%**,
mean IoU 52.42%. Under the last perturbation 30.6% of candidate IDs
change but only 7.0% of new forecasts overlap the original by less
than .80 IoU. These do not simulate systematic calibration error.

Size `3b8cac37ea82ec1b721f852a57b5fc3fb1f1612ffa9b9e0991062c343407b7a7`;
jitter `846122decb43eab9e5551965a8af05413518d4939b0fcbf24a4d0870b171d5f1`.

### Withhold a location, not just a game

Remove reference games whose R4 centers share the query tile (or fall
within 8 px of the tile). In the random control, remove the same counts
by map, profile, training fold and query tile. Four translated origins;
mean over the same 2,742 historical queries, none dropped.

| Tile + buffer | Library removed | Local removal | Random control |
|---|---:|---:|---:|
| 32 + 0 px | 0.47% | 11.26% | 23.79% |
| 32 + 8 px | 0.85% | 4.83% | 23.76% |
| 64 + 0 px | 1.13% | 7.80% | 23.70% |
| 64 + 8 px | 1.59% | 4.18% | 23.61% |

This is a deliberate stress test for extrapolation. It demonstrates a
strong dependence on local support, not a duplicate match or a
real-world event split. In a separate test, reweighting the original
three neighbors by R1→2 and R2→3 headings relative to R3→4 reduced
first hits from 653 to 641 on the larger profile, 56 to 45 on the
smaller, and reduced mean IoU on both. Keep the late rule unchanged.

Blocks `f414ae5cce545ad2edcd006966989eae883507860b5600df9841cfc09cf57270`;
turns `84cec17cbb3cb4d529f2732732ccbf1c5806f1d69e526c905cf4a65a22b737c3`.

### Same site or same shift?

A nearby example can vote for the historical endpoint itself, the
historical R4→5 vector applied at the new parent, or the midpoint.
Combine **votes for each of the 513 disks** equally, then select one.
Exploratory comparison of 13 transports, including independent along-
and across-movement fractions. Original three neighbors unchanged.

| Spent development | Site | Midpoint | Vector | Vote mix | Mean IoU mix | 45 retained |
|---|---:|---:|---:|---:|---:|---:|
| Larger | 620 | 653 | 563 | 697/2,742 (25.42%) | 53.45% | 2,702 |
| Smaller | 71 | 56 | 75 | 80/937 (8.54%) | 42.62% | 920 |

For larger openings, 128 gains and 84 losses vs midpoint, fold deltas
+15/+7/+11/+11 (WE +23, SP +21). At d ≥10 px, 146→178 hits out
of 1,072. Independent reproduction of neighbors, first choices and
scalar scoring. With 32 px local tiles withheld: 14.76%; plus an 8 px
buffer: 8.32%. Never compare Placement with a prior trained on it.

**Spent transfer check.** Keep the smaller-profile site model. Change
the larger-profile lookup alone, with and without the d <10 px guard.

| Prior group | Guarded midpoint → mix | Unrestricted midpoint → mix | Guarded mix mean IoU |
|---|---:|---:|---:|
| Short Pull | 36→36 | 36→36 | 50.21% |
| Timing bank | 28→29 | 19→24 | 46.37% |
| Timing peers | 8→8 | 10→9 | 45.49% |
| Timing stress | 44→43 | 44→44 | 47.22% |

No consistent transfer improvement in first picks. All guarded results
below 20%. No new games or model promotions.

Transport `a448ec313ebe62ef7f779854720cb969805177e2958fdec7708dc2a2bd785cbf`;
independent `dc8cd5d374aa3210f4ee307e3b57e59cfd39b4cdd40933af4c1be9b7a568dd74`;
replay calls `23744911fb289a2052adcf28699a28198007d3df08db6977720ba599d194df5c`;
regrade `0bb1a0193548222b260d709256bda651857faa21dbd6e2deb4f112d8e5a24ded`.

### Can R3 compensate for missing R4 support?

Same four folds. Keep every test game and remove training R4 centers
less than 8 or 16 px from it. Compare 6 retrieval metrics × 2 neighbor
counts × 4 vote rules. The table holds transport fixed at the three-way
vote on the larger opening profile (2,742 previously used games).

| R4 veto | Late pair, 3 | R3 only, 3 | R4 only, 3 | R4 only, 12 |
|---|---:|---:|---:|---:|
| None | 697 | 493 | 679 | 673 |
| 8 px | 439 | 303 | 456 | 409 |
| 16 px | 262 | 181 | 286 | 287 |

No support for upweighting R3 to extrapolate. The smaller-profile
lookup peaked at only 93/937 even without a veto. On those games,
the current site and a centered guess together have 158 + 90 − 59 =
**189 possible** first hits even with perfect hindsight, vs 188 needed
for 20%. Simply recognizing exact stays caps out at 173. No tested
stay-only override improved the site model. Do not pursue this branch.

Families `d2b1cfd41644313c458815239d60ab2363408683c1e3cf582a414406bff7d493`;
stays `e1657a9058d7f102770eec3a0ae6be927df17351e5a488ceee8bfafe8dabf0eb`;
ceiling `e0490ef22072920e851235db000ba914be681ee0fe82f9c6bf3322fbee3c82b9`.

### Learn to weight six advisers, or use equal weights?

Advisers: site, halfway, displacement, late 12-neighbor mixture,
parent-only 12-neighbor mixture, and cone. Normalize each 513-site field
with 2% uniform mass. For the learned selector, weight the six fields
by softmax regression, maximizing the log of mass near an outcome
(soft hit label around .80, width .035, normalized per game).
Train inputs for the selector exclude both the outer evaluation fold
and each training example's fold. Four input families and three
penalties. This is still adaptive discovery on spent games.

- Larger profile: unweighted six 708, learned best **719/2,742
  (26.22%)**, mean IoU 53.88%. Support features only: map, distances,
  relative gaps, peak votes and site vs vector disagreement, penalty
  50. Compared to the original three-way mix, SP 540→567, WE 157→152.
- Smaller profile: learned best 103, below cone alone at 136 and the
  separate site rule at 158. Keep that site rule on smaller openings.
- For the four **previously scored** panels below, use larger-profile
  lookup only at d <10 px; otherwise use the frozen comparator.

| Prior group | Always-double | Guarded midpoint | Guarded equal six | Guarded learned six |
|---|---:|---:|---:|---:|
| Short Pull / 203 | 27 | 36 | 36 | 36 |
| Timing bank / 155 | 21 | 28 | 28 | 27 |
| Timing peers / 42 | 4 | 8 | 9 | 7 |
| Timing stress / 225 | 22 | 44 | 49 | 49 |

No benefit from learning over equal weights here. No pooling, fresh
grade, claim of 20%, or replacement of frozen models. The stress group
had earlier R3 exposure. No model that trained on Placement was used
to predict Placement. 64 local tests passed.

Nested `2a96e79b479e7758b9d088cb5612d346a613a146f0a0acde60183b95e862c22b`;
replay calls `3d185b5bc05c0f88a45fefce206e176d051ce9a42343a8c9e7237ea987535581`;
regrade `7d92c2c9b45361edbb20362f15684f10b13163a332512040922853a7bcd06e2e`.

### What the smaller-profile scores hide

Rebuilt all 937 site picks. The selector chose travel 0/12.5/87.5/100%
in 81/483/226/147 cases: **no intermediate first picks**. Raw top
three included a hit in 195 games. Require each new center to be
more than twice the hit tolerance from previous nominees and the
same three slots reach 322. Only 15/273 actual medium moves have a hit
among those three, versus 223/545 long ones. Neither is first-place
accuracy. Of 779 misses, 251 could be recovered by angle only and
96 by distance only (15 overlap, no invented heading at a stay);
447 need a joint change. All 937 have a winner on the full grid.

- Train on one actual endpoint per game instead of counts of winning
  disks. Predict 16 interior bands plus stay and edge, Fourier headings
  with or without travel-specific coefficients, and sum predicted mass
  inside each of 513 hit windows. Four radial × 16 angular models,
  three ways to blend. Best unassisted 141; best with site or blended
  prior 157, both below 158. Even the best blend hit just 3 medium
  moves. No promotion.
- Among 818 moves ≥25%, test 8, 12, 16, 24, 32, 36, 48 and 64
  regularly spaced headings in six observed reference frames. No
  raw p below .05 from 4,095 locally continuous, re-rounded controls.
  Apparent 4- and 8-cycle distance effects under a piecewise uniform
  control did not survive the follow-up smooth density control.
  This does not rule out weaker or irregular structure.

Peaks `900e07e1897d77f10b48fcd77bde6d599f30960c0cd137b7868e78388e1c4ef2`;
endpoint `2cac5d0f21f80b6016caccefea17a730869c87dad099710377e4605a3e1930e5`;
angle grid `dcf63fedde30928a65ec9eefb7d27fbf9e15425c8d0f05af29c724e0127b895e`;
sensitivity `7e9a6732df49c16240c20b2ea737d558f1bd3915504640acba1ab2c688036f72`.

### Protecting short first choices

Three spatially distinct nominees as above. Pairwise logit on inner
out-of-fold nominations, fixed penalty 100, each discordant game given
unit total mass, site score difference as offset. Compare adviser fields
and placement geometry at each candidate. Allow a ≥75% move to override
the original first if it outscores it. No observed R5 is available when
applying this rule. Controls: adviser fields alone and a log(1.5) margin.

| 937 historical search games | Changed | Rescued | Lost | Hits | Mean IoU |
|---|---:|---:|---:|---:|---:|
| Site | 0 | 0 | 0 | 158 | 50.58% |
| Geometry, unrestricted first | 166 | 17 | 18 | 157 | 49.23% |
| Geometry, also require first ≥75% | 51 | 13 | 5 | 166 | 50.80% |

The protection was motivated by the unrestricted losses, so this is
post hoc. +4 hits per map, fold deltas +1/+2/+5/0, 921/937 retained;
SP mean IoU declined by 0.12 percentage point. **No promotion.**
Under the same protection, regrading Short Pull changed 21 first
choices with one rescue and three losses (36→34/203, mean IoU
50.21%→49.75%). Timing bank: three changes with no hit effect (28).
Timing peers and stress: larger-profile guarded equal six unchanged
by design (9 and 49). All groups previously scored; no fresh test.

Pairwise `304b7233ae09eb8171a3706014dd93596317a97467c7c290c935a2f013c5a282`;
replay calls `496824857d65ad26f04cd6f929e5afdfa5e18c11841b59ee87fbfcf3245b3a8c`;
regrade `85a3e136ac2dfa3507285bdfde65ac675e54d3f27e221392a6be0857a55514cb`.

### Pressure and the 30-degree arc

Motivation: [Faxer07's reverse-geometry hypothesis](genesis-backchain-01.md).
Measure absolute deviation from outward, **at the observed child**.
For each near-maximum transition (travel ≥.995 of the available gap),
count deviations >30°. Historical discovery, not a live forecast.

| Map | R1→2 | R2→3 | R3→4 | R4→5 |
|---|---:|---:|---:|---:|
| SP | 0/265 | 0/220 | 0/119 | 6/108 |
| WE | 5/466 | 14/144 | 4/67 | 9/34 |

All 15 R5 angular exceptions survive ±0.5 raw unit center rounding,
but only three are certain to retain ≥.995 travel under those shifts.
On travel ≥.90, smooth vs step-like variation in the observed child’s
distance to map center gave log loss .307 vs .352 SP and .593 vs .604
WE, fitted in the other folds. This is an explanatory comparison:
**neither the actual child nor the true travel is available at prediction**.

Re-estimate a radial origin per map in each training set by fitting
a softened 30° sector plus background. Under the same earlier site
model, using the first three transitions scored 157, using all four
158, a more inclusive ≥.98 training threshold 159, reversing the
learned shift 157; midpoint 158. Separately boost candidates near a
possible maximum move within 15/30/60° after correcting for parent
vs child position. With midpoint, 30° and weight 1.5, long hits
rose 88→94 but shorter outcomes cost nine, leaving 155. No blanket
override or hard exclusion. 69 tests passed; internal check sealed.

Arc `d09ef656848de7260961e3320f1f8e3dbd06a0fad692e303d266db5558e369a9`;
focus `1495f61dee46f0bbf363f683c1c2b62e11ffc586d83e8f89f935c3d6e79ced34`.

### Can the arc pick a better direction?

Hold predicted travel mass exactly fixed. Redistribute angle mass inside
and outside a smooth sector using training frequency by radial location
and step length. Compare measuring pressure at R4, a hypothetical R5,
or that candidate’s distance from midpoint plus the R4 radius. 108
combinations (3 transition sources × 3 coordinates × 2 widths × 3
sectors × 2 strengths). Best using R4→5 labels only: 156; earlier
transitions only: 157; all four: 155. None beat the 158 control.

In a separate **diagnostic**, 286 historical R4 centers were at least
5,500 raw units (SP) or 6,000 (WE) from midpoint. Of 191 nonzero R5
moves within the observed 30° arc, 90/190 shared the previous turn's
side (one undefined). Predicting side from map, position and travel
gave 93 correct; adding earlier signed angles gave 90, and magnitude
RMSE rose 8.93°→9.05°. This subgroup depends on the observed R5,
so these are not first-pick rates.

**Whole cohort removal.** Fit on one WE group plus the 279 SP games
and test the other WE group, then swap. All 658 WE games counted:
always-double 60; cone 78; blend 82; site 78. Four random partitions
of the same sizes gave 77–84 for site, so reduced training size could
contribute. These are hash groups, not event or chronological splits.
No change to the historical controls.

Arc update `1ea4a3a6dd9ccd3bf7f0fc807e049f235649139ead8bf33f340cf5af47404e8e`;
side `ec8935c6db46cf9d7356d182112ee4613fb9882cc6b4a5bf7d73c87f40430ed6`;
cohorts `729cbcdd16b58eed80c4c51131484870cfd1127a6152ef4213048cbced2f07e2`.

### Are popular endings just more reachable?

In each training split, compare R5 endpoint density against opportunities
from the same games’ R4 disks. Test R4 centers, uniform disk area, the
training games’ observed travel lengths with randomized direction
(integrated over 128 bearings), and a reverse-cone distribution fitted
with each reference game's own fold removed. Also test flipping the
cone, halving the correction, and a shrunk single-bandwidth comparison.
No query outcome is used to estimate opportunity. Keep the same
513 proposals and compare three weights (.25, .5, 1) for each field.

At the original .5 weight: unadjusted site 158/937, R4 center correction
156, uniform 153, distance-only 150, cross-fitted cone 155 (19 rescues,
22 losses; mean IoU .5045 vs .5058), flipped 151, half correction 149,
shrunk 153. The best adjusted total at any of the three weights was
157. This does not prove a game preference for popular locations;
it rules out a benefit from these adjustments on this development split.

The first projection requested unused widths and stopped before any fold
output. The two-width rerun matched all original control picks. Receipt
`f8594359c942544bf0bec705bff2bd6fceffdd7c7aaf83f66ab0543acde0db33`.

### Prefix-only replay and validation planning

A single offline reference now reconstructs the predictor from R1–4
and map, using keys for overlap and identity checks only. Compare
predictions against sealed, previously scored calls; no regrading.
Smaller: site (203 Short Pull, 20 Timing). Larger: six normalized
votes at d <10 px (243), otherwise frozen always-double (159).
All **625 challenger IDs and 625 baseline IDs** matched. Reversing
the rows and using every 31st row alone reproduced the corresponding
disks and 45-ID menus. No live integration or change to the models.

**Synthetic planning only.** For independent, identically distributed
matches with the hypothetical rates below, compute the probability
of getting ≥20% and a positive two-sided exact McNemar p < .05
together. Condition on disagreement count, then sum over rescued
and shared wins. The two events are not independent.

| True rates, new vs old | Rescued / lost | 500 games | 1,000 | 1,500 |
|---|---|---:|---:|---:|
| 20% vs 14% | 13% / 7% | 49.4% | 51.2% | 51.0% |
| 21% vs 15% | 13% / 7% | 66.5% | 79.0% | 83.7% |
| 22% vs 16% | 13% / 7% | 77.0% | 93.6% | 97.2% |
| 22% vs 18% | 12% / 8% | 46.3% | 77.2% | 91.3% |

These are **not success forecasts**. The mean-IoU gate can only lower
the pass rate; dependence within events can change it. No roster has
been enrolled. Fix one independent event list and window ahead of
time; no optional top-ups or repeated grades.

Replay `d7316853b29a0e6be289625a2d9ceef7826add915971c61363e0fbc852710948`;
planning `07e15bcb73e5891fb232d45e971f60dd01cbfd5387d4cb2735dcb2859de486a1`.

### How much depended on our first partition?

Re-fit the blend and location correction in **eight new four-fold
partitions of the same 937 historical games**. Match the original test
sizes (234/201/255/247) with proportional cohort counts. PCG64 seeds
2026122901 through 2026122908; no picking a favorite partition. Reproduce
the original 103/146/158 first; omit that split from all averages.

| Method | Mean first hits | Range | Mean IoU | Hits averaging log scores first |
|---|---:|---:|---:|---:|
| Frozen always-double | 103 | 103 | 43.53% | 103 |
| Blend | 142 | 138–148 | 49.47% | 143 |
| Blend + site | 142.75 | 134–152 | 50.05% | 146 |

Site minus blend: +11, +5, −12, −2, 0, +10, +3, −9. **The original
+12 advantage did not survive.** With score averaging the site arm
retained 923/937 in 45, rescued 81 and lost 38 vs always-double,
and averaged 50.69% overlap. These are repeated estimates, not 7,496
independent matches. No validation or model promotion.

### Is R3 informative at nearly equal R4 separation?

Diagnostic on larger-opening development games. In other folds on the
same map, select two references within 10 px of the query R4, one
<15 px and the other ≥30 px from its R3. Minimize the difference in R4
distances (maximum 2 px). For each, move the known reference endpoint
halfway by the R4 difference, choose the nearest of 513 candidates,
and compare their hits. For a stricter view require both reference
R4s within 5 px of each other and redo matching.

| Matched subset | R3 near | R3 far | Mean R4 distances (px) |
|---|---:|---:|---:|
| SP, 280 | 54 | 35 | 6.63 / 6.64 |
| SP, stricter 150 | 21 | 21 | 5.54 / 5.53 |
| WE, 58 | 10 | 6 | 6.83 / 6.96 |
| WE, stricter 30 | 3 | 1 | 6.00 / 6.15 |

SP median direction error improved (41.1°→30.7° in 275 comparable
cases, 45.9°→28.5° in the stricter 148), but finer agreement did
not consistently translate into hits. Subsets change, references
repeat. Only three smaller-profile games passed the looser matching
rule. No universal claim about R3 and no new override.

Stability `07de2cb51cdf924c6a91c24736222936777084cb863812695018e3b4db01f131`;
matched `d94646c76714fd6583cabe5ba52046a47dd795fea4e2d81920a1da7a7731e488`.

### Uncertainty in the site rule; sensitivity to geographic mix

**Smaller openings.** Same eight partitions. Estimate uncertainty in the
log-density contrast from each training endpoint's contribution at
16 and 64 px, accounting for covariance. Mean hits: blend 142, site
142.75, half strength 139.63, whole-field shrinkage 141.75, per-candidate
shrinkage 140.38, shrinkage relative to the blend's favorite 142.13.
The last improved average IoU slightly (.5018 vs .5005) but averaging
its scores over partitions tied site at 146/937. No override.

**Larger openings.** Reweight the original equal-six held-fold picks by
occupied R4 cell. The observed 708/2,742 breaks down as SP 564/1,849
(30.50%) and WE 144/893 (16.13%). Giving both maps equal weight:
23.31%. Keeping the observed map mix and weighting occupied cells
equally within each map: 27.86% for 64 px and 28.24% for 128 px,
averages over four grid offsets. Sparse cells get substantial weight.
This does not remove any training neighbors or predict accuracy where
the archive has no support. The [earlier tile removal](#withhold-a-location-not-just-a-game)
is the more appropriate stress test for new locations.

Shrinkage `3d1d76353d199baf54a305e29735b6912570cc67729fccc2b718ff1f37e5dac6`;
concentration `ed2f280a954ae201168dee221abfef064549647bcaffdbb01dd6697210c68536`.

### Can local shifts improve on the six-way vote?

Geometry only on 2,742 previously used Placement games. Reproduce the
original results first. Shuffle the four fold labels separately by map
with PCG64 seeds 2026122911–18. Save every pick before grading; compare
the same games across all eight shuffles, no seed selection.

Fit a weighted local ridge regression to 12 training neighbors. Explain
R5 position after subtracting half the R4 displacement; use R4 alone or
both R4 and .4 × R3. Limit the extra correction to half the input gap.
Predict the nearest of 513 sites to an average, or let the three closest
adjusted neighbors vote. Also mix the votes equally with the six-way
reference. Results are means over repartitions of one historical set.

| First-pick rule | Hits | Mean IoU |
|---|---:|---:|
| Equal six | 710.38 | .5375 |
| Original midpoint, three votes | 634.13 | .5249 |
| Local R4, average | 181.38 | .4882 |
| Local R4, vote | 569.75 | .5221 |
| Local R4, vote + six | 628.63 | .5302 |
| Local R3–4, vote + six | 606.13 | .5274 |
| Local R3–4, reverse correction + six | 655.13 | .5235 |
| Local R3–4, 12 votes + six | 641 | .5346 |

No alternative beat equal six overall on **any** repeat. The reference
ranged from 685 to 739 hits and retained 2,700.5/2,742 in its 45-site
menu on average. Not independent matches, and not a baseline comparison:
the frozen baseline had trained on this archive.

Receipt `63ebc2a0888d60483105f3e8af1a732838806e06bd3d691b31c91b8d730b0294`.

### Can Arbiter learn which past examples to trust?

For each larger-opening query use 12 other-fold late neighbors. Score
each neighbor by how well its site, midpoint and shift transfers
worked on **inner** training folds. Learn a softmax adjustment to
distance weights (ridge 45). Compare location and movement gaps alone
with additional endpoint reachability, heading and peer-agreement features.
The latter only use reference outcomes, never the current game's R5.

Same eight repartitions. Equal six averaged 710.38 first hits, full
learned weights alone 694.75, 50:50 with six 707.38, 25:75 with six
709. The 50:50 variant went from 186.38 to 191.13 hits **on the
subset with nearest weighted distance ≥10** (improvement on 7/8 splits)
but 524→516.25 on closer examples. Distance features alone at 25:75
tied 710.38 overall. No reason for universal reweighting.

**Follow-up, post hoc:** use 50:50 only when d ≥10, else six. Group
R4 cells before any model is trained; each held cell is excluded from
the library, training inputs and learned weights. Use matched random
counts within maps. Means over four origin shifts, same 2,742 games.

| Partition | Six hits | Selective mix hits | Six → selective mean IoU |
|---|---:|---:|---:|
| 32 px cells | 404.25 | 417.25 | .4253 → .4393 |
| Matched random | 711.25 | 717.25 | .5384 → .5431 |
| 64 px cells | 291.75 | 306.75 | .3579 → .3739 |
| Matched random | 709.75 | 714.00 | .5392 → .5426 |

Larger gaps remained costly. The deployment-independent reference
**uses always-double at d ≥10**, not six. Since always-double trained
on Placement, the above does not test replacement of that fallback.
Use only a separate, already scored transfer panel for that comparison.
No revised forecast or grade on fresh games.

Trust `ad92ee160182094134b6c87aaecd5cf593166ebdd27ae193e5ffcc60fc0d669e`;
cells `39f6e59cc8747cfdacf54e97de2ca11c082d64f6c39bae2a45f42281fc116c59`.

### Historical fallback comparison · forecasts only

Reforecast the three [Timing 01 groups](genesis-timing-01.md#sources-credits-and-exclusions)
using the earlier guarded equal-six predictions. Change only the larger-
opening calls with nearest d ≥10. Compare the original always-double
fallback, unrestricted equal six, and 50:50 trust plus six. Groups
previously scored; this is a direct historical challenge, not a fresh
validation. No result-based choice of panel or replacement of a loss.

Forecast lock `116c4d81622192e7322122c826bad1d1bffee2f74505e2d03175d8e496da0038`.

Separately, 95 tests passed, including synthetic validation checks for
opening roster, prefix linkage, precommitted outcomes, one local reveal,
paired exact testing, 10,000 event bootstrap draws and independent disk
calculation. No real enrollment. An external custodian still has to
verify match provenance, completeness, exclusions, timing and publication.
Synthetic audit `473b0462cdcfe762889b3cd16e24995ea7e53dfe5dd4b2a8207a183bee6546f1`.

### Spent fallback replay · do not change the guard

[Forecast digest published before regrading](https://github.com/cody-raves/Ring-Console/commit/9cbda787521fd171c724552586c3cc45fd64ae28).
Read back all 422 calls and reproduce the prior three columns. No change to
the model for the 20 smaller openings or the 243 close larger ones.

| Prior group | Fallback eligible | Always-double all | Original guard | Six without guard | Trust fallback | Rescued/lost vs guard | Guard → new mean IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bank / 155 | 96 | 21 | 28 | 22 | 21 | 7/14 | 45.88% → 42.36% |
| Peer / 42 | 12 | 4 | 9 | 11 | 9 | 0/0 | 47.52% → 50.37% |
| Stress / 225 | 51 | 22 | 49 | 50 | 51 | 5/3 | 48.27% → 50.95% |

The split stability gain over unguarded six does not justify replacing
always-double where the library is sparse. Keep the reference unchanged.
No pooled or fresh rate. Replay receipt
`369e49cd8093947f7529569b5cb0bf5d053242a78deedfaeedae06ee4a0a4fad`.

### Do earlier turns help after controlling for R4?

Spent discovery only. Same archive credits and reverse-geometry motivation
as above. No fresh validation. In the smaller profile, fit a two-vector
ridge in the R4 outward frame. Averaged over eight new partitions of
the same 937 games, directional cosines on 887 moving R5s are .348 for
R4 geography, .359 adding all three observed travel lengths, and .351
also including angles. Corresponding squared vector errors on all games
are .733, .741, .760. On long WE outcomes the length benefit was consistent,
but the true R5 length **cannot** be used to select a rule before reveal.

Tilt WE's existing log scores toward the extra directional signal from
lengths. Keep SP unchanged. Site rule first hits: 142.75 → 143.375 when
keeping the chosen distance and 143.5 for joint changes. The fixed-shell
choice changes 131.25 picks on average, rescues 2.375 and loses 1.75; mean
IoU 50.050% → 50.043%. Training-length shuffles within geographic strata
give 143.195 for fixed shell. No change to selection.

- Vector study `b0981fd615d22944b8cd4a7276c91e061941c062d6ef2ad9743dc2181705f329`.
- Selection study `37b3743e000511e411ad6f3a6de05f8c5be7b252f363a03db50b35cc50601ea0`.

Profiles also differ after balancing observed histories. Total variation
in five travel bands (stop, short under .25, medium under .75, long under
.995, contact) before → after cross-fitted overlap weighting on R4
geography plus prior motion: WE 11.64 → 10.39 points, SP 31.24 → 28.74.
SP residual imbalance remains; source and schedule are confounded.
Opposite-fold same-tile comparisons across four grid offsets still give
5.6–7.5 points more stops or short pulls on smaller WE and 7.1–11.1 on
smaller SP. Descriptive, not causal.
Receipt `bc014db8442f9979efcb1da0a0083cb2a4392a957bc599dd46b4402c774e3da3`.

On the larger SP profile, 563 R3→R4 moves cover ≥99.5% of the legal
distance. Estimate an outward origin from other games' early moves and
build a signed R5 travel/angle distribution from training games, keeping
or reflecting the prior side. The signed distribution gives 163.625
hits versus 98.75 mirrored and 143.25 ignoring side, across eight
repartitions on average. But the six-adviser vote already gets 292;
a signed blend gets 272.25 and a relative side correction gets 285.375
(6.375 rescues, 13 losses). The side matters, but adding it this way
loses information. No change.
Receipt `cc0e1bd3f8381b3baf59c22bca0742bc3954e78c904fac63293aea5d8f706d8d`.

### Are there repeat endings?

Count unique pairs within one panel pixel before rounding. Descriptive
diagnosis only. Compare with 1,999 local perturbations preserving the
archive's coordinate lattice (4 px disk), and a separate control keeping
R4 and R5 travel fixed while varying bearing by up to 16 px displacement.

| Profile | Observed | Disk mean [central 95% of draws] | Turn mean | Observed with R4 ≥16 px apart |
|---|---:|---:|---:|---:|
| Larger WE | 37 | 13.83 [7–22] | 6.34 | 12 |
| Larger SP | 153 | 51.75 [38–66] | 27.14 | 31 |

Smaller WE has 2 versus 1.95 disk mean; smaller SP 1 versus .85.
No exact repeats in any slice. Rounding first would create 21 apparent
exact pairs on larger WE and 83 on larger SP. Larger-profile endings
cluster even under the R4-separation restriction. These perturbations
can smooth away terrain effects as well as popular sites; this is **not**
a demonstration of fixed templates or a known game algorithm.
Receipt `3bf403b54af5af1ce41d405708c51ddefcaef91df7974fc827574134a77e967f`.

### How much does six rely on very close R4 examples?

For each held game remove reference games within an R4 radius, reselect
all five analog votes, and compare with removing the same count uniformly
within the same map for that query. The sixth expert (geographic pressure)
still uses all **training** games. The held R5 never determines removal.
Identical baseline IDs and distances verified against the earlier six
forecasts before scoring. Each row averages eight repartitions of 2,742
larger-profile development games, **not** eight independent samples.

| Excluded R4 radius | Queries affected (mean) | Six hits | Matched random-removal hits | Mean IoU after exclusion |
|---|---:|---:|---:|---:|
| None | 0 | 710.375 | — | 53.75% |
| 1 px | 133.625 | 703.125 | 710.500 | 53.53% |
| 4 px | 1,034.250 | 623.625 | 710.125 | 51.61% |
| 8 px | 1,931.750 | 455.000 | 709.250 | 46.99% |
| 16 px | 2,551.500 | 268.250 | 706.875 | 37.50% |

A one-pixel embargo costs little; a broader neighborhood matters a lot.
In a separate **after-scoring** diagnostic, a held R5 within 1 px of
another training R5 accounts for just 127 of 710.375 hits on average.
The other 583.375 hits do not require such a near-repeat. Do not use
future R5 proximity to filter a forecast. No models changed.
Receipt `44f1be3ce9e5cbb58b7418c971ec0b92daee39f6646467d15e4f5973d63ca36c`.

### Separate sideways, outward and total movement

**Development lead only.** For each of the 513 candidates, take the
usual six-expert vote and multiply by the square root of 0.005 plus a
smooth agreement vote among the 12 nearest R3–4 analogs. Compare
components in each match's own R4 outward frame. The promising
variant uses the absolute difference in travel **lengths**, not
the radial component or a fixed distance. No query R5 enters the vote.

| Six multiplied by | Original hits | Mean over 8 repartitions | Improved partitions |
|---|---:|---:|---:|
| No adjustment | 708 | 710.375 | — |
| Sideways | 713 | 692.750 | 0 |
| Outward | 707 | 696.125 | 1 |
| Mirrored sideways | 623 | 617.750 | 0 |
| Travel length | 717 | 729.000 | 8 |
| Both components | 712 | 685.625 | 1 |

Travel length improves 25.91% → 26.59% of 2,742, averaging 54.5
rescues and 35.875 losses. WE +11, SP +7.625. Mean IoU 53.75% →
53.85%; 45-choice retention 2,700.5 → 2,706.5. Near (d <10 px)
contributes +8.75; distant +9.875. These compare against unguarded
six, **not** against always-double or the routed challenger. Discovery
among 12 arms, not a locked test. Does the advantage require local travel
information, or just favoring generally common lengths? Test this before
considering a replay. No model change or fresh grade. 103 tests passed.
Receipt `baf63bd7c73382c53d2ac322f695ceeee84d349eea1419b19b13b1a6f783a15a`.

### What did length actually add?

Development only; the original 513 IDs are unchanged. Applying one
multiplier per distance leaves the best heading **within** that distance
unchanged. All original six and length calls reproduced. Eight repeated
splits of the same larger-profile games, 2,742 per split:

| Length vote applied to six | Mean first hits | Mean IoU |
|---|---:|---:|
| None | 710.375 | 53.75% |
| Map-wide | 716.375 | 52.99% |
| Similar distance from panel center, same map, 45 px Gaussian | 728.125 | 53.49% |
| Same as above, also exclude R4s within 80 px | 728.625 | 53.46% |
| 12 nearest R4 only | 728.875 | 53.87% |
| 12 nearest R3–4 | 729.000 | 53.85% |

32 within-map length permutations per split (six unchanged) average
712.816 hits. The extra length vote is not just favoring common lengths
for a map. The local vote does not have a clear **hit count** advantage
over a distant radial match; their mean IoUs move in opposite directions.
These are descriptive comparisons, not independent confirmation.
Receipt `c29f4dcd87a3e4ad714ddf33abbc4fa9c75b9ef93ed0f58bf8e1880549d433d4`.

The 100% → 87.5% change accounts for 10.5 of the 18.625 extra hits
per repeat (13.25 rescues, 2.75 lost). Among these switches, six gets
24.125 hits, shortening **without changing the original angle** gets
34.0, changing both gets 34.625. Across all changes, shortening improved
mean overlap and lengthening hurt it on each split. This is a diagnosis
using historical outcomes, not a reason to fix all distances at 87.5%.
Receipt `98bb18157d7189a1045bfb223c64fcd38f133ff717157dcdfbe5df652b1f9c18`.

### Shortening replay · calls only

Reforecast all 422 games from the three already scored
[Timing groups](genesis-timing-01.md#sources-credits-and-exclusions).
In the **243** supported larger cases (d <10), test the conditional
100% → 87.5% brake keeping the original heading. Compare with the full
length adjustment, any shortening, conditional re-aim, unconditional
cap, and map / annulus / distant controls. All arms use the unchanged
reference on the other 179. No pooling, replenishment or fresh claim.
Forecast digest `bb0abe43c279ac9aa319b97b5db1ea54a3983e8f26f1b815a5b14fbbfa694c71`.

Fresh-source screen: [VeryApex](https://training.vkapex.com/) describes
323 historical R1–5 sequences across four maps, not a documented
independent match roster with game IDs, projection, timestamps and
measurement quality. No outcomes opened or enrolled from that catalog.

### Close-path groups and replay of the shortening rule

Instead of removing neighbors from the analog vote only, connect all
games within the same map whose combined prefix distance
√(ΔR4² + 0.16 × ΔR3²) is at most the indicated radius. Assign whole
connected groups to four folds, training **all** votes including the
geographic prior without the withheld groups. Compare with reshuffling
the same map/fold counts. Mean hits / 2,742 over four partitions per
radius. There is no event/date field in the sealed discovery matrix;
this is spatial stress, not an event split.

| Radius | Grouped six → length | Matched random six → length | Grouped IoU before → after |
|---|---:|---:|---:|
| 4 px | 662.50 → 681.00 | 702.50 → 712.25 | 52.78% → 52.91% |
| 8 px | 479.25 → 491.25 | 703.75 → 715.50 | 47.39% → 47.43% |
| 16 px | 257.75 → 270.75 | 711.25 → 719.75 | 34.80% → 35.03% |

Length beats six in 12/12 grouped splits but the **absolute** rate
drops to 17.92% at 8 px and 9.87% at 16 px. This is why the 26.59%
random-split result is not a general accuracy estimate.
Receipt `2f597c1e76d81e8107499c90796fb42a0041545b3483fbd0653306be11b6d49f`.

[Forecast seal published before regrading](https://github.com/cody-raves/Ring-Console/commit/a238ec352d22153425bfa84136d8a051cd63499d).
Read back all 422 historical calls, checked the reference and used
both scalar and vector overlap. Only supported large cases can change.

| Group | Supported | Always | Routed reference | Full length | Conditional brake | Brake changes | Reference → brake mean IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bank / 155 | 39 | 21 | 28 | 28 | 28 | 2 | 45.88% → 45.92% |
| Peer / 42 | 30 | 4 | 9 | 10 | 10 | 2 | 47.52% → 47.88% |
| Stress / 225 | 174 | 22 | 49 | 49 | 49 | 8 | 48.27% → 48.38% |

Brake: one rescue among peers and no losses; retained 150, 42 and 217
in 45. Annulus and distant variants each scored 28/10/53 but both
lowered bank and peer mean IoU. No promotion. All groups previously
scored; no pooled grade.
Receipt `5061e00f9c482d608bac6a3a8b5eb047959e68d2d7fcaa2550b9f02c107ec412`.

**Smaller-profile counterexample.** Apply the same multipliers directly
to the **site** field (column 0 in this diagnostic is site even though
the reused arm label is six). Use the 937-game stability splits, training
lengths within each split only. Site 142.75 → local 125.0 (15.5 rescued,
33.25 lost); 50.05% → 47.05% mean IoU. Map 126.375, annulus 125.875,
conditional brake 142.375. None improved on any repeat overall. Smaller
inputs have different movement statistics and already have an explicit
distance term. Reject the common multiplier. No fresh or internal grade.
Receipt `9d8fc39cd97051385ef4bb9d795d40a208bdaf1a961a37adfe1d6a9f58bbea21`.

### Why not replace the explicit travel term?

The smaller-profile rule estimates the fraction of **individual headings**
at each distance that would win. A length-only vote instead estimates
whether the predicted distance is close enough for **some** bearing.
On the same eight repartitions, starting from site at 142.75:

| Distance treatment | Hits / 937 | Mean IoU |
|---|---:|---:|
| Remove learned distance term | 128.375 | 48.09% |
| Replace with length agreement from 12 peers | 105.250 | 44.41% |
| Replace with angular coverage from those peers | 130.875 | 48.48% |
| Half learned, half angular coverage (log scale) | 139.875 | 49.70% |
| Add length agreement to site | 125.000 | 47.05% |

Angular coverage integrates a uniform bearing at each observed training
distance and uses two map-level pseudo-observations. Numeric angular
quadrature checks passed. Raw replacement gained 19 long hits on average
but lost 59.25 at <25% travel, including stays. No variant beat site on
average. All 114 tests passed at this stage.
Receipt `529bcfd36c49a0e9389baa5126e759930c6feed6bdc7b602955e2ba294322cdb`.

**Hindsight limit on this family, not a game-wide ceiling.** On average
393.625 games switch from a 0/12.5% call to ≥75% with the raw replacement:
19.875 rescues, 54 losses there. A perfect selector between the two top
calls across all games could get only 166.75 on average. Choosing after
the fact among all 13 distance variations would give 187.5, versus 188
needed for 20%. On the original partition those two ceilings are 184
and 209. Repeats reuse games; no forecast uses these labels. The next
question is how many additional *directions* are needed before
selection, not how to tune another length weight.
Receipt `7b246fb36d3d344d8aade836bb19f15771b19f5403f6079bee9e9e8887a6ff9e`.

### Where did the heading disappear?

BoYanZh development groups only, same registration and sources as above.
On the original split, compare current first hits with an **after-the-fact**
choice of any heading at that same predicted distance. Measured travel
groups are not available at prediction time.

| Actual R5 travel | Games | Site first | Any heading at chosen distance | Misses requiring another distance |
|---|---:|---:|---:|---:|
| Under 25%, including stays | 119 | 69 | 88 | 31 |
| 25 to below 75% | 273 | 1 | 15 | 258 |
| At least 75% | 545 | 88 | 306 | 239 |

There are 218 possible angle-only rescues on long pulls. Selecting
one heading per distance plus stay retains 307 winners; selecting two,
three or five spread-out headings per moving distance retains 458, 560
or 728. For 45 positions, raw score order within each distance retains
453, equal spacing 557, spread by chord separation 765, the established
balanced geometry **922**. Average over eight reshuffles: 434.625,
543.25, 754 and 924.75. Keep balanced 45. A new direction chooser
may change the first ID but should not replace the shortlist.
Receipt `6a592f60b83261f2ede3b9036dbae8dec86c3674adbc674d3827c357cbad2a0d`.

### Reflect the incoming direction? Exploratory result and replay seal

Compare 30 variants, including unchanged site. On ≥75% **proposed**
moves, always reflecting the R3→4 heading across the R4 outward axis
gives 133 first hits vs 158. A post-hoc condition changes the result:
only on a full-distance site proposal and only if Evidence 513 scores
the reflected ID above the original, keep the distance and switch.
On the original split: 160 (seven gained, five lost). Repartitions:
142.75 → 147.625, mean overlap 50.050% → 50.067%. All eight improve
but only 16 distinct games were ever rescued and seven ever lost.
SP contributes 4.5 of the 4.875 gain and loses ~0.046 points mean
IoU. Requiring both Evidence and the anchored frozen Arbiter reduces
support to very few games. Not independent replications or a game rule.
Receipt `7d7cf0e23bbd5b6edf765b3c6902dc6016e105ef977877f089f8a0393f9123f4`.

Replay both conditions on previously scored [Short Pull](genesis-shortpull-01.md)
and [Timing](genesis-timing-01.md) groups. First comparison Evidence only.
No changes to the 402 larger routes. Verify all 625 baseline and
reference IDs. No fresh grade or substitution.
Forecast digest `6009874aed1d412a5d7a3e9db1a293956e4bc020b9d46e720ea3f204fc647ecc`.

### Heading challenges · development only

The reflected **incoming** direction replay changed five Short picks,
no hits gained or lost; one Bank change, one gain. Both-adviser
agreement changed two Short picks, net zero. No other changes. This
is insufficient support. Receipt
`e19aecb54854405802dde45a37e52dd36a65e263bf07833889a09c1ad338a600`.

Now with the 937 search matches, keep travel fixed and reconsider
the 64 headings only on proposals of at least 75% travel. Compare
two different ideas: train a correction to the site scores on nested
folds, or use similar prior games to tilt those scores. All eight
reshuffles reuse the same games.

| First-pick rule | Original hits | Reshuffled hits (avg) | Avg IoU on reshuffles |
|---|---:|---:|---:|
| Frozen always-double | 103 | 103 | 43.53% |
| Site reference | 158 | 142.75 | 50.05% |
| Learned: geometry + advisers, soft (primary) | 142 | 139.75 | 49.95% |
| Learned: geometry only, soft | 151 | 146.375 | 50.16% |
| Similar turns: same side (primary) | 138 | 130.125 | 49.65% |
| Similar turns: opposite side | 153 | 150.625 | 50.16% |
| Mirror vs radial prior, not side-balanced | 162 | 153.875 | 49.78% |

For nested training, remove the outer fold from every fit. Inside the
other three folds, obtain adviser fields from two folds and train the
heading adjustment on predictions for the third. Fit a regularized
conditional logit correcting the reference, giving soft weights
max(IoU − .55, 0)² normalized per supported game. Score every game.
The primary changed 233 original choices, rescued 14 and lost 30.
Geometry-only is exploratory (two centered outward features are
equivalent, effectively reducing their penalty); adding advisers
did not help. Independent readback reproduced all nine sets of calls.
Cache `c23813c6b12cc91768fe101c930fb6fa96d2a28df7be2b70f31eab96d7668ab4`;
result `31a8ecafadeb088fe525ece85c79259d50b6aa3e020e4eb2f470dad31a0be932`.

Similar turns: in the outward frame compare same-map long pulls
in other folds, weighting R4 location (32 px) and prior movement
(.4 normalized units). Compare a vote to its reflection across
the outward axis, smoothing toward a radial reference. The
opposite-side version rescued 23.5 and lost 15.625 per reshuffle,
mostly on Storm Point. It still lost five net on the original
split. Without the endpoint popularity score its average incremental
gain fell from 7.875 to 1.875. Subtracting the original tilt instead
of rewarding the other side also helped on reshuffles. This could
be correcting a bias, not detecting a game rule.
`7ce4da4aa8bf769cbcbe68f628e01e52672f4cd431a1760dd671ea387f190fcb`;
`53f4a745be6ebb3e43d915a083a0cb2e144604e721f02c13bbb64c8fc29d7b1e`.

Randomly reflecting each training turn in the local term gave a
5th–95th percentile of 138.125–143.5 hits for the eight-split mean
(128 draws), below 150.625. On the original split 153 is inside
141–155. Fixed site and smoothing scores still use real training
outcomes. This stress test is not a p-value or an independent grade.
`cb28829182879235ef704af5da70205bb5b7acc7ee3ab730e8adf4d72e37ce7d`.

Next: on already scored Short Pull and Timing, replay opposite-side
as primary, same-side and subtraction as controls. No changes to
the 402 larger profiles. No promotion or fresh claim.
Forecast digest `00d603a02d53eafa854b8eecc89f0bc620c4783f816aef7adfc1a0229296dfd3`.

### Signed-turn replay · do not adopt

[Published before regrading](https://github.com/cody-raves/Ring-Console/commit/e6414437df5a36161b840278613382462dd0a7c9).
The opposite-side rule changed 56 of 203 Short picks (97 eligible):
**two gains, four losses**. First hits fell 36 → 34, even as mean
IoU increased 50.21% → 50.37%. Retained 201 in 45. Same-side had
33 hits, subtraction 34. Four Bank switches under the primary,
28 hits unchanged; other routes identical. No further signed-turn
weight tuning. All 132 current research tests passed. The internal
245 and fresh validation remain unopened. Keep the reference.
Receipt `67d2ba3bee5fa316d8b88ce9cd6de282963de448e82818d43e2946cc87aa99a5`.

### Can the previous stage supply extra examples?

In the same two historical development sources, R3→4 and R4→5
each roughly halve the radius. Normalize by the measured radius
difference. Edge here means at least .995 of available travel.

| Source / map | Matches | Exact stays, R4 → R5 | Edge, R4 → R5 | Length correlation |
|---|---:|---:|---:|---:|
| Smaller WE | 658 | 5 → 26 | 67 → 34 | .254 |
| Smaller SP | 279 | 2 → 24 | 119 → 108 | .186 |
| Larger WE | 893 | 0 → 13 | 63 → 31 | .174 |
| Larger SP | 1,849 | 0 → 22 | 563 → 350 | .206 |

Within each map and profile, use the 24 closest training R3 parents
to each query R4. Compare parent location at 32 px scale and the
incoming normalized vector in each parent's outward frame at .4 scale.
Transfer the R3→4 movement in that frame, mapping positive lengths
to the corresponding training R5 quantiles; zeros stay zero.
Weight each existing R5 candidate by (.02 + smooth hit vote)^.25.
Mean first hits over eight reshuffles, with no labels from the held
fold, no frozen advisers on the larger archive, no fresh games:

| Rule | Smaller / 937 | Larger / 2,742 |
|---|---:|---:|
| Reference (site / six) | 142.750 | 710.375 |
| Joint without length adjustment | 134.125 | 693.250 |
| Joint, adjusted (primary) | 132.250 | 697.500 |
| Joint, shuffle adjusted movements | 137.125 | 701.750 |
| Change heading only | 137.875 | 691.500 |
| Change distance only | 140.125 | 727.375 |

**Reject joint transfer.** One larger SP R3→4 displacement exceeds
1.01 of available travel. Omitting it as an earlier training example
gives 697.375 vs 697.500, no held games removed. Distance-only
averages all 64 angle votes at each positive distance. The larger gain
is 34.875 rescues minus 17.875 losses, mean IoU .53747 → .53820,
2,706.625 winners retained in 45 vs 2,700.500. Both maps improve in
8/8 reshuffles, but this is post hoc. Test against simpler controls.
The first reporter tried to average an undefined distance subgroup
on the smaller archive. Omit only those inapplicable subgroup summaries
in a separate readback, without changing any of the 18 sealed forecasts.
Calls `81462c8fd229ad7800caa529f2fe31e2b27cc824b6ab9edc1e7bcfdec0c5057d`;
result `97389e0eb175f527411c7883f1012506778d8412f91e90efdb78612ffa30c18a`.

### What portion of the distance gain came from early moves?

Larger geometry archive only. Keep the top heading per distance from
the six-vote field. The previous-stage weight uses 24 training games,
adjusts lengths to training R5 quantiles, then averages the smooth
hit vote over 128 headings. Versus 64 headings this changes one
choice across nine partitions, no hit change. The late rule uses 12
R5 examples and a length tolerance alone. Combine by the geometric
mean of **multipliers**; do not change the six-vote score itself.

| Rule | Original hits | Mean hits over 8 reshuffles | First hits per 100 | Mean IoU |
|---|---:|---:|---:|---:|
| Six | 708 | 710.375 | 25.91 | .53747 |
| Early, map average only | 719 | 720.375 | 26.27 | .53698 |
| Early, local | 723 | 727.375 | 26.53 | .53819 |
| Late, local | 717 | 729.000 | 26.59 | .53848 |
| Combined | 725 | 732.875 | 26.73 | .53897 |

64 within-map shuffles of the adjusted lengths gave means from
715.875 to 721.125. The early and late rules respectively find
33.375 and 35 winners the other misses. Combining gains 3.875 vs late,
six wins / one tie / one loss; change is +4.375 on SP, −.5 on WE.
Keeps 2,706.75 in 45 on average. Independent calculation reproduced
the calls. Different scoring windows and neighborhood sizes confound
this contrast. The 2,742 historical games trained the frozen comparator;
these **cannot** establish a win over it or meet the fresh milestone.
Control `227b2597bba7c1769eb0b097c230e850e817a123037cf1983aba5528be017647`;
combined `a3e70ee139073bdab8a618065be17d494729facc86d31abdbacde7338647f2e0`.

**Replay seal, not fresh.** Same [Timing](genesis-timing-01.md)
bank / peers / stress, 422 games. Only the 243 supported larger
openings may change. Reproduce always-double, routed reference
and late IDs. Compare combined to reference, early/late separately.
No use of the internal 245. Forecast digest
`eaabf8184cffa27dfa9f0ef22559b929181ab4195f62de8ee6f5e00574c7838d`.

### Distance replay, spatial separation and matched controls

[Seal](https://github.com/cody-raves/Ring-Console/commit/76a89615d9c9d50ac0065f0bd25fd5195c6132e6)
before regrading. Same previously scored Timing sources. Combined
vs current historical reference (site on smaller openings, six if
supported on larger ones, otherwise always-double):

| Group | Always | Reference | Combined | Changed | Gains / losses vs reference | Mean IoU before → after |
|---|---:|---:|---:|---:|---:|---:|
| Bank / 155 | 21 | 28 | 28 | 4 | 0 / 0 | 45.88% → 45.83% |
| Peers / 42 | 4 | 9 | 10 | 4 | 1 / 0 | 47.52% → 47.36% |
| Stress / 225 | 22 | 49 | 50 | 31 | 3 / 2 | 48.27% → 49.03% |

Combined kept a winner in 150, 42 and 216 menus respectively.
Small effects with two mean declines. **Do not promote.**
`259c9e5de41c4ca0bebedc59105fe1a4689dee869ab76bf939c8111358c44408`.

Repeat [close path grouping](#close-path-groups-and-replay-of-the-shortening-rule)
on the 2,742 larger development cases. Four partitions per condition,
every group excluded from every fitted component when evaluated.

| Min separation | Six | Late distance | Combined | Combined per 100 | Combined, matched random counts |
|---|---:|---:|---:|---:|---:|
| 4 px | 662.50 | 681.00 | 684.25 | 24.95 | 717.25 |
| 8 px | 479.25 | 491.25 | 486.00 | 17.72 | 719.25 |
| 16 px | 257.75 | 270.75 | 268.50 | 9.79 | 723.25 |

At larger separations, combined trails late. Spatial stress doesn't
estimate general accuracy, but it shows why random splits alone
cannot support a claim of 20% on new matches.
`05a9a202e35720f052224f5eb5f7057d47746711085efe5a458517debe546e3d`.

**Matched ablation.** Replace only the early factor in the combined
rule by a 24-neighbor R5 factor, same retrieval features and kernel.
Eight reshuffles: 732.875 → 727.000, mean IoU .53897 → .53921.
Earlier information helps first hits in 7/8 partitions, but the two
terms may simply be less redundant. The result did not carry over
consistently under spatial stress. 143 tests passed before this ablation.
`612ceaed41ecde211a87d6f8289f414443895b616505013983aeb7c6268be0ab`.

### Reverse movement vs. location alone

Inspired by [Faxer07's reverse-local approach](https://github.com/Faxer07/Ring-PredictV1-Apex/blob/6375eb3e9b7613a1af232ccedccf9be11872fe28/Ring_PredictV2/src/PredictionEngine.cpp#L307-L368).
Independent implementation; no external data, code or constants imported.
Predict R5 from R1–R4. Give every training endpoint one normalized
displacement vote, weighted by its proximity to a hypothetical finish
(16 px bandwidth, two prior votes). Account for how often a location was
available, using training-only inner folds. Integrate the result over the
80% overlap window of each of the same 513 candidates. Compare adding
half its log mass to the reference score with and without local movements.

Eight repeat partitions per **already used development** set. Entries
are average first-pick hits per partition, not independent replications.

| Openings | Reference | With paths | Location without paths | Gains / losses, location vs reference | Mean IoU, reference → location | Shortlist retained, location |
|---|---:|---:|---:|---:|---:|---:|
| Smaller / 937 | 142.750 | 126.375 | 140.625 | 11.250 / 13.375 | 50.05% → 50.16% | 921.125 |
| Larger / 2,742 | 710.375 | 697.875 | 735.000 | 90.250 / 65.625 | 53.75% → 54.06% | 2,708.750 |

**Reject the primary addition.** Local movement blending beat its
constant-weight control alone but hurt both references as an addition.
The secondary location-only term improved the larger set in 8/8 splits
but the smaller one in just 3/8. This does not establish a fresh win.
Next check: keep close paths together at 4, 8 and 16 px versus matched
random partitions. Compare against six, late distance and combined.

An initial guard expected unit adviser mass even with denominator
flooring. Stopped before grading, allowed positive finite mass up to
one, and checked identical first picks. All nine smaller caches match
the initial attempts (keys, folds, picks and support). 153 tests passed.
No deployment. No live screenshots, reserved data or new evaluations.
Run receipt `64e8e4ef3e2101f199a7d5ff60727eaf159788b128d5fdaef4ae5f83ae2e6480`.

### Relative travel and asymmetric terrain

**Historical, 8 repeated partitions per sample.** Compare R3→4
travel against its own typical value around similar R4 positions.
Training games exclude themselves in this ranking. Reweight by
closeness in percentile (width .20), shrink toward geography by
12 effective examples, and compare expected angular hit fractions
at each distance. The adjustment cannot change the leading heading
at a given distance. A lower Brier score for <25% travel is better.

| Profile | Location → percentile Brier | Reference → adjusted hits | Rescued / lost | Mean IoU | 24 shuffled histories, hits |
|---|---:|---:|---:|---:|---:|
| 937 smaller | .11266 → .11296 | 142.75 → 142 | 2.875 / 3.625 | .50050 → .49849 | 141.82 |
| 2,742 larger | .02328 → .02338 | 710.375 → 707 | 13.50 / 16.875 | .53747 → .53583 | 708.73 |

Percentiles did not improve short-pull estimation or first choices.
The shuffles break historical pairings within map and radial band,
not a test of causation. No change to models.
`6348d8604d3fc08c43519893128f576c67c3e3fcd0db8945e76e01a60cc7235a`.

**Outward vs inward free space.** At the smaller profile's proposed
long distances (≥75%), compare the ground inside each candidate disk,
weighted toward its outer vs inner side using the fixed obstruction
raster. Original split: 158→158. Mean: 142.75→144.375, 2.375 gains
against 0.75 losses. A 65 px north shift achieved 144.625; without
site density the change was 142→140.5. Reject as a reliable signal.
`eec667a1e2009943a74f72308379977bd1f816027185fefcdee7e44013453c0a`.

**Fresh intake remains empty.** The [DGS API access notes](https://apexlegendsstatus.com/tournament/api)
do not establish access to complete third-party stage histories.
A synthetic offline adapter exercises separated completed-stage
extracts, modeled on the fields in [Hot-Metal's LiveAPI schema mirror](https://github.com/Hot-Metal/apex-legends-liveapi/blob/main/events.proto).
It requires a separately pinned projection, stage origin, clock and
radius schedule. No live connection or actual event records. A source
custodian must still verify completeness, stages, calibration, identity
and independent publication of the commitments.

**Pre-score replay seal.** Reforecast the same 422 previously scored
[Timing](genesis-timing-01.md#sources-credits-and-exclusions) matches.
Only the 243 supported larger-profile cases can change. Primary:
location-only addition vs guarded reference. Compare six, late and
combined, and retain local paths as a diagnostic. No fresh grade.
`37d290e8e22e64116b51d7bba9037c50111b03264bb9f60fe0359434aa3be999`.

### Supported replay, separated paths and a sparse challenge

[Pre-grade receipt](https://github.com/cody-raves/Ring-Console/commit/c5fd9aa250e5585cae7b7e9bdece6d7c384056ca).
Rerunning from the measured prefixes reproduced calls, old results and
the control on each spent Timing panel. Only d <10 larger-profile calls
can change. The location adjustment multiplies the six-way vote by
the square root of local opportunity-adjusted probability within 80%
hit tolerance. No path-conditioned vote in this primary comparison.

| Panel | Always | Guarded → location | Changes | Gains / losses | Mean IoU | Kept in 45 |
|---|---:|---:|---:|---:|---:|---:|
| Bank / 155 | 21 | 28 → 28 | 12 | 0 / 0 | .45879 → .45896 | 150 |
| Peers / 42 | 4 | 9 → 8 | 15 | 2 / 3 | .47516 → .45804 | 42 |
| Stress / 225 | 22 | 49 → 50 | 57 | 4 / 3 | .48266 → .49560 | 216 |

No consistent benefit. Adding path-conditioned votes gave 29, 7 and 48.
`e8d22b9f8740004d21042b47ce42e3c51275eef39e8496bb562cfa8ad176528e`.

**Larger development only.** Reproduce the previous group partitions,
keeping entire components of nearby R3–R4 pairs together. Average over
four splits each, 2,742 queries per split. No pre-trained comparator
on this data. Matched random partitions preserve map/fold counts.

| Separation | Six | Late | Combined | Location | Six → location mean IoU | Random six → location |
|---|---:|---:|---:|---:|---:|---:|
| 4 px | 662.50 | 681 | 684.25 | 695.50 | .52782 → .53316 | 702.50 → 729.75 |
| 8 px | 479.25 | 491.25 | 486 | 513 | .47389 → .48292 | 703.75 → 726.75 |
| 16 px | 257.75 | 270.75 | 268.50 | 296.75 | .34800 → .37304 | 711.25 → 738 |

Location improved on six in 12/12 grouped splits but only reached
10.82% at 16 px. This is a historical stress diagnostic, not a fresh
win or evidence of transfer. 166 tests passed.
`ed26f97a2f66306812cb3fd49ca1a8187f8bda2bbb1db9dcb34aa6639f46b784`.

**Sparse challenge seal.** Keep all supported and smaller calls.
Test the very same location adjustment against the current fallback
on the other 159 larger cases with d ≥10 in the same 422 Timing games.
Compare unrestricted six, path-conditioned and pressure/location alone
diagnostically. No threshold changes. No evaluation on fresh cases.
`6e6d9ce6e7d10eb620ee2332d2b64f19aaf8948cf8105f0b964a9e4478eccb52`.

### Sparse fallback result — historical replay only

The [forecast seal](https://github.com/cody-raves/Ring-Console/commit/15af14c8353ddd0cd00b8f130388f97dbeb590bf)
reproduced before grading. Guarded uses frozen always-double on the sparse
subset. Only that subset can change; hit, mean and shortlist counts
cover each entire previously used Timing panel. Gains/losses count
crossings of 0.80 first-pick disk IoU versus guarded.

| Panel | Sparse / total | Changed | Guarded → location hits | Gained / lost | Mean IoU | Shortlist kept |
|---|---:|---:|---:|---:|---:|---:|
| Bank | 96 / 155 | 95 | 28 → 27 | 12 / 13 | .45879 → .43772 | 150 → 153 |
| Peer | 12 / 42 | 12 | 9 → 10 | 1 / 0 | .47516 → .50362 | 42 → 42 |
| Stress | 51 / 225 | 48 | 49 → 53 | 7 / 3 | .48266 → .50869 | 217 → 217 |

For reference, unrestricted six / path-adjusted / pressure alone gave
22 / 23 / 24 hits on Bank, 11 / 11 / 8 on Peer and 50 / 52 / 52 on Stress.
Location cuts losses compared with six on Bank but still loses a first
hit and .02108 mean IoU there versus guarded. Keep the fallback. The
direction of the effect is inconsistent; these are not fresh validation
matches. No change to frozen methods, blind records or live predictions.

Receipt: `63ad43a7fbcaf3dc4524503d1b8310eb5a5e6bd4c89d5d7feacda33abe112894`.

### How much of the gap survives comparable histories?

Same historical sources, registration and [credit](#credit). Rebuild
every equal-size library in the 16 draws above, reproducing first
distances and predictions. Compare the same late-three rule in the
smaller vs larger opening profiles, never crossing profiles for retrieval.

| Map | Equal libraries | Overlap-weighted | One-to-one | Pairs per draw |
|---|---:|---:|---:|---:|
| WE | 4.26 → 13.00% | 4.72 → 8.81% | 6.04 → 8.73% | 199.69 |
| SP | 10.04 → 11.16% | 10.81 → 8.69% | 12.14 → 9.45% | 121.56 |

Arrows here compare **archives**, not model changes. Equal-prior,
fold-excluded propensity fit using R4 location, normalized prior
motions, and log(2+d) at neighbors 1 and 3. Overlap effective sizes
WE 433 / 475, SP 205 / 1,120. Alternative: maximize number of unique
pairs with R4 gap ≤80 px, normalized incoming vector discrepancy ≤.50,
same .995 contact status, (2+d) ratios ≤1.5, then minimize scaled
squared mismatch. Average maximum standardized differences on core
features after weighting / pairing: .075 / .238 WE, .092 / .077 SP;
across expanded features .138 / .299 and .261 / .319 respectively.
Residual imbalance, source/schedule confounding and limited common
support rule out causal claims. Receipt
`9b999ac4596568e529af34bf165aef87f8c344e0b0f4c265ac56d9d13bec162d`.

### Can we just take the single closest example?

On the matched subset, nearest alone beat late-three on both maps in
both profiles. Recheck with full reference libraries, using eight
repartitions, no seed choice. Each neighbor proposes the grid disk
nearest to its half-transported R5. Precision reweights the three
smooth hit votes by 1 / (d² + (half of hit tolerance in px)²).
Half mixes the normalized precision and reference fields equally.

| Historical first hits, average | Reference | Three | Nearest | Precision | Half | Half reversed | Any of three, hindsight |
|---|---:|---:|---:|---:|---:|---:|---:|
| Smaller / 937 | 142.75 site | 52.75 | 62.75 | 54.875 | 66.125 | 54.375 | 139.375 |
| Larger / 2,742 | 710.375 six | 634.125 | 620.25 | 647.75 | 667.625 | 505.25 | 1,044.25 |

Half lost to the reference in every repeat. On larger openings it
rescued 72.375 but lost 115.125, mean .5375 → .5309; 45 retained
2,700.5 → 2,704.75. Do not replace the reference. Larger training
archive never receives an adviser pretrained on it.
`29a336e943a8bc76b9fab29935da8e9bc778cd857e7373f477122019d8b3c6c0`.

**Hindsight audit.** Six and at least one of three both won on 636.75
larger games per partition. Three added 407.5 possible rescues, but
missed 73.625 existing six hits. Across all 2,031.625 six misses,
the complete grid had 1,131.375 angle-only remedies, 199.75
distance-only, 75.75 either, and 624.75 requiring both. A moving
choice can shorten to stay; a stay has no bearing. No future outcomes
used for prediction. Receipt
`b1ae19a189e8da568a68202a263f7184258dfd9f3bb68a069520bc340cd5b798`.

**Bracketing control.** Where d₁ ≥10 px, check for R4 triangles
containing the query among 12 neighbors within 1.5 × d₃. Replace
the three local votes, not the broader votes. Compare a non-bracketing
trio with equal replacement count and each gap within 10%, else keep
the reference for that control. At 8 px grouped separation, six /
triangle / control average 479.25 / 479.25 / 477 hits; at 16 px,
257.75 / 253.25 / 258. On the matched subset alone, +2 then −4 vs
six. No consistent improvement. Receipt
`f112aaab3796c535f03755f5112cc1cbad3aad5bcfae802e8220306391ada746`.

**Pre-grade checks.** The offline guarded-reference wrapper rebuilds
the fixed method and separately orders the baseline, checking every
forecast field before requesting answers. Replayed all 625 previously
scored prefixes exactly. An additional completed-stage wrapper pins
each game's R4 clock and raw outcome escrow. 199 tests passed.
Neither verifies the external provenance or publication time of a
future event roster. No new enrollment, internal check or fresh grade.
Historical replay receipt
`89706ee885110bcef80874a1207013364aab06f2b4904860322f34e3b745d604`.

### Do 64 headings at the chosen distance rescue more games?

Larger historical profile, 2,742 games. Within each of four outer
folds, fit the chooser using predictions for the other three folds,
each made from just the two remaining folds. Keep the six-vote
distance and compare its 64 headings (stays locked). Optimize the
log of the total softmax probability on any winning heading, with
a .002 offset and ridge 100. No current game's outcome in its fit.
Same [sources and credit](#credit).

| First hits per split | Original | Eight repartitions, mean | Beats six |
|---|---:|---:|---:|
| Six | 708 | 710.375 | — |
| Reweight adviser scores | 712 | 715.875 | 6/8 |
| Add peer features | 715 | 705.25 | 2/8 |
| Add motion instead | 701 | 714.375 | 3/8 |
| Both (primary) | 718 | 707.75 | 3/8 |
| Both, half adjustment | 712 | 713.75 | 6/8 |
| Both, 1.25× margin | 720 | 712.75 | 7/8 |
| Randomly rotated training answers | 203 | 224.25 | 0/8 |

Primary **reject**: 87 rescues vs 89.625 lost, mean IoU .53747 →
.53796, balanced 45 retained 2,700.5 → 2,703.375. The gain on the
original partition didn't repeat. No model change or fresh grade.
Receipt `6d7b5e909b258886269cda2f431f0f8f9634310e4e224ec540cffe32d3a2fa15`.

### Correction: what did the “location” term actually add?

The earlier 735 vs 710.375 result included **two** signals. Reproduce
both sets of calls exactly, add the regional movement distribution
alone, then weight it by the square root of the observed / expected
ending densities with a +1 smoothing count. Integrate over each hit
window and multiply the original six scores by the square root of the
resulting mass. The original six already include a pressure adviser.

| Historical first pick on 2,742 | Mean hits | Mean IoU | Retained in 45 |
|---|---:|---:|---:|
| Six unchanged | 710.375 | .53747 | 2,700.5 |
| Extra movement | 727.375 | .53809 | 2,710.125 |
| Site ratio alone within movement-weighted windows | 708.25 | .53839 | 2,701.75 |
| Both | 735 | .54055 | 2,708.75 |
| Both, adjust heading at original distance | 716.5 | .53962 | 2,701.875 |
| Both, take adjusted distance, original best heading there | 733.25 | .53889 | 2,707.5 |

Site after movement: 20.25 rescues vs 12.625 losses, positive in
8/8 repeats. Shifting the map lookup 65 px east/west gives 727.625 /
726.25; reversing the ratio gives 718.75. The last row changes only
the distance decision, but uses the full joint score to do so.
Neither adjustment isolates a physical rule.

**Separate libraries.** Use two folds for six and the extra movement
model and one equal-sized map-matched library for site estimates.
Six 624.25 → extra movement 650.75 → both 655.375 (shared) or
656.25 (disjoint). Difference fluctuated from −15 to +18, positive
in 4/8 repeats; disjoint also uses more unique training games.
No consistent independent-library advantage. Same games as above,
not eight independent samples; no new enrollment. 206 tests passed.
[Sources and credit](#credit). No changes to models or blind records.
Receipt `5a4658841d746eae24b77572ab1306af580f78e931d700f0738b201356efe6ba`.

### Is it just safer to call inside the edge?

**Historical decomposition.** On 2,742 larger games, the combined
adjustment's distance decision added 22.875 hits on average over eight
repartitions. Of those, 13.625 came from switching 100% → 87.5%.
If all distance changes keep the old bearing (stay remains stay),
710.375 → 725.125 but mean IoU .53747 → .53586. Reselecting the
original field's best bearing at the new distance reached 733.25
and .53889. 261 distinct games ever rescued, 157 ever lost, 14 both.
These are repeated observations, not 21,936 games.
Receipt `a99fc48c008223e2571253823c4373385721f77d8b62f57c7232966ea45d5ee7`.

**Null:** assuming centers uniform over the legal disk, an 80% hit
window covers 1.4703% of that disk at full travel and 2.7663% at
87.5%. Multiply six by the square root of this exact area fraction
or use different travel distributions instead. For regional radius,
average the extra regional movement model over bearings at each
of its 18 distances before integrating each candidate hit window.
This preserves angular ordering within each distance; it still uses
the six original advisers, which include a directional vote.

| Extra multiplier | Larger hits / 2,742 | Mean IoU | Larger retained | Smaller hits / 937 |
|---|---:|---:|---:|---:|
| None: six / site | 710.375 | .53747 | 2,700.5 | 142.75 |
| Uniform disk | 694.75 | .53869 | 2,698.25 | 129.5 |
| Map distance histogram + uniform angles | 719.125 | .53253 | 2,702.875 | 127.75 |
| Regional distance + uniform angles | 733.5 | .53781 | 2,707.5 | 133.25 |
| Regional, allow only shorter | 723.25 | .54158 | 2,702.875 | 133.25 |
| Full movement | 727.375 | .53809 | 2,710.125 | 136.875 |

The area adjustment lost to the reference in all eight larger splits.
Regional distance rescued 60.875 and lost 37.75 vs six; vs full
movement it gained 51.25 and lost 45.125. It did not improve the
smaller site predictor. No universal cap, no changes to the models.
210 tests passed. [Sources and credit](#credit).
Receipt `3c058c88fcbe0cc070e96aaa516239ae68f39126ea58589e2ccba8a34ad2f38e`.

**Historical replay seal:** [Timing panels](genesis-timing-01.md#sources-credits-and-exclusions)
only; regional distance vs guarded six, change only 243 supported
large-profile calls of 422. Controls: uniform disk, map distance, full
movement, shortening with and without re-aiming, location + movement
and its distance decision. No fresh grade. Report panels separately.
Forecast receipt `8e4be5530c06c3463357aca2319dc4c06c53e986a795b7d3011b13eb92ac7b74`.

### Regional travel replay · historic only

[Forecast digest](https://github.com/cody-raves/Ring-Console/commit/0bb353e243cb51244026bd76a137e1a7cb75d031)
published before rereading the old answers. Reproduced baseline, guard
and earlier location predictions; independent scalar disk check. Primary:
regional distance with uniform bearings for the extra vote. Same
[historical panels and credit](genesis-timing-01.md#sources-credits-and-exclusions).

| Panel | Always | Guard → regional | Changes | Gained / lost | Mean IoU | Kept in 45 |
|---|---:|---:|---:|---:|---:|---:|
| Bank / 155 | 21 | 28 → 28 | 11 | 0 / 0 | .45879 → .45528 | 150 |
| Peer / 42 | 4 | 9 → 11 | 5 | 2 / 0 | .47516 → .47595 | 42 |
| Stress / 225 | 22 | 49 → 52 | 38 | 4 / 1 | .48266 → .49436 | 218 |

The uniform disk control got 28/9/49, the map-wide histogram 28/11/50,
and full movement 28/7/49. Allowing only shorter regional adjustments
gave 28/10/49 with or without re-aiming. The primary didn't help bank
hits and hurt its mean. Small peer sample; stress had prior R3 exposure.
No pooling, promotion or fresh claim. Receipt
`e5c5570fedbb0a6b6bb771362e494e82118d754cd54431e19c8bbdeee4e061f4`.

**Source audit:** [Wang et al. §III](https://arxiv.org/html/2612.01565v1#S3)
describe 3,218 unique historical matches and stage timelines, including
some incomplete timing. Their [companion study](https://arxiv.org/html/2612.25746v1#S2)
references the same corpus. No separately verifiable archive of eligible
events located; no matches enrolled or results consulted from this lead.

### How much travels beyond close examples?

Repeat the earlier connected-group stress at 4/8/16 px joint R3–4
separation. Keep entire components on the same side of the split.
Each row averages four divisions of the same 2,742 development games.
Matched shuffles preserve counts within maps, not geographic separation.

| Gap | Six → regional distance | Mean IoU | Regional / 45 retained | Full extra movement | Location + movement | Matched shuffle, six → regional |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 662.5 → 687.25 | .52782 → .52833 | 2,702.5 | 692 | 695.5 | 702.5 → 723.75 |
| 8 | 479.25 → 488.75 | .47389 → .47326 | 2,696.75 | 508.25 | 513 | 703.75 → 720.25 |
| 16 | 257.75 → 268.5 | .34800 → .35036 | 2,683.5 | 298.25 | 296.75 | 711.25 → 722.25 |

Regional distance improved hits vs six in all 12 separated splits,
but its absolute rate fell from 25.06% at 4 px to 9.79% at 16.
The extra heading information helped more with broad separation.
No comparison here to always-double, which trained on this archive.

All 24 call files sealed before scoring. The first reporter rejected
the undefined mean on the empty d <10 stratum at 16 px. A separate
reader checked all seals, group assignments and previous control counts
and recorded the unavailable mean as null without changing predictions.
Receipt `e5c01244245d90603542719552a1603c4de525edf0419fec961eaf09be14a77b`.

**Is history informative for distance?** On the eight ordinary repeated
partitions, fit 96 extremely randomized trees per training fold, minimum
leaf 24. Targets are exact fractions of uniform headings reaching .8 IoU
at each of the nine distances. Add the square root of predicted fractions
(2% training mean, +1e−6 before the root) as a multiplier on six scores.
As a control, permute the past movement features together in each map
and 50 px radial band, training only. Six remains unshuffled in every arm.

| Extra predictors | Mean first hits | Mean IoU | Coverage MSE, lower better |
|---|---:|---:|---:|
| Map and R4 radius from panel center | 734 | .53721 | .004894 |
| Also R4 coordinates | 731.125 | .53802 | .004892 |
| Also R3→4 movement | 734.125 | .53858 | .004883 |
| All preceding movements | 733.25 | .53784 | .004871 |
| Shuffled preceding movements | 733 | .53750 | .004908 |

All movements beat the shuffled coverage error in 8/8 but the first-hit
count in only 2/8. The simpler regional distance adjustment got 733.5.
The incremental information did not buy reliable selection gains.
No fresh or internal evaluation. 213 tests passed. [Credit](#credit).
Receipt `f1a4fc84a5d10877cd63cd5f7ca61cdbd192a446e4102d8de5ab84ba0a73d151`.

### Is the comparison fair across historical sources?

On the larger profile only, the 42 peer and 225 stress prefixes share
the development coordinate spacing and phase and identical R2–4 radii
on each map. SP R1 differs (403.743 rather than 410.361 px) for 13/36
peer and 210/217 stress versus 0/1,849 development SP games. All 135 bank
prefixes instead use a coarser .08270 px grid. Even there, under nearest
rounding with radii fixed, the weighted R3–4 distance to a development
example can shift by at most .075 px. This does **not** exclude systematic
registration differences. Prefix-only receipt
`3f1bbd515d66654c6dba877ee49ea0550fb507f18b6eff9b7f6ef246301d46d8`.

**Historical diagnostic, before regrade.** Use the same three training
folds to predict the held development fold and its assigned Timing rows.
Run unguarded geometric six and regional-radius without fallback. All eight
repartitions reproduced both original development picks for every game.
Compare six to development donors on the same map and fold, first all,
then 12 nearest by log(2 + distance) for training neighbors 1, 3 and 12.
Sensitivity checks also match R4 position and incoming motion, then vote
concentration. Match with replacement, no outcome matching. Reuse the
same 2,742 development and 135/42/225 previously examined Timing games:
not independent trials, not fresh, no pooling, no selector change.
[Credit](#credit) and [Timing sources](genesis-timing-01.md#sources-credits-and-exclusions).
Predictions and donor weights: `3b9b0edc6ecc63fd4b858892ac6e1a9457edfd669d5f3d9856484b81a9c02145`.

| Larger profile | Six: map only | + neighbor distances | + context | + vote concentration | Observed six | Observed regional |
|---|---:|---:|---:|---:|---:|---:|
| Bank · 135 | 24.44% | 18.55% | 20.07% | 20.80% | 13.52% | 14.91% |
| Peer · 42 | 28.29% | 25.30% | 26.09% | 25.67% | 20.83% | 23.21% |
| Stress · 225 | 29.70% | 27.19% | 26.78% | 26.87% | 19.00% | 20.83% |

First four columns are standardized development rates for six, not new
predictions. The stress shortfall vs matching on neighbor distances ranged
from 6.0 to 11.2 percentage points. The maximum imbalance of the three
distance means averaged .032 development SD there, but .217 SD for bank,
so the bank adjustment is less convincing. No evidence of a unique cause.
Regional increased mean IoU from .3951 to .4061, .4828 to .4866 and
.4906 to .4990 respectively, while retention changed from 98.61% to
98.70%, 99.70% to 97.62% and 97.00% to 96.89%. These are **unguarded**
historical controls, not replacement calls or validation. 216 tests passed.
Receipt `b4c7510eb1dbc07c536e1ea61651942b5f94ad6c1021ac63f65e3905f9711121`.

### Storm Point · does the R1 schedule matter?

Use the 1,849 Placement SP histories above and 1,448 spent openings
with R1 30,500 instead of 31,000 but identical R2–5 sizes. Re-read the
corrected [Contrast](contrast-64-01.md) (800), [Preferences](genesis-preferences-01.md)
(400) and [Diverse](genesis-diverse-01.md) (248) intakes against all
three published receipt chains. No old predictors, no held-back records
beyond the games *already graded* in those three studies.
[Credit](#credit): Placement.gg via akilatrades, Overstat, ALS, ALGS,
Eastiro registration; reverse-geometry motivation from Faxer07.

Use eight repeated stratified four-fold partitions. Every development
game is forecast out of fold by six and regional-radius using three
equal-sized libraries: 1,086 from the first schedule, 1,086 from the
second, and 543 each. Also compare the entire 31k training fold complement
to adding all eligible 30.5k training games. Score separately on the two
development groups. Secondary diagnostic: SP peer (36) and stress (217)
from spent Timing, never used to train. No fallback, hidden adviser,
deployment, or fresh or internal grade. No selecting the best partition.
A schedule difference can reflect era or population; it is not an intervention.

Plan: `81fd32b47389b6c057ffe9e7287e071bb9b364d7e84a1ff9a8fbbea5bed34c12`.
Scorer: `6d0b0728a2f117fdbbfb8b33146c52795f24be7c400b7847aca92dc9b3f6cced`.
Verifier: `fde05eb22b8d003a0a27d994933eb20afcf3a51e04066755f9b361c9d58587f1`.
Eight-part prediction seal: `b0dd3a1518de4090455d5a8e84cf93753a5e4ac7c351167ca85e1ed764e90410`.

**Result.** Eight-repeat mean first-hit rates, six / regional, in percent.
The 1,086 columns compare equally sized libraries. The last two add examples;
they do not isolate a schedule effect.

| SP tests | 31k · 1086 | 30.5k · 1086 | Mixed · 1086 | All 31k train | Both train |
|---|---:|---:|---:|---:|---:|
| 31k / 1,849 | 27.45 / 28.05 | 25.47 / 26.18 | 26.08 / 26.82 | 29.64 / 30.21 | 31.96 / 32.72 |
| 30.5k / 1,448 | 24.95 / 26.09 | 23.67 / 25.03 | 24.59 / 26.01 | 26.33 / 27.58 | 28.65 / 30.50 |
| Peer / 36 | 21.53 / 23.61 | 15.97 / 16.67 | 20.14 / 21.53 | 26.74 / 27.43 | 23.96 / 26.04 |
| Stress / 217 | 18.20 / 19.53 | 19.70 / 20.97 | 19.41 / 20.74 | 18.72 / 19.99 | 22.52 / 24.08 |

No general advantage to matching the starting size: the 30.5k group
itself did better with the opposite library. Adding examples improved
both rules on both development groups and stress in all eight partitions,
but only twice each on peer. For regional, mean IoU changed .5653 → .5799,
.5423 → .5637, .4932 → .5216 and .5001 → .5159 in row order. Both-library
45-site retention was 98.75%, 98.46%, 100% and 97.52% respectively.
Same games across repeats. No claim about always-double, or a fresh win.

Independent check: 160 training libraries, 142,000 nearest-example distances
and 1,280 sampled picks reconstructed. Second disk calculation agreed;
219 tests passed. Receipt
`3b05083033bd8fce438bfa31813b32b4aed735405b3bfa86a44f29efc2273d02`.

**Follow-up forecast seal.** Repeat the archived Timing replay with
the original 10 px guard. Change only larger SP, using all 3,297 library
games. Reproduce previous six and regional calls first. Compare with
each corresponding smaller library, and with always-double. Split the
change into replacement where already supported vs replacing fallback
only where the extra examples bring a query below 10 px. Same three
spent panels separately; no change to the frozen reference.
`5bccaecb700ea42e4753874b9f11327b1a92e2c29cc77a96f60adc0ea179f293`.

### What did the added examples actually rescue?

Same historical Timing panels. The two arms below use the original
10 px cutoff throughout. Within each cell: six / regional, **first hits**.

| Panel | Always | Prior | Change existing only | Newly supported only | Change both |
|---|---:|---:|---:|---:|---:|
| Bank / 155 | 21 | 28 / 28 | 27 / 27 | 29 / 30 | 28 / 29 |
| Peer / 42 | 4 | 9 / 11 | 9 / 8 | 9 / 11 | 9 / 8 |
| Stress / 225 | 22 | 49 / 52 | 50 / 54 | 50 / 54 | 51 / 56 |

The expanded library newly supported 4, 6 and 24 games respectively.
For regional, those games gained/lost 2/0, 0/0 and 3/1 first hits; the
already supported changes gained/lost 0/1, 1/4 and 11/9. This explains
why simply swapping libraries lost three peer hits despite higher overlap.

For regional changing both, mean IoU rose from .45528 to .46468, .47595
to .50770 and .49436 to .51659. Retention was 150/155, 42/42 and
219/225. Versus always-double: 9/1, 6/2 and 44/10 rescues/losses.
**29/155 (18.71%) and 8/42 (19.05%) still miss 20%.** Stress reached
56/225 (24.89%), with prior R3 exposure. Newly supported only is a
hypothesis, not a replacement selected on these replays. Do not pool.
No fresh validation, no promotion. [Attribution](#credit).
221 tests passed. Receipt
`fff81164fbd4c785a273581ab756d750739b2e50e6e1d16c9ba2af5dd3ae0c31`.

### When should additional examples change a pick?

**Development only.** Reuse the sealed eight SP partitions. Use regional
on both sides even when sparse; no always-double (trained on Placement).
New coverage means d fell from ≥10 to <10 px. The 31k group averaged
26.75 extra hits per 220.625 newly covered games; the 30.5k group
19.375 per 186.5. Even in already covered games there were 9.75 and
21 additional hits. Restricting changes there to ≥25% closer examples
gave +5.625 and +9.875 instead; restricting to moves under the .8-IoU
center tolerance gave +6 and +2.375. A closer example helps, but those
simple filters leave wins behind. These deltas compare geometric controls,
not replacing always-double. Receipt
`8e7db3d50dddb759a9e5a42d6b0a8d980f27114d4f82712ec7a0a4e7e06fa9d1`.

For previously supported rows only, compare the two picks by a weighted
mean of sigmoid votes for their proximity to earlier sites, vectors and
midpoints (width .035 of travel, equal transports). Soft vote margin =
expanded minus original. Primary: exclude every one of the two libraries'
12 late and 12 parent neighbors, then take the closest 12 remaining by
late distance. Those examples can still contribute to the regional prior.
Compare to reversing the vote. Average hits across eight repeats, not
independent events:

| Regional decision | 31k (mean n=1,324.625) | 30.5k (mean n=1,026.5) |
|---|---:|---:|
| Original library | 451.375 | 314.875 |
| Expanded | 461.125 | 335.875 |
| Exclude all local nominations | 458.125 | 330.500 |
| Reverse that vote | 454.375 | 320.250 |
| Nearest 12 including nominators | 466.750 | 338.125 |
| Exclude the two sets of 3 main nominators | 464.750 | 332.250 |
| Same exclusion, revert only below −.05 | 466.250 | 339.375 |

Reject the primary. The last secondary rule gained/lost 18/12.875 and
13.75/10.25, with mean IoU .59222 → .59670 and .57761 → .57972.
It improved first hits on 7/8 and 6/8 repetitions. The broader local
votes overlap; this is a hypothesis chosen after comparison, not proof.
[Credit](#credit). Receipt
`4c0b88850cf8ee3af0f75c10cc75a681b3d0184db6639ca98bf9903d328ba87b`.

**Source review.** [Bohedata](https://www.bohedata.site/) lists its
source as Apex Legends Status. [ApexMapViewer](https://www.apexmapviewer.com/)
describes ALGS/Overstat sources and keyed API access. These may overlap
existing archives. No verified unexposed event roster, IDs, projection
or authorized staged intake from either one. No games enrolled.

**Historical replay design.** Apply the −.05 rule unchanged to originally
supported larger SP only. Primary comparator: expanded regional under
the same 10 px guard. Record zero cutoff, inclusion and strict exclusion as
controls. Repeat spent Timing panels separately. 225 tests passed.
Prediction digest: `d9e00eb734b46c8872fa56be2208760629b484cf60d565bfc0cc48bd92b6203c`.

### Vote replay: do not replace the expanded rule

[Forecasts sealed before historical regrade](https://github.com/cody-raves/Ring-Console/commit/506bfe4376d8afd402cee0a7654553619a532f1f).
The −.05 override rescued one hit in each of bank and peer but lost
two in stress. Against the expanded regional control:

| Spent panel | Changed | First hits | Mean IoU | 45 retained |
|---|---:|---:|---:|---:|
| Bank / 155 | 3 | 29 → 30 | .46468 → .46269 | 150 |
| Peer / 42 | 3 | 8 → 9 | .50770 → .51084 | 42 |
| Stress / 225 | 9 | 56 → 54 | .51659 → .51392 | 219 |

Other first-hit counts (bank / peer / stress): zero cutoff 30/10/50,
include nominators 29/9/54, strict exclusion 30/9/55. No rule improves
all three. Stop tuning this switch. No new matches, interventions, or
blind scores. [Sources and credit](#credit). Receipt
`2d2b4bcd2ebfb3eb1f29a96449977a7290117bd25c25fbfd1e7348db2f4b2aa3`.

### Independent R5 comparison

**First question for a collaborator:** Can you identify a future batch of
World’s Edge or Storm Point events, with stable game IDs and measured
circle centers and radii, where a third party can hold back R5?

At first we only need the source, map names, proposed event window,
coordinate convention and whether the records can be split by round.
Please don't post IDs, screenshots, replays, private links or later
rings in an issue. This is a protocol outline, **not** an enrollment.

1. **Before play:** agree on permission, independent custody, whole
   events, a fixed sample minimum and end date, the two methods and
   scoring rules. Register hashes and timestamps outside the scoring
   machine. Verify stage numbering, clock and 1,355 px map registration
   on separate controls. No grading on the control matches.
2. **After the window closes:** the custodian accounts for every game.
   Screen privately by source/event, UTC start, game ID and aliases,
   per-game provenance digest, map, radius profile and measured R1–2.
   Check duplicate IDs, receipts and joint R1–2 centers within 6 px
   against prior games and the batch. Freeze the inclusion report.
3. **Predict:** release R3–4 in the same order, never R5. Independently
   commit the salted R5 packets and normalized answers; keep both
   private. Publish the prefix and prediction digests before release.
   No cherry-picking games, late substitutions, previews or refitting.
4. **Reveal once:** compare the registered challenger against frozen
   always-double on identical games. A hit means first-pick disk IoU
   ≥.80. Target ≥20% hits, more hits with two-sided exact paired
   McNemar p < .05 and no decrease in mean IoU. Report rescues/losses,
   uncertainty by event and 45-choice coverage (aim ≥95%) separately.
   Missing stages or a failed receipt require review, not replacements.

Publish aggregates, methods, attribution and receipts only. A comparison
with another predictor would need its own agreed protocol. See
[the data and research credits](#credit).

### Is voting too sensitive to three close examples?

Same eight partitions of 1,849 / 1,448 historical Storm Point games,
with both schedules available in the training folds. **Primary:** within
the 12 nearest training games by R3–4 distance, choose eight without
replacement and let the nearest three of those vote. Average raw site,
midpoint and shift votes across all 495 subsets before normalizing each
field. Leave the broader votes, cone and regional travel term unchanged.
For a zero-based third index c, each possible leading triple occurs
C(11−c, 5) times. Verify against enumerating all subsets directly.
Secondary comparisons include taking four neighbors directly, dropping
the nearest and reversing the marginalized weights.

No adviser trained on these games, no fallback or internal or fresh grade.
[Credits](#credit). Plan `44c60a65b7aa5bbe6d7880da0534509cf93b7d75227be3db12036a4578a1e432`.
Independent verifier `01fca2da75030a456b461e9e43909a7e58fc2a2e4a13855566bc4d675139db4b`.
Prediction digest `d2b45b8aa09692208c7f98677fcf53377dc17b6fe15933473e33beb77eea1b87`.

### Keep the closest match, reduce its influence

All 384 sampled IDs matched independent enumeration. Mean over the
eight historical partitions. First picks with disk IoU ≥.80:

| SP group | Regional | Eight of 12 | Gained / lost | Mean IoU | Retained in 45 |
|---|---:|---:|---:|---:|---:|
| 31k / 1,849 | 605 | 621 | 58.50 / 42.50 | .57991 → .58605 | 1,827.875 |
| 30.5k / 1,448 | 441.625 | 453.625 | 44.875 / 32.875 | .56365 → .57155 | 1,431 |

Eight improved first hits on 8/8 and 7/8 repeats. Gains were +14.25
and +10.5 within 10 px versus +1.75 and +1.5 elsewhere. Dropping the
nearest instead cost 65.375 and 50.625 hits. Counted as changes relative
to regional, weighting just the first three with the new weights gave
−1.75 and +1.5; adding a fourth directly with ordinary smoothing gave
+14.25 and +6.75. Using six-element subsets gave +20.875 and +18.125.
No selected subset size, no fresh or internal grade. 227 tests passed.
Receipt `e8487c4d546dbfc3a78ffab35732299796137930507d882f70c19b646815b189`.

**Do not generalize to WE.** Reproduce regional on the earlier eight
splits of 893 WE development games. Eight changed 161.75 → 161.875
hits (+21 / −20.875), winning only 4/8 repeats. Mean IoU .47850 → .48058,
45 retained 880 → 879.875. Six-element subsets reached 168.625 (7/8),
four reached 170.125 (8/8); dropping the closest fell to 132. Receipt
`520973253b01faf6fd910daae5596bd0695e99817cb3cbb3fa9db89314643866`.

**Timing diagnostic.** Regrade the same historical bank, peer and stress
panels, changing only the supported larger profiles, both maps, from
expanded regional to eight of 12. Six, four, direct fourth neighbor
and dropping nearest are secondary. Leave all other calls unchanged.
No outcome-based exceptions, no fresh validation or model change.
Predictions: `11c683a4a932333d1ba060300d9dee52aaa73dbcfa40dd8a44b5e3ef1296aa9d`.

### How far did the subset gains transfer?

Reproduced the frozen historical calls, support mask and previous hit
totals. This is the same spent [Timing archive](genesis-timing-01.md#sources-credits-and-exclusions),
with the same credit, qualifications and no promotion.

| Group | Always | Expanded → eight | Gained / lost | Mean IoU | 45 retained |
|---|---:|---:|---:|---:|---:|
| Bank / 155 | 21 | 29 → 28 | 0 / 1 | .46468 → .45995 | 150 |
| Peer / 42 | 4 | 8 → 9 | 2 / 1 | .50770 → .51503 | 42 |
| Stress / 225 | 22 | 56 → 61 | 7 / 2 | .51659 → .53722 | 217 |

Secondary first hits, same order: six 29/7/62, four 28/7/60,
fourth added directly 29/9/60, nearest removed 28/11/55. All primary
net changes were on SP. In the bank's 13 supported WE cases, expanded
and eight both scored 0/13. Do not conclude the WE rate is zero.
Stress is R3-exposed, not a substitute for fresh results. Receipt
`c2d1a3d41a1aa267941341d661e3c7d4f1dd421c3047d7a1ca954b2bb73090bb`.

### Are useful examples available in the first place?

Larger profiles, historical Timing bank only (59 WE, 76 SP). Use the
same development splits per map, same three training folds for each pair.
Assign each bank game once per partition. Pair it to a unique held
development game using only R1–4. Maximize number paired subject to
(2+d) ratios ≤1.25 at neighbors 1, 3 and 12, same side of 10 px cutoff,
then minimize mismatch of distances, position and prior movement.
Stricter check: radial position difference ≤90 px and incoming fraction
difference ≤.25. No replacement for unmatched cases.

Each neighbor suggests one of the 513 disks by shifting its historical
endpoint by half the R4 difference, then snapping to the grid. Primary:
did any of 12 reach .80? Also report the first one and first three.
This is a **hindsight availability check**, not the ceiling of the
full grid or a new selector. Assignment and proposals:
`9415ff370851a0a40eadcf0c1f6537a3839b0da22fb53de85a0370735d64e6c0`.

**Matched availability.** Within each map sum successes over matched
appearances and divide by the number of those appearances, keeping the
two sides paired. Eight reuses, not eight new samples. Entries are bank
vs held development percentages. Sample sizes are averages per repeat.

| Map | Matched | First | Any of three | Any of twelve |
|---|---:|---:|---:|---:|
| WE | 46.375 / 59 | 8.63 vs 11.32 | 15.36 vs 20.75 | 31.00 vs 37.47 |
| WE stricter | 34 / 59 | 8.82 vs 12.13 | 17.28 vs 23.16 | 33.46 vs 43.75 |
| SP | 64.5 / 76 | 18.02 vs 18.41 | 27.13 vs 34.11 | 52.71 vs 53.10 |
| SP stricter | 52.125 / 76 | 19.18 vs 21.82 | 29.98 vs 37.41 | 56.35 vs 57.55 |

Mean nearest distances were 22.60 vs 22.03 px on WE and 14.09 vs 13.44
on SP. All 59 WE and 76 SP bank games (including unmatched) averaged
15.5 and 37.375 hindsight hits among 12. The WE primary shortfall was
present across all eight splits. On SP, hits appeared later in the list,
but by 12 the matched difference was small. This does not establish a
cause or give a deployable hit rate. The wider 513-site search and
blended votes can choose outside these twelve. No validation, blind
or production changes. [Credit](#credit). 229 tests passed. Receipt
`2997906bb5c014760ade70209ca42b70f40b867e7fc6da333baf033727b57d72`.

### What if nearby matches suggest unreachable sites?

Larger historical profiles, same eight partitions and 513 legal choices.
A raw historical endpoint may fall outside the feasible disk for the
**query**. It is not an illegal forecast: it can still support nearby
legal choices. The primary comparison moves such sites and midpoints
radially onto the boundary, without changing shifted vectors, the three
broader fields, or regional term. Two controls: original three nearest
and [eight of twelve](#is-voting-too-sensitive-to-three-close-examples).
Independent direct enumeration reproduced 128/128 sampled IDs.
[Sources and credit](#credit), including Faxer07's reverse geometry
inspiration. No use of models pretrained on this archive.

| Group | ≥1 / all 3 raw sites outside | Three: original → project | Eight: original → project | Eight gained / lost | Eight mean IoU |
|---|---:|---:|---:|---:|---:|
| WE / 893 | 68.0% / 9.7% | 161.75 → 159.25 | 161.875 → 154.625 | 16.625 / 23.875 | .48058 → .47092 |
| SP / 1,849 | 59.9% / 8.0% | 605 → 603 | 621 → 612.375 | 25.25 / 33.875 | .58605 → .58168 |
| SP / 1,448 | 59.5% / 8.1% | 441.625 → 435.75 | 453.625 → 445.125 | 16.5 / 25 | .57155 → .56801 |

Dropping the whole example from all three local votes if the site was
outside (renormalize; unchanged on empty) left eight at 149.875, 574.875,
437.375 hits. With a .005 normalized allowance: 151.5, 577.125, 440.
Filtering only sites or midpoints beyond one hit tolerance changed few
calls (eight: 163, 622, 452.375). Segment adjustments, reflecting, or
filtering each channel separately did not give consistent gains. All
variants kept over 98% in 45. Do not promote or spend another transfer
replay on these changes. Historical only; 233 tests passed.
Forecast `ce72b678bfc6b2bbc215e4b071a7aedd2e812221397537c1a6ea4a67a55c61dd`.
Receipt `df5412df8862cb0f56672c072fa4a082669997c4e26a1f318172602fefdf96e2`.

### How precise should a neighbor vote be?

Large historical development partitions only. Previous local sigmoid
width .035, normalized by R5 radius. Change the three local fields only.
Primary: use sqrt(.035² + (d / (5 × radius))²), capped at .14, with
each neighbor's total vote integral in the plane kept constant. Negative
control: reverse the widths within ranks 1–3 and separately within 4–7.
Fixed wide: .070 for all local votes. Shared: use the second neighbor's
width for the group. Other fields and regional factor unchanged.
[Sources and credit](#credit). The 237 tests include numerical checks
of that integral. First-pick hits averaged across eight reuses:

| Group | Eight | Scaled | Reversed | Fixed wide | Shared | Wide gains / losses | Mean IoU before → wide |
|---|---:|---:|---:|---:|---:|---:|---:|
| WE / 893 | 161.875 | 163.625 | 166.625 | 164.875 | 164.625 | 13.75 / 10.75 | .48058 → .48307 |
| SP / 1,849 | 621 | 626.375 | 618.25 | 628.875 | 630.25 | 31.75 / 23.875 | .58605 → .58968 |
| SP / 1,448 | 453.625 | 454.625 | 452 | 457.5 | 458.25 | 20.625 / 16.75 | .57155 → .57490 |

Fixed wide helped in 7/8, 7/8 and 6/8; 45-site retention 878.75,
1828.75, 1432.5. The simpler regional control also improved with .070
(161.75 → 166.125, 605 → 612.375, 441.625 → 446.5). The primary scaled
width has not shown why distance would be the cause.
Forecast `e5f3400901d96d7224b7f090487c2c951f321ea68cf61c51f6a77764bafe931a`.
Receipt `dfc4e90b9f7f2ba4456abc077df6b5667429d4262e381dbb14f80b6e19ba0d52`.

**Spent Timing replay.** Post-hoc comparison: eight vs eight fixed wide
for supported large profiles (d < 10 px). Same small and sparse fallback.
Secondary: scaled, reversed, shared and regional wide. Same games,
qualifications and [credit](genesis-timing-01.md#sources-credits-and-exclusions).
Forecasts `656d2641968cbde986f6da7b34cad2b1e545c4c35447692183f775794044aee3`.

### Vote width replay and provenance check

Historical only. Reproduced all earlier control calls and counts. No
reason to change the selector: no panel gained hits and all three lost
mean overlap. Do not retune on these panels.

| [Timing](genesis-timing-01.md#sources-credits-and-exclusions) | Frozen always | Eight → wide | Gained / lost | Mean IoU | 45 kept |
|---|---:|---:|---:|---:|---:|
| Bank / 155 | 21 | 28 → 28 | 1 / 1 | .45995 → .45972 | 150 |
| Peer / 42 | 4 | 9 → 8 | 0 / 1 | .51503 → .49635 | 42 |
| Stress / 225 (R3-exposed) | 22 | 61 → 59 | 1 / 3 | .53722 → .53103 | 217 |

Scaled 28/10/59, reversed 28/8/59, shared 27/8/59, regional wide
29/10/54. No fresh or internal score. [Research credits](#credit).
Receipt `735e79299bb6002f375379532973f7980823385c372bd36f8a1ab7a506074809`.

**Future validation, synthetic rehearsal only.** The original intake
checked historical IDs and openings, but source receipts only within
the new batch. A synthetic old receipt passed under changed IDs and
geometry. This does not establish a collision in real data. For any
future comparison require the additional preflight at intake and again
before forecast and grade. Before play independently pin a receipt
inventory covering all prior opening rows and IDs/aliases. After close
obtain an independently pinned ordered event manifest covering **all**
games, even excluded games. Abort on incomplete accounting, a historical
receipt collision or digest drift; never repair by silently omitting
matches. Keep the original peer vetoes and minimum. Independently
approve the preflight code and its result before later stages. The
original route alone is insufficient. A separate custodian must still
verify completeness, provenance, dates and actual upstream identity.
No such roster has been enrolled. 244 tests passed.
Preflight `965410b4b5737097751adc796f20fa7c8aa32d5d14c286311f4ea1a8c7d5c848`.

### Equal budgets and geographic generalization

Historical Placement data only ([credits](#credit), including Eastiro
registration and Faxer07's reverse-geometry inspiration). Four partitions
per condition; every query held out once in each partition. The sealed
tables have no event or start time; hash order is not chronology.

Within each map connect R3–4 paths with weighted distance d ≤ .375 ×
R5 radius (11.28 px WE, 9.93 px SP). Keep entire components together
in four folds. WE: 531 components, largest 18; SP: 724, largest 187.
For the random control shuffle fold labels within map and R1 schedule.
Resample 640 training games per fold without replacement, SP 320 per
schedule. Train **all** fields from that subset. Use the same random
priorities for three draws: uniform, favoring common prefixes or
favoring less common ones. Multiply or divide exponential priorities
by the training-only count within .375, keeping the smallest values.
Full = all three other folds, ~670 WE or ~2,473 SP. The SP schedule
mix is fixed for the 640 arms, not for full: it isn't solely a size
intervention. No pretrained predictors or fallback.

| First hits, eight of twelve | Uniform 640 | Common 640 | Diverse 640 | Full | Mean IoU, uniform → full |
|---|---:|---:|---:|---:|---:|
| WE / 893 random | 18.14% | 18.48% | 17.83% | 18.09% | .47676 → .48201 |
| SP 31k / 1,849 random | 23.28% | 21.50% | 23.51% | 33.32% | .50481 → .58687 |
| SP 30.5k / 1,448 random | 22.74% | 20.89% | 22.62% | 31.44% | .49460 → .57102 |
| WE grouped | 10.81% | 10.69% | 11.00% | 11.00% | .41360 → .41951 |
| SP 31k grouped | 11.34% | 9.91% | 14.68% | 16.67% | .35818 → .45206 |
| SP 30.5k grouped | 11.60% | 9.39% | 14.76% | 17.61% | .35870 → .45824 |

SP diverse beat uniform on 4/4 grouped partitions per schedule, not
consistently with random splits. It still lost to the full library
on every grouped SP repeat. No basis for deleting examples. All arms
kept more than 97% in 45. Development only, not a fresh grade.
Predictions `91c16dcfe0e83b6b1b7c12405211ca31aa3a0a553b1287087c224a90a64ea81f`.
Receipt `0bd691095a95b5e842b8d30809d9d2f6699013cd58f7e5640fe1eb6528e3c258`.

**Equal support.** For each repeat, fold and SP group, pair games
without replacement to WE by d at ranks 1, 3 and 12. Divide d by
R5 radius, add 1/16 and require all three ratios within a factor of
1.20; maximize pair count then minimize squared log differences.
At 640 uniform, matched percentages are WE vs SP; n is mean pairs
per partition. Rates use total hits divided by matched appearances.

| SP group | Random n | Random hits | Grouped n | Grouped hits |
|---|---:|---:|---:|---:|
| 31k | 831.25 | 17.41% vs 19.91% | 711.25 | 10.40% vs 12.41% |
| 30.5k | 808.5 | 17.50% vs 20.93% | 645.5 | 10.34% vs 13.05% |

Matching changes the sample. At full size the random comparison has
only 526 and 457 pairs on average and gaps are much larger (17.82%
vs 31.65%, 18.44% vs 32.44%). Distance matching alone is insufficient.
Neither a map-specific mechanism nor a future forecast is established.
249 tests passed. Pairing `5ef67fc311fcdacf5b1842f02965f20c11720b5598c5024f470e90a88babef69`.
Receipt `fa197e9b0bf6d9a01f6762dfdc3af1e9c316cc912b34d13098affb90a41fb268`.

**Source review.** [TZT Esport](https://tozetopesport.com/) describes
organized scrims, not a verified data export. [Overwolf's ring schema](https://dev.overwolf.com/ow-electron/live-game-data-gep/supported-games/apex-legends/#ring)
allows a moving active circle; the [match identifier](https://dev.overwolf.com/ow-electron/live-game-data-gep/supported-games/apex-legends/#match_info)
is provider-specific. Its [318.2.0 release notes](https://dev.overwolf.com/ow-native/getting-started/changelog/ow-changelog/)
record a coordinate correction. These are not eligible data. A consenting
custodian would need independent IDs, version, stage, registration and
escrow evidence, excluding upcoming rings from inputs. No contact,
download, live access or enrollment.

### Can we downweight repeated paths without discarding games?

Same full training folds, 513 options and eight-of-twelve control as
the equal-size diagnostic. Divide each local vote weight by the square
root of its training path's neighbor count within .375 R5 radii (include
itself), then normalize. Falsifiers multiply instead or shuffle the
counts within the 12 neighbors. Leave broader fields and travel fixed.
[Credits](#credit). First hits averaged over four historical partitions.

| Map / split | Control | Downweight | Multiply | Shuffle | Rescued / lost | Mean IoU before → after |
|---|---:|---:|---:|---:|---:|---:|
| WE random | 161.5 | 163.5 | 161.25 | 159.25 | 10.25 / 8.25 | .48201 → .48176 |
| SP 31k random | 616 | 622 | 606.75 | 609 | 32 / 26 | .58687 → .58855 |
| SP 30.5k random | 455.25 | 450.25 | 443 | 450.25 | 22.75 / 27.75 | .57102 → .56984 |
| WE grouped | 98.25 | 101.75 | 97 | 99.75 | 8.5 / 5 | .41951 → .42306 |
| SP 31k grouped | 308.25 | 314 | 299 | 305.5 | 22.5 / 16.75 | .45206 → .45883 |
| SP 30.5k grouped | 255 | 256 | 246.25 | 253.5 | 19.25 / 18.25 | .45824 → .45885 |

All three grouped means improved slightly, but random SP 30.5k lost
first hits in three of four repeats and tied once. Stronger inverse-count
weighting cost 22.75 hits there. No reliable general gain. Retained
more than 97% in 45. 252 tests passed. No adoption or new grade.
Forecasts `fca454eb2fd46a3948205beea138b80bcb2eda99ec81f694483cf8beafda6b15`.
Receipt `a49966dfbc9b720b61b639a4b63334e16918c8211da97b1389d1da84342e8832`.

### Separate a useful top three from a better first choice

Revisit the [earlier distinct nominations](#what-the-smaller-profile-scores-hide)
on the larger historical profiles. [Credit](#credit), including
[Faxer07](https://github.com/Faxer07/Ring-PredictV1-Apex) for the
top-three research direction. Independent implementation; these are
**our own** measurements, not another predictor's results. No fresh
grade, changed models or deployment.

Use the full training libraries and the same four grouped and random
splits per map. Reproduce the regional and eight-of-twelve first picks.
Raw three takes the three highest scores; distinct keeps the first,
then requires each additional center to be more than twice the 80%
hit tolerance from all earlier nominees. No outcome can satisfy two
distinct picks at once. A success means disk IoU ≥.80. Average rates:

| Eight of twelve | First | Raw three | Distinct two | Distinct three | Reranked first |
|---|---:|---:|---:|---:|---:|
| WE / 893 random | 18.09% | 27.16% | 27.55% | 33.73% | 18.25% |
| SP 31k / 1,849 random | 33.32% | 43.88% | 45.17% | 52.18% | 32.92% |
| SP 30.5k / 1,448 random | 31.44% | 40.92% | 41.26% | 47.76% | 31.66% |
| WE grouped | 11.00% | 18.17% | 19.54% | 25.53% | 11.11% |
| SP 31k grouped | 16.67% | 24.66% | 26.76% | 33.86% | 16.58% |
| SP 30.5k grouped | 17.61% | 25.67% | 27.87% | 35.51% | 18.11% |

Even **two** separated choices beat three raw scores in each row on
average. This is retrospective coverage, not an automatic choice.
The reranker chooses the highest local mean of the exponentiated
score among the three, weighting grid cells by their area in the
unit disk, normalizing within one hit tolerance. This smooths an
already smooth vote; it is not a separate source of probabilities.
A flat field would give a naive count 65 sites at stay vs 6 on the rim.

On random SP 31k this reranker rescued 9.25 and lost 16.5, losing
hits on 4/4 repeats. On grouped SP 30.5k it rescued 20.5 and lost
13.25, gaining on 4/4. Retention in 45 stayed above 97% for the
control and primary. No promotion. 255 tests passed. Forecasts
`d46321ee08eb87d799d909c8d498507a54f53b6e77be9c70e80a5f5e54e4479a`.
Receipt `72c19297914da7afb7cf6ab4c733c11dd8cc1b7089f6f77a9aa1b73b5ff44aa2`.

### The right half is not necessarily the right spot

[Credit](#credit), especially [Faxer07](https://github.com/Faxer07/Ring-PredictV1-Apex)
for pull-center geometry and the three-spot direction. Independent
R4 → R5 development study; neither reproduces nor rates another tool.
Same 4 historical repetitions and separated nominees as above. No
internal check or fresh grade. Do not equate an endpoint-distance
score with disk overlap.

In each training fold, fit the [soft sector](#pressure-and-the-30-degree-arc)
to R1→2 through R3→4 moves at ≥.995 travel. Far means R4→5 displacement
has positive dot product with the outward vector **at R4**. Estimate
its frequency p among training R5s by R4 distance from the fitted center
(Gaussian width 85 panel units, 5 pseudo-observations each way).
Multiply existing scores by sqrt(2p) on the far side and sqrt(2−2p)
on the other, leaving neutral scores alone. This is a ranking weight,
not independent evidence: the base already sees radial geometry.
Site control instead multiplies by sqrt(1 + count of feasible training
R5 centers within one hit tolerance), with no side adjustment.

| Historical split | Always far¹ | Estimated side¹ | First ≥.80 | Side rerank | Site rerank |
|---|---:|---:|---:|---:|---:|
| WE random | 55.28% | 62.16% | 18.09% | 17.78% | 18.62% |
| SP 31k random | 67.76% | 69.20% | 33.32% | 33.02% | 33.67% |
| SP 30.5k random | 66.57% | 67.28% | 31.44% | 31.15% | 32.17% |
| WE grouped | 55.14% | 61.73% | 11.00% | 10.86% | 11.76% |
| SP 31k grouped | 67.76% | 67.75% | 16.67% | 16.96% | 16.12% |
| SP 30.5k grouped | 66.51% | 64.78% | 17.61% | 17.66% | 17.78% |

¹ Side only (p > .5 predicts far), excluding neutral outcomes. Last
three columns use all games. For p ≥ .75 on random SP 31k / 30.5k,
**91.62% / 92.75%** of non-neutral movements went far (691.75 / 513.75
cases per repetition). The original first choice went far 93.02% /
92.75% of the time, and **all three** did so in 80.66% / 78.88%.
The original first actually hit 53.02% / 50.85% on this subset;
any of three hit 74.41% / 71.78%. WE had only six qualifying cases
per random repetition. This is a conditional diagnosis, not
overall accuracy, calibrated confidence or a validation set.

Side reranking lost first hits on 11/12 random comparisons and tied
once. Site counts improved the random averages but hurt SP 31k grouped
and lowered mean IoU on all three grouped profiles. No promotion.
259 tests passed. Forecasts
`4f99e568b7f9703b29ab2401c87fc0ab882fbc859b3db3374d63a9b0ca0ca2cd`.
Receipt `09db012a2c6e17365dafa7fc2059a4105c419dd944198af06ccaa1fb88999844`.
Diagnostic `4ebfef818ea7b5ee7155cd3328bb9f7e585bec90a323f38ad4a9a0be8d973d7f`.

### Can less similar paths break a tie on the same side?

Same [credit](#credit), historical data, splits and 3 distinct
nominations. Keep first unless one of the other nominees on its
same side of the fitted radial half-plane wins after the site
multiplier. Count only feasible historical endings **outside** the
close-path neighborhood (.375 R5 radii in the weighted R3/R4
metric). A neutral stay may only be replaced by another neutral.
This removes close matches from the **additional** votes, not the
original selector. For grouped evaluations there are no close
training paths by design. Four-repeat averages:

| Profile | Original | Same side, non-close | Rescue / loss | Mean IoU before → after | First-hit deltas, by repeat |
|---|---:|---:|---:|---:|---|
| WE random | 18.09% | 18.65% | 10 / 5 | .48201 → .48500 | +5, +6, +4, +5 |
| WE grouped | 11.00% | 12.07% | 13 / 3.5 | .41951 → .42226 | +9, +12, +7, +10 |
| SP 31k random | 33.32% | 33.32% | 24.25 / 24.25 | .58687 → .58718 | −5, +2, +4, −1 |
| SP 31k grouped | 16.67% | 16.59% | 19.5 / 21 | .45206 → .44925 | +5, −8, −6, +3 |
| SP 30.5k random | 31.44% | 31.70% | 19.5 / 15.75 | .57102 → .57162 | −7, +13, +3, +6 |
| SP 30.5k grouped | 17.61% | 17.92% | 16.75 / 12.25 | .45824 → .45699 | +5, +5, +9, −1 |

On random WE, same-side voting with **all** examples did slightly
better (18.81%). Allowing either side but excluding close votes got
18.67%, vs 18.65% excluding the same number randomly. Removing the
12 nearest voters instead cut it to 17.97%; rotating the non-close
votes by 90° gave 17.72%. Single votes per connected group of
training paths scored 18.56%. Neither distance exclusion nor a new
underlying mechanism is established. All repeats reuse games; eight
positive WE differences are not eight independent experiments.
Minimum retention in 45 for the primary was 97.31%. 262 tests passed.
No adoption, fresh evaluation or live changes. Forecasts
`5221a2b9d7db89416a4812beb40d12266db80665cb1eb3c5d420dcdea7877d98`.
Receipt `1d0ad577bf27d17382271a10515488a4ccea343efb851838fcdfef6c717a4e58`.

### Can Arbiter learn which historical vote justifies switching?

[Credits](#credit), including Placement source/registration and
[Faxer07](https://github.com/Faxer07/Ring-PredictV1-Apex) for geometric
and three-spot inspiration. Independent historical development; no
public match records, new validation labels, deployment or model changes.

**Nested control.** Keep the three separated nominees. To train a
chooser for outer fold j, rebuild predictions for each other fold k
excluding **both** j and k from the reference library. Use only k's
labels for those training examples. Check the assigned libraries,
nominee separation, key order and reproduction of the unchanged first,
site and same-side selections. At evaluation the three choices use
the original three training folds. Same four repetitions, not
independent samples. Use separate WE / SP fits (both SP schedules
train together). First-hit percentages, averaged over repetitions:

| Profile | Original | Arbiter | Without vote counts | Without explicit radii | Utility | Shuffled |
|---|---:|---:|---:|---:|---:|---:|
| WE random | 18.09 | 18.59 | 17.39 | 18.65 | 18.42 | 18.62 |
| WE grouped | 11.00 | 12.18 | 11.59 | 12.09 | 12.43 | 9.99 |
| SP 31k random | 33.32 | 33.88 | 33.19 | 33.91 | 33.76 | 33.27 |
| SP 31k grouped | 16.67 | 16.94 | 16.40 | 16.93 | 16.81 | 16.18 |
| SP 30.5k random | 31.44 | 32.01 | 31.44 | 32.18 | 32.13 | 31.73 |
| SP 30.5k grouped | 17.61 | 18.18 | 17.52 | 18.16 | 18.23 | 17.51 |

Conditional logit with L2 penalty 12 (summed loss, ½ λ‖w‖²).
Features: original score, log counts of feasible training endings
within hit tolerance (all, close and non-close), fitted side, outward
and previous-step projections, radius and short/rim flags, interactions
with nearest-path distance, midpoint distance and same-side status.
Removing explicit radius terms leaves length information in projections
and original scores. Shuffling whole training label rows retains
rank frequencies; this is not chance or a significance test.

The hard objective learns from slates with one winner. The secondary
utility target (hit + .25 × IoU per spot) learns also from all-miss
slates. Hard beat original average first hits by 0.27–1.18 percentage
points but lost mean IoU in 3/6 profiles. Utility improved mean in
5/6. Grouped SP 30.5k fell .45824 → .45649 even with utility. On
grouped SP 31k hard gained 24, lost 22, gained 9 and gained 9 first
hits in the four repetitions. Minimum primary retention in 45 was
97.20%. **No promotion**. Next: treat protection against large misses
as its own decision, not just a target weight.

Three SP random batches stopped at optimizer checks before scoring.
Recomputed all with a damped Newton solve (gradient max < 1e-5),
matching every pick in the 13 previously complete batches.
268 tests passed. Nested libraries
`34f632c145d40782c4d3959e9ecf88ebf1d4bc2f24a94634a9aa9ba3dbda734d`.
Forecasts `ea4b03e8588881c259adfd757fdb5d4d13fbb7492f0c4fa1e6b942d3342b519e`.
Receipt `935f3b2a98c7b21e101949f7bbcebccb3e0c73ec67192adc72f3012ca7765f97`.

### Opening similarity, archived map evidence and override cost

Same nested split, three distinct nominations, unchanged first pick
and [credits](#credit) as above. Independent hypothesis; credit
[Faxer07](https://github.com/Faxer07/Ring-PredictV1-Apex) for inspiration.
These are **not** measurements of that tool. No new holdout or deployment.

Each training R5 center that fits within the query R4 contributes
according to R1 and R2 center similarity. Use Gaussian weights of
width .35 and .15 on RMS center offsets normalized by query ring
radii. Count exact, smoothed and strongest votes near each nominee.
Add static obstruction clearance, signed archived ALS exclusion and
ending-circle margins, three area fractions within the hit tolerance
and opening interactions. These are hints, not known game rules.
Controls shift map evidence 65 panel units east or disrupt the opening
association by permuting training R1–2 pairs. No query R5 in fitting.

A separate ridge regression (λ=12, inputs and IoUs centered within
each training game) predicts relative overlap. **Guard** lets the
combined ranker override only with a predicted overlap at least as high
as the original first choice; a different alternate can still win.

| First ≥.80 (%) | Original | Prior Arbiter | +Opening | +Map | Both | Both + guard | Guarded mean vs original |
|---|---:|---:|---:|---:|---:|---:|---:|
| WE random | 18.09 | 18.59 | 18.34 | 18.65 | 18.39 | 18.65 | +.00278 |
| WE grouped | 11.00 | 12.18 | 12.09 | 12.18 | 12.21 | 11.65 | +.00819 |
| SP 31k random | 33.32 | 33.88 | 33.72 | 33.84 | 33.78 | 33.49 | +.00211 |
| SP 31k grouped | 16.67 | 16.94 | 16.89 | 16.90 | 16.75 | 17.09 | +.00931 |
| SP 30.5k random | 31.44 | 32.01 | 32.17 | 32.01 | 32.03 | 31.84 | +.00410 |
| SP 30.5k grouped | 17.61 | 18.18 | 18.06 | 18.51 | 18.32 | 18.09 | +.00369 |

The combined unguarded ranker lost to shuffled openings on five
of six averages. This tests incremental value for choosing among
three **after** using R3–4, not whether R1–2 can predict broad areas.
The guard improved mean IoU vs the original in all six averages, and
reduced losses >.20 IoU vs uniformly accepting the same number of
unguarded overrides in expectation. Example, grouped SP 31k: 129
large losses vs 149.79 expected, 164 large gains vs 150.02. Compared
to the unrestricted combined model, the guard cost 5.25 first hits
on random SP 31k but gained 6.25 grouped. First hits beat the original
by only 0.17–0.65 points on average. Repetitions share games.
Retention in 45 ≥97.20%. No fresh first-pick claim. 271 tests passed.

Source audit: [VESA scrim history](https://huggingface.co/datasets/VESA-apex/apex-scrims/commits/main)
and [documentation](https://huggingface.co/datasets/VESA-apex/apex-scrims/blob/main/README.md)
do not certify complete stationary R1–5, registration, disjoint games
or independent custody. Not enrolled or graded.

Forecasts `1e889aa93458dab503f47b3ea43dfac3d1dc8530ad73bf703a9df785d398263d`.
Receipt `14162c237377ffd99b5e7be14e423e19d4b5a9c86a13eb5bf94d0dc5329e250f`.
Switch diagnostics `220d67247a8709b55574642964438300a7854470d164900b6c6ae53c7cc41c72`.

### Early vs late evidence before choosing three

Historical development only. [Credit](#credit) including archived
ALS circles and [Faxer07](https://github.com/Faxer07/Ring-PredictV1-Apex)
for inspiration. Independent weights; no external predictor results.
Now apply the intervention to **all 513** centers. For each R5 proposal,
give feasible training endpoints within the hit tolerance a vote of
exp(−½ × squared opening mismatch / .35²), with the same R1–2
normalization as above. Add ½ log(1 + vote sum) and .25 times each of
two area fractions (free, outside exclusions) to the eight-of-twelve
log score. Use the unchanged separated three procedure. Compare equal
votes without surfaces (**Count**), and R3–R4 similarity without
surfaces (**Late**, one R5-radius bandwidth). All use measured R1–4.

| Historical split | Original | Combined | Count | Late | Original 3 | Combined 3 | Keep #1, change backups |
|---|---:|---:|---:|---:|---:|---:|---:|
| WE random | 18.09 | 19.18 | 19.32 | 19.09 | 33.73 | 34.74 | 34.60 |
| WE grouped | 11.00 | 12.82 | 12.85 | 12.63 | 25.53 | 27.27 | 26.79 |
| SP 31k random | 33.32 | 34.52 | 34.29 | 34.29 | 52.18 | 53.26 | 52.61 |
| SP 31k grouped | 16.67 | 16.56 | 16.56 | 16.83 | 33.86 | 33.79 | 33.86 |
| SP 30.5k random | 31.44 | 31.82 | 32.34 | 32.37 | 47.76 | 48.81 | 48.91 |
| SP 30.5k grouped | 17.61 | 18.27 | 18.46 | 19.01 | 35.51 | 35.84 | 35.53 |

Percentages meeting .80 IoU, averaged over four historical repetitions.
Combined lost to plain counts in four of six, tied in one and won in
one. On grouped SP 31k the combined rule rescued 42.75 but lost 44.75;
mean IoU fell .45206 → .44251. On grouped WE it rescued 27.25 and lost
11, but replacing opening weights with ones and dropping the mask did
just as well. **Do not compare to frozen always-double on these 4,190**
because the training histories overlap. These are internal comparisons.
273 tests passed. Forecasts
`e7f4857cbb30a1f871ca11ab1fc29ccd4572c4c7fab2a2762b979dceb6c432ca`.
Receipt `785ab6e8b39c3c8d4f8921318fe17eca00d39f4bf39842a4a03f3b51712a76d6`.

### Different historical profile: which pick should change?

Repeat the fixed additive intervention on the earlier compact site
scores from the [eight existing partitions](#how-much-depended-on-our-first-partition)
of the same 937 spent discovery games. No new split or weight choice.
[Credits](#credit): BoYanZh, ichang22, ALS and Faxer07.
Frozen always-double: **103/937 (10.99%)** first, mean IoU .43526.
Original site: **15.23%** first, .50050 mean. Combined: **14.69%**
first, .49929 mean, 81 rescues and 46.375 losses vs always-double,
at least 923/937 retained in 45. **Versus site** it rescued 15.125
and lost 20.25; worse in seven of eight partitions. Independently
checked equal-radius lens, paired first hits and retained hits.

| Compact | First before → after | Any three before → after | Change backups only: any three |
|---|---:|---:|---:|
| WE 658 | 12.35 → 11.68 | 24.45 → 24.37 | 25.82 |
| SP 279 | 22.04 → 21.77 | 48.25 → 47.36 | 47.98 |
| All 937 | 15.23 → 14.69 | 31.54 → 31.22 | 32.42 |

Changing backups only added 11, 3, 7, 5, 15, 5, 7 and 13 hits among
three, driven by WE. This is **not** a first-pick improvement. Reusing
matches makes these counts dependent. Not fresh confirmation; no adoption.
Compact forecasts
`1eebb999c2f9505d9184b57effcb245b2d7d4023b0116785e9a4492c99ea5621`.
Compact receipt `73570e3753baf55acfb14c03eb8bde59a0480a669d5bb51e9b25c3b6bcf55ccb`.

### Does sparse support justify smaller votes?

[Credit](#credit) and the same historical, not chronological, splits.
Restrict the extra vote to feasible R5 endings. For late distance d
(weighted R3–4 path distance in R5-radius units) set w = exp(−d²/2),
s = sum of w. Blur each .80 hit boundary by a normal CDF with width
.015 + .06/(1+s), then multiply ½ log(1 + weighted votes) by s/(s+3)
and add to the original log score. **Count** instead uses uniform hard
votes; **Late** uses hard votes weighted by w. Same grid and separated
top three. The gate control vetoes first choices with lower estimated
IoU than original, using weighted endpoint overlaps plus three units
of prior weight on the original score field integrated by grid area.

| First hit % | Original | Count | Late | Adaptive | Adaptive Δ (pp), geographic band | Δ without largest (pp) |
|---|---:|---:|---:|---:|---:|---:|
| WE random | 18.09 | 19.32 | 19.09 | 18.06 | −0.03 [−0.73, +0.68] | −0.09 |
| WE grouped | 11.00 | 12.85 | 12.63 | 11.37 | +0.36 [−0.26, +1.02] | +0.29 |
| SP 31k random | 33.32 | 34.29 | 34.29 | 34.28 | +0.96 [+0.17, +1.73] | +0.82 |
| SP 31k grouped | 16.67 | 16.56 | 16.83 | 16.86 | +0.19 [−0.28, +0.67] | +0.20 |
| SP 30.5k random | 31.44 | 32.34 | 32.37 | 32.63 | +1.19 [+0.44, +1.99] | +1.17 |
| SP 30.5k grouped | 17.61 | 18.46 | 19.01 | 18.47 | +0.86 [+0.30, +1.47] | +0.88 |

Average paired differences per game across four repetitions. Draw
10,000 bootstrap samples of whole connected path components, with
replacement; compute match-weighted changes. Groups formed **before**
SP schedule filtering (531 WE, 724 SP); 527 / 449 SP components
represented per schedule. Brackets: central 95% of draws with fixed
fits. Sensitivity to geographic mix only, not intervals for new events,
fresh accuracy or multiple-test-adjusted evidence. Omitting the largest
group is a scoring diagnostic, not a refit.

Adaptive mean IoU fell on random WE and grouped SP 31k; on the latter
.45206 → .44971, and .44946 with gate. Even the strongest observed
grouped adaptive profile did not clear 20%. ≥96.86% retained in 45
for original, adaptive and gated. 276 tests passed. Forecasts
`0eb18f16c9350662e6715ab4e0a9ad1548e4866137d619e43f51345cb3d72996`.
Receipt `145db57ab00315f083d558a20dfbd25d9f74020b62e6dda7a7f4105fd2970390`.
Mix `d0af51f45a09c4ab6b64d969af1da9784b8247a6aadfe61b0fcd8d4ec859e0c3`.

### Adaptive historical replay · calls only

[Timing sources and limitations](genesis-timing-01.md#sources-credits-and-exclusions).
Compare adaptive vs eight-of-twelve, only where the original expanded
guard found support (277 broad-profile cases under 10 panel units).
Keep the old fallback. Secondary: gated, uniform, late, nearest three,
rotated. Report the three spent groups separately; no new validation,
reselection, live or blind data. Measure disk feasibility and normalize
with each query's R4 radius divided by two; historical R5 radii differ
by under .5%. Verify original calls and native equal-radius results.
Forecasts `fec60fe5cad36f5b00a147133b31c4fe8a54dd2dd3dc86253513d06aab20ce0e`.

### Adaptive replay result · historical only

After the [prediction seal](https://github.com/cody-raves/Ring-Console/commit/3d6ba6db35be9caf483d975dc4a2f8eba064054c),
reproduced the three earlier first-hit totals and cross-checked IoU.
[Timing sources, prior exposures and credits](genesis-timing-01.md#sources-credits-and-exclusions).
Whole-group first hits; rescues and losses vs eight-of-twelve. Last
column is **only** the subset eligible for reranking, not all cases.

| Group | Always | Eight → adaptive | Rescued / lost | Mean IoU | Kept in 45 | Any of three, supported |
|---|---:|---:|---:|---:|---:|---:|
| Bank / 155 | 21 | 28 → 29 | 1 / 0 | .45995 → .45817 | 150 | 22 → 23 / 43 |
| Peer / 42 | 4 | 9 → 11 | 3 / 1 | .51503 → .52427 | 42 | 16 → 20 / 36 |
| Stress / 225 | 22 | 61 → 62 | 6 / 5 | .53722 → .53153 | 219 | 88 → 87 / 198 |

Secondary first hits in the same order: plain counts **29 / 13 / 64**,
late weights 29 / 12 / 63, gated 29 / 10 / 62, three nearest 29 / 10 / 62,
rotated 27 / 8 / 58. Adaptive switched 7 / 12 / 76 calls, with a
single extra hit for 76 changes on stress. Mean overlap fell in two
groups. Bank first rate 18.71%, below 20%; peer is small and stress
previously exposed at R3. No pooling, promotion or fresh grade.
Receipt `2db5950989d48537956d3ef455e92aa6b204e72e11f236db229c1f6518f151b6`.

### Three spots from Ring 2

How often does at least one proposed center come within **100 m of
the recorded R5 center** given R2? The scoring radii (R2 100 m, R3
50 m, R4 20 m), minimum spot spacings (150/75/30 m), and .0254 m
per game unit follow [Faxer07's published definitions](https://github.com/Faxer07/Ring-PredictV1-Apex/blob/25825ab1c9eb7752c2561dffab9257dbe02f3f4e/rings.js#L1-L28).
[Their reference scores](https://github.com/Faxer07/Ring-PredictV1-Apex/blob/25825ab1c9eb7752c2561dffab9257dbe02f3f4e/Ring_PredictV2/tools/export_v1_data.js)
use other rosters. This is our independent **historical** benchmark,
not their model or a matched head-to-head. No R6, live, blind, reserved
or fresh data. [Credits](#credit): Placement.gg via akilatrades
(Overstat, ALS, ALGS), eastiro registration. The 5,635 previously
used [Evidence training games](evidence-513-01.md) plus the 1,448
spent Storm Point 30.5k games. The same games recur at each stage.

From each map's history, remove the query game before using any ending.
Keep R5 centers that would fit inside the known ring. Weight each by
exp(−½(d/(.25r))²), where d is the distance between the two same-stage
centers and r is that stage's radius. Scale the 513 grid to r minus the
known R5 radius. Greedily maximize additional covered weight,
imposing the above spacing; ties use grid order (origin first). Use
only the current center and schedule in the primary arm. No predicted
or actual later ring as an input. Score all rows, even empty pools
(0 R2, 0 R3, 41 R4); check distances independently in panel and
meter coordinates. Counts below are cumulative successes.

| From | Map | N | Midpoint | First | Any two | Any three |
|---|---|---:|---:|---:|---:|---:|
| R2 | E-District | 2,893 | 665 | 1,566 | 2,238 | 2,520 |
| R2 | World's Edge | 893 | 209 | 438 | 630 | 734 |
| R2 | Storm Point | 3,297 | 429 | 1,793 | 2,447 | 2,806 |
| R2 | All | 7,083 | 18.40% | 53.61% | 75.04% | **85.56%** |
| R3 | All | 7,083 | 8.17% | 43.74% | 61.49% | 73.15% |
| R4 | All | 7,083 | 5.53% | 38.44% | 53.30% | 61.26% |

E-District R2: 54.13% first, 87.11% any three, 22.99% midpoint.
Adding R1 similarity (Gaussian width .5 R1 radius) to R2 weights
across all maps gives 53.72% / 85.29%; uniform feasible weights
31.29% / 68.80%. Excluding all references with R2 centers within
100 m of the query gives **31.81% / 65.88%**. Nearby historical
coverage matters. This stress test is not an event or time holdout.
The first spot stays fixed when backups are added. A distance hit is
not disk overlap: for equal 50.8 m R5 disks, .80 IoU needs about
**8.88 m**. Just 0.52% first / 0.79% any three from R2 at that
stricter threshold. The stage scores above have different tolerances.

**What the website actually does.** Offline replay of the
[Dec 23 Pages package](https://github.com/cody-raves/Ring-Console/tree/56d0fec33dee0593cde20018587ca235aba8c980)
classic chain using measured R1–R2 on the 1,355 panel, no detector.
One R5 spot, not three. No mask for ED (no matching layer); bundled
map masks for WE/SP. No optional single-step modes. The same pixel
fraction is computed inside a bounding box; verified identical paths
and scores against full raster on three records per map. R2 → R5 at
100 m: ED 444/2,893, WE 141/893, SP 395/3,297; **980/7,083 (13.84%)**.
The independent historical spot rule rescued 3,296 and lost 479 vs
classic. Neither this comparison nor the homepage's older next-ring
scores measure real-world screenshot accuracy. No deployment.

**Existing R4 picks, no change to forecasts.** Regrade the [four
repeat splits](#separate-a-useful-top-three-from-a-better-first-choice)
on WE and SP only, 4,190 games. The former spacing is retained here,
not replaced with 30 m. At 20 m, grouped: 35.11% first, 43.11% raw
three, **62.85%** distinct three. Random: 52.37%, 59.09%, **77.59%**.
At .80 IoU those same first / distinct-three rates are 15.79% /
32.66% grouped and 29.42% / 46.72% random. Applying 100 m after R4
would give nearly everyone a hit even at center, so don't do that.
Not evidence of the fresh selection goal. 279 tests passed.

Historical nominations `5299df8802e1ff4bb36098839ea0152b75a3c102548e45316ab81afceba168bb`.
Spot receipt `a5b1e9a401bbe498bcf0e961ad5589273ef5f5fcb0ae80e96d34642d4df0612c`.
Regrade `52c1427a82f95872e5a13dd28bb1e6175baf5df86e6055c4848056927980320b`.
Pages replay `a2e9c3d6e349c335a0921c19a75aee2b2187f13d965435480cb0738f8498eff0`.

### Should two historical matches have to agree?

**No replacement.** Same 4,190 spent WE/SP games as above. First
pick with IoU ≥ .80, using actual R1–4. Percentages average four
repartitions of the same matches, not 16,760 independent games.

| Split | Base | Weighted | Bridge | Tight | Cross | Permuted |
|---|---:|---:|---:|---:|---:|---:|
| WE grouped | 11.00 | 12.63 | 11.45 | 11.67 | 12.15 | 11.93 |
| SP 31k grouped | 16.67 | 16.83 | 16.85 | 16.63 | 16.52 | 16.71 |
| SP 30.5k grouped | 17.61 | 19.01 | 18.75 | 17.71 | 18.16 | 18.51 |
| Grouped overall | 15.79 | 16.69 | 16.35 | 15.95 | 16.16 | 16.31 |
| Random overall | 29.42 | 30.39 | 30.14 | 29.83 | 29.66 | 30.10 |

Weighted is the [late vote](#early-vs-late-evidence-before-choosing-three)
on top of the eight-of-twelve score. For each candidate, consider
distinct training games whose reachable endings it would hit.
Bridge gives credit to pairs with centers farther apart than one
hit tolerance (0.174756 R5 radii); Tight uses the rest. Cross uses
different training R3–4 families instead of endpoint separation;
Permuted shuffles family IDs. Replace the weight sum inside the log
by the square root of twice the sum of qualifying weight products.
No requirement on the base score.

Cross never beat Weighted over 3 strata × 2 splits × 4 repeats
(22 losses, 2 ties). Grouped per repeat: 61.75 rescues vs 84 losses;
mean IoU .4473 → .4462. Bridge vs Weighted on grouped WE: 11.75
rescues vs 22.25 losses; −1.18 points (conditional resampling
band −2.13 to −0.27). Both SP Bridge bands include zero. These
are descriptive resamples by group with forecasts fixed. An exploratory
bonus for Bridge share reached 16.72% grouped, just five extra hit
observations over all repeats. Not a reliable upgrade. At least
96.6% retained in the balanced shortlist in every full stratum.
No fresh test, comparison to frozen always-double or promotion.
285 tests passed. [Credit](#credit): Placement.gg via akilatrades,
Overstat/ALS/ALGS, eastiro and [Faxer07](https://github.com/Faxer07/Ring-PredictV1-Apex)
for historical ending inspiration; independent implementation.

Bridge seal `cf0acd2184e8008d3702b1a739db778ff7271346d6a33d2686c25ee5d36addb4`.
Cross seal `8419f3c267b41ff9397a53dad25f69d40c3ebf214e32f1549eadba2bda75d4fb`.
Bridge receipt `1090fc20fc80c713f8f43b9edcde27baaf94f69747e86e5a0410ea2b5cd6d0f1`.
Cross receipt `9edec61944088077075c762c19f73d23c8c01b2d2943baa93597d83e3c92c539`.
Paired audit `e60cf7f8817f2676d4d4b4d40e015d3816f68e82bd49f395b391be6ad1d5f664`.

### How close is the first spot, and what do two backups add?

**Keep two scoreboards.** Use the [Faxer07 center-distance
definition](#three-spots-from-ring-2) from actual R4 to the R5 center:
≤20 m for first, any two or any three; ≥30 m between new spots.
Also keep the original first-pick ≥.80 disk IoU and mean IoU. A 20 m
hit can be a miss at the much tighter 8.88 m threshold. Score the
union of three successes once per game, not overlap of a larger disk.
[Credits](#credit) including Placement.gg via akilatrades,
Overstat/ALS/ALGS, eastiro and Faxer07. Independent implementation.

Same historical 893 WE and 3,297 SP games and splits as above.
Precision = Weighted from the previous section. Area = weight the
513 centers by represented annular area times the exponential of
the base log score, normalize, and maximize weight within 20 m.
This is a ranking rule, **not** calibrated probabilities. In the
first experiment the planned combination (three Area votes plus
weighted reachable training endpoints within 20 m) **failed**:
29.48% grouped vs 35.36% Precision. Choosing the best Precision
site within 20 m of that combined pick only recovered 13.74%
strict hits vs 16.69%. Area alone was an exploratory alternative
that improved distance. The follow-up reuses these games.

| Split / first | Within 20 m, first | Any two | Any three | First mean error | First ≥.80 | First mean IoU |
|---|---:|---:|---:|---:|---:|---:|
| Grouped / Precision | 35.36% | 55.33% | 68.10% | 37.95 m | 16.69% | .4473 |
| Grouped / Area | 37.21% | 55.69% | 67.88% | 34.39 m | 9.03% | .4656 |
| Random / Precision | 53.23% | 72.48% | 81.45% | 28.22 m | 30.39% | .5626 |
| Random / Area | 55.61% | 72.47% | 81.07% | 26.94 m | 19.36% | .5604 |

In both rows per split the next spot covers the largest **remaining**
Area weight, excluding already covered sites. Keeping Precision first
and using its old backups (>2 strict tolerances apart) gave 63.11%
grouped. Increasing spacing alone gave 65.94%; targeting uncovered
weight gave 68.10%. Against the old backups, per grouped repeat:
439.25 rescues vs 230.25 losses. Improvements in all four repeats
on both maps. Fixed-fit group resampling bands on the change:
WE +1.77 to +5.68 points; SP +4.06 to +6.55. Even with Area first,
rotating the backup weights 90° gave only 53.94%, uniform 49.66%.

Area first reduced grouped misses beyond 50.8 m from 32.73% to
25.91%. Its first-hit improvement at 20 m was less clear on WE
(−0.62 to +3.29 points) than SP (+0.63 to +3.42). Exploratory
compromise: take the highest Precision score among sites with ≥90%
of the best Area weight within 20 m. Grouped first 36.71%, any
three 68.30%, first strict 14.99%, mean IoU .4636. No new winner
declared. No fresh matches, live data, tuning of frozen models or
deployment. 294 tests passed.

Location seal `d155e0a1917512a67a9189177345457f3a377bf31902bb19b07f8503fc867ee8`.
Receipt `cf82c301f0829c7ded9da4e39099dade896e1665811810b78665b540065e6cb5`.
Audit `2a23e4adbc095661908583c05de83c07014b425adc022927aae7bb267092aa7e`.
Backups seal `395420e49509fe15d0f01a4d06ff2ada23ec9ceebd6a1a1a159b42f5188a7082`.
Receipt `4c57d34c39d8634621433185f9d5e8ecad63eb8514967b2c76a40f615c73f56b`.
Audit `7f6f81a53afce6ed8380c580be8a2c87105aa495cd662ce22cee7f1a1b7108e7`.

### Does a historical ending need the same movement length?

**No advantage over the simpler late vote.** Same WE/SP historical
splits, actual R1–4 and all 513 candidates, no changes to past
forecasts or the independent validation protocol. [Credit](#credit)
including Placement.gg via akilatrades, Overstat/ALS/ALGS, eastiro;
[Faxer07](https://github.com/Faxer07/Ring-PredictV1-Apex) for the
historical-ending idea and distance targets. Independent implementation.

For each training ending reachable from the query R4, compare its
distance from the query R4 to its distance from its own R4. Multiply
the late weight by exp(−½ × squared difference / 8.88²) in meters,
using the full-precision .80 tolerance. Normalize back to the same
total weight per query. Control: swap factors between adjacent
donors by late mismatch, cycling the last three of an odd group.
One donor stays unchanged. A first implementation required exact
nesting of archived coordinates and stopped before any forecasts:
four WE and 172 SP records exceeded by >1e−8 px, at most .071 px.
Preserve those measurements within the existing archive tolerance;
still require exact feasibility of transferred centers.

| Split | Late ≥.80 | Length ≥.80 | Swap ≥.80 | Late mean IoU | Length mean IoU |
|---|---:|---:|---:|---:|---:|
| Grouped | 16.69% | 16.61% | 16.21% | .4473 | .4450 |
| Random | 30.39% | 30.56% | 30.13% | .5626 | .5631 |

Grouped rescues / losses vs Late per repeat: WE 7.75 / 8.75,
SP 32 / 34.5. Grouped 20 m first 35.36% → 35.35%; any three
68.10% → 68.27%. Balanced retention 98.06%. Reweighting on
direction mismatch instead got 15.94% strict. No promotion.

**Sensitivity to reveal center only.** Reuse the previous
Precision forecasts. Displace each recorded R5 center by 2 panel
pixels (3.38 m WE, 3.84 m SP), same direction for every match,
16 directions. Hold radii, prefixes and predictions fixed. Grouped
20 m any-three hits with new backups: 66.71–67.42% vs old
62.06–62.76%, paired gain +4.27 to +5.02 points. Random gain +2.09
to +2.85 points. This does **not** prove robustness to arbitrary
match-specific errors. Under any displacement ≤2 px, 55.51% of
grouped games have a guaranteed 20 m hit with the new three by
triangle inequality. For the **first** Precision pick the guaranteed
floors are 30.30% at 20 m and only 7.75% at ≥.80 IoU. Stress bounds,
not error estimates, independent trials or confidence intervals.

No fresh enrollment. A [DGS scoreboard](https://apexlegendsstatus.com/tournament-stable/faq)
alone is insufficient: observer data can be lost and manual scoring
is possible. Still need independently held, calibrated, complete
round records. 299 tests passed.

Stopped plan `64cb7c856deb7e9195e93504eaf17128331fdb2975b90d05862d46a6e4888470`.
Length seal `5c7409a007919d37b26ec781861c435d06376252ffbb494faaaf8c31de9046f5`.
Receipt `0bdf38b6ab16818138dd6cf57a451f5d1d1a1a56ff968da18aa1483c85322c8d`.
Audit `e9f15b52cdd348c9b7c41c09c165e89a7cf81cb85dbde0a426f5999463972298`.
Margin `2d3dcee13016e29ad8da68ef3c31b6c196c213fb8d46af257cca71878317a97f`.

### Are neighboring hits counting one ending many times?

A first-pick field scores overlapping disks, not exclusive locations.
Treating it as a distribution over final centers can count the same
endpoint multiple times. Try the following correction, using only the
earlier predicted fields. Historical research; [credit](#credit)
including Placement.gg via akilatrades, Overstat/ALS/ALGS, eastiro
and [Faxer07](https://github.com/Faxer07/Ring-PredictV1-Apex) for
the three-spot and distance framework. Independent implementation.

Let H mark pairs among the 513 centers within the strict tolerance,
a denote the represented annular areas, and q the normalized
area-weighted exponential of the Precision log scores. Start p = a.
Five times, normalize p × H(q / Hp) / Ha (elementwise products and
division). Use Hp for the strict choice or sum p within 20 m for a
distance choice. No outcome fitting; the weights need not be calibrated.
Verify against an explicit conditional-probability implementation.

**Fixed WE/SP experiment, 4,190 historical games.** Five-step strict
vs Precision: 16.46 vs 16.69% grouped and 30.05 vs 30.39% random.
Grouped WE +5.75 hits per repeat (+.64 points) but SP −15.5 (−.47);
mean IoU .4473 → .4534 across both. Grouped distance first vs Area
37.37 vs 37.21%; spatially rotating just the correction got 37.69%.
Precision first with corrected backups: 67.99 vs 68.10% any three.
A single iteration, taking the distance-first option, got 69.68%
any three, exploratory only (10.21% strict first).
Forecasts `643812739eec1c37229cbd7fcc9d6f930736a441af513e9436568412f5248b0e`.
Receipt `51a8e132958cf513d3f51088b7692cdb669a979590157f7fe8a3cf1294b7114c`.
Audit `1866a8bdfbf0a6d6c302afc1410f4dd65fb080aec2e53b698c7d0d866cdefee4`.

### How much does the chosen radius change the answer?

**Historical only, all 7,083 games.** Include E-District without
assuming a calibrated terrain or pressure layer. Rebuild on each map
separately using only training histories and their R5 endpoints.
Use actual R3/R4 for late retrieval, R4 for parent retrieval; average
the closest-three votes over eight-of-twelve subsets (direct endpoint,
half correction, translated displacement) plus the late and parent
12-neighbor smoothers. Add half the log regional travel prior,
estimated over map-center distances with Gaussian width 1.5 R4 radii,
18 length bins and uniform bearings. Precision adds half log(1 +
weighted feasible late-site votes). Compare to the one-step correction
above. Greedily add uncovered weight at 20 m, ≥30 m apart. All three
spots are committed before scoring, 513 choices at each step.

Four repeats of four folds, held groups connected by close R3/R4
paths (ED 468, SP 724, WE 531), compared with random folds. Each game
counts once per repeat. No event or time holdout, no new data.
[Source and metric credit](#three-spots-from-ring-2), including Faxer07.
These methods are ours. Not an evaluation of his predictions.

| 20 m after R4 | First | Any two | Any three | First .80 IoU |
|---|---:|---:|---:|---:|
| Distance-first, ED grouped | 29.98% | 45.88% | 57.05% | 8.72% |
| Distance-first, SP grouped | 37.78% | 56.66% | 69.40% | 10.18% |
| Distance-first, WE grouped | 34.27% | 52.35% | 64.81% | 8.09% |
| Distance-first, all grouped | 34.15% | 51.71% | 63.78% | 9.32% |
| Strict-first, all grouped | 32.81% | 51.18% | 63.62% | 14.16% |
| Distance-first, all random | 51.20% | 69.42% | 79.17% | 18.71% |
| Strict-first, all random | 48.82% | 68.87% | 78.78% | 26.22% |

Both use one update. Switching to strict-first preserved nearly all
of the 20 m top-three rate while gaining 4.84 points of stringent
first hits on the grouped split. Mean IoU .4401 → .4270, shortlist
97.98 → 97.86%. Do not equate a hit somewhere in three to selection.

**Original questions.** ED strict-first vs uncorrected map-local
Precision: 10.56 → 11.80% (+40, +37, +35, +31 per repeat); mean IoU
+.0114. Holding Precision first unchanged, using the updated distribution
for backups rather than the original area weights: 55.81 → 56.64% any
three, vs 48.62% rotating the new backup weights. Conditional geographic
sensitivity bands on ED: +.65 to +1.88 and +.25 to +1.40 percentage points
respectively. Strict did not transfer uniformly: WE +.28, SP −.74
points. Pooled Precision → strict 13.96 → 14.16%. No promotion or
comparison to frozen always-double on its own training games.

**Same predictions rescored**, post-hoc sensitivity, grouped. Meters
assume 50.8 m R5 radius. Neither a 30 m threshold nor one full radius
is equivalent to the preselected 20 m target.

| Tolerance | Distance first | Any three | Strict first | Any three |
|---|---:|---:|---:|---:|
| 10 m | 11.63% | 21.89% | 16.69% | 26.55% |
| 15 m | 23.88% | 44.77% | 25.69% | 46.95% |
| 20 m | 34.15% | 63.78% | 32.81% | 63.62% |
| 30 m | 47.47% | 80.22% | 44.30% | 79.61% |
| 50.8 m | 69.68% | 95.07% | 65.29% | 94.69% |

307 tests passed. Forecasts `38c1f9d6405b33a3bb7d9a65c3f333c2e0e3f35138a07f944be529673fb0daca`.
Receipt `6be34f3491a504f5438b980caf83b132db0a71052c516fbae73995b78b0ee19f`.
Initial pair audit reused key 2-1 for first and three, retaining only
the latter there. Recomputed with rank-specific keys from the same
sealed calls. Range audit `ebc7349984e21f6f0f81e0c6324e32d91fe12f33c5e53fd58be60a09d2bceb6c`.

### Can we pick the two backups together?

Keep the strict one-step first pick. Compare the existing greedy
additions with the pair maximizing **joint** 20 m coverage of the same
estimated endpoint mass. Require ≥30 m between all three spots.
Remove mass served by first, sort remaining single-spot gains, skip
pairs when their sum cannot beat the incumbent, subtract mass in the
intersection and rank the two backups by solo contribution. Compare
to exhaustive search on four synthetic distributions with and without
a half-weight extra strict objective. Reproduce all earlier reference
menus exactly. Same [historical protocol and credit](#three-spots-from-ring-2).

Grouped, any three 63.62 → 63.86% (+16, +19, +20, +12 hits across
four repeats; 111.50 rescued, 94.75 lost on average). ED +.63,
WE +.62, SP −.21 points; the first **two** got worse on all three
maps on average. Random 78.78 → 79.11%. Using the distance lead
instead: grouped 63.78 → 63.83%. Adding the half-weight bonus to
the strict-lead pair: 63.37% at 20 m. No consistent advantage.
The first pick is identical by construction.

Forecasts `ef97a847bcb8371848865d736985b58ea279acf8b30d47de526bba1c8062c6fa`.
Receipt `5479c9333e72a0f1a7a57c848217dd6bc96c8a4fc1091475c287e00178b67fbc`.
Audit `68f7df34ce8ecea540fbfaa3525891d96b8dd5c3c21838e60a276e05cab5a7ba`.

### Does treating possible endings as exact grid points hurt selection?

Keep all 513 **output** centers. Treat each possible ending as spread
uniformly over its polar cell rather than at its center. For each
prediction integrate the angular fraction covered by its strict
tolerance across 256 equal-area radial midpoints in each cell, using
exact disk fraction for the center prediction. Use this fractional
matrix H in both the earlier correction and the strict vote. H is
no longer symmetric; use its transpose for the backward step and
for exposure. The official match outcome and disk scorer do not change.

Uniform legal-disk check: the old grid credited a center pick with
3.516% rather than the correct 3.054%. With the new integration all
513 uniform probabilities are within .000001 absolute of the exact
circle intersection. But on grouped games one update moved first hits
14.157 → 14.200% (+0, −4, +16, +0 per repeat), +3 hits per 7,083 on
average, mean IoU .4270 → .4277. Backups at 20 m: 63.62 → 63.69%.
Rotating just the final scoring adjustment yielded 14.210%.
Random first hits 26.22 → 26.12%. Five updates grouped: 14.51 → 14.37%.
No material selection improvement. Same [data, credits and historical
limitations](#three-spots-from-ring-2). 313 tests passed.

Forecasts `df61de07e1b7af18d0dbb1b507b52f95dfb257e23bd238863ee6f999a581b307`.
Receipt `249e36e91860b43bd87af8f50bf8dc1a795ce5ba71aca98cc205aca726a39ba1`.
Audit `4880f27782dec29b50cd13acd0dab498c602a05191e4fea4887740e237d446a9`.

### Can the model identify the matches where backups help?

**Same 7,083 historical games and exact same strict one-step picks**
as [the three-map comparison](#how-much-does-the-chosen-radius-change-the-answer).
Forecasts checked against that seal. Within each map, repeat and fold,
sort without labels into four similar-sized bands, using a seeded
shuffle for ties. No games excluded. Rank by estimated weight within
the strict window of first. These are retrospective bands, not
thresholds for new games.

| Grouped paths | Low | Second | Third | High |
|---|---:|---:|---:|---:|
| Estimated mass | 13.44% | 18.64% | 24.14% | 34.66% |
| First .80 IoU | 9.01% | 12.23% | 14.81% | 20.60% |
| First within 20 m | 25.00% | 30.43% | 34.61% | 41.24% |
| Any three within 20 m | 58.93% | 61.94% | 66.08% | 67.57% |

High-band strict rate across four repeats: 19.71–21.46%; across maps
ED 16.82%, WE 16.74%, SP 24.94%. Ranking by closeness to the nearest
historical prefix instead: low 10.21 → high 17.82%. **Overall 14.16%**,
not 20%. Estimated mass overstates strict success (22.71 vs 14.16%)
and any three at 20 m (81.74 vs 63.62%). Don't present it as odds.

Sort instead by **additional** forecast mass covered by spots 2/3.
They rescue a first miss on 24.86 / 29.47 / 32.48 / 36.47% of all
games in each band at 20 m. Showing backups to just the upper half
retains 55.88% of rescues, 50.03% overall within 20 m, vs 32.81%
first and 63.62% for all three. No clear reason to hide the backups.

**Can the scores be made more realistic?** For each map separately,
fit just an intercept and nonnegative slope on the log odds of the
estimated mass using out-of-fold results **only on the other two
maps** in the same repeat and split. Apply to the held map's existing
predictions, never changing order or coordinates. Three binary events
separately; not a joint probability model. The base forecasts still
use training games from their own map. No fresh data.
[Historical and metric credit](#three-spots-from-ring-2).

| Grouped Brier loss, lower better | Strict | 20 m first | 20 m any three |
|---|---:|---:|---:|
| Raw | .12809 | .22760 | .25661 |
| Rate on other maps | .12264 | .22427 | .23780 |
| Recalibrated | .11970 | .21284 | .22687 |
| Shuffled within fold and R1 schedule | .12341 | .22908 | .23864 |
| Distance to nearest training prefix | .12164 | .21886 | .23130 |
| Fit on random splits instead | .12429 | .21840 | .23195 |

Grouped log loss raw → adjusted .423 → .400, .649 → .616, .745 → .645.
The adjusted three-spot average looks close at 63.53% vs 63.62%
observed, but **overstates ED** (65.71 vs 57.37%) and **understates SP**
(62.74 vs 68.99%). WE 59.40 vs 64.08%; its three-spot Brier was
slightly worse than the donor rate. Separate event odds even violated
nesting on two of 28,332 grouped predictions (four repeats of 7,083
games). On random splits strict Brier slightly worsened .17343 →
.17392. Useful signal, not trustworthy per-match probabilities or a
change in selection. No deployment.

320 tests passed. Trust seal `06be56d232c417ea6b84b615688f916b9bcf698f4b82f843832fa181ac00c527`.
Receipt `0948d7cb860d0e82406de0b595d80e7ec74b44fcf2e273d8eb8b53efede1b940`.
Transfer seal `f2c7b24095a1ed812ee50d22b522e0abb1f4fa7dedb11264b0b0e342b6d4710f`.
Receipt `f8184e5210d3c5a7195bc563f3302ab508ff032c984a8ea717f5b81af62009f4`.

### Before any prospective validation

[The protocol](#independent-r5-comparison) requires both provenance
and stage chronology. The earlier provenance route by itself allowed
a callback supplying normalized answers without necessarily verifying
the original stage clocks. In the supplemental offline route the only
answer callback supplies raw packets. Independently register code,
predictor, plan, contract and prior inventory; then the manifest,
accounting and prefix receipts, stage record and distinct salted
commitments to raw and normalized answers. The published digest bundle
binds those inputs to the sealed predictions. Recheck provenance,
reconstruct the prefix, replay the registered predictor and independent
always-double comparison before requesting the raw answers. A stale
or mismatched raw R5 consumes the single attempt.

13 new synthetic checks; no enrollment, escrow or new outcome. This
cannot prove source authenticity or independent timing. A detached
custodian, permissions, protected single-use register and directory
remain necessary. It does not extend the current run's time limit.
Supplemental gate code digest
`f2adf2b2e2e625e5c267c773ce05ebb07203dd180d6b83bdcb4d382f0be24c7f`.

### Can confidence steer Arbiter's first selection?

[Same 7,083 spent games and credits](#three-spots-from-ring-2).
Keep the actual prior rings, all 513 candidates, and three-spot
separation. For each map, hold out fold j; for each training fold k
rebuild the adviser fields excluding **both** j and k. Never pool
inner labels across outer splits, maps or repeats. Reproduce outer
one- and five-step menus. 240 batches, including all six double
exclusions per map, split and repeat. No later game data or grades
from the earlier blind tests, no frozen-model changes.

In each training match sample the top 16 by one-step strict mass
and 48 other candidates uniformly, without looking at outcomes.
Train 40 boosted trees, seven leaves, learning rate .08, minimum
60 candidate rows per leaf, L2 8. Score **all 513** at inference.
Inputs: strict and 20 m mass, five-step strict, Precision, regional
and late evidence, radius, five advisers, peak and margin over a
separated rival, closest prefix distance, local support, distance
to original first and ratio to its mass. Remove the last six for
the context ablation. The shuffle swaps entire winner vectors
before sampling; not a significance test. Ties keep first if possible.
Compare the unrestricted ranker to a switch permitted only below
the median inner peak. Rebuild backups from the same one-step weights.

| Selector | Grouped strict | Mean IoU | Any three 20 m | Kept in 45 | Random strict |
|---|---:|---:|---:|---:|---:|
| Original one-step | 14.16% | .4270 | 63.62% | 97.86% | 26.22% |
| Arbiter | 14.65% | .4295 | 63.55% | 98.18% | 26.61% |
| Only below median | 14.21% | .4269 | 63.51% | 98.15% | 26.19% |
| Without context | 14.90% | .4294 | 63.54% | 98.14% | 26.49% |
| Require agreement of both rankers to change first | 14.87% | .4289 | 63.56% | 98.00% | 26.73% |
| Geometric mean of Arbiter and original mass | 14.93% | .4297 | 63.79% | 98.03% | 26.35% |
| Shuffled training outcomes | 7.37% | .3329 | 61.83% | 97.81% | 11.89% |

Grouped Arbiter switched 64.67% of picks, rescuing 313.75 hits
and losing 279 per repeat. **Storm Point** provided +54.25 net;
E-District −17.25 and World's Edge −2.25. SP gained 18/61/56/82
hits over four repeats while ED lost hits in three of four. WE mean
fell .0035. Unrestricted learning helped some maps; confidence by
itself didn't show which replacements were better. No promotion.

Advisers `a27bc2d55d337ac9b56dfd1e574db98531f00438a887ae5336e0c9c00669494e`.
Forecasts `29594ab4699fff79270b5c0180b72d543fbf6ea005088eef521de99de6429cba`.
Receipt `c6040a5715a578a84a7cb08a28b46af7be5e37124426f50da4ee6c607161e806`.
Audit `f227fd753d544b8a08b72251b66a840464756a8aad057d762103e603b265a8b6`.

**Replication on the compact profile.** Use the same eight previous
stratified partitions of 937 discovery games, rebuilding inner fields
within each map. The compact archive's saved site control is indexed by
repeat, match, adviser; an initial shape assertion stopped a wrong-axis
read before forecasting. Corrected to select the adviser axis. No edits
to prior forecasts or labels. [Source and measurement credits](#credit).

| First policy | Hits / 937, repeat average | Mean IoU |
|---|---:|---:|
| Frozen always-double | 103 | .4353 |
| Earlier compact site | 142.75 | .5005 |
| Map-local one-step | 97.75 | .4260 |
| Arbiter | 111 | .4573 |
| Without context | 116 | .4617 |
| Agreement | 103.5 | .4381 |

Arbiter vs frozen: 77.875 rescues, 69.875 losses on average,
ahead on six of eight splits. It lost to compact site on **all eight**.
The 45 balanced slots retained 918.875/937 on average for Arbiter.
No independent cohort or inference from rerunning the same matches.
336 tests passed.
Forecasts `27873cc115457f8a1a4d8af490850a215cdcbf9f39ab32dca9b013ac4074a347`.
Receipt `c0b637a564a5bdd0688a56ee5f737d6efd90d3cd50f64efb47bc7bb6b87d12af`.

### Does Arbiter at least choose a better heading?

Same eight repeats of the 937 spent [discovery games](#credit).
Replay the original frozen, compact site and full Arbiter menus exactly.
Fix the distance to compact site's first pick and maximize Arbiter's
score over just that ring of candidates (center stays at center).

| Heading and distance rule | Strict hits / 937 | Mean IoU | First within 20 m |
|---|---:|---:|---:|
| Site unchanged | 142.75 | .5005 | 305.375 |
| Site distance, Arbiter angle | 130.75 | .4794 | 281.375 |
| Site angle score at Arbiter distance | 118.25 | .4751 | 281.25 |
| Site distance, Arbiter limited to ±22.5° | 142.5 | .4960 | 297.375 |
| Site distance, site log score + half log Arbiter | 145 | .4998 | 302.875 |
| Site distance, Arbiter turned 90° | 73.125 | .3547 | 151.625 |

Arbiter's heading at the original distance gained 42.875 and lost
54.875 strict hits on average; worse on **all eight repeats**. Even
the favorable blend gained 23.625 but lost 21.375 and gave up some
mean IoU and 20 m hits. In hindsight, of 273 true moves between
25% (inclusive) and 75% (exclusive) of maximum travel, site caught
just 1.625, vs 3.625 for Arbiter. Do not infer the correct distance
is available at prediction time. No change to the first pick.
338 tests passed.
Forecasts `be217898d9f1edc5154c834a60fd51daeea55dd747293d68db9bd6129ead7d84`.
Receipt `b8cdc8184a20145b38b758abd688ada40a1ae6e55cbc3a40020bae96d571c6c1`.

### Should backups cover different travel distances?

Same 937 discovery matches, eight historical splits, actual R1–4.
Build a nine-bin movement prior **only** from the other folds of
the same map. Split each length between adjacent eighths, add one
pseudocount per bin and spread each mass uniformly over its bearings.
Use it instead of uniform area to initialize [one inversion step](#are-neighboring-hits-counting-one-ending-many-times)
on the compact site log scores. First and any-three results are
different questions. Nominal 20 m center tolerance and 30 m spot
spacing after R4 inspired by [Faxer07](https://github.com/Faxer07/Ring-PredictV1-Apex);
[credits](#credit). No claim about his model.

| First / backup weights | First ≥.80 | Any three ≥.80 | First 20 m | Any two 20 m | Any three 20 m |
|---|---:|---:|---:|---:|---:|
| Site / previous map-local | 15.23% | 21.62% | 32.59% | 50.05% | 61.07% |
| Site / site area without inversion | 15.23% | 20.70% | 32.59% | 50.31% | 63.70% |
| Site / site area one step | 15.23% | 21.95% | 32.59% | 51.83% | 65.42% |
| Site / movement prior one step | 15.23% | 22.92% | 32.59% | 51.61% | 64.67% |
| Site / same but force a middle option if needed | 15.23% | 21.88% | 32.59% | 51.61% | 63.75% |
| Site / optimize for strict hits instead | 15.23% | 25.87% | 32.59% | 48.88% | 61.42% |
| Movement prior strict / movement prior | 13.77% | 21.62% | 33.44% | 51.39% | 64.35% |
| Site distance, prior angle / movement prior | 15.66% | 23.65% | 32.66% | 51.24% | 64.38% |

Changing **only** the backups gained 40.75 games within 20 m on
average with one-step area vs previous map-local, 16.125 vs site area
without inversion. Rotating prior-based backups by 90° fell to 49.27%.
Reserving a medium pull rescued six net medium outcomes but cost 8.625
net hits overall vs unconstrained prior backups. Selecting freely with
the movement prior lost strict hits in all eight repeats, and reversing
the training distances did just as well (13.89%). Holding site distance
while choosing an angle from the corrected field gained 4 strict hits
on average (range +1 to +7), mean IoU .5023 and 919.5/937 retained
in 45. Exploratory across many arms, not a fresh test. 341 tests passed.
Forecasts `d6f8b7b252524ded61f180592e1ca0091ff9654ffb383918dbfda0bb4d5a935d`.
Receipt `a334341c0e8dcff3277399a252d356cba2ba22c551832fb965286c081838cb82`.

### How much of that change holds with nearby paths grouped?

Related but **not identical** rule; use the [larger panel's own
map-local fields](#how-much-does-the-chosen-radius-change-the-answer)
and replay its original one- and five-step menus exactly. Same 7,083
spent histories, four repeats; no pooling with the compact profile.
Rebuild the movement prior on same-map training folds only. The new
angle must stay at the old distance. 20 m and ≥30 m spacing as above.

| Grouped rule | Strict first | Strict any three | 20 m any three |
|---|---:|---:|---:|
| Original one-step strict | 14.16% | 22.01% | 63.62% |
| Same distance, new angle weights | 14.26% | 22.91% | 63.67% |
| Same first, new backup weights | 14.16% | 22.78% | 63.67% |
| Same first, choose backups for strict | 14.16% | 24.73% | 61.52% |
| Precision first, uncorrected backup weights | 13.96% | 20.83% | 62.17% |
| Precision first, one-step area backups | 13.96% | 21.51% | 62.95% |
| Precision first, one-step movement backups | 13.96% | 22.33% | 63.25% |

With Precision fixed, one-step area vs uncorrected rescued 170.25
and lost 115.5 netting +54.75 per repeat; +26 ED, +21.5 SP, +7.25 WE.
With the original one-step first, area vs uncorrected gained 48, but
adding the observed travel prior on top of area only gained 3.25.
The angle adjustment to one-step netted 7.25 strict hits, yet reversing
the training movement lengths got 14.35% first. **No clear evidence
the movement distribution caused the gain.** Compare backups against
their own first choice. This cannot validate the compact method.
Forecasts `f7777f2a5496e74691e862a36cc749bdabddf1ae27a7b611ab0d67a6157c454d`.
Receipt `930b323d4e10574f173668de2112e41ca4077149dae661b77e2533df3fd94de0`.
Paired audit `24990f8931b95c9332b507c5bb32e1fbf5588ff42306a4186d2915474825174f`.

### Is three-spot coverage just geometry?

No refitting. Rotate all three calls **together** around the known
center at all 64 headings, including the original. Preserve order,
spacing and travel. This is a descriptive control; rotated centers
can lie on unsuitable terrain. Random member is the expected result
of selecting uniformly from the three original picks. It is not
an alternative forecast. [Roster, approach and Faxer07 metric
credit](#three-spots-from-ring-2). These are R5 center distances,
not hit rates on the next intermediate ring.

| Known ring / target | First | Random member | Mean rotated first | Any three | Mean rotated three |
|---|---:|---:|---:|---:|---:|
| R2 / 100 m | 53.61% | 29.82% | 18.40% | 85.56% | 39.22% |
| R2 / 100 m, purge nearby histories | 31.81% | 22.77% | 15.60% | 65.88% | 37.40% |
| R3 / 50 m | 43.74% | 25.35% | 12.84% | 73.15% | 31.89% |
| R4 / 20 m | 38.44% | 20.89% | 12.17% | 61.26% | 32.57% |
| R4 grouped / 20 m | 32.81% | 21.86% | 13.21% | 63.62% | 38.40% |
| Same grouped picks / ≥.80 IoU | 14.16% | 7.34% | 4.09% | 22.01% | 10.04% |

First four rows: historical leave-one-game-out spot rule. Last two:
original one-step strict rule with related paths held together.
Both direction and ordering contributed, and the choice of tolerance
still dominates headlines. 7,083 spent games, not a new event or a
comparison against another person's model. 344 tests passed.
Orbit audit `01ad2a2600c433db90beb2875aaa4fc7c5a1af4f893145aad36c215b068eb870`.

### Should Arbiter learn “near enough” before “precise”?

Historical development. Same map-local, double-exclusion training
as [the full-field experiment](#can-confidence-steer-arbiters-first-selection).
Keep its first 12 signals and the same 16+48 sample per training match.
Replay the direct strict model's three calls exactly. Train two more
models on those candidates: near (within 20 m) and, among those near,
strict (≥.80 IoU). Rank **all 513** by their product. This decomposition
does not require independence, but it doesn't make the model outputs
calibrated probabilities. Fix the same backup generator for each first
pick. [Data and credit](#three-spots-from-ring-2) including Faxer07.

| Grouped, 7,083 | First ≥.80 | First 20 m | Three 20 m | Mean IoU | Random split first ≥.80 |
|---|---:|---:|---:|---:|---:|
| Direct strict | 14.90% | 32.61% | 63.54% | .4294 | 26.49% |
| Near only | 12.87% | 33.78% | 63.71% | .4399 | 20.81% |
| Near × conditional | 15.05% | 33.25% | 63.65% | .4310 | 26.22% |
| Product × direct | 15.04% | 33.21% | 63.75% | .4319 | 26.51% |
| Product, do not lower near score vs direct | 14.89% | 33.46% | 63.84% | .4330 | 26.17% |
| Product with conditional rows shuffled | 12.76% | 31.80% | 63.31% | .4218 | 19.72% |

Product vs direct, grouped: 228.5 rescues / 218 losses averaged over
the same four partitions. Net +4.75 ED, −4.75 WE and +10.5 SP; change
by partition pooled +25/+7/−3/+13. Each map's conditional geographic
sensitivity band for strict hits crossed zero. Retained 98.16% in 45.
Shuffling broke alignment, not all signal. The strict gain reversed on
random splits. No adoption. No fresh sample or trained-on comparison.
347 tests passed.
Forecasts `d451b4ef02dd7b10054bcde70ed9bbeccf24ae10916c46fcac2584c995d14754`.
Receipt `2d092fa6ad5659fb24f42c98efbbb01a1acdee3b7df3ac39af92d6c1a1ce120c`.
Paired audit `a57fb5ba39e72fb3fe5676b74860a4bae25dac6fb78505fbd65354bc2e9f7030`.

**Compact check.** Replay direct menus and the two reference models
on the 937 spent games. Direct strict 116 → product 116.75, 39 rescues
and 38.25 losses on average, mean IoU .4617 → .4645. Always-double
103, compact site 142.75. Product lost to site on all eight splits;
shuffling conditional rows reached 119. Keeping site distance while
using product alone to select direction scored 129.625; site log
score plus half log product at that distance scored 144 but mean
fell .5005 → .4989. No change to the guarded challenger.
Forecasts `6a8a9370ea215362a54d021a3a11127329777caec2917a5951cc1b9e2ac31ff9`.
Receipt `73af2da17a007d6a883939982d67b5a1165dbdb7fcc0969e0930eb78d420a6d4`.

### Paired 20 m check on the four previously scored panels · calls only

Use the same [625 reference pairs](#prefix-only-replay-and-validation-planning).
No changes to either first selection. Generate retrospective second
and third choices at ≥30 m separation from the same one-step area
weights for each: use compact site scores on smaller profiles, the six
normalized adviser scores on larger (including the sparse fallback).
Score **separately by old panel** at 20 m, check recorded R5 radii
and both distance and IoU on the entire grid. Compare with uncorrected
weights, rotated weights and strict-oriented backups. This is an audit
of old histories, never a blind grade. [Sources and credits](#credit)
and [Faxer07's scoring convention](#three-spots-from-ring-2).
Forecasts `e6635e3887189450351af3a43d221d393a0c62e6f8f18cf2c4ebb4125d7073a5`.

### Same predictions, new scoreboard · retrospective only

[Published menu receipt](https://github.com/cody-raves/Ring-Console/commit/7d63d369c2ca07588fe2d4d4a49467f717f5ec68).
The equal-radius check stopped on **one** bank record. Its R5 radius
exceeded R4/2 by 0.5 raw grid unit (0.04135 panel px). No call or
record changed. A separate diagnostic used both actual radii for IoU,
rechecked with scalar and vector lens calculations, and used the
known R4/2 as nominal 50.8 m scale for distances. Scaling by recorded
R5 instead altered **zero** 20 m classifications across all 513 × 625
pairs. No claim of absolute in-game calibration. Same [Short Pull](genesis-shortpull-01.md#attribution-and-inputs)
and [Timing sources and credit](genesis-timing-01.md#sources-credits-and-exclusions).

Counts show **always-double → guarded challenger**. Only the original
first picks existed at the original evaluation. Newly constructed
backups are historical diagnostics, not backfilled blind calls.

| Spent group | First ≥.80 IoU | First within 20 m | 20 m rescued/lost | Any three 20 m | First mean error (nominal m) |
|---|---:|---:|---:|---:|---:|
| Short Pull, 203 | 27 → 36 | 60 → 69 | 25/16 | 144 → 139 | 36.19 → 29.97 |
| Bank, 155 | 21 → 28 | 45 → 50 | 12/7 | 106 → 106 | 37.42 → 35.25 |
| Peer, 42 | 4 → 9 | 7 → 17 | 13/3 | 28 → 29 | 42.86 → 35.61 |
| Stress, 225 | 22 → 49 | 46 → 92 | 60/14 | 168 → 170 | 41.58 → 34.85 |

The first pick improved on both measures in all four. Gains in
three-spot coverage were not consistent. With the guard fixed,
optimizing backups for strict hits instead changed strict any-three
from 51/37/12/72 to 61/47/17/76 across the four rows, but **reduced**
20 m any-three to 129/98/27/163. Peer is small; Stress may have R3
exposure. No pooling, fresh grade or change to existing predictors.
350 tests passed.
Diagnostic plan `9e904d425664d5dc2e5950e9127a25a416d3650f12e8897baec423df6c9cd60b`.
Receipt `ea418a88ca9a7ca09be6ac69242ccb1f596b950defa87bf185b76b69410b18b0`.

### Hindsight: what could a small turn fix?

**Diagnostic only.** Inspect all grid hits, keeping the first choice's
distance or heading fixed. A zero move has no heading and stays at zero
for either single-coordinate repair. A nonzero ray may move to zero.
Allow a small turn of up to four steps (22.5°) each way, or one radial
step (12.5% of available travel). Same [sources](#credit) and
[distance conventions](#three-spots-from-ring-2); no predictions
changed. All 513 grids contained at least one strict hit per game.
That does not imply we could identify one.

| First ≤20 m but IoU <.80 | Misses | Only angle can fix¹ | Only distance¹ | Either¹ | Neither alone¹ | Small turn possible | One radial step possible |
|---|---:|---:|---:|---:|---:|---:|---:|
| Compact site, 937 | 162.625 | 106.375 | 16.375 | 14.125 | 25.75 | 99.25 | 22.625 |
| Grouped one-step, 7,083 | 1,321.25 | 847 | 218.75 | 151.5 | 104 | 988 | 289.5 |
| Short Pull guard, 203 | 33 | 20 | 3 | 3 | 7 | 21 | 5 |
| Bank guard, 155 | 22 | 15 | 3 | 1 | 3 | 13 | 3 |
| Peer guard, 42 | 8 | 5 | 2 | 1 | 0 | 6 | 2 |
| Stress guard, 225 | 43 | 32 | 6 | 3 | 2 | 34 | 7 |

¹ Unrestricted changes of one coordinate. Last two columns overlap.
First two rows average the prior eight and four splits respectively.
Among grouped near misses 74.78% admitted a small angular repair;
among 4,759 outside 20 m only 257.25 did. Across **all** strict
misses the same option was available in just 1,245.25/6,080.25.
We do not know before reveal whether the first pick is near or which
way to turn. The angular search also has more choices than radial.
353 tests passed.
Audit `b87a35b53fb2c464fc5ecdf990e0687fc213563859ea1d9b72064306acb8574a`.

### Can we predict the small turn without the answer?

Reuse the [grouped historical map splits and credits](#how-much-does-the-chosen-radius-change-the-answer)
and the nested adviser cache, never the hindsight flags. Take the original
one-step strict angle and its four neighbors each way at the same length.
Zero stays zero. Estimate the change vs keeping the original, with
36 boosted trees (7 leaves, .08 rate, minimum 60 rows, L2 8) per map,
outer fold and repeat. Target: strict hit + .25 × 20 m hit + .25 × IoU.
Features: strict and 20 m mass, five-step mass, the Precision score and
seven vote and context inputs, those eleven differences normalized by
local range, movement length, and absolute step size. Ties keep the
original when possible. Exclude stays in fitting, include them in scores.

| 7,083 grouped | First ≥.80 | First 20 m | Mean IoU | Strict on random split |
|---|---:|---:|---:|---:|
| Keep one-step | 14.16% | 32.81% | .4270 | 26.22% |
| Learn signed adjustment¹ | 14.22% | 32.32% | .4252 | 26.10% |
| Train on strict only | 14.05% | 31.97% | .4232 | 26.12% |
| Train on 20 m only | 13.31% | 32.57% | .4262 | 24.33% |
| Reverse training outcome columns | 13.93% | 32.22% | .4240 | 25.81% |
| Shuffle training outcome rows | 13.57% | 32.48% | .4245 | 25.90% |

¹ Learn scores for each of the nine options; no direction sign input.
3,337.25 changes, 188.25 rescued, 183.75 lost on average. Net −4.25
ED, −8 WE, +16.75 SP. WE lost hits on every repeat; SP won on every
repeat but lost mean IoU. At 20 m the first pick lost 34.5 net across
maps and any three fell to 63.44%. **Reject the correction.** No
promotion or fresh claim. 356 tests passed.
Forecasts `01cf4d20f901e632b32a0e1d814e953c96b32e0e58fcbf70a98940538f7aa93d`.
Receipt `2c6ddc8b86044e10547fe8c06cff6ef2da9032d64a64b42a9c25f6df31f493d5`.
Paired audit `70abf771727c4118fe38e30308d804ae2463893d2d42a78e235ab24b23d95d3f`.
