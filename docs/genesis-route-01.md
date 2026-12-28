# Genesis Route 01 — keep, refine or reopen?

**Credit.** [Faxer07 / Ring-PredictV1-Apex](https://github.com/Faxer07/Ring-PredictV1-Apex/blob/0c7f083813258ce87521fae1dd1cbdb9c8be6cd7/README.md#L106-L186)
inspired the reverse geometry in our independent [Backchain](genesis-backchain-01.md)
baseline. Primary historical source: [Ge1sT0327 / ALGS circle prediction](https://github.com/Ge1sT0327/ALGS-circle-prediction-project/blob/d718be398f2b4b7ea554c701c7d8d896407c1c12/scraper.py#L324-L360)
via Apex Legends Status. Separate stress source: [WintryWind7 / ApexRingLab](https://github.com/WintryWind7/ApexRingLab/blob/7f7f2e1d14592db926782333e5f52debd11626d4/ringlab/dataset.py#L105-L107).
Registration and overlap screens also use [eastiro](https://github.com/eastiro/apex-ring-lab/tree/235150fd2a923b9b21ed74448441763165eebd88/data),
[qiiiiii4869](https://github.com/qiiiiii4869/apex-ringlab/blob/8b4113014efd28fe7dea9ff840704472daf73640/data/DATASET.md),
[BoYanZh](https://github.com/BoYanZh/Apex-Ring-Searcher/tree/dd02fb44a6306c9415e9cc3e78860b689b0161f6/src/lib/assets)
and the [previous archives](measurement-intake.md). No external predictor code,
weights or predictions imported. Aggregate research only.

## Protocol registered before fitting

[Angle 01](genesis-angle-01.md) oversteered. Can visible information
tell us when to leave the top pick alone? One forecast per visible
prefix, never conditioned on whether the measured answer is available
in the menu. Fix the baseline's **per-call** travel and predicted radius
for all three actions. A stay cannot move.

1. Keep: frozen Soft 01 hard peak over stay and 8 distances × 64 headings.
2. Refine: choose the highest area-weighted 80%-overlap mass within
   ±22.5° in 1.40625° steps (Angle 01 mass control, **not** its learned
   rule). Include keep.
3. Reopen: independently rescore all 64 headings by same-map historical
   movement. Weight development examples by distance from current center
   (3 travel budgets) and incoming normalized motion (0.65); Gaussian
   agreement with the proposed next displacement (0.20). Motion in
   units of each transition's available travel, map coordinates.

Train the router only on 198 previously scored Soft games, 3 calls each.
Retain the 443-game historical bank and frozen map equations. No fit on
test rows. Genesis: 64 cycles, seed 2817, up to three ordered threshold
rules on prefix geometry, movement, agreement and score strength.
First match wins, otherwise keep. Prefer more first hits, then mean
IoU and fewer clauses. Require gains beyond the best single game,
positive in ≥2 of 5 game blocks and no mean regression. Challenge by
deleting clauses. No passing rule → keep. Compare to each fixed action,
shuffling routes within panel/map/round, and dropping clauses.

Primary: first-time historical R3 test on the ALGS release above.
Separate stress: PUBLIC R3, no IDs, not a claim of distinct events.
Register direct 1355/16384 scaling on ≥10 distinct opening references
per map (primary also requires matching IDs). Exclude E-District,
known IDs where available, same-map R1–2 joint center distances ≤6 px
to prior banks or peers, and from stress to primary source; collapse
exact stress duplicates first. Enforce map radius schedules and nesting
within integer rounding. Ignore unverified later endpoints. These
archives are new to our scoring, not prospective or live blind tests.
Separately replay earlier Backchain, Short and Olympus Split 2 R3–5
cohorts with [Angle 01](genesis-angle-01.md) references; held out from
router training, already studied. Never pool panels. No blind or
reserved records, model changes or automatic promotion.

Freeze rule before test intake, seal first picks before grading.
Primary endpoint: first-disk IoU ≥ .80 vs keep, paired by game.
Require positive change, exact two-sided sign randomization p < .05,
no mean IoU regression, more primary hits than either other fixed
action and positive stress replication vs keep. Report paired 95%
bootstrap intervals (10,000 whole games) and hindsight limits separately.

## Rule locked before new-panel intake

10 synthetic tests passed. Original hard picks replayed for all 594
training prefixes. 4,447 rules tried. **Training only:** keep 51 hits,
refine 54, reopen 75, Genesis 83. Training routes K/F/R = 15/128/451.
The fitted rule is aggressive; requesting a branch need not change a
disk. Numeric inputs rounded to 10 decimal places. First match wins:

1. If absolute local correction (radians) ≤ 0.0245436926 (one step), reopen.
2. Else if effective neighbors (1 / sum of squared normalized weights)
   ≤ 10.950079170950001, reopen.
3. Else if cosine agreement of local and global proposals
   ≤ 0.9914886272200002 (about 7.48° apart or more), refine.
4. Otherwise keep.

Thresholds offered at training p10/25/50/75/90. This is a candidate
policy, not a finding about the game's generation process.

Rule and dependency chain SHA-256: `a6627b28855739d90281626db28538e0527855f10b6e39907d5cf205e27c21d8`.
