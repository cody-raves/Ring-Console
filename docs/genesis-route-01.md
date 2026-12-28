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

## Evaluation roster and forecasts before scoring

| Archive | Map | Raw | Registration pairs¹ | Peer/known exclusions² | Schedule/nesting rejects | Tested |
|---|---|---:|---:|---:|---:|---:|
| Ge1sT0327 | World's Edge | 158 | 30 | 46 | 2 | 110 |
| Ge1sT0327 | Storm Point | 251 | 66 | 77 | 0 | 174 |
| WintryWind7 | World's Edge | 1,039 | 426 | 548 | 8 | 483 |
| WintryWind7 | Storm Point | 973 | 20 | 83 | 9 | 881 |

¹ Primary ID + geometry (maximum joint opening error 1.35 px).
Stress counts exact unique opening references without IDs.
² Union, including registration matches. E-District excluded: 51
primary records without registration and 911 stress records outside
scope. No full-triple duplicates within either stress map. Raw R1–3
schedules: WE 4825/2367/1457; SP 4894/2407/1284 (primary also
accepts 4974 for R1). Nesting slack 1 + √2 source units. No fourth
entry from the new archives used. Event dates and version differences
may matter; the two panels are not an independent live replication.

- [Primary data](https://github.com/Ge1sT0327/ALGS-circle-prediction-project/blob/d718be398f2b4b7ea554c701c7d8d896407c1c12/collected_data/full_rings.json): `45e54215cfe528886ab0b1befdf7ea5b269c1910ca6697bcf8c4411da3fd9df5`
- [Stress data](https://github.com/WintryWind7/ApexRingLab/blob/7f7f2e1d14592db926782333e5f52debd11626d4/data/crawler/public_rings.jsonl): `47cdb18511b845959a06f9464fa15858c75d8c9e16e23a5217562ee03c9266ad`
- Linked intake SHA-256: `f825ea7f34a804234d17781800d15ea32f602ffff5aad445e0514d274312d581`
- Linked forecast SHA-256: `da320a2076495942662ab253531bc586391a5167b163d69782c85a381e99f0d2`

Each stage uses only the measured prefix and is recorded before
advancing to its target. The chain covers menu, prefix, original
pick, both proposals, choices, deletions and shuffle. Forecasts:
2,140 R3, 492 R4 and 492 R5. These are retrospective commitments.

## Results — do not promote

Genesis **did not win** either new R3 comparison. In 284 tournament
records the first-pick hit rate fell from 48/284 (16.90%) to 42/284
(14.79%): 8 gains and 14 losses, **−2.11 percentage points** (paired
95% interval −5.28 to +1.06; two-sided p = .286). Mean IoU fell from
54.50% to 52.44% (unrounded change −2.05 points, interval −4.00 to
−0.11). The hit difference is uncertain, not evidence of improvement.

On 1,364 separate public records, 258 (18.91%) → 255 (18.70%):
77 gains and 80 losses, −0.22 points (−1.98 to +1.54; p = .873).
Mean IoU fell from 56.05% to 54.84% (change −1.22 points, interval
−2.12 to −0.34). Stress did not replicate a gain.

Counts of first picks with IoU ≥ .80; −1/−2/−3 remove that clause
without retraining. Shuffle is a single descriptive control, not
the primary statistical test.

| New R3 | Games | Keep | Refine | Reopen | Genesis | Shuffle | −1 | −2 | −3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tournament** | 284 | 48 | 47 | 51 | 42 | 50 | 47 | 42 | 43 |
| Tournament SP | 174 | 32 | 30 | 37 | 29 | 33 | 31 | 29 | 30 |
| Tournament WE | 110 | 16 | 17 | 14 | 13 | 17 | 16 | 13 | 13 |
| **Public** | 1364 | 258 | 264 | 261 | 255 | 259 | 264 | 255 | 252 |
| Public SP | 881 | 160 | 163 | 164 | 157 | 158 | 163 | 157 | 156 |
| Public WE | 483 | 98 | 101 | 97 | 98 | 101 | 101 | 98 | 96 |

### What failed? Post-score diagnostics only

Genesis changed the actual disk on 252/284 and 1,199/1,364 calls.
On both panels every reopen came from clause 1: the model read
“very small local correction” as permission for a global change.
That signal selected the **wrong subset** in these samples. Below,
each row compares all three fixed choices on exactly the same records.

| Panel / selected action | Games | Keep hits | Refine hits | Reopen hits |
|---|---:|---:|---:|---:|
| Tournament / keep | 19 | 4 | 4 | 4 |
| Tournament / refine | 114 | 23 | 22 | 31 |
| Tournament / reopen | 151 | 21 | 21 | 16 |
| Public / keep | 108 | 35 | 36 | 34 |
| Public / refine | 530 | 96 | 99 | 106 |
| Public / reopen | 726 | 127 | 129 | 121 |

Reopening could rescue 29 original misses on the primary panel, but
the rule took only 7 of them, losing 12 original hits on that branch.
The local branch rescued 1 and lost 2. No primary record had a hit
**only** from refining (16 such cases on stress). Inverting the switch
after inspection would be another hypothesis, not a validated fix.

| Hindsight existence of a winner | Full 513 | Same travel / 64 | Local 33 | Any of three proposals | Actually selected |
|---|---:|---:|---:|---:|---:|
| Tournament | 284 | 251 | 138 | 77 | 42 |
| Public | 1,364 | 1,174 | 721 | 427 | 255 |

On both R3 panels, adding the local fine grid to the 64 bearings
did not increase the number of reachable games. Of 284, **33** had
no winner at that travel on the tested grids, **174** had one but it
was absent from all three proposals, **35** had a proposal that the
selector missed, and **42** got a hit. Public: 190, 747, 172, 255.
These are availability counts after reveal, not predictions. Exact
continuous bearings were not tested here. The larger loss is upstream
of the final three-way choice.

### Previously studied cohorts — not new validation

| Independent round | Calls | Keep | Refine | Reopen | Genesis | Shuffle | −1 | −2 | −3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Backchain** | 558 | 52 | 47 | 75 | 77 | 74 | 58 | 73 | 80 |
| Backchain R3 | 186 | 41 | 38 | 32 | 35 | 38 | 40 | 35 | 37 |
| Backchain R4 | 186 | 5 | 4 | 28 | 28 | 22 | 4 | 28 | 28 |
| Backchain R5 | 186 | 6 | 5 | 15 | 14 | 14 | 14 | 10 | 15 |
| **Short** | 786 | 86 | 82 | 93 | 96 | 86 | 89 | 96 | 97 |
| Short R3 | 262 | 54 | 52 | 51 | 57 | 45 | 52 | 57 | 58 |
| Short R4 | 262 | 18 | 17 | 22 | 19 | 21 | 17 | 19 | 19 |
| Short R5 | 262 | 14 | 13 | 20 | 20 | 20 | 20 | 20 | 20 |
| **Olympus 2** | 132 | 17 | 18 | 20 | 17 | 20 | 15 | 19 | 17 |
| Olympus 2 R3 | 44 | 11 | 12 | 15 | 12 | 15 | 11 | 12 | 12 |
| Olympus 2 R4 | 44 | 3 | 3 | 4 | 4 | 4 | 3 | 4 | 4 |
| Olympus 2 R5 | 44 | 3 | 3 | 1 | 1 | 1 | 1 | 3 | 1 |

Some historical late-round gains vs keep are real counts but not
evidence for routing: **none** of these R4 or R5 rows beat always
reopening. R5 used reopen 469 times in 492 calls. This comparison
changes the scoring function as well as search width; it cannot
attribute a gain to wider angles alone. There was no new R4/R5 test.

**Next experiment:** rank the 64 headings directly before discarding
alternatives. Compare the same scorer inside and outside the small
sector. Require new data and separate decisions by round. No retuning
on these results, no updated blind scores and no production changes.

All ten synthetic tests passed. Rule, prediction chain and aggregate
report independently reran to identical hashes. Each offered overlap
also matched the scalar implementation within 1e−9.

Report SHA-256: `84838eb95ea7b3ecfb0c4346f616c942c856dd2fbe9fbc647f3acdd181d1bd42`.

Follow-up: [Genesis Direct 01 — rank all 64 headings](genesis-direct-01.md).
