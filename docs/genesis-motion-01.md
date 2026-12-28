# Genesis Motion 01 — can map-specific movement improve R5 selection?

[Direct 01](genesis-direct-01.md) could choose the bearing but not the
travel distance. All 179 historical R5 menus had an 80% winner. Only
107 had one at the original travel, and only 24 were picked first.
Here **the same 513 candidates stay in place**. Only selection changes.

## Credit and sources

- [Faxer07 / Ring-PredictV1-Apex](https://github.com/Faxer07/Ring-PredictV1-Apex/blob/0c7f083813258ce87521fae1dd1cbdb9c8be6cd7/README.md#L106-L186)
  inspired the reverse geometry in our independent [Backchain](genesis-backchain-01.md)
  baseline. No external model code or fitted parameters imported.
- [ichang22 / Apex-Ring-Prediction, S16](https://github.com/ichang22/Apex-Ring-Prediction/blob/626ba90717610f71eae26cbff8eb64f11cbc8631/apex_data/S16_circles.json)
  for the first R5 evaluation of this historical group.
  [BoYanZh / Apex-Ring-Searcher](https://github.com/BoYanZh/Apex-Ring-Searcher/tree/dd02fb44a6306c9415e9cc3e78860b689b0161f6/src/lib/assets)
  provides public ID and opening checks only. S16 openings were used
  to check registration in Direct; overlapping older public geometry
  was screened before. This is a new **prediction test**, not a
  claim of untouched data or an independent new season.
- [eastiro / Apex Ring Lab](https://github.com/eastiro/apex-ring-lab/tree/235150fd2a923b9b21ed74448441763165eebd88/data)
  for prior training and transfer records; [ichang22](https://github.com/ichang22/Apex-Ring-Prediction/tree/626ba90717610f71eae26cbff8eb64f11cbc8631/apex_data)
  and [AdrianoLF](https://github.com/AdrianoLF/ApexLegendsRings)
  for the same earlier circles@1 archive counted once. Overlap checks
  include [Ge1sT0327](https://github.com/Ge1sT0327/ALGS-circle-prediction-project),
  [WintryWind7](https://github.com/WintryWind7/ApexRingLab) and
  [qiiiiii4869](https://github.com/qiiiiii4869/apex-ringlab). See
  [intake history](measurement-intake.md) for shared upstream sources.

## Protocol before fitting

One first pick per game, R1–4 only. R5 radius is half R4; the menu
is stay plus 64 bearings on each of eight travel distances from 12.5%
through 100% of available center movement. Rank all 513, no hindsight
filtering. A hit means first disk IoU ≥ .80, not a winner somewhere
among alternatives. Keep previous models and blind records frozen.

- Fixed development bank: 443. Fit new rules only on [Soft](genesis-soft-01.md)'s
  198 prior games (65 WE, 75 SP, 58 ED). Learn one ranking per map
  and a pooled comparator. No Olympus-specific training: use the
  pooled rule for that historical transfer with its existing reference.
- Candidate evidence includes hard score and reverse geometry, location
  and travel, incoming direction and movement size, turns, and historical
  next moves weighted by similarity to the prefix. Normalize differences
  vs the incumbent within each call. Genesis evolves sparse signed
  weights for 64 cycles per search, seed family 2830. Prefer training
  first hits, then mean IoU, then simpler rules. Require net gains beyond
  one game, positive in ≥3 of 5 game blocks and no mean regression.
  Challenge by removing terms. No passing improvement → keep.
- Main arm: map-specific movement plus variable distance. Compare
  frozen original, frozen Direct, same new scores restricted to original
  travel, a separately trained movement rule at original travel, a
  variable-distance map rule trained without prior movement, and a
  pooled variable-distance rule. Also measure what happens when
  motion terms are removed from the main rule without relearning.
- Primary S16: require unique complete R1–5, valid ranges, radii
  within 6 raw units of WE 4370/2367/1457/728/364 or SP
  4493/2407/1284/642/321 and nesting within 4 panel px. Direct
  1355/16384 scaling. Require same ID and one-to-one opening geometry
  vs public BoYanZh references within joint 6 panel px. Exclude near
  peers and prior scored/development overlaps by opening and known
  ID. The registration archive is not scored or used for training.
  Report WE and SP separately as well as the whole S16 panel.
- Separately replay the earlier Direct R5 groups. They are held out
  from fitting but their prior results influenced this experiment.
  No blind, reserved or local quarantine files. No data pooled across
  tests. Publish fit before intake and predictions before grading.
- Primary comparison: joint vs keep, exact paired two-sided sign
  randomization, 10,000 paired bootstrap draws. Require positive gain
  with p < .05, no mean IoU regression, improvement on both maps
  and more hits than Direct, static, pooled and restricted controls
  before calling the combined change supported. Other comparisons
  descriptive. Track rescued vs lost hits, rank, and opportunities
  missing at the original distance separately. No automatic promotion.

## Additional transfer panel registered before fitting

The primary S16 test and gates above stay unchanged. To check whether
the same frozen selection transfers, also record one separate test
on [Placement's Rings archive](https://placement.gg/rings/). Credit
Placement and its upstream data providers (Overstat, Apex Legends
Status and ALGS); [akilatrades / apex-algs-model](https://github.com/akilatrades/apex-algs-model/blob/4eb0a5cbd3afdc43afc0940dcb4836a315882dd0/data/rings/ring_sequences.txt)
pointed to this data source. Use only aggregate results. No inference
that all records are independently collected or the same game mode.

- Freeze [WE](https://placement.gg/data/zones/mp_rr_desertlands_mu5.json),
  [SP](https://placement.gg/data/zones/mp_rr_tropic_island_mu2_landscape.json)
  and [ED](https://placement.gg/data/zones/mp_rr_district_mu1.json).
  Apply [eastiro's existing map calibration](https://github.com/eastiro/apex-ring-lab/blob/235150fd2a923b9b21ed74448441763165eebd88/data/rings6.json)
  to raw centers and radii. Require ≥10 one-to-one opening pairs within
  1 panel px per map and median ≤1 px among unique pairs within 6 px.
- Require raw radius profile 26500/13000/8000/4000/2000 for WE and
  ED, 31000/15000/8000/4000/2000 for SP. Exclude estimates, prior IDs
  where available and same-map joint R1–2 neighbors within 6 px to
  prior sources or peers, both sides. Take up to 300 per map by
  lowest SHA-256 of `GenesisMotion01:<map>:<mid>` before inspecting
  the later centers. Require finite in-panel centers, positive radii,
  nesting within 4 px. No replacement. Do not score remaining rows.
- This secondary comparison is descriptive. No selector, threshold or
  approval changes based on either test. The 671 previous R5 records
  are comparison panels only; no overlap of any of them with new fit data.

## Selection rules sealed before test intake

26,074 rule evaluations across 12 searches (including controls), 64 cycles
each, seeds 2830–2833 for WE/SP/ED/pooled. The original 198 training
picks, menus and prefixes replayed. **Training only:** keep 9, joint
36, same score restricted to original travel 23, separately learned
fixed-travel 33, static 34, pooled 25, joint with motion terms removed
without refitting 13. Ten synthetic Motion unit tests passed.

Each feature is a difference vs keep divided by the largest absolute
difference within that game (floor 1e−9). Prefer keep in a tie, then
the original grid order. Selected joint scores:

- WE: −1 error from incoming move −1 log density +4 distance from
  original pick −2 travel. 10 training hits.
- SP: +2 alignment with latest movement +2 alignment with original
  bearing +0.25 historical motion support −0.5 log hard peak. 17 hits.
- ED: −0.5 alignment with original bearing +0.5 log hard peak −1
  absolute error from linear extrapolation of travel fraction +0.5
  alignment with net movement since R1. 9 hits.
- Pooled: +0.25 distance from original pick +1 latest alignment
  +2 log reverse score −0.25 travel extrapolation error.

Normalized displacement uses each stage's available travel. Historical
support uses same-map neighbors as in Route. These are trained
preferences, not verified properties of the game. No test used to fit.

Rule and dependency SHA-256: `0f4b5b7fc2e1097650a4c80e3e062cef4c838c3d1ca38acc78b84444488c71ed`.

## Intake and forecast record before scoring

S16: retain **54/72 WE and 46/55 SP**. All had ID agreement; 27
had ambiguous openings against the full reference inventory. No
further loss. Of 100 unique pairs, 91 have exact opening centers;
maximum error 0.53 panel px. No match from the earlier scored
circles@1 sample. The 671 earlier R5 prefixes are separate.

| Placement | Raw | Excluded¹ | Eligible after opening checks | Held back | Selected | Scored if valid |
|---|---:|---:|---:|---:|---:|---:|
| WE | 1,137 | 244 | 893 | 593 | 300 | 300 |
| SP | 3,845 | 1,996 | 1,849 | 1,549 | 300 | 300 |
| ED | 4,028 | 543 | 3,485 | 3,185 | 300 | 300 |

¹ Union of exclusions, not summed flags. Matched replay ID and
opening within 1 px in 128/139/139 checks respectively, all within
0.02 px. All such controls excluded. 5,327 other opening-eligible
records left unscored; future R5 quality not checked. No sampling
replacements. No assumption of equal map, patch or mode mix.

Source and intake SHA-256:

- S16: `5c5ffdb5df07856d17c950c5a571963c59acf26c967552e751aa68b36f5c675b`
- Placement index: `ab33ecc7fa4e9f6374b4fa6543b74612ebbcad4e913d66f8f042893b1c768ceb`
- WE: `0d6f4ab70becb0b8d07bfc0bf92efdb6e41aa10ca713df5c47ac8f8a7f05d363`
- SP: `199a0a37af0903467f0cd9aa7461f3529d1e957a3b38376cbabd1b510ecf39d1`
- ED: `95602d9cb4f3c9472748a9ae2b24a94680d9cfe9cd4a1edddf473c20fe0684cf`
- Intake: `d75f6f91bf8d8717d5fcb02f42106113c2811c405216496bd4a8d50f841a4cc5`
- Complete ranking and controls: `7ad6d5e4110b2d04a273147c00c729570eeaecf3a54e98e2bc35b8c5dc6adf5a`

All 1,671 R5 rankings sealed before scoring. Each ranking is a
permutation of the original 513 proposals. The previous 671
incumbents, prefixes and full Direct heading orders matched their
frozen receipts. All calls are retrospective, not blind ledger entries.

## Results — do not promote the map-specific selector

On S16 the new selector lost 10 of the original 12 hits and
recovered 7 different ones. **9/100 vs 12/100**, −3 points (paired
95% interval −11 to +5, two-sided p = .629). Mean IoU fell from
45.99% to 42.38%. Neither map improved. The registered test failed.

On the separate Placement panel it recovered 47 hits but lost 55,
**48/900 (5.33%) vs 56/900 (6.22%)**, −0.89 points (−3.11 to +1.22;
p = .488). Mean IoU rose from 33.21% to 36.29% (+3.08 points,
interval +0.79 to +5.39). Better average overlap did **not** mean
more first picks above the target. The hit differences are uncertain.

### First picks at or above 80% disk IoU

| Panel | Games | Original | Direct | Joint | Restricted | Fixed | Static | Pooled | Ablated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **S16** | 100 | 12 | 10 | 9 | 11 | 14 | 10 | 11 | 5 |
| S16 WE | 54 | 5 | 2 | 4 | 3 | 4 | 3 | 3 | 1 |
| S16 SP | 46 | 7 | 8 | 5 | 8 | 10 | 7 | 8 | 4 |
| **Placement** | 900 | 56 | 64 | 48 | 68 | 65 | 56 | 70 | 27 |
| Placement WE | 300 | 21 | 23 | 13 | 17 | 20 | 14 | 20 | 8 |
| Placement SP | 300 | 22 | 25 | 28 | 37 | 28 | 22 | 31 | 5 |
| Placement ED | 300 | 13 | 16 | 7 | 14 | 17 | 20 | 19 | 14 |

Direct is the frozen heading ranker. Joint selects both movement and
distance per map. Restricted uses the exact same scores as Joint but
must keep the original distance. Fixed is trained separately under
that restriction. Static can change distance without past movement.
Pooled fits one common weighting of map-relative features. Ablated
deletes movement terms from Joint without refitting (empty → original).

**Distance freedom hurt this ranking.** On Placement, Joint gained 16
and lost 36 vs Restricted (−2.22 points, paired interval −3.78 to
−0.67; descriptive). Compared with the original, shorter moves
(443 games) gained 12 and lost 36, longer moves (302) gained and
lost 13 each, and unchanged travel (155) gained 22 and lost 6.
Those subsets are defined by the learned decision, not randomized
interventions. Only one of 56 original hits survived Joint. It
changed the original disk in 899/900 calls.

The pooled rule had the highest Placement count (70), but its
advantage vs original was uncertain (+1.56 points, exploratory
paired interval −0.89 to +4.00, p = .243) and it trailed on S16.
Dropping motion terms without retraining reduced Joint to 27 on
Placement, but the retrained static control got 56. Term dependence
does not establish that motion improves selection.

### Where winning candidates were lost

All S16 and Placement menus had a winner. A distance is counted as
viable only when at least one of its sampled bearings won (stay has
just one candidate). These are **post-score diagnostics**, never
used as predictors. Top k counts include rank one.

| Panel | Games | Viable at original travel | Viable at Joint travel | Joint first | Top 5 | Top 64 |
|---|---:|---:|---:|---:|---:|---:|
| S16 | 100 | 63 | 28 | 9 | 10 | 37 |
| Placement | 900 | 600 | 345 | 48 | 74 | 328 |
| Placement WE | 300 | 196 | 106 | 13 | 19 | 73 |
| Placement SP | 300 | 221 | 73 | 28 | 31 | 112 |
| Placement ED | 300 | 183 | 166 | 7 | 24 | 143 |

On Placement, switches removed a viable distance in 332 games and
created one in 77. **555** selected distances had no winning heading;
**297** had one but the chosen angle missed; **48** hit. The first
winner's median rank was 125 of 513. Of 300 calls with no winner at
the original distance, Joint actually rescued 14. The S16 breakdown
was 72 / 19 / 9; 5 of 37 distance-blocked calls were rescued.
This is a decomposition of the selected disk, not evidence that
the game or the model chooses distance before angle.

### Reused R5 tests, reported separately

| Panel | Games | Original | Direct | Joint | Restricted | Fixed | Static | Pooled | Ablated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| circles@1 | 179 | 18 | 24 | 12 | 16 | 17 | 20 | 18 | 6 |
| Backchain | 186 | 6 | 16 | 16 | 16 | 9 | 14 | 12 | 9 |
| Short | 262 | 14 | 19 | 14 | 12 | 13 | 14 | 22 | 10 |
| Olympus 2 (pooled) | 44 | 3 | 6 | 6 | 6 | 7 | 2 | 6 | 3 |

**Decision:** preserve the original. A useful follow-up would require
evidence before changing travel, rather than always accepting the
global maximum. First test whether a distance can retain a winning
heading on different games; compare any override with always keeping
the original distance and changing only the bearing. Do not tune on
the 1,000 new calls. No patch or mode invariance is established.

Training, rankings and grade reproduced identical hashes. The scalar
overlap cross-check matched within 1e−9. No original model, blind
score, raw data or weights published or altered.

Report SHA-256: `93e9bc425f11c2fbebda95a446506723113466eefccdc666cdea889d78e2c4dd`.

Follow-up: [Genesis Elimination 01 — preserving R5 winners](genesis-elimination-01.md).
