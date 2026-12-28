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
