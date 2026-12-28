# Genesis Direct 01 — rank every direction before picking one

Follow-up to [Route 01](genesis-route-01.md). Research only. No
changes to existing models or live, blind, reserved, or quarantined
records. Publish aggregate results only.

## Credit and provenance

- [Faxer07 / Ring-PredictV1-Apex](https://github.com/Faxer07/Ring-PredictV1-Apex/blob/0c7f083813258ce87521fae1dd1cbdb9c8be6cd7/README.md#L106-L186)
  inspired the reverse geometry in our independently fitted
  [Backchain](genesis-backchain-01.md) baseline. No external prediction
  code, calls or fitted weights used.
- [ichang22 / Apex-Ring-Prediction](https://github.com/ichang22/Apex-Ring-Prediction/tree/626ba90717610f71eae26cbff8eb64f11cbc8631/apex_data):
  circles@1 for the new historical test (also credited to
  [AdrianoLF / ApexLegendsRings](https://github.com/AdrianoLF/ApexLegendsRings),
  same file, counted once); S16 for opening registration
  only against [BoYanZh / Apex-Ring-Searcher](https://github.com/BoYanZh/Apex-Ring-Searcher/blob/dd02fb44a6306c9415e9cc3e78860b689b0161f6/src/lib/utils.js#L1-L29).
- [WintryWind7 / ApexRingLab](https://github.com/WintryWind7/ApexRingLab/blob/7f7f2e1d14592db926782333e5f52debd11626d4/data/crawler/public_rings.jsonl)
  for public records and [map artwork](https://github.com/WintryWind7/ApexRingLab/blob/7f7f2e1d14592db926782333e5f52debd11626d4/data/map/mp_rr_district.png);
  [eastiro / Apex Ring Lab](https://github.com/eastiro/apex-ring-lab/tree/235150fd2a923b9b21ed74448441763165eebd88/data)
  for tournament histories and [reference artwork](https://github.com/eastiro/apex-ring-lab/blob/235150fd2a923b9b21ed74448441763165eebd88/app/maps/mp_rr_district.jpg).
  [Ge1sT0327 / ALGS](https://github.com/Ge1sT0327/ALGS-circle-prediction-project/tree/d718be398f2b4b7ea554c701c7d8d896407c1c12/collected_data)
  for the previous tournament test, [qiiiiii4869](https://github.com/qiiiiii4869/apex-ringlab/blob/8b4113014efd28fe7dea9ff840704472daf73640/data/DATASET.md)
  for opening exclusions. Several public archives may share Apex
  Legends Status as an upstream source. See [intake history](measurement-intake.md).

## Protocol before fitting

**Prediction.** For each measured prefix, keep the frozen original
hard pick's distance and nominal child radius. Score **every** heading
at that distance before selecting a single winner. No three-way gate,
no fixed 87.5%, no outcome-based filtering. A stay remains stationary.
Resolve score ties by smallest change from the incumbent. Save complete
rank order, including losing directions. Each R3, R4 and R5 call is
independent, using only measurements through the preceding round.

**Fit.** Same 443 reference trajectories, frozen equations and 198
Soft training games as Route. A separate Genesis search per round
(64 cycles, seeds 2820 + round) evolves sparse signed mixtures of
directional evidence: reverse scores, historical density, expected
80% overlap mass, forward motion agreement, incoming/overall turn,
edge geometry and consistency with the original. No learned map
exceptions. Challenge by deleting terms. Prefer more first hits, then
mean IoU and simplicity. Veto gains that disappear on removing one
game, help fewer than three of five game blocks or reduce training
mean IoU. Fall back to original if nothing passes. No refitting.

**Comparisons.** Original, fixed all-64 forward scorer from Route,
the new learned scorer restricted to ±22.5° around the original
(nine of the same headings), and the previous Route strategy.
Ablations are diagnostics only. Reproduce prior controls on previously
scored panels. Primary metric: proportion of first picks with disk IoU
≥ .80, not mean IoU or the probability a winner exists. Report top-k
availability in ranked order separately, using all calls as denominator.

**Panels, never pooled:**

1. Primary: first evaluation of ichang22 circles@1, 181 older games
   before screening. Require ≥10 exact joint R1/R2 centers per map
   in separate ID-matched S16 vs BoYanZh openings under direct
   1355/16384 scaling, unambiguous within 6 panel px. Stages 1–5
   only, complete unique stages, bounds, radii within 6 raw units
   of WE 4370/2367/1457/728/364 or SP 4493/2407/1284/642/321,
   nesting within 4 panel px. Exclude both sides of ≤6 px near
   opening pairs and overlaps with previous sources and registration
   games, including IDs where available. This checks the archive
   convention, not the build or game mode of every row.
2. First-time E-District stress only: 911 anonymous public rows
   before screening; R3 only, 4930/2419/1488, direct scaling, integer
   rounding tolerance, exact triple deduplication then near-opening
   exclusion vs peers, development, eastiro and Ge1sT0327. No exact
   game registration; require artwork correlation ≥.99, ≥500 mutual
   feature matches with ≥90% within 2 px and quadrant coverage.
   Radii differ from the later calibration by about 2.4%. Do not
   interpret as a current-build or independently identified sample.
3. Historical comparisons: the five Route panels, held out from
   fitting but previously evaluated. Keep new and reused results
   distinct. Do not claim prospective blind performance.

Publish the fit before test intake and complete prediction hashes
before grading. Primary comparison: all three rounds together on
the new five-ring panel, paired by whole game. Require positive
hit gain over keep with two-sided exact sign randomization p < .05,
no loss of mean IoU, more hits than both reopen and restricted
search, and a positive hit difference vs keep on the ED stress
panel. Bootstrap paired differences by game (10,000 draws). Other
comparisons are descriptive. No automatic promotion.

## Frozen before evaluation intake

11 synthetic tests passed, including circular wrap, ties, shell order,
the ±22.5° cutoff, angular mass against the earlier integral, prefix
isolation and grouped metrics. The 594 original training picks and
menus matched their seals. **Training only**, 198 games per round:

| Round | Rules tried | Keep | Reopen | Restricted | Direct |
|---|---:|---:|---:|---:|---:|
| R3 | 2,182 | 34 | 40 | 47 | 50 |
| R4 | 2,233 | 8 | 21 | 11 | 26 |
| R5 | 2,147 | 9 | 14 | 18 | 26 |

Each heading's features are differences from the original, divided
by the largest absolute difference per feature and call (floor 1e−9).
Rank descending by weighted sum. Incumbent direction first on ties,
then alternate negative and positive increments of 5.625° by increasing
distance. No labels or fitted thresholds from any test panel.

- R3: −0.5 density − 2 follow + 2 peak + 4 radial.
- R4: +1 motion + 1 radial − 1 reverse − 0.5 total.
- R5: −0.25 density + 0.5 follow − 0.25 original + 4 reverse.

Density and peak use log historical density and log hard score;
reverse is the difference of the logs before normalization. Follow,
radial, total and original are cosine agreements with the last
movement, the direction away from the fitted map center, net
movement since R1 and original pick. Motion is the Route forward
kernel. Coefficients describe the search output, not causal rules.

Fit and dependency SHA-256: `b98d2034474bdd507f0d94e7e54e9eb1c8db02f126a494ec6e3c6370811b971b`.

## Test intake and forecast seal

- circles@1: 91 of 92 WE and 88 of 89 SP. One near prior opening
  per map excluded, no remaining quality exclusions. S16 registration:
  72 WE / 55 SP shared IDs, 62 / 51 unique within the paired inventory,
  57 / 46 exact XY pairs, maximum ID-matched opening gaps 0.530 /
  0.370 panel px. The controls and evaluation records are separate.
  This is evidence for a common coordinate convention, not event identity
  across eras or evidence of unchanged map geometry.
- E-District: no exact match IDs available and no exact joint opening
  matches. Artwork correlation .99512; 2,426 of 2,446 mutual features
  within 2 px, minimum 413 in each quadrant. From 911 records exclude
  81 near openings and 11 more off-schedule, leaving 819 R3 stress
  records. No build equivalence assumed, no re-registration fit.
- Older Route reports kept separate. All controls evaluated on the
  same prefixes. The previous strategy can choose a fine angle between
  headings, so its hit count is not constrained by the 64-grid ceiling.

Source fingerprints (SHA-256):

- circles@1: `0d74b7e4bd05102845c4685d052a4617a04b095930852584c13680ed19d42a98`
- S16: `5c5ffdb5df07856d17c950c5a571963c59acf26c967552e751aa68b36f5c675b`
- PUBLIC: `47cdb18511b845959a06f9464fa15858c75d8c9e16e23a5217562ee03c9266ad`
- Intake chain: `fbd8c8519b6c9263ce9c82092d9e003f814160b0fb835dd4b8b8b5a32ff21569`
- Forecast chain: `6fc99aedae4d3f15387266483d9c4f558c1578f3a5a4c31d715ca9efa104ee51`

Sealed 4,480 ordered forecasts (3,138 R3, 671 R4 and 671 R5). Each
round's predictions and controls were committed locally before advancing
to the next prefix. This public digest precedes scoring. Historical
replay only, no live blind calls.
