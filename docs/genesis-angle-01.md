# Genesis Angle 01 — precision without changing travel

**Credit:** [Faxer07 / Ring-PredictV1-Apex](https://github.com/Faxer07/Ring-PredictV1-Apex/blob/0c7f083813258ce87521fae1dd1cbdb9c8be6cd7/README.md#L106-L186)
for the reverse-geometry hypothesis behind our independently fitted
[Backchain](genesis-backchain-01.md) and [Soft](genesis-soft-01.md)
scorer. [eastiro / Apex Ring Lab](https://github.com/eastiro/apex-ring-lab/tree/235150fd2a923b9b21ed74448441763165eebd88/data)
for registered tournament records; [qiiiiii4869 / apex-ringlab](https://github.com/qiiiiii4869/apex-ringlab/blob/8b4113014efd28fe7dea9ff840704472daf73640/data/DATASET.md)
for the separate World's Edge R1–3 release, both via Apex Legends Status.
[Other overlap sources](measurement-intake.md). No external predictor code,
constants, cached calls or fitted rules imported.

## Protocol before fitting

The [earlier local test](origin-15.md) could move by 45° and used a
single travel distance. Here, start with the sealed **hard** 513-choice
forecast from Soft 01. Keep its child radius and chosen travel *per call*.
Permit no change or ±1 through ±16 increments of 1.40625°, a ±22.5°
neighborhood. Leave a stay stationary. Use every eligible game, never
filter by whether the true answer lies nearby. Independent one-step
R3, R4 and R5 calls use only the measured prefix of each game.

- Hold the 443 development bank and map equations fixed. Learn a new
  angle rule only on the 48 + 150 previously scored Soft games. Verify
  the old base picks. Genesis searches 64 cycles (seed 2814) over
  sparse signed mixtures of local reverse agreement, historical density,
  pressure, motion and the mass of nearby possible 80% outcomes.
  No map-specific edits. Prefer 80% first picks, then mean IoU and
  simplicity. Require training gains spanning games and positive in at
  least two of five deterministic game blocks, without mean regression.
  Challenge by deleting terms. Keep the hard pick if no rule passes.
- Compute hit mass by treating the hard field as piecewise-constant
  density on the 513 polar cells. Weight by area, integrating angular
  arcs with IoU ≥ .80 against each proposed disk at the nominal radius.
  This is a score, not a calibrated probability. Controls: local mass
  alone, finer-grid hard peak, mirror of the selected correction, and
  deleting each retained term without refitting. Ties favor keep, then
  small changes. No changes to shipped or previously fitted models.
- Primary: previously unused PUBLIC WE rows from qiiiiii4869, **R3 only**.
  Registration requires ≥10 distinct ALGS matches by ID and same-map
  R1–2 centers within joint 6 panel px under direct 1355/16384 scaling.
  ALGS is excluded from scoring. Require 4825/2367/1457 schedule and
  nesting within integer rounding (1+√2 source units). Reject overlapping
  IDs and near openings against peers, development, Atlas tournaments,
  eastiro and the two auxiliary public sources. Use no final label.
  No known event date/build or guarantee of ranked provenance.
- Separately test first-time Olympus transfer: Split 1 only supplies
  historical density and a separate research-only Backchain reference
  fitted by the original 80-cycle algorithm (seed 2815). Split 2 only
  for scoring. No Olympus fit for the angle rule. Require verified
  projection, exact 22000/13000/8000/4000/2000 schedule, nesting within
  4 px, unique IDs and exclude both sides of near opening pairs within
  or across splits. Use .615 then .5 then .5 nominal child ratios.
- Report the 186 Backchain and 262 Short games separately as historical
  transfer on the supported maps. These are unseen to the selector, not
  project-fresh. Do not pool groups. No live, reserved or blind data.
  Public research informing the hypothesis studied the wider tournament
  archive; these are not pristine prospective tests.
- Lock trained rule and code before evaluation, and ordered picks before
  scoring. Primary is paired first-pick ≥80% disk IoU; exact two-sided
  sign randomization by game (α=.05) with positive gain and no mean IoU
  loss. Require positive Olympus change too for replicated success.
  Report whole-game paired 95% bootstrap intervals (10,000, seed 2814),
  absolute angular error for directional cases, and after scoring only:
  availability anywhere in 513, on the fixed 64-heading distance shell,
  and among local fine choices. Controls and deletions are descriptive;
  no retuning, promotion or causal conclusions from this replay.

## Training lock

[Registered plan](https://github.com/cody-raves/Ring-Console/commit/837c5c9961252f48ebc6c55fe58d7699285e21f3).
16 synthetic checks passed. Reproduced all 594 menu, prefix and
incumbent choices. 198 games, three calls each, assigned to blocks by
hashed match ID modulo five. After 64 cycles (2,094 distinct proposals),
the four-edit leader scored 79/594 vs 51/594 original hits in training.
Mean IoU 39.68% → 41.39%. **588 changes**: high risk of overfitting.

Start with locally normalized log hard score, then add:

- +4 × raw pressure (farther from fitted origin at the same parent radius)
- +0.25 × alignment with incoming movement
- −1 × alignment with displacement from R1 to current center
- +2 × squared fraction of allowed turn (a negative weight on keeping close)

Each contribution uses its contrast to the original heading divided by
max(.05, maximum absolute local contrast). Alignment is cosine. Ties
at 12 decimals favor keep then smallest turn, negative first. Pressure
is computed for the **proposal**. A negative keep coefficient rewards
moving toward the edge of the sector; this need not mean precise angle
learning. Score the mirror, deletions, peak-only and mass-only controls
as registered. Olympus uses deterministic Split 1 source order mod five
for the internal Backchain check. No evaluation feedback.

Rule, implementation and provenance receipt:
`f3fed9a8ce3ac79b38d27e69f87f3350c3a540f408bba6bf6979b3f40386ff36`.

## External replay lock

[Learned rule sealed before test intake](https://github.com/cody-raves/Ring-Console/commit/16b3370884e1d0acea1c36374981bc6c9c394596).
PUBLIC WE: 967 rows, 78 exclusions by opening and two schedule
mismatches. **887 R3 calls**. All 34 excluded ALGS controls matched by ID
and joint opening (30 Ge1sT0327 and four eastiro; maximum .848 px
rounded up, median zero). PUBLIC release SHA-256:
`3a5037816e8277d064bbe635b0fa7ebd0ca08c4206ccd6537210b544c2c78f9a`.

Olympus: all 89 Split 1 games for map reference only; all 44 Split 2
games for transfer. No cross-split near openings. Other historical
comparisons: 186 Backchain and 262 Short, all distinct. Only the
observed prefix for each round enters the selector. No true target
distance for any group. Angle alternatives include both sector edges.
Report all four cohorts separately. Intake and reference lock:
`b1c42aa5cfc4feb2bbd907711e6ca25d59ca95fe78309f8433d77653cccaa262`.

Changed calls before grading: R3 1,368/1,379, R4 490/492 and
R5 492/492. Linked first-pick and prefix SHA-256:
`b79af59fef8b255d87e06cf5a533a8d307a69577b58f93c97996881f724a124c`.

## Results — the learned correction did not improve precision

[Forecast lock](https://github.com/cody-raves/Ring-Console/commit/8cb933251897ebd9cf2df11107d3409f3948ba35).
The original, called **hard**, is the frozen research comparator, not
the deployed app. Hits are first-pick disk IoU ≥ .80. Only the first
row is the primary test. Confidence intervals are for paired hit-rate
changes in percentage points, clustered by game.

| Evaluation | Calls | Hard → Genesis hits | Rescued / lost | Δ pp [95%] | Mean IoU | Mean angle error |
|---|---:|---:|---:|---:|---:|---:|
| Public WE R3 | 887 | 174 → 177 | 117 / 114 | +0.34 [−2.93, +3.72] | 58.20 → 56.31% | 58.36 → 61.64° |
| Olympus Split 2 | 132 | 17 → 14 | 5 / 8 | −2.27 [−8.33, +3.79] | 40.52 → 40.99% | 72.38 → 70.27° |
| Backchain, reused | 558 | 52 → 62 | 39 / 29 | +1.79 [−1.08, +5.02] | 40.89 → 40.20% | 69.04 → 70.37° |
| Short, reused | 786 | 86 → 83 | 54 / 57 | −0.38 [−3.05, +2.16] | 41.18 → 41.03% | 71.31 → 71.65° |

Primary 19.62% → 19.95% (paired p=.895). Mean IoU fell 1.89 pp
[−2.80, −0.95]. Bearing error increased 3.28° [1.88, 4.65].
The training improvement did not transfer. **Do not promote.**

| Hits by control | Public WE | Olympus | Backchain | Short |
|---|---:|---:|---:|---:|
| Original | 174 | 17 | 52 | 86 |
| Genesis | 177 | 14 | 62 | 83 |
| Same correction reflected | 175 | 19 | 71 | 86 |
| Fine peak alone | 177 | 19 | 49 | 84 |
| 80% mass alone | 180 | 18 | 47 | 82 |
| Remove continuation | 179 | 15 | 66 | 80 |
| Remove cumulative alignment | 168 | 15 | 55 | 77 |
| Remove turn-size reward | 180 | 17 | 53 | 81 |
| Remove pressure | 188 | 19 | 62 | 86 |

Removing pressure helped or tied the learned rule on all four counts;
removing cumulative alignment hurt it on three and helped on Olympus.
These are exploratory deletions, not evidence that an alternate rule
would win a fresh test. No picking a new winner from this table.

### Where the angle search ran out of room

| Hindsight existence of an 80% call | Full 513 | Same travel, 64 headings | Local 33 angles |
|---|---:|---:|---:|
| Public WE, 887 | 887 | 805 | 407 |
| Olympus, 132 | 132 | 103 | 43 |
| Backchain, 558 | 558 | 436 | 176 |
| Short, 786 | 786 | 602 | 233 |

The local angles include finer increments, not simply a subset of the
64. A post-score check on public WE evaluated the continuous optimum
too: point at the measured target bearing or clamp to the nearest
sector edge, keeping predicted travel and radius. Same totals: **805**
without the sector limit and **407** inside it. Of 887, 82 needed a
different distance, 398 more needed a direction outside ±22.5° at the
chosen distance, and 230 had a local winner Genesis failed to choose.
These are hindsight limits, never inputs.

**Post-score diagnosis:** the rule selected a full 22.5° turn in
832/887 primary games and all 492 R5 calls. It moved closer to the
true heading in only 383/887 primary games. For the 257 R3 games
where the observed bearing fell within ±22.5°, mean angle error grew
from 11.81° to 21.18°, and hits fell 174 → 102. In the other 630,
hits rose 0 → 75: a disk can overlap enough even with its center's
direction outside the sector. Only 60 original hits survived overall.
A push toward the boundary is not a precise bearing estimate.

By round (R3, R4, R5), original → learned hits: Olympus (11,3,3) →
(13,1,0); Backchain (41,5,6) → (42,11,9); Short (54,18,14) → (52,18,13).
Next question: can the visible prefix distinguish **keep** from
**reopen the full direction search** before asking for a small correction?
Test on different matches. No new blind scores or frozen model changes.
Rule, forecasts and report reproduced; scalar overlaps checked.
Report SHA-256: `6325f5973f557036b633b37f4be201ea76a050d80665f5674d19fc6afac536d0`.

Follow-up: [Genesis Route 01 — keep, refine or reopen](genesis-route-01.md).
