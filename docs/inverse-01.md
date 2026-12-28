# Inverse 01 — can a proposed R5 explain the R4 we see?

Research only. [Previous measurement and intake checks](measurement-intake.md).
No changes to deployed predictors, frozen checkpoints, or live blind scores.

**Research credit (added after scoring):** [Faxer07, Ring-PredictV1-Apex](https://github.com/Faxer07/Ring-PredictV1-Apex/blob/0c7f083813258ce87521fae1dd1cbdb9c8be6cd7/README.md#L160-L186)
inspired combining ending frequency with backward reconstruction. See
[the original prediction code](https://github.com/Faxer07/Ring-PredictV1-Apex/blob/0c7f083813258ce87521fae1dd1cbdb9c8be6cd7/rings.js#L110-L160).
Inverse 01 independently estimated a single reverse step from development
examples; it did not import Faxer07's code, fit or prediction tables.
LCQ match records: [eastiro, Apex Ring Lab](https://github.com/eastiro/apex-ring-lab/tree/235150fd2a923b9b21ed74448441763165eebd88/data).

## Test plan before evaluation

- Predict one R5 from observed R1–4, per game. The same 513 options for every
  arm: stay, or 64 headings at each eighth of available travel through 100%;
  R5 radius = half R4. No shortlist, no abstention. Success is **first pick
  disk IoU ≥ 0.80**, not mean overlap, area recall or a hit anywhere in the menu.
- Build new research heads with the existing Genesis V3 and Arbiter 513
  search procedures. Use only the pinned 443 development games. Cross-fit
  all historical evidence over their existing five folds (other four only);
  build final evidence from all 443. Only map and observed circles as inputs,
  plus static terrain. No tuned third-party rules, fitted map centers, prior
  lookup banks, tournament training or live calls.
- Shared baseline = original descriptors including terrain plus same-map R5
  endpoint density. Inverse adds a conditional reconstruction score and
  its product with endpoint density. For every hypothetical R5, replay all
  same-map development R5→R4 displacements in the local inward frame
  (panel midpoint, distances in units of R4 radius / 2). Give nearer
  endpoints more weight. Average the agreement with the observed R4.
  Gaussian widths: 3 travel units for location, 0.20 for reconstruction.
  No random subsampling. Bound each log feature by tanh after subtracting
  its per-menu mean and dividing by 1.5.
- Direction control: instead of the reverse terms give each learner
  forward agreement and its product with endpoint density. Same kernels
  but anchor on R4 and replay R4→R5. Also score the inverse rule with its
  reverse terms removed **without refitting**, plus direct density,
  density × reverse and density × forward first picks. Diagnostics only.
- Equal budgets within selector, seed 13601. Genesis: 16 × 24 proposals;
  Arbiter: one 64 × 128 wave, stable continuation rank as default index
  learned on development, then map back to the original menu. Use discovery
  winners, no tuning or veto on the evaluation set. Ties use original
  candidate order at final selection. Seal every choice before scoring.
- Evaluation: one release of the 150 screened November LCQ histories
  from the pinned intake (WE 43, SP 49, ED 58), conditional on prefix,
  version and lookup checks. All games count. Sensitivity removes same-map
  R3–4 pairs within 6 panel pixels at both centers of a development game.
  Historical event transfer only: the idea was influenced by public work
  using overlapping source data. Not a pristine hypothesis holdout, a
  chronological guarantee, a prospective blind test, or evidence of server logic.
- Two primary comparisons: each selector with Inverse vs its own baseline.
  Report gains and losses, exact two-sided discordant-pair tests with Holm
  correction across the two comparisons (family alpha .05), paired match
  bootstrap intervals (10,000, seed 13601), mean IoU and map breakdowns.
  Intervals do not capture search or event-level uncertainty. Reverse vs
  forward and term deletion check attribution. No promotion or retuning.

## Pre-score call lock

The [plan](https://github.com/cody-raves/Ring-Console/commit/9a44db99165d8032f4c8e9d1747adf5dad70fdd2)
is fixed. All 150 prefixes passed the pinned event, version, schedule,
containment and separation checks. No near R1–2 openings (joint 6 px)
or whole R2–4 center runs (6 px per stage) against the development bank.
No direct existing lookup match on available stages in the separate bank
check; no such bank enters selection. Five near R3–4 pairs against the 443
(WE 2, SP 2, ED 1) leave 145 for sensitivity only. Registered 1,355-panel
units, no refit: ED R4 radius 63.03 vs development 61.17–62.28. ED lacks
the WE/SP paired source check. Matching schedule and event version do
not guarantee identical underlying map builds or registration.

Two menu generators agreed exactly on all 593 histories. Synthetic
tests checked all 513 scores against explicit particle replays, rotations,
map isolation and whole-fold exclusion. Eleven policies, 150 choices each.
Call receipt sealed at 2026-12-28 06:54:00.797 UTC, including code/input
fingerprints, rules, stage and map checks, ordered picks and menu digest:
`50c10e5911caad2ecf9cd73f450c872fd3747a9aedf66592751f8239b2a0b17c`.

- Genesis tried 384 proposals per arm. Neither expanded arm retained
  its new terms. Both make identical picks, differing from base on 14
  games. The existing reversal × pull term is not Inverse.
- Arbiter tested 8,192 proposals per arm. Base and forward reverted to
  development's 8th continuation rank; no challenger passed their stress
  tests. Inverse retained reverse agreement on SP and on tight incoming
  pulls (≥90% of room), plus density × reverse on straight histories
  (turn cosine >0.5), density on short pulls and a south coordinate.
  It changes 59 picks vs base. These are development choices, not results.

## Result — no gain in first picks

All calls were [published by hash before scoring](https://github.com/cody-raves/Ring-Console/commit/fda0194a6cc0480bb8588d507693db320803e0ea).
The independent scalar overlap implementation agreed with the vectorized
one to <4e-15 across 76,950 circles. Replaying the lock and scores gave
the same report. **Do not promote Inverse.** LCQ is now used historical
evaluation, not a fresh test set for another revision.

| One R5 call | WE /43 | SP /49 | ED /58 | Total /150 | Hit rate | Mean IoU | Mean travel |
|---|---:|---:|---:|---:|---:|---:|---:|
| Genesis base | 5 | 6 | 3 | 14 | 9.33% | 38.77% | 76.42% |
| Genesis + Inverse | 5 | 6 | 3 | 14 | 9.33% | 38.93% | 76.50% |
| Arbiter base | 7 | 4 | 2 | 13 | 8.67% | 36.95% | 90.17% |
| Arbiter + Inverse | 6 | 3 | 3 | 12 | 8.00% | 35.62% | 88.17% |
| Density only | 0 | 2 | 0 | 2 | 1.33% | 18.46% | 97.83% |
| Density × reverse | 1 | 6 | 2 | 9 | 6.00% | 34.61% | 83.08% |
| Density × forward | 1 | 6 | 1 | 8 | 5.33% | 33.53% | 82.83% |

Mean travel is relative to available movement. Both forward and reverse-deleted
Genesis rules reproduced Genesis + Inverse exactly. For Arbiter the two
controls reproduced base exactly. These are **new research runs** of the
search procedures, not live scores or comparisons to production weights.

- **Genesis** gained 0 and lost 0. The 14 changed choices reflect a different
  search path, not use of backward information. The paired bootstrap is
  degenerate at zero because no match changed hit status; not proof of
  equivalence on new events.
- **Arbiter** gained 4 and lost 5 across 59 changes. Net −0.67 percentage
  points (paired 95% bootstrap −4.67 to +3.33). Gains/losses: WE 1/2,
  SP 1/2, ED 2/1. Both primary exact Holm-adjusted p-values = 1.
  Removing the five near-pair games, both selectors tie their bases
  at 12/145 each; Arbiter gains 4 and loses 4. No supported map switch.
- **Direction diagnostic:** direct backward scoring changed 28 picks
  vs forward, gained one and lost none (exact p=1). Both beat density
  alone numerically; neither beat the matched search controls. We have
  no evidence here that reversing the calculation is the useful part.
- At least one 80% option existed on **150/150** menus (min/median/max
  winning options: 6/9/65). A uniformly random menu index would average
  3.37 hits (2.24%). Availability is hindsight, not a selectable forecast.
  A useful next question for *different* data is whether the evidence
  concentrates winners into a small shortlist even when rank one is wrong.

Report receipt: `b821edaf4ee210c650cc32d9cdf1c66afdd00521a7ccf6873ff9c05ff7d26911`.
All 17 earlier Origin report chains verified. No model updates or blind
results added.
