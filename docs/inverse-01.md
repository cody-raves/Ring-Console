# Inverse 01 — can a proposed R5 explain the R4 we see?

Research only. [Previous measurement and intake checks](measurement-intake.md).
No changes to deployed predictors, frozen checkpoints, or live blind scores.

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
