# Genesis + Arbiter: directional diversity at 45

Can we retain more R5 winners **and** pick one first? Compare
equal budgets of 45 from the same 513. A winner means circle
intersection over union (IoU) of at least 80%, not area recall.

## Protocol before training or reserve intake

- Train one new research selector on the 400 already graded
  [Preferences](genesis-preferences-01.md) Storm Point games.
  These are now development, not another test. Existing models,
  the terrain proxy and the 443-game movement prior stay frozen.
  No screenshot, live or blind records. No tuning or retries.
- Test once on the last 248 previously ungraded Storm Point games
  (eligible hash positions 1201–1448, 30,500 opening radius).
  Replay the [Contrast 64](contrast-64-01.md) and Preferences
  screens, including aliases, estimates, 6 px joint R1–R2
  exclusion, projection and nesting. No replacements. Use measured
  R1–R4 only, R5 radius half R4. Freeze before intake and publish
  complete prediction digests before grading. This exhausts this
  historical schedule, not a live or cross-map test.
- Control: top 45 by [Evidence 513](evidence-513-02.md).
  Genesis keeps its first choice and draws from the rotated
  [63-site geometry](genesis-elimination-01.md). Ensure at least
  one outer (7/8 travel) site in each of 16 sectors relative to
  the incoming pull. Favor sites covering the most previously
  uncovered historical movement mass at 80% IoU; fill to 45
  by marginal mass across the four shells. Use the frozen 8,192
  integration points. Sort the retained disks by Evidence again.
  The 63-site geometric guarantee does **not** apply to 45.
- Arbiter learns one regularized within-list correction to frozen
  Evidence log odds. Use movement, heading relative to earlier
  pulls and map center, terrain, travel and interactions. Center
  features within list and scale from training only. Minimize
  summed softmax cross-entropy plus 10 times the squared coefficient
  norm. Split one game's weight equally across its lists with
  winners, then equally among winners on that list. No preference
  from empty lists; keep **all** admitted games for evaluation.
  No IDs, numeric ranks, future rings or shortlist position as
  features. Tie-break scores by lowest global ID. Apply the same
  selector to both lists without refitting.
- Two primary paired tests vs unmodified Evidence: existence of
  a winner in the diverse 45 and first-pick hits after Arbiter
  on that list. Two-sided exact McNemar, Holm family alpha .05.
  Require positive significant lift for each respective claim,
  plus nondeclining mean first IoU for selector success. Report
  gains/losses, Wilson rates and unadjusted paired percentile
  intervals (10,000 whole-game resamples, seed 51345). Other
  comparisons and top-k counts descriptive only. No promotion.

Evidence SHA-256: `833e2a509aad8a0d1e3c2f025a27e72d7df0aa80b6bb24d3e613fcfa6e2a88de`.
Development report SHA-256: `4635917b0c095718c27332ab76c8b59fb6a62f4f1b6f69212f1de522978ef63f`.

## Credits

[Placement / Rings](https://placement.gg/rings/) and its upstream
providers Overstat, Apex Legends Status and ALGS supply the archive.
[akilatrades](https://github.com/akilatrades/apex-algs-model/blob/4eb0a5cbd3afdc43afc0940dcb4836a315882dd0/data/rings/ring_sequences.txt)
pointed to it. [eastiro / Apex Ring Lab](https://github.com/eastiro/apex-ring-lab/tree/235150fd2a923b9b21ed74448441763165eebd88/data)
provides calibration; [WintryWind7](https://github.com/WintryWind7/ApexRingLab/tree/7f7f2e1d14592db926782333e5f52debd11626d4)
is an opening check. [Faxer07 / Ring-PredictV1-Apex](https://github.com/Faxer07/Ring-PredictV1-Apex/blob/0c7f083813258ce87521fae1dd1cbdb9c8be6cd7/README.md#L106-L186)
inspired earlier reverse-geometry work. [Genesis Motion](genesis-motion-01.md#credit-and-sources)
lists additional exclusion sources. See [Origin 05](origin-05.md)
for prior menus. No third-party model code or weights imported.
Only aggregate evidence and verification digests are published.

## Selector frozen before intake

The diverse lists retained a winner in 373 of 400 **development**
games vs 244 for the control. These counts are not validation.
380 games had a winner in at least one list and supplied a training
preference. Nothing from the reserved 248 was used to fit Arbiter.

Genesis rotates 16 equal sectors with the nearest incoming grid
heading. The incumbent satisfies its sector if it is already on
the 7/8 shell. Fill unrepresented outer sectors first, then any
remaining safety sites, each time maximizing additional covered
mass. Marginal-gain ties use the lowest incoming-frame grid ID;
ranking ties use the lowest global ID.

The selector uses 22 centered inputs including the Evidence log
odds, prior movement support, heading components, earlier turns,
travel mismatch, clearance, and heading and travel interactions.
Training uses a weighted RMS scale (floor .01) and a single
regularized linear adjustment fitted by L-BFGS. No search over
penalties or variations. Nine synthetic checks passed including
coverage, game weights, gradient, toy learning, ordering, ties,
paired counts, intervals and invalid inputs. A second fit exactly
reproduced the receipt.

Selector and protocol SHA-256: `12d543ad2ca40a399d1380372f72574a6fae76233be8e909e88c569b66d79a4b`.

## Historical test intake

All 248 selected games passed geometry. No replacements and no
key overlap against 7,427 prior archive keys. Minimum joint R1–R2
distances were 6.22 px to original SP training, 6.49 px to Contrast,
6.38 px to Preferences and 6.56 px within the final 248. The
previously screened openings were used for exclusions. The fixed
intake checks R5 geometry and stores targets separately from the
prefixes. Only prefixes are used to generate choices.

[Storm Point archive](https://placement.gg/data/zones/mp_rr_tropic_island_mu2_landscape.json) SHA-256: `199a0a37af0903467f0cd9aa7461f3529d1e957a3b38376cbabd1b510ecf39d1`.

Intake SHA-256: `ef4d92a798dc4f3ee4fc37eb58f3f3da59099f661c76a2a8a4dd5eb8dabaa70d`.

## Verification amendment before grading

Reversing all columns gave **bit-identical features, every rank
and every first pick** but not bit-identical floating-point dot
products. The initial exact-score assertion stopped before writing
a picks receipt or grading anything. Maximum absolute discrepancies
were 2.23e-16 or less (plain) and 4.45e-16 or less (diverse);
smallest adjacent score gaps exceeded 1.3e-6 on both lists.

The separate verifier keeps the original forward scores, exact
feature and ranking equality and additionally checks the model
against an explicit elementwise sum in both column orders. Require
absolute score error below 1e-12 and identical complete rankings
for every comparison. No selector code, parameter, roster, choice
or grading change.

Verifier SHA-256: `becaef294b71d4add82445304e26e1c7e42ea4aeef4c4dc15d7c241543c6afac`.

## Predictions sealed

2026-12-28 19:40:11.294247 UTC. All four lists per game, including
both first-choice comparisons, were sealed over 248 R1–R4 prefixes.
The verifier passed on every list. A separate replay reproduced the
entire predictions receipt before any scoring.

Predictions SHA-256: `3ef99ba5adcb8491f4f04e8ebcf24bbeea72b5bea89d5ce02df211e3a9b6ff1b`.
