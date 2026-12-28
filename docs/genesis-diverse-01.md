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

## Results: 248 held-out historical Storm Point matches

**Genesis preserved more winners. Arbiter did not pick more
winners first.** All 248 grids contained at least one 80% disk
(2,603 of 127,224 candidates). The shortlist question and the
one-prediction question have different answers.

| Ranking / list | First hits | Wilson 95% | First mean IoU | Top 5 | Top 10 | Top 45 |
|---|---:|---:|---:|---:|---:|---:|
| Evidence / original | 25 (10.08%) | 6.92%–14.46% | 39.68% | 51 | 80 | 157 |
| Evidence / diverse | 25 (10.08%) | 6.92%–14.46% | 39.68% | 86 | 129 | 240 |
| Arbiter / original | 24 (9.68%) | 6.59%–14.00% | 35.87% | 66 | 91 | 157 |
| Arbiter / diverse | 20 (8.06%) | 5.28%–12.13% | 35.37% | 87 | 134 | 240 |

Top-k counts are games with at least one qualifying disk within
k, not extra credited attempts. Evidence on the diverse list
retains its original first pick by design. Every arm has 45
candidates and every rate uses all 248 games.

### Primary tests

1. **Shortlist coverage passed.** Original 157/248 (63.31%,
   Wilson 95% 57.15–69.06%) vs diverse 240/248 (96.77%,
   93.76–98.36%). Gained 83, lost 0, a net **+33.47 points**
   (paired bootstrap 95% +27.82 to +39.52, Holm p = 4.14e-25).
   Eight games had no winner on either list. This compares the full selection
   procedures; it does not isolate sector protection from spacing
   or historical movement weights.
2. **First choice did not pass.** Arbiter on the diverse list
   changed 186 first choices vs frozen Evidence. It rescued 13
   misses but lost 18 of the original 25 hits, net **−5 games**
   (−2.02 points; paired 95% −6.45 to +2.42, Holm p = .4731).
   Mean IoU fell by 4.31 points (paired 95% −8.40 to −0.14).
   The hit-rate difference is inconclusive, not proof of harm.
   Neither the hit improvement nor mean IoU requirement was met.

### Where the extra choices went

In the 157 games with winners on both lists, Evidence got 25
first and diverse Arbiter got 16: seven retained hits, nine new
hits, 18 losses. In the 83 games **only Genesis covered**, Arbiter
converted **4** into first-choice wins. Those four could not
offset the nine net losses in the shared games.

Exploratory first-pick comparisons: Arbiter on the original list
vs Evidence switched 228, gained 20 and lost 21 (−0.40 points,
paired 95% −5.65 to +4.44). Arbiter on the diverse list vs the
same selector on the original switched 182, gained eight and
lost 12 (−1.61 points, −5.24 to +2.02).

A useful follow-up would be to keep Evidence first unless an
independent check predicts that an alternative is more likely to
win. Evaluate rescues **and** lost incumbents on a fresh cohort;
these 248 are now spent. No adoption, tuning or live blind score.
The earlier 63-site guarantee is not claimed for 45, and there
is no claim of real-time or other-map accuracy.

Separate scalar and vector overlap calculations agreed within
1e-9 on all 127,224 disks with identical threshold labels.
A read-only replay reproduced both prediction and report hashes.

Report SHA-256: `a9775f49e42830a90b96370b91aee029a673f22e9f77746c891a0e1743702453`.
