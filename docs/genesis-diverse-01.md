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
