# Origin 16 · Turn left, turn right, or keep the original R5 call?

## Protocol before fitting

[Origin 15](origin-15.md) lost options by filtering to ±45°. Test a
three-way correction that scores **all 64 headings** at the same 87.5%
travel, radius half observed R4. Full Origin 14 is the incumbent.
No tuning, model replacement, live calls or reserved tests.

- Use all 246 prior training games and their five-fold out-of-fold
  Origin 14 centers, including bad sectors. Transfer once to the 310
  disjoint public WE/SP games. These have been studied before; they are
  unseen by this fit, not project-untouched. Verify prior receipts and
  every old choice. Lock and read back every R4-only call and score
  vector before asking for the corresponding 310 R5 outcomes.
- Relative to the original bearing in screen coordinates, measured
  residuals within ±11.25° including equality are keep; negative is left,
  positive right. Split a perfect reversal equally. This is an angle
  label, not an assertion that the old pick meets the IoU threshold.
- Learn a regularized three-way softmax with reflection symmetry: signed
  disagreement of prior movement, turn, outward bearing, model and
  terrain preferences for left/right; unsigned agreement, score margins,
  travel and support for keep. Fit on training only, feature RMS floor
  .05, mean cross entropy plus .10 times half squared coefficient norm.
  No direction-specific intercept. Compare probabilities to constant
  training class frequencies.
- Estimate 80%-hit utility at each of 64 relative offsets using **training**
  overlap frequencies conditional on the three labels. Average left with
  mirrored right and symmetrize keep. Weight the three curves by predicted
  probabilities. Ungated choice maximizes expected hits, ties favor the
  smallest move then lower absolute index. Primary policy keeps the original
  unless the proposed turn's side has ≥50% probability and expected gain
  ≥1 percentage point (exact reversal uses the sum of both sides).
  A turn never excludes the other sectors from the scored menu.
- Score all 310 games. Require reduced side log loss vs training frequencies
  on both maps and a one-sided paired bootstrap p ≤ .05 pooled. Separately
  require more first-pick ≥80% IoU hits and nondecreasing mean IoU on each
  map vs full Origin 14, pooled paired exact one-sided p ≤ .05. Report
  rescues, losses, distance from original, and outside-sector results.
  Intervals use 19,999 whole-game draws conditional on this fit.
  Other arms (ungated, 2D, motion, Origin 15) descriptive. No promotion
  based on side prediction alone or after-the-fact cutoffs.

## Implementation seal

Before fitting: plan `c97ded05c9c5bf8508be2ac84af00dc5a53a1149`,
implementation manifest SHA-256
`77e7adb8c8f2db2d58c307bcc3d64ddeb5718731eb7bcc12b9c45d321b2190a0`.
158 tests passed, including reflection, wrap, reversals, action thresholds,
and full-circle retention. The unpenalized keep intercept estimates the
overall propensity to stay. A side probability forecasts an angular
region; it is not the probability of an 80% hit. Every choice is recorded
with the complete 64-heading ranking. The ungated arm removes the side
confidence and gain checks, not the option of keeping the original.

**Startup correction before any fit or transfer outcome query.** The
first launch stopped at surface construction: a module alias was not
in scope. The first receipt directory remained empty. Corrected the
surface reference, selected a fresh write-once output directory, and
reran through map verification before stopping at the protocol boundary.
No policy, threshold, split or scoring change. Superseding implementation:
`0e21fe4b42ec704490bd28c880f2c3c7b32ca516e196a87c4abbb3592beac13a`.

## Sealed transfer result: neither criterion passed

First-pick hits mean at least 80% intersection over union (IoU), not
mean coverage. All 310 games count, including 63 with no qualifying heading.

| Map | Games | Full 14 hits → 16 | Mean IoU | Rescued / lost |
|---|---:|---:|---:|---:|
| World's Edge | 164 | 12 → 13 | 36.83% → 37.00% | 4 / 3 |
| Storm Point | 146 | 17 → 13 | 37.33% → 35.07% | 4 / 8 |
| Both | 310 | 29 → 26 | 37.06% → 36.09% | 8 / 11 |

The policy kept 207 picks (18 original hits), turned left 54 times
(+4/−5) and right 49 (+4/−6). Seven rescues had no hit within ±45°.
The paired hit difference was −0.97 percentage points (95% interval
−3.87 to +1.61, one-sided p=.820); mean IoU difference −0.97 points
(−3.02 to +1.04). Ungated had 23 hits; motion-only 30, 2D 20, local 15
had 19. Mean bearing error rose from 68.63° to 69.97°.

The classifier's highest probability was correct 147/310 vs 144/310
for the training majority. Keep never had the highest probability.
Log loss was worse: .99480 vs .97585 (gain −.01895, p=.877).
Of 103 actual turns, 52 went to the correct side, 36 the opposite side
and 15 should have stayed within the keep band. Predicting a side is
different from choosing a winning angle.

### Why the first design did not preserve the full circle in practice

All rankings contained 64 headings, but every turn was exactly 56.25°.
Normalizing each of the three fitted utility curves by its own peak,
the largest column sum outside the three peaks was below .973. Thus
for any probability mixture, a nonpeak utility falls below the largest
probability times its corresponding peak, which some peak always attains.
An independent linear program confirmed only 0° and ±56.25° could win.
Those three contain a hit in only 68/310 games, versus 123 for ±45°
and 247 for the full menu. These counts use outcomes for diagnosis only.

SHA-256, replay verified:

- Fit: `d650f8d394327fd6ac660b0d3fae7bf55485bc21e3e0604059e233a767d61147`
- Calls: `eaf0bc970b35d70a837c403f4d48e1ed9d1e65915062ba29c30f36f535e8c868`
- Report: `63ab955d4c776b51841b1efcec98562794858ccd1d1d019fce09a26092e452c9`
- Structural audit: `1b47c0a20b5a8d1819e8faa33121c157b84b287c4a6fedd158d272821955674d`

## 16B · Exploratory repair fixed before rerun

Same sealed inputs, coefficients, probabilities and evaluation games.
No refit. Preserve every original heading logit. At clockwise displacement
t from the incumbent, add half log(right/left) times sin(t), plus half
the change in keep log odds from training frequency times cos(t).
This tilts rather than replaces the match-specific scores. Ties at 12
decimals prefer smallest turn then lower heading index. Keep unless
the proposed side reaches .50 and adjusted gain reaches .01 **score
units**, not hit probability. Reversal pools both sides as before.
Also show the unguarded maximum, realized offsets, and paired results
against 14 and 16. Require synthetic checks that any offset can win.
This is a follow-up on a known panel, not a new confirmation sample.

16B plan `cdeb2169d6b4d0af6958ee108cf0d986ee75237e`; before replay,
manifest `cd7405aa67d3543ca8a5f168759f1c41f54d8c8b2e5779310f2e70e7e05153e4`.
All 162 synthetic checks passed, including witnesses for all 64 offsets
under both choice rules. This checks possibility, not predictive skill.
