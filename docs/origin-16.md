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
