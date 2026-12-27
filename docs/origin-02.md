# Origin 02 · elimination before selection

Registered December 27, 2026 before fitting or scoring. [Origin 01](origin.md)
ranked a real turn against its reflection after reveal. Here, every menu,
group and pick must be defined from the visible prefix before grading.

**New fit, historical data.** Hold E-District out as a whole map: all
133 public games are the main transfer test. Learn only on the other
310 public games from the same pinned 443 (World's Edge and Storm Point).
Separately replay the 142 tournament games from Origin 01 (73 WE / 69 SP).
No pooling. E-District was in earlier projects' development data, including
Origin 01; neither test set is project-untouched or live blind evidence.
No inherited fits or held labels for learning, no reserved or live games,
no model changes or automatic promotion.

R4 primary, R3 and R5 descriptive. At each round use the actual measured
prefix and Origin's grid: 64 headings, 87.5% travel, fixed child radius
fraction (.533 for SP R3, .615 for other R3, .5 thereafter). A winner
has intersection over union (IoU) ≥80%. Use all games for first-pick
hit rates and mean IoU, including those with no possible winner. Lock and
read back both cohorts together before each round's outcome query.

## 1 · What can be removed?

Use the pinned obstruction mask as a proxy, not game legality. Test
blocked center, then fewer than 24, 30, 36, 39 or 42 of 48 disk samples
open: disk alone, in conjunction with a blocked center, or in conjunction
with fewer than four of seven path samples open. Test each as-is and
buffered (reject only if both adjacent headings are rejected too).
Wrap at the 63/0 seam; never empty a menu, restore all in that case.

On development folds 0–3 require ≥5% removal, ≤2% loss of the nearest
measured heading among defined bearings, **zero games losing every
available winner**, and smaller per-game winning fraction lost than
uniform pruning at identical counts. Prefer maximum removal, then
minimum winner loss, then test order. One check on fold 4 under the
same criteria, no retry. On failure keep all 64. Report raw nominee
even if vetoed, plus the guarded result. Test against the same hurdles
on both transfers without changing anything. Report the exact one-sided
95% upper bound on total-winner loss per reachable game. A reliability
claim requires both transfers to pass and each bound ≤5%, not immunity
to exceptions. The risk when a filter actually fires may be higher.

## 2 · What breaks ties?

- Before outcomes, mark headings with open centers and disk clearance
  within five percentage points of the best open-center heading. One
  circular run of ≤16 is **narrow**. At least two distinct runs each
  ≥3 headings is **competing**. All other cases form a third group.
  This classification uses terrain before pruning and does not force
  a choice into the best-looking arc. Report actual picks for all groups.
- Fit pooled conditional softmax rankings only on discovery folds 0–3.
  Each game with a surviving ≥80% heading contributes one unit, split
  equally over its surviving winners. No training signal from games
  with none, no dropping such games from scoring. Max probability wins;
  lowest heading index breaks ties. Compare the same rankings with and
  without the filter. Fit on the **discovery nominee's** menu, before
  the veto. If it fails the veto, use the unfiltered fits on all headings.
- Control: center, path, disk clearance. Full: add (P) pooled absolute
  heading and alignment to map center, scaled and squared as in Origin 01;
  (M) incoming movement alignment, square and alignment × pull;
  (N) neighborhood: open-center and disk averages at ±1–4 heading
  offsets, worst disk there, local center clearance at eight probes
  one-quarter child radius from each candidate, and open disk fraction
  farther out at the maximum step. No per-map coefficients. Same scaling,
  regularization and optimization as Origin 01. Refit minus P, M or N
  separately. No transfer-based choice, no estimator or adviser updates.
- Primary selection test: full vs terrain on the **same guarded menu**,
  E-District R4. Report changed picks, paired rescues/losses, first hits
  and mean IoU, exact one-sided paired binomial test on discordant hits,
  95% whole-game paired percentile intervals (19,999; seed 271240).
  To claim a gain require p ≤.05, no drop in mean and positive hit gain
  without mean loss on tournament R4. Test three full-minus-omission
  contrasts with Holm correction at .05 and the same replication and
  mean safeguards. Also report all vs filtered for each control and
  the full ranking, uniform surviving-choice expectation, and conditional
  conversion when a winner survives. Other rounds and subsets descriptive.
  Predictive differences cannot establish causation or server rules.

## Implementation freeze

Before scoring: 25 new synthetic tests plus 24 Origin 01 checks passed.
These include sequential target queries, omitted-feature fits, circular
arcs, veto fallback, tied rankings and exclusion risk. Masks use the
unchanged historical obstruction layer; E-District has no verified
invalid-zone layer. No production outputs, per-game records or fitted
parameters are published.

Origin 02 implementation manifest SHA-256:
`ec1a7a5d9e77ebf711272018136c3988a1a0f7f9b7c3baa8726ebc04cb11674d`.
Origin 01's implementation manifest still matches its published hash.
