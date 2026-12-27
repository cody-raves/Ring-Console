# Origin 03 · which comparable region wins?

Registered 27 December 2026 before scoring. [Origin 02](origin-02.md)
eliminated some R4 headings without changing first picks. This time we
test a region preference before testing exact circles.

## Holdout and scope

Fit only on the 310 pinned public World's Edge and Storm Point games.
Hold out the whole E-District map (133 public games, primary); repeat on
the 142 tournament games (73 WE and 69 SP). Both sets were studied in
prior work, including Origin 02; these are historical tests unseen by
the new fits, **not** project-untouched or live blind evidence. No
reserved data, production weights, live calls or model changes. R4 is
primary. R3 and R5 are descriptive. No R6.

Use the same 64 directions and fixed 87.5% travel as Origin 02 with
measured prefixes and fixed projected radii. At R4 alone keep directions
with ≥36 of 48 open disk samples (all if none pass). Static masks are
proxies, not verified game legality.

## Define a fair comparison before seeing the turn

1. Eight 45° sectors of eight consecutive headings, first sector 0–7
   starting at +x. For each, average the eight center-open indicators,
   path and disk clearances, kept indicators, and joint open-and-kept
   indicators. Do not condition these means on the actual destination.
2. Both sectors must have ≥4 jointly open and kept headings and be at
   least 90° apart. Allow differences of one heading in each of the
   three counts, ten percentage points in mean path and five in mean
   disk clearance. This is approximate balance, not identical terrain.
3. Find the largest set of disjoint pairs per game, breaking ties by
   minimum summed absolute differences scaled by those tolerances
   (round total to ten decimals), then lexicographic order. Freeze
   pairings, all region scores and all picks together before querying
   each target. One game supplies **at most one** scored comparison:
   the pair containing the actual nearest heading, if defined and
   paired. Report unmatched outcomes. Equal-width regions avoid giving
   wider regions more chances to win.

## Four possible explanations

Average each signal across all eight nominal bearings in a region.
Test the directional prediction that **higher** wins.

- **Inward:** alignment to map center.
- **Continuation:** alignment to the incoming move. Undefined axes are
  neutral. Report the subset where these first two disagree.
- **Travel support:** open center and ≥75% disk clear at shorter (62.5%)
  and maximum travel, averaged over the two alternatives.
- **Future room:** fraction of 16 evenly spaced half-radius child sites
  with open center and ≥75% disk clear, moving 87.5% of available room
  from each proposed site. Geometry only, never the next measured ring.
  Omit at R5.

## Challenge each explanation

- For each raw clue score the fraction favoring the realized side with
  half credit for ties (absolute difference ≤1e-10). Use an exact
  one-sided binomial test against 50% on decisive comparisons; apply
  Holm across four E-District R4 tests. Require adjusted p ≤.05 and
  replication above 50% on tournament R4. At least 20 decisive games
  per cohort or label inconclusive.
- For additional safeguards fit paired conditional logistic regressions
  using only discovery games with a defined paired result. One signed
  difference vector per game, actual minus alternative. Fit a control
  on the five matching descriptors to account for residual imbalance,
  the control plus each clue individually, and all clues together.
  Scale columns by discovery RMS (floor .01), no intercept; minimize
  average logistic loss plus .05 × half squared scaled coefficients
  with 500 full gradient steps of .1 from zero. No tuning.
- Require each passing clue to improve mean paired log probability over
  the terrain control **and** over its own fit with the clue rotated
  90° at evaluation, on each cohort. Rebuild everything independently
  with boundaries shifted four headings (22.5°); require the raw
  preference to stay positive on both. Also show the pre-specified
  stricter subset of the original pairs with identical center, kept
  and joint counts, path within .05 and disk within .025. No new tests
  or refitting for this subset. No sign reversal following scoring.
- Separately compare the combined fit to terrain on paired log gain,
  with Origin's one-sided centered bootstrap and 95% paired intervals
  over games (19,999 draws, seed 271240). Require p ≤.05 on ED and
  positive gain on tournament. This is a model check, not an extra
  route to confirm a clue. No causal inference from associations.

## Does the preference produce a useful call?

A paired choice is not an eight-way prediction. In **every** game,
choose the highest scoring region with a kept heading; choose its kept
heading nearest the sector midpoint. Ties: lower sector then earlier
offset within sector. Score exact region of actual bearing, proposed
region containing any kept ≥80% IoU option, first-pick ≥80% IoU and
mean IoU. Include unreachable games. Compare full versus terrain;
report paired gains and losses, no model promotion or best-of credit.

## Implementation freeze

73 synthetic tests passed before archive scoring, including disjoint
matching, input rotation, held-target gates and unmatched outcomes.
Origin 02's manifest was checked unchanged. Local implementation manifest
SHA-256: `300c50e2d76d1344539a106a962ba6f52441da095492c2d5844dd67c82de107d`.
Only aggregate notes and checksums are published.
Report this separately from conditional pair tests.
