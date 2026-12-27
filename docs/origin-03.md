# Origin 03 · which comparable region wins?

Follow-up: [local terrain vs whole-disk depth](origin-disk-depth.md) (maps only).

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
Report this separately from conditional pair tests.

## Implementation freeze

73 synthetic tests passed before archive scoring, including disjoint
matching, input rotation, held-target gates and unmatched outcomes.
Origin 02's manifest was checked unchanged. Local implementation manifest
SHA-256: `300c50e2d76d1344539a106a962ba6f52441da095492c2d5844dd67c82de107d`.
Only aggregate notes and checksums are published.

## Verified results

[Plan](https://github.com/cody-raves/Ring-Console/commit/bb29cb321d0bb6e0bf93461c99f9f7945bda5965)
and [implementation freeze](https://github.com/cody-raves/Ring-Console/commit/5bc0c664fad512ed2b1ae16d26fee1f09f72d681)
preceded grading. All fits, locks and results reproduced. No promotion.

**No individual explanation passed all R4 checks.** Continuation came
closest (ED Holm p=.0406). With boundaries shifted 22.5° it scored
54/109 on tournament games, failing the positive-direction check. This
shift also changes which matches qualify. Inward had the opposite sign
on ED; we did not reverse it after seeing results. Future room tied
frequently and did not beat the terrain fit on ED (Holm p=.608).
Support had only seven and five decisive comparisons. Inward and support
both had adjusted p=1. Where inward and continuation disagreed,
continuation won 41/60 ED and 43/72 tournament comparisons.

### Matched R4 comparisons only

236/310 development games contributed one R4 pair (234 with shifted
boundaries). Pairing was possible in 117/133 ED and 134/142 tournament
games. The observed direction fell in a pair on **75 and 108** games;
58 and 34 were unmatched. No undefined bearings. The matched sectors
differed on average by 1.30 and 0.98 percentage points of disk clearance,
and 0.57 and 0.23 points of path clearance. Comparable is not identical.

Wins/losses/ties for the stated clue; half-credit rate. Strict and shifted
are sensitivity checks. Last column: mean paired log gain in nats for a
single-clue fit over terrain / over the same fit with a rotated signal.
A fit can learn a negative weight. Positive gain does not imply that the
stated direction won.

| Cohort and clue | Main | Rate | Strict | Shifted | Fit gains |
|---|---:|---:|---:|---:|---:|
| ED continuation | 48/27/0 | 64.0% | 39/16/0 | 53/27/0 | 0.0337 / 0.0473 |
| ED future | 21/15/39 | 54.0% | 11/9/35 | 26/19/35 | -0.0123 / 0.1048 |
| ED inward | 26/49/0 | 34.7% | 15/40/0 | 23/57/0 | 0.0568 / 0.0711 |
| ED support | 3/4/68 | 49.3% | 1/1/53 | 9/4/67 | 0.0001 / 0.0013 |
| tournament continuation | 63/45/0 | 58.3% | 57/36/0 | 54/55/0 | 0.0077 / 0.0109 |
| tournament future | 20/8/80 | 55.6% | 14/5/74 | 13/12/84 | 0.0145 / 0.3187 |
| tournament inward | 49/59/0 | 45.4% | 40/53/0 | 55/54/0 | 0.0023 / 0.0223 |
| tournament support | 3/2/103 | 50.5% | 0/1/92 | 3/3/103 | -0.0001 / -0.0010 |

The **combined model check passed**: ED paired log gain +.0539 nats
(95% interval +.0016 to +.1031, p=.0151), tournament +.0201
(−.0178 to +.0573, p=.1485; the replication gate required positive sign
only). Combined chose 48/75 and 66/108 correctly, versus terrain's
33 wins with 11 ties and 35 wins with 47 ties. These are conditional
comparisons, not eight-way or first-pick accuracy. The tournament
uncertainty includes no improvement.

### Whole-game outcomes

Terrain-only → combined. Region = sector containing measured bearing.
Option = chosen sector contains a kept ≥80% IoU heading. Hit = the one
locked circle reaches that threshold. No oracle sector or angle supplied.

| Round and cohort | Region | Option | Hits | Gained/lost | Mean IoU |
|---|---:|---:|---:|---:|---:|
| R3 ED (133) | 36 → 57 | 45 → 71 | 22 → 43 | 23/2 | 51.4% → 62.3% |
| R3 tournament (142) | 44 → 65 | 52 → 76 | 26 → 40 | 20/6 | 50.4% → 60.9% |
| R4 ED (133) | 7 → 14 | 7 → 17 | 0 → 7 | 7/0 | 23.2% → 28.6% |
| R4 tournament (142) | 17 → 21 | 19 → 23 | 5 → 8 | 4/1 | 26.2% → 30.2% |
| R5 ED (133) | 20 → 18 | 15 → 16 | 8 → 4 | 3/7 | 30.1% → 30.7% |
| R5 tournament (142) | 19 → 27 | 10 → 23 | 2 → 8 | 7/1 | 25.0% → 32.5% |

The R4 all-game selector located the actual sector in just 14/133 and
21/142. It also fell below Origin 02's historical first-pick counts
(27 and 17); the methods and training samples differ. Do not use the
paired advantage to justify replacing a predictor. A boundary-independent
test of continuation on new data would address the largest unresolved
sensitivity. This study cannot identify the server's placement logic.

### SHA-256 receipts

- Protocol: `e4494ffbe3b0b6a11ca9ebb798f1551228c9bd09df7512844ee40115144baae5`
- R3: `36195cbd7afc1544a3c657d1dfa1f33a1812967f90158ce64596decc66207a10`
- R4: `4a47bec7001b0cd04816f074677c93e48d5f59dca03abd3960edfdc902a9e7f8`
- R5: `e81f0114a00482376475b98304d6775b976f9572edf70f256fe559d7e6457e76`
- Report: `d495af0b9d4d5bccb7779244f0d9170da8ab96cb9a89b3ab48d89498c125aa31`
