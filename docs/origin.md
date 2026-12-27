# Origin 01 · what information changes the next bearing?

Follow-up: [Origin 02 · elimination before selection](origin-02.md).

Registered before scoring · 27 December 2026. Separate historical research.
No production model, adviser, blind ledger, live or reserved evaluation data.
Development: the pinned 443 Atlas public games. Transfer: the same unflagged
142 PL/Playoffs games as Axiom (73 World's Edge, 69 Storm Point). They are
excluded from all Origin fitting but previously studied by the project.
This is not new blind evidence. No retraining on transfer results.

## Five tests, one primary transition

Predict R4 from measured R1–3, where Axiom Twins saw paths separate.
The question is whether each signal assigns more probability to the actual
direction on held-out games. Positive means better. Also report how often
the first pick reaches 80% intersection over union (IoU) and mean IoU.

1. **History.** Does adding the incoming displacement to current map and
   position beat map and position alone? Challenge by exchanging incoming
   displacements between nearby same-map parents in the evaluation set.
2. **Destination.** With the same inputs and estimator, aim toward the
   predicted R5 center bearing from R3 instead of directly learning R4.
   Compare to direct R4 using position, motion and terrain. Only development
   R5s are training labels; never supply the actual test destination.
   This tests the value of aiming ahead, not when a server chooses a point.
3. **Environment.** Add static obstruction at proposed centers, paths and
   disks to position and motion. Challenge with the same measurements
   rotated 180 degrees around the parent. The mask is not proof of legality.
4. **Persistent match signature.** Beyond the same direct predictor,
   does the previous step's unusual travel length help? Subtract the mean
   fraction traveled among the 16 nearest same-map development parents
   at that earlier step, excluding self. Interact that residual with local
   and incoming directions. Exchange residuals as in test 1. This is one
   observable proxy for persistence, not a measurement of hidden state.
5. **Randomness.** Is the full predictor indifferent to the actual turn
   versus its reflection across the incoming axis? This null preserves
   travel and absolute turn. Report separately when each side has similar
   open disk area (within five points) and the same center mask status.
   A reflection can violate unobserved constraints. This tests fair left/right
   symmetry, not determinism or the presence or absence of a random generator.

## Fixed design and decision rules

- One conditional softmax over 64 absolute directions, spaced 5.625° from
  +x. Target nearest bearing, first index breaks ties. One equal-weight
  row per game. The call travels 87.5% of available room; radius fraction
  .533 for SP R3, .615 for other R3 and .5 thereafter. Undefined target
  directions contribute zero to paired contrasts (omit from fit); no
  incoming axis means zero mirror contrast. Keep all games for IoU.
- Position: axis components, projections on inward unit and scaled
  center displacement, and squared inward alignment, pooled and by map.
  History adds incoming alignment, square and alignment times pull.
  Terrain adds open center, seven interior path samples and 48 disk
  samples (fractions). Signature adds residual times incoming and inward
  alignment. Normalize each column by its development RMS after centering
  across headings (floor .01). Minimize mean negative log probability
  plus .005 × half squared weights; 300 full-batch gradient steps from
  zero, learning rate .1. No tuning, feature selection or adviser inputs.
  For exchanges pair nearest remaining parents greedily by distance
  within map, cycling the final three if odd. No outcomes used to pair.
- Seal and read back all probability vectors and first choices before
  querying each target round. R3 then R4 then R5; actual earlier rings
  replace guesses. R3 and R5 are secondary, not additional routes to pass.
  No signature before R4 and no destination beyond R5.
- Primary: per-game log probability of observed bearing minus comparison
  log probability, in natural log units. Test 5 compares observed and
  reflected bearings under the signature model. Paired 95% percentile
  intervals over whole games; one-sided centered bootstrap tests for
  1–4 and independent paired sign flips for 5 (19,999 each, seeds 271240
  and 271241, plus-one correction). Holm across the five primary tests,
  cutoff .05. Require positive gain, both maps positive and, for 1/3/4,
  improvement over the corrupted input as well. A failed test does not
  exclude other mechanisms. Report absolute log gains, interval and
  first-pick rescues/losses separately. No change to deployed models.
  Intervals condition on fixed fits, not repeated search or refitting.

## Implementation freeze

24 synthetic checks passed before archive scoring, including rejection of
premature queries, altered receipts, wrong rounds, label leakage and
invalid probabilities. Two implementations cross-check first-pick IoU.
Local implementation manifest SHA-256 (canonical filename-to-digest map):
`ea73ff67d5db34deb57b311ddf3d8203336bea65b968929348623dc2f4e15a87`.
The plan and this digest precede the first historical run. Only aggregate
research notes are public.

## Verified results · 142 historical transfer games

**R4 distinguished the observed turn from its mirror, especially where
the terrain differed. It did not reliably choose the right angle from 64.**
All 142 games were scored at each round. No undefined bearings. All calls,
fits and scores reproduced on read-only replay. No existing predictor or
blind record changed. [Plan](https://github.com/cody-raves/Ring-Console/commit/fec3fb0311872d260b79281f8818df09f3533cec)
and [implementation freeze](https://github.com/cody-raves/Ring-Console/commit/25808cb2bd1e53f73b642b0a509097da87fbfb05)
preceded grading.

### The five primary results

Positive log gain means the tested model assigned greater probability to
the observed bearing on a geometric-average basis. Values are nats per
game, not percentage points. Intervals are nominal, not simultaneous.
The final column compares the same fit using true versus corrupted inputs.

| R4 contrast | Mean change [95%] | WE / SP | Raw p | Holm p | vs corruption |
|---|---:|---:|---:|---:|---:|
| Incoming move vs position only | −.003 [−.016, +.011] | −.001 / −.006 | .6659 | .6659 | +.001 |
| Aim toward predicted R5 vs direct R4 | +.033 [−.014, +.082] | −.0005 / +.068 | .0914 | .2742 | — |
| Add terrain vs movement | +.110 [+.009, +.209] | +.162 / +.054 | .0151 | .0604 | +1.368 |
| Add earlier travel residual vs direct | +.002 [−.006, +.011] | +.003 / +.002 | .29625 | .5925 | +.009 |
| Actual vs reflected, same full fit | +.948 [+.598, +1.335] | +.986 / +.909 | .00005 | .00025 | — |

Only the last test passed. It rejects a **specific** equal-side random
model under these conditions. It does not rule out a random choice among
legal sites, demonstrate a particular game rule, establish an early
destination, or identify a hidden variable. The terrain increment fell
short of the registered cutoff. Rotating terrain is an intentionally
severe control, not a forecast or a replacement for the no-terrain test.

### Where the mirror contrast comes from

For the same observed travel and turn magnitude, compare the actual
landing to the alternative on the other side of the incoming axis.
The ranking was sealed before seeing the turn; the two options were
constructed **after** reveal. This cannot be used as a live two-choice
hit rate. Similar = same center mask status and open disk fractions
within five percentage points. A separate Cartesian reflection and angle
calculation reproduced the contrasts. Subgroup counts are descriptive.

| Round | Actual / mirror favored / tied | All: log gain | Similar terrain: n, gain | Other: n, gain |
|---|---:|---:|---:|---:|
| R3 | 99 / 41 / 2 | +1.081 | 57, +.084 | 85, +1.750 |
| R4 | 88 / 53 / 1 | +.948 | 99, +.138 | 43, +2.814 |
| R5 | 70 / 66 / 6 | +.062 | 129, −.010 | 13, +.782 |

In the 43 dissimilar R4 pairs the score favored the actual turn 35–8.
The actual center was open on the static mask in 42, the mirror in 32.
In the other 99 pairs **both centers were open in all 99** and the score
favored the actual turn 53–45 with one tie. On comparable R5 pairs the
split was 61–62 with six ties. This highlights the unresolved choice among
plausible directions. These subsets depend on the actual outcome and are
not usable as a pre-reveal filter.

### Actual first picks

Each entry is **hits out of 142 / mean IoU across all 142**. These are
simple diagnostic fits, not V5, and use the latest measured prefix rather
than a recursive path. R3 and R5 are secondary. Reachability is the
number with any ≥80% option among 64 fixed-distance directions, in hindsight.

| Forecast | R3 | R4 | R5 |
|---|---:|---:|---:|
| Position only | 23 / 53.74% | 11 / 34.81% | 5 / 32.66% |
| + incoming move | 21 / 54.68% | 9 / 35.35% | 6 / 32.09% |
| + terrain (direct) | 32 / 60.68% | 15 / 37.62% | 6 / 32.82% |
| Direct + earlier travel residual | — | 14 / 37.77% | 5 / 32.54% |
| Aim toward predicted R5 instead of direct | 21 / 55.55% | 16 / 38.77% | — |
| Any ≥80% option | 124 | 115 | 109 |

| Contrast · ≥80% hits gained / lost | R3 | R4 | R5 |
|---|---:|---:|---:|
| Incoming vs position | 2 / 4 | 0 / 2 | 2 / 1 |
| Terrain vs incoming | 21 / 10 | 11 / 5 | 0 / 0 |
| Residual vs direct | — | 0 / 1 | 1 / 2 |
| Destination vs direct | 7 / 18 | 5 / 4 | — |

**Next discriminating test:** define the feasible directions before
reveal, without using the actual angle or distance. On a new cohort,
compare first-pick quality when only a narrow arc is open versus when
several equally open arcs compete. Test whether additional information
breaks ties within that second group. Do not promote a terrain rule
on this report alone.

### Receipts · SHA-256

- Protocol: `6c0564322bc9119047477edf8a0d52af77bb76205fe07d3627c3b2d1871e98c4`
- R3: `4bbd19627f94192f2fa33f7f0ceac0334fd981dc4b59dda06205049b71068d56`
- R4: `dfe6e0585490713b2659d274c795def669737aabfd082cc694ccb6d9cbb84ccf`
- R5: `a519820aa89aa0fb3b17ed713f6b0caf02786eff4a22d2055798d4a8b5537b84`
- Verified report: `a3209e877bc59c561606f9a31ba457d68f1932bc6b2c3caef6ca166c9b71968c`
