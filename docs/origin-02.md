# Origin 02 · elimination before selection

Follow-up: [Origin 03 · comparing similarly open regions](origin-03.md).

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

## Verified elimination result

The [registration](https://github.com/cody-raves/Ring-Console/commit/1074fc7814ad9b72a7adac3d6296e116a35f7bdf)
and [implementation freeze](https://github.com/cody-raves/Ring-Console/commit/32b689c15d282169dc8f725577a0464b7fdb564d)
preceded scoring. All three batches and the report reproduced.

**R4 only: reject a heading when fewer than 36 of the 48 points in its
candidate disk are open.** This cutoff had also surfaced in Axiom. Here
it was selected without E-District and tested on a fixed-distance menu.
No buffering, center or path condition. At 36 exactly, keep it. R3 and
R5 produced no eligible discovery nominee; all 64 directions remained.
The raw nominee and guarded menu were identical in every round.

| R4 stage | Games affected / total | Removed | Nearest lost | Lost all / reachable | Any winning headings removed¹ |
|---|---:|---:|---:|---:|---:|
| Discovery | 114/250 | 12.85% | 1 | 0/224 | 0.33% |
| Veto | 21/60 | 8.05% | 0 | 0/54 | 0% |
| E-District | 63/133 | 7.64% | 0 | 0/122 | 0% |
| Tournament | 57/142 | 11.84% | 0 | 0/115 | 0% |
| ↳ World's Edge | 24/73 | 7.08% | 0 | 0/59 | 0% |
| ↳ Storm Point | 33/69 | 16.87% | 0 | 0/56 | 0% |

¹ Fraction of winning headings removed, averaged over reachable games.
Uniform same-count removal would lose 8.07% and 13.25% respectively
on the two transfer groups, destroying all winners in an expected
1.93 and 3.58 games. The observed 95% upper risk bounds for losing
all winners were 2.43% and 2.57% per reachable game. Restricting to
reachable games where removal actually fired, 0/60 and 0/49, those
bounds widen to 4.87% and 5.93%. Zero observed losses is not proof
of a universal exclusion rule. The transfer criteria apply separately
to E-District and tournament, not each tournament map in isolation.

**Switch the filter off with the same weights: zero first choices
change** for both the terrain control and full model on each transfer.
The rule identifies low-value options that these rankings already avoid.
This does not test the separate effect of training on a filtered menu.

## Verified selection result

**No confirmed tie-breaker.** The full ranker gained five R4 hits on
E-District (ED; one-sided paired p=.2291) and lost one in tournament
play. Mean overlap rose in both. These are probes, not a comparison
with V5. The R3 and R5 contrasts warrant investigation but were not
the primary tests.

250 public discovery games, 60 distinct public veto games. Fitted once
per target without ED or tournament matches. All evaluation masks and
picks were read back before querying each target. The two menu versions
gave identical first picks for the full and terrain fits throughout.
"Uniform" is the expected number of hits picking one surviving direction
uniformly; conversion counts full-model hits only against games retaining
at least one possible winner.

| Test | Reachable / all | Uniform | Terrain hits / mean IoU | Full hits / mean IoU | Full hit rate | Conversion |
|---|---:|---:|---:|---:|---:|---:|
| R3 ED | 117/133 | 10.41 | 31 / 54.47% | 47 / 66.89% | 35.34% | 40.17% |
| R3 tournament | 124/142 | 9.14 | 33 / 56.43% | 43 / 60.54% | 30.28% | 34.68% |
| R4 ED | 122/133 | 7.65 | 22 / 36.88% | 27 / 42.67% | 20.30% | 22.13% |
| R4 tournament | 115/142 | 7.50 | 18 / 32.03% | 17 / 36.08% | 11.97% | 14.78% |
| R5 ED | 97/133 | 5.38 | 3 / 24.17% | 11 / 35.52% | 8.27% | 11.34% |
| R5 tournament | 109/142 | 5.72 | 4 / 25.49% | 13 / 36.42% | 9.15% | 11.93% |

Full minus terrain; both differences in percentage points with
fixed-fit 95% paired intervals. Same games used at each round.

| Test | Changed | Gained / lost | Hit rate Δ | Mean IoU Δ |
|---|---:|---:|---:|---:|
| R3 ED | 105 | 24 / 8 | 12.03 [3.76, 20.30] | 12.42 [8.25, 16.70] |
| R3 tournament | 109 | 24 / 14 | 7.04 [-1.41, 15.49] | 4.11 [-0.16, 8.40] |
| R4 ED | 114 | 17 / 12 | 3.76 [-3.76, 11.28] | 5.78 [-0.77, 12.41] |
| R4 tournament | 131 | 7 / 8 | -0.70 [-6.34, 4.93] | 4.05 [-1.54, 9.52] |
| R5 ED | 129 | 10 / 2 | 6.02 [1.50, 11.28] | 11.35 [5.20, 17.34] |
| R5 tournament | 133 | 13 / 4 | 6.34 [0.70, 11.97] | 10.93 [4.96, 16.88] |

### Which information changed viable picks?

Full minus a refit omitting each component, same surviving directions.
No component passed. Neighborhood was the most consistent lead by net
hits (+3 ED, +4 tournament), but mean fell on ED. Holm-adjusted ED
p-values: position 1, motion 1, neighborhood .9714.

| Test | Omitted | Changed | Gained / lost | Hit rate Δ | Mean IoU Δ |
|---|---|---:|---:|---:|---:|
| R4 ED | position | 60 | 8 / 7 | 0.75 [-4.51, 6.77] | -1.11 [-6.08, 3.82] |
| R4 ED | motion | 28 | 4 / 3 | 0.75 [-3.01, 4.51] | 1.37 [-1.00, 3.89] |
| R4 ED | neighborhood | 89 | 11 / 8 | 2.26 [-3.76, 8.27] | -1.04 [-4.89, 2.73] |
| R4 tournament | position | 94 | 8 / 7 | 0.70 [-4.93, 6.34] | -0.30 [-5.03, 4.49] |
| R4 tournament | motion | 57 | 2 / 5 | -2.11 [-5.63, 1.41] | -1.00 [-4.02, 1.93] |
| R4 tournament | neighborhood | 77 | 7 / 3 | 2.82 [-1.41, 7.04] | 1.04 [-1.48, 3.66] |

Pre-reveal arc groups. Entries show **games: terrain hits → full hits**.
A dash means no games. A narrow high-clearance arc need not contain the
winner, and these are not estimates of server eligibility.

| Test | Narrow | Competing | Other |
|---|---:|---:|---:|
| R3 ED | 8: 5 → 6 | 53: 7 → 15 | 72: 19 → 26 |
| R3 tournament | 38: 14 → 16 | 31: 4 → 4 | 73: 15 → 23 |
| R4 ED | 17: 5 → 1 | 62: 11 → 12 | 54: 6 → 14 |
| R4 tournament | 19: 5 → 6 | 33: 3 → 2 | 90: 10 → 9 |
| R5 ED | — | 18: 0 → 1 | 115: 3 → 10 |
| R5 tournament | — | 1: 0 → 0 | 141: 4 → 13 |

### Exploratory miss audit, after scoring

Keeping all first picks fixed, count the shortest circular distance to
**any** surviving 80% option, not the actual center. Each step is 5.625°.

| R4 test | No option | Hit | 1–4 steps short | 5–8 | >8 (>45°) |
|---|---:|---:|---:|---:|---:|
| ED | 11 | 27 | 25 | 17 | 53 |
| Tournament | 27 | 17 | 17 | 16 | 65 |

Among competing-arc games where a winner survived but the full pick
missed, 21 of 45 ED and 5 of 20 tournament calls chose a different
high-clearance arc from every winning one. Another 14 and 7 missed
within a winning arc. In 7 and 7 no qualifying high-clearance arc
contained a winner; in 3 and 1 the pick fell outside all such arcs
despite a winning one. These outcome-dependent diagnostics were not
used for fitting or grading a new selector. A testable follow-up is
to rank broad regions on new games before refining the angle; a
high-clearance-only hard gate would have discarded real opportunities.

### SHA-256 receipts

- Protocol: `bc4e2fc6c5db4208b8006075f0d3a53eb9ea990bc49a26909ff551f1caf7fbc1`
- R3: `f00366e0516366769061ddd971337daecd90461c8cee878fc56c5f3083a2c276`
- R4: `700c5f6dfee3aa7023e7a081fbccf460ba30731357a86d93dcd23fbb39cf5a32`
- R5: `7ab2f3e53a3cc4e8b7f254fd7884ca2abec4231c27d602365be2489693dc2c98`
- Verified report: `415cadf628bfbec9428890daba808607315558421da8b887d77639c021af4e71`
