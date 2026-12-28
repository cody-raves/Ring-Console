# Genesis Short Pull 01: when should Arbiter favor a shorter R5?

## Protocol before fitting

[Tilt 01](genesis-arbiter-tilt-01.md) and [Tilt 02](genesis-arbiter-tilt-02.md)
motivated the question. Short-only rescued seven and lost none
across those windows. Neither window can test this new idea.

- Define short as R4→R5 center travel **below 75% of the available
  radius gap**, the midpoint between 62.5% and 87.5%. This is a
  working definition, not a discovered game threshold. Forecast it
  from R1–4 only. Use a new Genesis research model, not a refit of
  any adviser. Develop on the 843 graded WE matches above and 777 SP
  matches from [Switch](arbiter-switch-01.md) and
  [Finalists](arbiter-finalists-01.md). Verify receipts before use.
- Fit one ridge logistic model: map, normalized lengths of the
  three previous moves, changes, heading agreement and signed
  turn, R4 position, inward direction, local openness, forward
  vs backward openness and selected interactions. Standardize on
  fitting rows only (scale floor .01), summed log loss plus 10
  times squared slopes; no intercept penalty. Compare five-fold
  hash-held-out forecasts against each training fold's map rates.
  Refit once on development only. No tuning. Report the strongest
  associations and whether high-risk groups actually pull shorter
  in held-out games. No causal interpretation.
- Same Genesis 45 and frozen Evidence/Arbiter scoring as Tilt,
  using each map's own features. Compare frozen Arbiter, unchanged
  short-only ln(1.5) bonus and **conditional**: double that bonus
  where Genesis predicts above the map's development short rate,
  otherwise no bonus. No rarity preference. Also report Evidence.
  Same 513 grid, nominal R5 half R4. Smallest ID breaks ties.
  Check reversed order and publish the prediction seal before grades.
- Primary: conditional vs frozen Arbiter, one first pick at R5
  disk IoU ≥ .80 per accepted game, including uncovered games.
  Require more hits, exact two-sided McNemar p < .05 and no
  decrease in mean IoU. Only if that passes, require the same
  vs constant short to claim added value for timing. Other arms,
  map splits, top-k and diagnostics descriptive. Show paired whole-game
  bootstrap 95% intervals (10,000 draws, seed 51345), Wilson rates,
  Brier score vs fixed development map rates, AUC and short fractions
  in the two predicted groups. No retry or promotion.

## New historical panel and limits

The original single-record pools are exhausted. Test only groups
previously **excluded** as peers, not any member of a previously
eligible roster. Group exact identical first two circles on the same
map in the pinned archive, ≥2 records per group. Exclude the entire
group for any known ID/alias or proximity within 6 joint R1–2 panel
px of any **different** opening group or reference. Require original
opening and S16 registration checks. Include both maps in the primary
test, with results also reported separately. Roster by openings only,
before checking R3–5.

- World’s Edge: 4370/2367/1457/728/364. Storm Point: 4493/2407/1284/642/321.
  All members must pass original exact profile, bounds and nesting
  checks (two raw units) and match on all five circles. Count each
  group once; reject incomplete or conflicting groups without replacement.
- Previously ungraded paths, not a new source or live blind evidence.
  Duplicated histories may be unrepresentative; identical coordinates
  cannot establish that different IDs refer to one underlying game.
  No local quarantine, reserved blind, live, WE 4825 or SP 4894 data.

## Attribution and inputs

Test archive: [BoYanZh / Apex-Ring-Searcher](https://github.com/BoYanZh/Apex-Ring-Searcher/tree/dd02fb44a6306c9415e9cc3e78860b689b0161f6/src/lib/assets).
Opening controls: [ichang22 S16](https://github.com/ichang22/Apex-Ring-Prediction/blob/626ba90717610f71eae26cbff8eb64f11cbc8631/apex_data/S16_circles.json);
require at least ten unambiguous exact ID and opening matches.
Direct 1355/16384 scale. Use same-profile controls only.

[Placement / Rings](https://placement.gg/rings/) and its upstream
providers Overstat, Apex Legends Status and ALGS supply the development archive.
[akilatrades](https://github.com/akilatrades/apex-algs-model/blob/4eb0a5cbd3afdc43afc0940dcb4836a315882dd0/data/rings/ring_sequences.txt)
pointed to it. [eastiro / Apex Ring Lab](https://github.com/eastiro/apex-ring-lab/tree/235150fd2a923b9b21ed74448441763165eebd88/data)
provides calibration; [WintryWind7](https://github.com/WintryWind7/ApexRingLab/tree/7f7f2e1d14592db926782333e5f52debd11626d4)
is an opening check. [Faxer07 / Ring-PredictV1-Apex](https://github.com/Faxer07/Ring-PredictV1-Apex/blob/0c7f083813258ce87521fae1dd1cbdb9c8be6cd7/README.md#L106-L186)
inspired earlier reverse-geometry work. [Genesis Motion](genesis-motion-01.md#credit-and-sources)
lists additional exclusion sources. See [Origin 05](origin-05.md)
for prior menus. No third-party model code or weights imported.
Only aggregate evidence and verification digests are published.

Public evaluation source SHA-256: `8c181183c9295c2a4da71a0f61c59f7ed0a0f7f687e9c0ddd7f14b26e1872e3b`.

Evidence SHA-256: `833e2a509aad8a0d1e3c2f025a27e72d7df0aa80b6bb24d3e613fcfa6e2a88de`.

Frozen Diverse selector SHA-256: `12d543ad2ca40a399d1380372f72574a6fae76233be8e909e88c569b66d79a4b`.

Switch receipt SHA-256: `60dd51edf71428a10b098bf7c67dc2a2d32d71954a5309a2fe9db7e71092d6f9`.

Frozen independent Arbiter SHA-256: `4ea01b08003536808838b4b48547bccbe8b079a0cd5c4a304c66a51f62812c5d`.

Original rule, code and settings: `13a51aefa43ff485f95bfdca5e2fd5dd7ce1ab30a8b4b82c327ce3bdffc00cf1`.

Prior grades (development only):
[WE 1](genesis-arbiter-tilt-01.md) `cb27a277d3b5b190ac57ca6abc226afd7abb5af6c74fa0c103dbbbaee32ed0f4`,
[WE 2](genesis-arbiter-tilt-02.md) `460dae8c02cf96e92986697929294004faa3f4d0da882604b4fd68aec1d8d95c`,
[SP 2](arbiter-finalists-01.md) `45ec18560ac87b3e49cd521aa77f8c9eced6ec328a3f4cc17cc89726ed1461f5`.

## Development freeze

1,620 distinct verified histories (843 WE, 777 SP), no new
evaluation outcomes. The development rates were 46.03% and 30.89%
respectively. Use those exact, unrounded rates to turn the bonus on
or off. Cross-validation predictions used only each fold's training
rates, means, scales and coefficients.

| Development only | Above rate: short | At/below: short | AUC | Brier vs map rate |
| --- | ---: | ---: | ---: | ---: |
| WE | 261/421 | 127/422 | .727 | .211 vs .249 |
| SP | 172/284 | 68/493 | .776 | .169 vs .215 |
| All | 433/705 | 195/915 | .765 | .191 vs .232 |

Largest absolute standardized coefficients in the new distance
model: open fraction × distance from map center (−.293), heading
inward (+.226), last travel × open fraction (−.216), and change
in normalized travel magnitude from R1→2 to R2→3 (+.213).
Openness samples the map mask at half R4 radius around the R4
center. Correlated inputs and interaction terms preclude interpreting
individual coefficients as isolated effects. These are associations,
not recovered game logic.

All 16 synthetic checks passed. A second fit reproduced the digest.
The test of first picks remains open.

Fit and code SHA-256: `667c7b43ca31eecd8c2ebe4ff1100181879d37666faa4d999ec6354279140383`.

## Historical intake

All 925 WE and 875 SP previously eligible openings were reproduced
and excluded. The original 46 and 38 exact registration controls
passed. Minimum joint distance from those earlier eligible pools was
8.16 px for WE and 6.10 px for SP, above the 6 px veto.

| Map | Repeated groups | After overlap checks | Incomplete | Schedule | Conflicting | Kept once |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WE | 155 | 139 | 10 | 5 | 7 | 117 |
| SP | 127 | 116 | 15 | 0 | 15 | 86 |

The 460 qualifying source rows represent **203 distinct five-ring
paths**. No substitution. The 22 conflicts mean agreement cannot be
assumed from R1–2 alone. Outcome agreement was a quality check, not
an input feature. This screen may favor unusually repeatable paths.

Intake SHA-256: `f41d5b8325dd82780e3c3775447cb09a23baa182293f40473bb72f942f0416ed`.

## Predictions before grading

Sealed 2026-12-28 20:42:43.048208 UTC. All 203 short-pull forecasts,
map references and four permutations of the same 45 finalists per
path reproduced on rerun, including the conditional order check
with columns reversed. No held-out outcomes used in prediction.

Prediction SHA-256: `258c2883d26efd0acf459b0179e4caac7b2a1b90a8b79010ee6cfcdbebd7643f`.

## Held-out historical results

[Prediction seal before scoring](https://github.com/cody-raves/Ring-Console/commit/af75d314a96322240273828d74cabd2f869c0035).
The conditional rule turned eight frozen misses into first-pick
wins without losing a frozen win. It passed the primary test,
but **did not establish a benefit over the constant short bonus**.

### When did R5 pull short?

| Panel | Above map rate: short | At/below rate: short | AUC | Brier vs map rate |
| --- | ---: | ---: | ---: | ---: |
| World’s Edge | 28/51 (54.9%) | 18/66 (27.3%) | .707 | .213 vs .243 |
| Storm Point | 20/35 (57.1%) | 8/51 (15.7%) | .753 | .184 vs .220 |
| Combined | 48/86 (55.8%) | 26/117 (22.2%) | .728 | .200 vs .233 |

The split held in both maps, and the probability forecasts improved
on using the map rates alone (lower Brier is better). Of the 86
above-rate paths, 38 still pulled long by our definition. This
forecast changes the preference among finalists, not their eligibility.

### First picks with at least 80% disk IoU

| Order | Hits / 203 | Wilson 95% | Mean IoU | WE / 117 | SP / 86 | Top 3 | Top 5 | Top 10 | Median rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Evidence 513 | 14 (6.90%) | 4.15%–11.24% | 39.20% | 5 | 9 | 49 | 65 | 93 | 10 |
| Frozen Arbiter | 20 (9.85%) | 6.47%–14.73% | 41.70% | 8 | 12 | 40 | 64 | 98 | 9 |
| Constant short bonus | 24 (11.82%) | 8.07%–16.99% | 43.17% | 11 | 13 | 45 | 69 | 103 | 9 |
| Conditional bonus | 28 (13.79%) | 9.72%–19.21% | 44.36% | 12 | 16 | 49 | 71 | 102 | 9 |

Top-k counts paths with at least one winner in those ranks.
Median first-winner rank uses covered paths only. All 203 had
a winner in the 513 grid (3,239 winning candidates); 184/203
(90.64%) retained one among the same 45 finalists (263 winners).
The 19 uncovered paths count as misses for all four orders.

| Comparison | Changed first | Rescued | Lost | Hit Δ pp [95%] | Mean IoU Δ pp [95%] | Exact p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Conditional vs frozen | 23 | 8 | 0 | +3.94 [+1.48, +6.90] | +2.66 [+0.96, +4.53] | 0.0078125 |
| Conditional vs constant | 9 | 4 | 0 | +1.97 [+0.49, +3.94] | +1.19 [+0.06, +2.48] | 0.125 |
| Constant vs frozen | 14 | 4 | 0 | +1.97 [+0.49, +3.94] | +1.47 [+0.24, +2.91] | 0.125 |

The conditional rule rescued four frozen misses per map (each
map separately p = .125). The intervals are paired bootstrap
percentiles, not inversions of the exact test. With few changes
and zero observed losses, resampling cannot generate any losses.
The prespecified exact test determines the decision.

Timing and strength changed together: the conditional arm used
twice the constant bonus or none. A future comparison with an
always-on double bonus would help isolate timing. These 203 paths
are now spent; the agreement screen limits generalization. No
promotion, change to frozen models or use of live blind results.

The independent scalar and vector calculations agreed within
1e-9 on all 104,139 disk overlaps with identical hit labels.
Replaying the fit, predictions and grade reproduced their digests.

Grade SHA-256: `aac3fcf0e8114a7bda480ce26adcdd54d3370e5ef57f11bf18d967944f71f059`.
