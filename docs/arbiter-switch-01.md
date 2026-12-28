# Arbiter Switch 01: when to leave Evidence alone

## Registered before fitting

Does a selective override outperform always keeping Evidence's
first R5 pick? Freeze [Evidence 513](evidence-513-02.md), the
[Genesis 45 and Arbiter selector](genesis-diverse-01.md), the
movement reference and terrain proxy. One new research-only gate.
No model deployment, blind records, live captures or local quarantine
inputs. No mixing validation and historical development.

- Reuse the already graded 800 [Contrast](contrast-64-01.md) and
  248 [Diverse](genesis-diverse-01.md) Storm Point matches for
  development. These 1,048 were not in the advisers' training sets.
  Do not train the gate on the 400 games that fitted the reranker.
  Rebuild both proposals from R1–R4. Evidence leads the same 45;
  the alternative is the frozen Arbiter's first choice on that
  exact list. No other search, extra candidates or distance change.
- On disagreements where exactly one disk hit IoU ≥ .80, learn
  which pick won. Both-hit, both-miss and equal picks give no
  head-to-head preference. Keep **all** games for testing. Features:
  adviser score gaps, movement support, travel, direction, preceding
  pull and turn, open area, separation and adviser confidence.
  No match ID, outcome or numeric candidate rank as predictor.
- Use ridge logistic regression, summed loss plus 10 times squared
  slopes, unpenalized intercept. Standardize from fitting data only.
  Fit one full gate and five stability checks each omitting one
  deterministic game block. Switch only for distinct picks when
  the full gate estimates >55% in favor of the challenger given a
  decisive comparison and at least four of five checks favor it
  (>50%). Otherwise keep. These are not absolute win probabilities.
  Fixed rule, no hyperparameter search or retuning.
- One primary comparison: selective gate vs Evidence, first choice
  IoU ≥ .80, exact paired two-sided McNemar p < .05, positive hit
  gain and nondeclining mean IoU required. Include any games with
  no winning candidate. Show gains, losses, missed rescues, protected
  hits, Wilson rates and 95% paired whole-game bootstrap intervals
  (10,000 draws, seed 51345). Always taking Arbiter is a descriptive
  control. Publish selector, intake and prediction hashes before
  grading. Do not promote automatically.

## First evaluation on an older public Storm Point schedule

- The standard Placement windows are exhausted. Use the distinct
  **4493 / 2407 / 1284 / 642 / 321** profile from
  [BoYanZh / Apex-Ring-Searcher](https://github.com/BoYanZh/Apex-Ring-Searcher/tree/dd02fb44a6306c9415e9cc3e78860b689b0161f6/src/lib/assets).
  This is a first prediction test on previously ungraded games.
  The public archive was previously screened for schedules,
  openings and registration; not an untouched source or current
  live estimate. The [separate 4894 intake](measurement-intake.md)
  stays quarantined and is excluded by the opening schedule.
- Direct 1355/16384 scale. Require at least ten exact, unambiguous
  ID + R1/R2 center checks against [ichang22 S16](https://github.com/ichang22/Apex-Ring-Prediction/blob/626ba90717610f71eae26cbff8eb64f11cbc8631/apex_data/S16_circles.json).
  Exclude those control games, known IDs and aliases, every joint
  opening within 6 panel px of peers or reference matches including
  all Placement SP openings. Require in-range integer coordinates,
  the exact radii above and nesting within two raw units. Select
  up to 500 by lowest SHA-256 of `Switch01:SP:<id>` using only the
  eligible opening roster, before five-ring geometry; no replacements.
  Registration checks coordinates, not identical game versions,
  rules or terrain. Older data may behave differently.
- Development and upstream credits:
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

## Frozen gate

The two advisers disagreed in 758 of 1,048 development games.
Only 118 cases supplied a decisive training label: 57 opportunities
to rescue a miss and 61 hits at risk. The other 640 disagreements
and 290 agreements don't distinguish the two policies on first hits.
Block = SHA-256 of `SwitchBlock:<development key>` modulo five.
All fits use only their own decisive rows for scaling.

Reproduced the 800 original Evidence choices and 248 frozen
diverse lists and challenger picks. Checked feature order reversal
and the original adviser's independent sum verifier. Nine synthetic
tests passed, including vote thresholds, label neutrality, arithmetic,
membership, source profile and aggregate scoring. A second training
run reproduced the gate from the prior grade-linked receipts.

Gate and protocol SHA-256: `c236fae48c49122f4f65a6fa74c6a93203298e3eabb667083d65815d088efc92`.

## Historical intake

Of 3,691 public SP records, 3,612 had openings and 1,219 matched
the target opening radii. Of 46 unambiguous ID pairs with S16,
41 had exact opening centers across profiles. After the specific
profile check 43 pairs remained, 38 exact, maximum gap 0.185 px.
All registration games were excluded, not used as evaluation labels.

The opening checks admitted 875 games. Of the first 500 by hash,
59 lacked five rings and three failed nesting. **438** passed,
without substitutions. This estimate is conditional on having
a valid five-stage record. Another 375 openings remain reserved,
not yet checked for five-stage completeness.

Among the selected 500, minimum joint opening distances were
6.10 px to any other source peer, 6.86 px within the 500, 8.64 px
to prior reference groups and 10.38 px to Placement. Outcomes
were separated from prefixes at intake. No quarantine file was
used to source these different-profile histories.

Intake SHA-256: `0f2a609b2246a01b8e767da0114cb0dae0c2af3e039b3db797fb50b91235627b`.

## Sealed before evaluation

2026-12-28 19:48:25.305738 UTC. Saved all 438 lists and the
three first picks per game from R1–R4 only. Both advisers agreed
158 times. Of 280 disagreements, the gate switched 81 times and
kept Evidence 199 times. A second run reproduced the digest.

Predictions SHA-256: `6688217ce146765ffdcaed87689b22d416b68a5b72de825e38e04efb36c8c5c3`.

## Results: 438 previously ungraded historical matches

**The selective override did not improve on Evidence.** An 80%
winner means a first pick with at least .80 intersection over
union. It does not mean 80% of the games were predicted correctly.

| Policy on the same Genesis 45 | First hits | Rate | Wilson 95% | Mean first IoU |
|---|---:|---:|---:|---:|
| Keep Evidence | 42/438 | 9.59% | 7.17%–12.71% | 45.49% |
| Always take prior Arbiter | 34/438 | 7.76% | 5.61%–10.65% | 37.59% |
| Selective switch | 39/438 | 8.90% | 6.58%–11.94% | 42.84% |

Of 81 overrides, six rescued an Evidence miss, nine lost an
Evidence hit and 66 left both below .80. The primary paired
difference was **−3 hits** (−0.68 percentage points, 95% interval
−2.51 to +1.14, exact two-sided McNemar p = .6072). Mean IoU fell
by 2.65 points (95% interval −4.25 to −1.08). The first-hit
difference is inconclusive. Neither success criterion passed.

| Decision | Games | Winner in 45 | Evidence hits | Prior Arbiter hits | Gate hits |
|---|---:|---:|---:|---:|---:|
| Agree | 158 | 146 | 22 | 22 | 22 |
| Keep on disagreement | 199 | 193 | 11 | 6 | 11 |
| Switch | 81 | 78 | 9 | 6 | 6 |

Always switching on a disagreement would gain 12 but lose 20
vs Evidence. The gate protected 11 of those 20, but it also
passed up six of the 12 possible rescues. Compared with always
taking the challenger, the gate gained five hits (+1.14 points,
95% interval −0.68 to +2.97). This comparison is descriptive.

### The limit of choosing between two picks

All 438 full grids contained a winner (6,087 qualifying disks).
The unchanged Genesis lists retained 592 such disks in **417/438
games (95.21%)**. In hindsight, even a perfect decision between
the two nominated disks could have scored only 42 + 12 = **54/438
(12.33%)**. This is a ceiling for this particular pair of picks
on this sample, not estimated skill or a limit on ring prediction.

The other 384 cases split into **363** with a winning option on
the 45-list that neither adviser picked, and **21** without one
on the list. That distinction is why the next research question
is how to nominate a complementary alternative, not just when to
veto the same one. No changes were promoted or tried on this cohort.

All 224,694 candidate IoUs agreed across two implementations to
within 1e-9 and every threshold classification matched. A separate
read-only run reproduced both the prediction and grading digests.
These results do not update live blind accuracy or establish
performance on the current map build.

Grading SHA-256: `60dd51edf71428a10b098bf7c67dc2a2d32d71954a5309a2fe9db7e71092d6f9`.
