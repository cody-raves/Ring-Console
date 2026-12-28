# Arbiter Finalists 01: rank all 45 independently

## Protocol before fitting

Can a specialist pick the 80% R5 winner first more often than
Evidence, including when neither former first pick would work?
Use the identical frozen [Genesis 45](genesis-diverse-01.md).
Genesis still protects Evidence's first disk. The **new ranking**
gets no incumbent marker, adviser score, ranking, ID, or shortlist
position as a feature. All 45 compete, with no veto or fallback.

- Development: previously graded SP games from [Contrast](contrast-64-01.md)
  (800), [Diverse](genesis-diverse-01.md) (248) and
  [Switch](arbiter-switch-01.md) (438). None fitted Evidence
  or the old Arbiter ranker. Omit the 400 Preferences games used
  to train that ranker. This is a separate model, not an update
  to any earlier model. No training on the reserve or blind records.
- For every training list with at least one hit and one miss,
  split one target equally across hits (R5 disk IoU ≥ .80). Give
  85% loss weight to softmax cross-entropy over all 45: mistakes
  the new model scores highly get larger downward corrections.
  Give 15% to pairwise logistic loss against the union of the
  five highest misses under each frozen ordering. Weight each
  qualifying game equally, each winner and distinct hard miss
  equally within it. Adviser order defines examples for training
  only. Retain empty lists in evaluation, not the preference fit.
- One linear score on within-game contrasts in movement, travel,
  heading, earlier turns, location, clearance and interactions.
  Scale with training RMS (floor .01); summed loss plus 10 times
  squared coefficient norm. No hyperparameter search. Smallest
  global candidate ID breaks ties. Check reversed list order.
  Also compare winners to the top misses on prespecified features,
  half credit for ties and equal game weights. Descriptive only.
- Use only measured R1–R4 as inputs; nominal R5 half R4. Freeze
  before intake, publish the full prediction digest before grading.
  Primary: one first pick vs frozen Evidence, paired exact two-sided
  McNemar p < .05, positive hit change and nondeclining mean IoU
  required. Show gain/loss counts, Wilson rates, unadjusted paired
  game bootstrap 95% intervals (10,000 draws, seed 51345). Old
  Arbiter, top-k, opportunity breakdown and contrasts descriptive.
  No retry, tuning, promotion or live blind scores.

## Historical test panel and credits

Use **all 375 remaining openings**, hash positions 501–875 from
[Switch](arbiter-switch-01.md). Preserve its screen and verify
the first 500 and previous 438 admitted games. Use the exact SP
4493 / 2407 / 1284 / 642 / 321 schedule. Reject both sides of
near openings (≤6 joint R1–R2 panel px), aliases, prior matches
and all reference overlaps, including Placement. Require exact
integer schedule, valid coordinates, five rings, nesting within
two raw units; no replacements. Previously screened openings,
first outcome evaluation. This exhausts this schedule. Older
game versions, terrain and modes may differ from current play.

Test archive: [BoYanZh / Apex-Ring-Searcher](https://github.com/BoYanZh/Apex-Ring-Searcher/tree/dd02fb44a6306c9415e9cc3e78860b689b0161f6/src/lib/assets).
Opening controls: [ichang22 S16](https://github.com/ichang22/Apex-Ring-Prediction/blob/626ba90717610f71eae26cbff8eb64f11cbc8631/apex_data/S16_circles.json);
require at least ten unambiguous exact ID and opening matches.
Direct 1355/16384 scale. No 4894 quarantine or local live files.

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

## Training freeze

All 1,486 development games were distinct. Of these, 1,412 supplied
within-game comparisons: 2,017 qualifying disks and 11,777 distinct
high-ranked misses across lists, giving 15,894 pairs. A miss in
both top-five groups counts once per game. Pair counts are **not**
independent observations. The 74 no-winner games supplied no
preference. The test denominator will include all admitted games.

The 31 inputs use within-list centering. In addition to prior
movement support, heading and travel, they include forward and
sideways displacement, map edge, clearance and interactions with
the last turn. No adviser ordering is passed to the new scoring
function. Nine synthetic checks passed, including equal weights,
hard-miss deduplication, gradient, ordering, ties and paired scoring.
The fit reproduced its exact hash. The complete comparison by
feature will include training, the older-profile subset of training,
and test. In training, winners tended to travel less and have lower
historical movement support than these particular high-ranked misses.

Ranker and protocol SHA-256: `4ea01b08003536808838b4b48547bccbe8b079a0cd5c4a304c66a51f62812c5d`.

## Historical intake

Reproduced Switch's first 500 and the earlier 438 admitted keys and
openings. Of **375** remaining, 35 were incomplete and one failed
nesting. **339** passed, no replacements; no reserve left in this
schedule. Minimum joint R1–R2 distance 7.32 px within the 375, 7.25
to the preceding 500 (7.91 to the previously admitted 438), 10.85
to external reference groups, 18.06 to Placement. Reproduced 38
exact same-profile registrations; controls excluded. Five-stage
geometry was screened at intake; outcomes stored separately.
Only R1–R4 feeds prediction.

Intake SHA-256: `4f577ab3fe1203c0cd6da101b97ba2bf73778d20144b00db0aa2dc9356d8f9fb`.

## Predictions sealed before grading

At 2026-12-28 20:08:46.064780 UTC, sealed three full orderings
across 339 games, each with the identical 45 Genesis finalists
(15,255 disks total). Reversing the list left every independent
score and ordering unchanged after matching the disk IDs.
A second run reproduced the prediction receipt exactly.

Prediction SHA-256: `04d6674d9f09b5f2fbb4ca0b32b90fff585e090b019992bd0e844faaa36274b0`.

## Results: 339 held-out Storm Point matches

**Five more first-pick hits than Evidence, not a confirmed improvement.**
The independent ranker made 19 rescues and lost 14 Evidence hits.
The difference was +1.47 percentage points (paired 95% interval
−1.77 to +4.72; exact two-sided McNemar p = .487). Mean first-pick
IoU increased 2.28 points (+0.32 to +4.29). The prespecified first-hit
test failed; keep the existing models frozen.

| Ordering of Genesis 45 | First hit | Wilson 95% | Mean first IoU | Top 3 | Top 5 | Top 10 | Median first hit rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Evidence | 47 (13.86%) | 10.59%–17.95% | 45.34% | 98 | 132 | 194 | 7 |
| Previous Arbiter | 33 (9.73%) | 7.02%–13.36% | 37.59% | 74 | 111 | 166 | 9 |
| Independent Arbiter | 52 (15.34%) | 11.89%–19.56% | 47.62% | 105 | 155 | 193 | 6 |

Top-k counts games containing at least one ≥80% IoU disk in the
first k, not k guesses counted as one. Median rank uses only the
315 covered games. The full 513 contained a winner in 339/339;
the 45 kept one or more in 315/339 (92.92%), retaining 451 of 5,126
winning disks. Of 287 first-pick misses, 24 lacked a qualifying
finalist; in the other **263** one was present but ranked lower.
The independent ranker hit 52/315 (16.51%) when a hit was possible.

The independent ordering changed 194 Evidence first choices:
19 gains, 14 losses, two hits by both and 159 misses by both.
Compared with previous Arbiter it changed 243: 30 gains, 11 losses,
zero shared hits and 202 shared misses among changes. This secondary
comparison yielded +5.60 hit points (+2.06 to +9.44; p = .0043)
and +10.04 mean IoU points (+6.74 to +13.34). Intervals on changes
are unadjusted paired 95% whole-game bootstrap intervals.

### Which first picks changed the result?

| Earlier first-pick outcomes | Matches | Independent first hits |
| --- | ---: | ---: |
| Both hit | 24 | 22 |
| Evidence alone hit | 23 | 11 |
| Previous Arbiter alone hit | 9 | 0 |
| Both missed but the 45 contained a winner | 259 | 19 |
| No winner in the 45 | 24 | 0 |

All 19 rescues over Evidence came from matches where **both** earlier
first choices missed. In 192 games the new first choice differed from
both others; 21 of those hit. This is not an override rule: the table
requires knowing outcomes. It cannot be used to select a model live.

### Winners compared with the older models' highest-ranked misses

Each percentage is the share of within-match comparisons where
the winner had a **larger** attribute than a high-ranked miss (half
credit for ties). Equal weight per game with both; the final column
is the mean held-out winner minus miss in original feature units.
These are not first-pick success rates.

| Attribute | Development (1,412) | Same schedule subset (417) | Held out (315) | Mean gap |
| --- | ---: | ---: | ---: | ---: |
| Historical movement support | 37.04% | 41.41% | 39.87% | -0.0107 |
| Fraction of available travel | 38.89% | 36.83% | 36.55% | -0.1429 |
| Absolute difference from last travel fraction | 54.93% | 52.54% | 54.02% | 0.0522 |
| Alignment with last pull | 48.56% | 52.44% | 51.89% | -0.0319 |
| Absolute sideways heading | 51.73% | 48.20% | 49.64% | 0.0028 |
| Heading toward map center | 53.77% | 40.65% | 43.44% | -0.0068 |
| Local open area | 50.65% | 47.74% | 46.62% | -0.0235 |
| Distance from continuing the last move | 48.51% | 41.90% | 43.68% | -0.0414 |

Two patterns repeated. Winners traveled **14.29 percentage points
less** of the available distance on average than the high-ranked
misses in this test. They also had **lower historical movement
support**. Alignment with the last pull and sideways heading were
near even; the direction of the map-center comparison changed
between pooled development and test. These comparisons describe
the misses selected by the two rankers, not a universal preference
for short pulls or a causal rule for the game. No feature attribution
or follow-up tuning on this panel.

### Verification and scope

Two IoU implementations agreed within 1e−9 and gave identical hit
labels on all 173,907 candidates. Full grading reproduced the receipt.
The prediction seal is in [6e16f65](https://github.com/cody-raves/Ring-Console/commit/6e16f65aeb10f4d3c28685cf2f1e927744b48f48).
This is a historical replication on an older Storm Point schedule,
not a live blind score or evidence of transfer to other maps.
Any new test needs a separate unused cohort.

Grade SHA-256: `45ec18560ac87b3e49cd521aa77f8c9eced6ec328a3f4cc17cc89726ed1461f5`.
