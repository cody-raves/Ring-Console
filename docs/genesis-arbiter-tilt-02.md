# Genesis + Arbiter Tilt 02: locked replication

Repeat [Tilt 01](genesis-arbiter-tilt-01.md) **without changing weights**
on the remaining **425** historical World’s Edge openings only.
The original [pre-score plan](https://github.com/cody-raves/Ring-Console/commit/25a8a33054ead2b056417f1cb92262819b0d1663)
and its first-window results are fixed. The second test stands on its
own. Do not pool windows to decide whether the gain replicated.

## Protocol before reserve intake

- Reproduce the first 500 of 925 in the original SHA-256 order
  (`Tilt01:WE:<id>`) and verify the 460 admitted records. Take
  positions 501–925 only. Apply the exact previous opening,
  overlap, alias, registration, geometry and five-stage gates on the
  same 4370/2367/1457/728/364 profile. No replacements. Keep R5
  separate from measured R1–4. No quarantine, live or blind data.
- Reuse all six orderings, the same 45 Genesis finalists per game,
  both original ln(1.5) bonuses and the original scoring code. No
  training, model changes, threshold search, retry or promotion.
  Record the hash of the full prediction set before grading.
- Primary: combined (shorter + uncommon within distance) vs frozen
  independent Arbiter. Require more first picks with R5 disk IoU ≥80%,
  exact two-sided paired McNemar p < .05, and no mean IoU decline
  on this window. Other arms descriptive. Same Wilson and paired
  whole-game bootstrap intervals (10,000 draws, seed 51345). Keep
  no-winner games in the denominator. This tests new games in the
  same historical archive, not transfer to current live play.

## Credits and frozen inputs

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

Original intake: `b40b87d36a048929b0ae8e696bda6481e0dcae6bc88331e3da203c637b5faf1e`.

Original prediction seal: `d587b8b373596a26e015065e4f591b5116305884d1aaf94c61d8c2680179eb28`.

Original grade: `cb27a277d3b5b190ac57ca6abc226afd7abb5af6c74fa0c103dbbbaee32ed0f4`.

## Replication freeze

The original rule digest reproduced. Rechecked the previous intake,
prediction and grade digests, replayed the prior opening receipts,
and reran all nine original synthetic checks successfully. This
replication invokes Tilt 01's prediction function directly and
checks the grading function for exact source equality. The new
receipt identifies the separate window and output files, not new
weights. No fitting or parameter selection.

Replication SHA-256: `57cf620c376955edd8b0cbbc1a93fc247528d7ab08f0583a73b275a2228f7342`.

## Second-window intake

Reproduced all 925 eligible openings, the first 500 in their
original order, the 460 retained keys and their opening geometry,
and the 46 exact registration controls. The final **425** openings
had no identity overlap with the first group. Minimum joint R1–2
distance: 6.53 panel px from the first 500, 7.99 within the 425
and 7.71 from the other reference sources. Each exceeds 6 px.

**383** passed the five-stage checks. The other **42** were incomplete
and remain unscored, with no replacements. No remaining openings in
this pool. After geometry checks, R5 outcomes were stored separately.

Intake SHA-256: `bad40b85625bc0baeda440896728aa378b77abd6d2292edaa655362b4517e696`.

## Pre-grade prediction seal

Sealed at 2026-12-28 20:33:40.877636 UTC. All six rankings cover
the same 17,235 finalists (383 × 45), with the Evidence leader
included each time. Reversing the candidates preserved Arbiter's
scores and all four alternative rankings. The complete prediction
digest reproduced before grading.

Prediction SHA-256: `801269c56c825bfc878bf056daf9ed3d3deed13bbbf769be0db473c574ad916a`.

## Replication result: the first-pick gain did not repeat

On the 383 admitted matches, the combined weighting scored **30**
first picks at ≥80% IoU vs **34** for unchanged Arbiter. It changed
158 choices, rescued four misses and lost eight hits. The paired
difference was −1.04 percentage points (95% interval −2.87 to +0.78;
exact two-sided McNemar p = .38770). This does not establish harm
either. Mean first IoU **did** improve by 1.63 points, but the
first-pick requirement failed. Do not promote the combined rule.

| Ordering | First hits | Wilson 95% | Mean IoU | Top 3 | Top 5 | Top 10 | Median rank | Travel | Support percentile |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen independent Arbiter | 34 (8.88%) | 6.42%–12.15% | 38.86% | 61 | 87 | 154 | 14 | 72.68% | 66.6 |
| Short only | 38 (9.92%) | 7.31%–13.33% | 40.77% | 64 | 94 | 155 | 13 | 66.06% | 67.2 |
| Uncommon only | 27 (7.05%) | 4.89%–10.06% | 38.97% | 57 | 91 | 153 | 13 | 72.68% | 51.2 |
| Both (primary) | 30 (7.83%) | 5.54%–10.96% | 40.49% | 63 | 92 | 157 | 12 | 67.20% | 53.0 |
| Short + support across 513 | 36 (9.40%) | 6.87%–12.74% | 42.03% | 67 | 94 | 164 | 12 | 62.14% | 57.3 |
| Evidence | 27 (7.05%) | 4.89%–10.06% | 36.92% | 62 | 93 | 139 | 14 | 75.85% | 77.6 |

The 513-grid contained a winner in all 383. Genesis retained one or
more in 355/383 (92.69%), keeping 506 of 6,759 qualifying disks.
Top-k counts matches with a winner anywhere in the first k. Median
first-hit rank uses those 355 only. Travel and within-distance
support percentile are means for the first pick.

### Paired results vs frozen independent Arbiter

| Ordering | Changed picks | Rescued | Lost | Hit rate Δ, pp [95%] | Mean IoU Δ, pp [95%] | Exact p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short only | 34 | 4 | 0 | +1.04 [+0.26, +2.09] | +1.91 [+1.07, +2.86] | 0.12500 |
| Uncommon only | 151 | 2 | 9 | -1.83 [-3.66, -0.26] | +0.11 [-1.07, +1.27] | 0.06543 |
| Both (primary) | 158 | 4 | 8 | -1.04 [-2.87, +0.78] | +1.63 [+0.34, +2.92] | 0.38770 |
| Short + support across 513 | 129 | 6 | 4 | +0.52 [-1.04, +2.09] | +3.17 [+1.79, +4.58] | 0.75391 |
| Evidence | 330 | 18 | 25 | -1.83 [-5.22, +1.57] | -1.94 [-4.42, +0.61] | 0.36038 |

The intervals above use unadjusted whole-game bootstrap percentiles;
the exact paired test governs the decision. With few changed outcomes
and a zero cell, bootstrap intervals can exclude zero even when the
exact test does not reject.

### What held up?

| Comparison vs frozen Arbiter | First 460: rescued / lost | Next 383: rescued / lost |
| --- | ---: | ---: |
| Both bonuses (primary) | 13 / 4 | 4 / 8 |
| Short only | 3 / 0 | 4 / 0 |
| Uncommon only | 11 / 6 | 2 / 9 |

Short-only improved both first hits and average overlap in both
windows. It was a descriptive comparison, with just four changed
hit outcomes here (p = .125). Do not treat it as a substitute
primary test. Both windows favored the combined weighting on mean
overlap, but closer average forecasts did not translate to more
≥80% winners first in this replication. The separate low-support
control using all distances produced the best mean IoU here, not
the most first hits.

### Verification

[Protocol](https://github.com/cody-raves/Ring-Console/commit/0877c9b74dcba2bc3c1b307e03feaf1fe36da234)
and [pre-grade prediction seal](https://github.com/cody-raves/Ring-Console/commit/ffeeb7b19b74744255a49e3b37cce0ffc6a87da1).
Separate scalar and vector computations agreed within 1e−9 on
196,479 IoUs and every hit label. The grading digest reproduced.
The original Evidence, Genesis/Diverse and Arbiter/Finalists hashes
verified unchanged. No live or blind test results added.

Grade SHA-256: `460dae8c02cf96e92986697929294004faa3f4d0da882604b4fd68aec1d8d95c`.
