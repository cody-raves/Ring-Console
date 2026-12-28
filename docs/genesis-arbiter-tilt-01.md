# Genesis + Arbiter Tilt 01: shorter pulls and uncommon bearings

## Protocol before predictions

[Finalists](arbiter-finalists-01.md) found shorter travel and lower
historical support among R5 hits than among high-ranked misses.
That outcome-conditioned contrast does **not** tell us whether
rewarding either property improves the first pick.

- Hold all previous parameters fixed. Use the same Genesis 45 procedure
  for every arm: protect the top Evidence disk, enforce sector coverage
  and fill by marginal mass. Keep its original SP shortlist weights
  even on transfer. Use actual WE coordinates, map, terrain and WE
  movement support for scoring. Apply the frozen SP-trained independent
  Arbiter to each list. No new fitting, no rank or labels as inputs.
  R1–4 only; nominal R5 radius half R4. Keep Evidence as a reference.
- **Short**: add ln(1.5) × (0.5 − fraction of available travel)
  to each frozen Arbiter score. **Uncommon**: add ln(1.5) ×
  (0.5 − support percentile) within the same distance across all
  64 bearings. Support is historical mass inside a candidate's
  ≥80% neighborhood, not raw frequency. Percentile is (number below
  + half the number tied) / 64, center neutral. Comparing within
  distance avoids giving the same move two bonuses just for being
  short. **Combined** adds both. No change to candidate membership.
  Ties: lowest global ID. Verify reversed candidate order.
- Also record one descriptive control adding the short bonus and
  a low-support bonus using percentiles across **all 513** instead,
  to check the original unconditioned pattern. These are fixed
  score perturbations, not calibrated probabilities.
- Primary comparison: combined vs unchanged independent Arbiter,
  one pick per admitted match. Require more ≥80% IoU first hits,
  exact two-sided McNemar p < .05 and no mean IoU decline.
  All other comparisons descriptive. Show rescues, losses, Wilson
  intervals and unadjusted paired game bootstrap 95% intervals
  (10,000 draws, seed 51345). Keep games with no hit on the list.
  Publish the prediction digest before grading, no retry or promotion.

## Historical transfer and credits

The previous SP pool is exhausted. Use the **first 500 eligible**
World's Edge openings by ascending SHA-256 of `Tilt01:WE:<id>`
from the **4370/2367/1457/728/364** schedule only. Leave any
remainder for later. Source has prior opening and geometry screens;
this is the first R5 prediction test on this group, not fresh live
games or a within-SP replication. Historical versions and terrain may
differ. An opening-only inventory identified 1,360 matching R1–2
and 46 exact mutually unique S16 controls before registration freeze.

Apply the Switch screen for WE. Exclude both sides of any near
opening (joint R1–R2 distance ≤6 panel px), known IDs and aliases,
reference openings including every WE Placement row, and S16 controls.
Select before checking R3–5. Require five complete integer circles,
coordinates in 0..16384, exact radii above and nesting within two
raw units. No replacement. No use of local quarantine, blind,
live or reserved records. No 4825 WE or 4894 SP evaluation.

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

## Pre-intake freeze

The frozen model receipts and dependencies verified. Nine synthetic
checks passed, including exact threshold, reversal, equal masses,
within-distance comparisons, candidate membership, withheld outcomes
and input geometry. No model fitting. Also record each first pick's
mean travel fraction and within-distance support percentile to check
that the proposed changes actually shift the picks.

Protocol and implementation SHA-256: `13a51aefa43ff485f95bfdca5e2fd5dd7ce1ab30a8b4b82c327ce3bdffc00cf1`.

## Intake

Of 5,595 records, 5,465 had openings and 1,360 matched both radii.
925 survived the opening screens. Of the first 500 by hash, 37
were incomplete, two failed nesting and one had a different later
radius. **460** admitted without replacements. The other 425
openings (positions 501–925) remain ungraded; later circles not used.
Registration reproduced 46 exact controls out of 50 pairs. Minimum
joint opening separation was 9.64 px within the 500, 6.16 against
any peer or reference and 25.33 against Placement. The R5 labels
were stored separately after geometry checks.

Intake SHA-256: `b40b87d36a048929b0ae8e696bda6481e0dcae6bc88331e3da203c637b5faf1e`.

## Prediction seal

Sealed at 2026-12-28 20:26:52.748624 UTC. Six rankings on the
same 20,700 finalists (460 games × 45). Evidence's top 513-grid
choice was present in every one. Reversing candidate order did
not alter Arbiter or any tilted ranking. A second run reproduced
the exact prediction digest before grading.

Prediction SHA-256: `d587b8b373596a26e015065e4f591b5116305884d1aaf94c61d8c2680179eb28`.

## Results: first R5 picks in 460 historical World’s Edge matches

**The combined bonus narrowly passed the prespecified test.** It
picked 44 winners to frozen Arbiter's 35, rescuing 13 misses and
losing four correct picks. The gain was 1.96 percentage points
(95% paired interval +0.22 to +3.70), with mean IoU up 1.81 points.
Only 17 matches changed hit status. The two-sided exact paired
p-value is 0.04904. That is close to the .05 threshold and merits
replication, not a change to the deployed selector.

| Ordering | First hits | Wilson 95% | Mean IoU | Top 3 | Top 5 | Top 10 | Median rank | Travel | Support percentile |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen independent Arbiter | 35 (7.61%) | 5.52%–10.40% | 37.30% | 80 | 111 | 186 | 13 | 72.80% | 66.9 |
| Short only | 38 (8.26%) | 6.08%–11.14% | 38.85% | 81 | 113 | 189 | 12 | 67.20% | 66.9 |
| Uncommon only | 40 (8.70%) | 6.45%–11.62% | 37.57% | 78 | 111 | 188 | 13 | 74.27% | 53.0 |
| Both (primary) | 44 (9.57%) | 7.20%–12.60% | 39.11% | 79 | 112 | 189 | 12 | 68.18% | 55.4 |
| Short + support across 513 | 42 (9.13%) | 6.83%–12.11% | 40.54% | 82 | 112 | 192 | 12 | 63.61% | 59.1 |
| Evidence | 21 (4.57%) | 3.01%–6.88% | 34.62% | 68 | 98 | 164 | 14 | 78.91% | 79.7 |

The 513 choices had a winner in 460/460 cases. Genesis retained
at least one in **428/460 (93.04%)**, keeping 594 of 7,430 winning
disks. Top-k counts games with a winner among k; median rank uses
only those 428. Travel is the mean fraction of available movement
chosen first. Support is the mean within-distance percentile of
the chosen heading, even for the pooled control. A lower number
means less historical support at that distance.

### Paired changes vs frozen independent Arbiter

| Ordering | Changed picks | Rescued | Lost | Hit rate Δ, pp [95%] | Mean IoU Δ, pp [95%] | Exact p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short only | 34 | 3 | 0 | +0.65 [0.00, +1.52] | +1.55 [+0.77, +2.39] | 0.25000 |
| Uncommon only | 168 | 11 | 6 | +1.09 [-0.65, +2.83] | +0.27 [-0.82, +1.39] | 0.33231 |
| Both (primary) | 163 | 13 | 4 | +1.96 [+0.22, +3.70] | +1.81 [+0.72, +2.98] | 0.04904 |
| Short + support across 513 | 119 | 11 | 4 | +1.52 [0.00, +3.26] | +3.24 [+2.08, +4.47] | 0.11847 |
| Evidence | 391 | 18 | 32 | -3.04 [-6.09, 0.00] | -2.68 [-4.93, -0.46] | 0.06491 |

The combined treatment moved first picks from 72.80% to 68.18% of
available travel and from the 66.9th to the 55.4th support percentile.
It **reduced** the preference for common directions; this does not imply a rule to
select extreme outliers. The pooled control had the
highest mean overlap but fewer first hits than the combined arm.
The short-only and uncommon-only arms are descriptive, not separate
confirmations. The data do not establish that either change is
necessary, that the two interact, or that the game prefers rare
moves. Of 416 combined misses, 384 still had a winner in the 45.

This historical cross-map result cannot estimate live blind accuracy.
The 425 remaining openings can support a locked repeat, with unknown
final count after quality checks. Do not tune this rule on them.

### Verification

[Registered plan](https://github.com/cody-raves/Ring-Console/commit/25a8a33054ead2b056417f1cb92262819b0d1663)
and [pre-grade prediction seal](https://github.com/cody-raves/Ring-Console/commit/16ef38ac172067ce4097ab5c232c01f6e99c7d50).
Separate scalar and vector geometry checks agreed within 1e−9 on
235,980 candidate IoUs and agreed on every ≥80% label. The grading
rerun matched the original digest. The Evidence, Genesis/Diverse and
Arbiter/Finalists receipts verified unchanged. No blind scores added.

Grade SHA-256: `cb27a277d3b5b190ac57ca6abc226afd7abb5af6c74fa0c103dbbbaee32ed0f4`.
