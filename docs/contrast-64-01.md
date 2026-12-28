# Genesis + Arbiter: Contrast 64

Can a selector trained to compare **the 64 choices in the same
game** pick more R5 winners first than [frozen Evidence](evidence-513-02.md)
on exactly those choices? A hit is one first disk at ≥80% R5 IoU.

## Protocol before fitting

- Train a separate research selector on the same 5,635 Placement
  games as [Evidence 513](evidence-513-01.md). No live or blind data.
  Exclude both earlier Evidence test windows from fitting. Keep all
  existing models fixed. Use the original [geometric 64](genesis-elimination-01.md),
  not the 64 highest predictions. Same R1–R4 inputs, checked terrain,
  443-game movement reference and stable lowest global ID tie rule.
- Genesis compares every qualifying disk to the misses within
  each game. Summarize equal-game winner and miss means, and the
  chance a randomly chosen winner scores higher than a miss on
  each feature (half credit for ties). Use 2,000 game-level bootstrap resamples for descriptive intervals. Contrast travel,
  prior pulls, map location, prior movement mass, obstruction and
  local space. Training contrasts are not causal or validation wins.
- Arbiter learns one listwise selector. Start with equal preference
  over 64. Give every game with a win one unit of target mass split
  evenly among its hits. Fit 64 small trees to the difference between
  that target and the within-game softmax, with log target/predicted
  leaf corrections (0.5 smoothing, clip ±1.5, step 0.12), up to eight
  leaves, minimum 1,800 candidates per leaf, seed 640701 plus round.
  No tuning or validation-based selection. Include game context,
  disk attributes and within-game contrasts. No ID, rank, score from
  a previous test, future circles or shortlist position as predictors.
- **Fresh historical transfer**, not new live games: [Placement's
  Storm Point index](https://placement.gg/data/zones/index.json)
  lists 1,720 season 25–27 records excluded from earlier tests
  by R1 radius 30,500 rather than 31,000. Keep the actual schedule
  (30,500 / 15,000 / 8,000 / 4,000 / 2,000) and original projection.
  R1–R2 openings were previously screened, not new R5 evaluations.
  Verify registration and exclude known IDs, aliases, estimated
  positions and openings within six joint panel pixels of peers
  or prior references. Take the first 800 eligible in existing
  Genesis Motion hash order before geometry checks, no replacements;
  reserve the rest. Freeze model before intake and choices before grading.
- **Primary:** Arbiter minus frozen Evidence restricted to the same
  64. Require more hits, paired exact two-sided McNemar p < .05
  and no mean IoU decline. Keep all admitted games in the denominator.
  Report gains/losses, Wilson rates, 10,000 paired bootstrap resamples,
  ranking and hit availability. Frozen unrestricted Evidence and
  movement-mass picks are descriptive controls. Repeat the feature
  contrasts on held-out games after scoring, without retuning.
  No automatic promotion or retry.

Evidence model SHA-256: `833e2a509aad8a0d1e3c2f025a27e72d7df0aa80b6bb24d3e613fcfa6e2a88de`.

## Credits

[Placement / Rings](https://placement.gg/rings/) and its upstream
providers Overstat, Apex Legends Status and ALGS supply historical
matches. [akilatrades](https://github.com/akilatrades/apex-algs-model/blob/4eb0a5cbd3afdc43afc0940dcb4836a315882dd0/data/rings/ring_sequences.txt)
pointed to that archive. [eastiro / Apex Ring Lab](https://github.com/eastiro/apex-ring-lab/tree/235150fd2a923b9b21ed74448441763165eebd88/data)
provides registration checks. [Faxer07 / Ring-PredictV1-Apex](https://github.com/Faxer07/Ring-PredictV1-Apex/blob/0c7f083813258ce87521fae1dd1cbdb9c8be6cd7/README.md#L106-L186)
inspired the reverse geometry in our frozen baseline. See
[Motion 01](genesis-motion-01.md) for the full overlap sources,
map registration and archive pins, and [Origin 05](origin-05.md)
for prior menu work. No external model code or weights imported.

## Implementation checks

Eleven synthetic tests passed. They cover game weights, tie-aware
contrasts, a held-out toy signal, numeric serialization, candidate
permutations and invalid input. The 5,635 training keys and full
513-disk label matrix matched Evidence's original hashes.

Genesis describes 21 candidate attributes. Arbiter sees those,
nine map/history inputs and five deviations from the same game's
candidate means. Local clearance averages the frozen obstruction
proxy for proposals within 0.25 R5 radii; it is not a server rule.
The 64 trees use up to 64 training-quantile bins per input,
depth at most three and deterministic split tie order. Games
without a winner cannot supply a training preference, but remain
in every held-out first-pick rate.

**Source boundary:** only the R1 schedule is relaxed for this
separate test. The new intake replays the prior 1,849 Storm Point
openings and checks registration across the map, not a new fit to
the alternate profile. The historical map and mode mix can differ
from both the training archive and current matches.

## Training findings and freeze

There were 10,597 winners among 360,640 options. All 5,635
games had at least one. The saved 64-tree numeric selector
reproduced every training score exactly. No trained selector
parameters are being published.

Here and below each game counts once, including when it has
several hits. “Higher for winner” compares one random winning
disk to one random miss in the same game, ties split equally.
50% means no ordering advantage. These percentages **are not
first-pick hit rates**. Intervals are descriptive, not adjusted
for scanning features. Correlated features are not separate votes.

### Pooled training games

| Attribute | Winners | Misses | Higher for winner | 95% interval |
|---|---:|---:|---:|---:|
| movement mass | 0.0395 | 0.0295 | 64.4% | 63.6%–65.1% |
| forward displacement | 0.200 | -0.003 | 61.4% | 60.6%–62.2% |
| travel | 0.770 | 0.676 | 61.1% | 60.5%–61.6% |
| travel mismatch | 0.175 | 0.259 | 39.9% | 39.4%–40.5% |
| follow | 0.236 | -0.001 | 59.4% | 58.7%–60.2% |
| radial | 357.839 | 354.136 | 57.3% | 56.5%–58.1% |
| inward displacement | -0.130 | -0.001 | 42.9% | 42.1%–43.7% |
| cross | 0.008 | -0.001 | 50.3% | 49.6%–51.0% |
| unblocked center | 0.999 | 0.991 | 50.4% | 50.3%–50.4% |
| open area | 0.988 | 0.985 | 49.7% | 49.3%–50.2% |

### Storm Point training reference (1,849 games)

| Attribute | Winners | Misses | Higher for winner | 95% interval |
|---|---:|---:|---:|---:|
| movement mass | 0.0444 | 0.0293 | 68.8% | 67.6%–70.1% |
| forward displacement | 0.269 | -0.002 | 65.2% | 63.8%–66.6% |
| travel | 0.795 | 0.676 | 64.4% | 63.5%–65.4% |
| travel mismatch | 0.169 | 0.272 | 37.6% | 36.6%–38.5% |
| follow | 0.313 | 0.000 | 62.8% | 61.5%–64.0% |
| radial | 382.687 | 376.150 | 63.6% | 62.3%–65.0% |
| inward displacement | -0.244 | 0.000 | 36.6% | 35.2%–37.9% |
| cross | -0.004 | 0.000 | 49.8% | 48.6%–51.1% |
| unblocked center | 0.999 | 0.995 | 50.2% | 50.1%–50.3% |
| open area | 0.985 | 0.987 | 47.9% | 47.2%–48.6% |

Movement mass estimates how much of the historical movement
distribution a disk covers, in the last pull's coordinate frame.
Travel is the fraction of available movement used. Mismatch is
the absolute difference from the prior travel fraction. Forward
and inward measure displacement along the last pull and toward
map center respectively; follow and cross are signed heading
components. Radial is map-center distance in panel pixels.
Open area and unblocked center use the static obstruction proxy.

Compare these same ten attributes on the new schedule. In particular,
do the historical preference for higher movement mass, greater forward
travel and smaller travel mismatch persist? Does left versus right
(cross) stay close to 50%?

Model and training receipt SHA-256: `5242e2f44f1e0d60db877187561c8c43c1fa023ce47484e14c1f6a1437e01c0e`.

## Intake correction before roster selection or prediction

An extra assertion in the initial intake incorrectly required
eastiro-projected Placement radii to equal the rounded **other
archive** schedule (4894, 2407, 1284) within 1.5 grid units.
It stopped at the schedule check before any new game reached
R3–R5 quality screening. No roster, predictions or results
were produced. No model or prediction code was changed.

A separate intake checks the exact [eastiro calibration](https://github.com/eastiro/apex-ring-lab/blob/235150fd2a923b9b21ed74448441763165eebd88/data/rings6.json)
used by Motion and Evidence: 0.16006101 grid units per engine
unit. Applied to the registered raw profile, the first three
radii are 4881.860805, 2400.91515 and 1280.48808 **before** panel
scaling. No new projection or tolerance fit. The roster rules,
exclusions, original map registration and nesting checks stand.
Also report an opening-only check of the alternate profile
against [WintryWind7](https://github.com/WintryWind7/ApexRingLab/tree/7f7f2e1d14592db926782333e5f52debd11626d4);
those near matches are excluded from scoring.

Corrected intake code SHA-256: `8ffac6c2d11c70f79439fdc8b78c85f69a8a668bc250bf9f2a718fd165708971`.

## Historical transfer intake

1,448 of the 1,720 profile-matched games passed all opening
and identity filters. All 800 selected games passed geometry,
with no replacements. **648** remain unselected, subject to
later geometry checks. Minimum joint R1–R2 separation: 6.20 px
against 1,849 reproduced SP training openings and 6.86 px
within the 800. Earlier Evidence test batches were E-District.

The SP map-wide registration found 139 one-to-one ID pairs within
1 panel px. The supplemental older-profile check found 208 unique
near pairs to WintryWind7 (median 0.83 px, maximum 5.88 px).
These are geometry checks without shared IDs, not proof of
identical map builds or separate independent game sources.

Intake SHA-256: `56d00e34432808e2aa1da8fb9930bb5cab35482038bed4a84ee6f5bd171e198b`.

## Choices sealed before scoring

At 2026-12-28T18:36:26.112280+00:00 the new selector's 51,200
scores, original candidate IDs, frozen Evidence's 410,400 scores
and four first choices per game were sealed. Every 64-candidate
set matched the original shortlist implementation and the new
scores were unchanged when the candidates were shuffled.

Selections SHA-256: `8adc537d3d80c72c0ee658c0865327043865272f72000b925d7367889d51e689`.

## Results — 800 held-out Storm Point games

**Arbiter picked 95 winners first vs 89 for Evidence on 64.**
It changed the pick 634 times, gained 47 hits and lost 41.
Net lift was **+0.75 percentage points** (paired bootstrap 95%
interval −1.50 to +3.00, exact two-sided McNemar p = .5943).
Mean IoU gained 0.41 points. The primary threshold was not met.
No promotion. This is an older-schedule historical comparison,
not a live blind score or a current-season accuracy estimate.

| First choice | Hits /800 | Rate | Wilson 95% | Mean IoU | Median first winner rank | Top 5 | Top 10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Arbiter Contrast 64 | 95 | 11.88% | 9.81%–14.30% | 40.38% | 9 | 291 | 433 |
| Frozen Evidence on 64 | 89 | 11.13% | 9.13%–13.49% | 39.97% | 10 | 281 | 420 |
| Frozen Evidence on 513 | 88 | 11.00% | 9.02%–13.36% | 40.44% | — | — | — |
| Frozen movement mass on 64 | 83 | 10.38% | 8.45%–12.68% | 39.27% | 10 | 245 | 404 |

Both menus contained a winner in all 800 games. Of 51,200
shortlisted disks, 1,468 qualified. Uniform choice would average
22.94 first hits. Top-k counts are games with any hit among
those k, not additional picks. Only the 64-disk arms have
rank diagnostics here. Tied leaders: 16 games for Arbiter vs
318 for Evidence on 64. Uniform top-tie breaking would average
95 and 84.75 hits respectively. Recorded picks are unchanged.
The movement control orders the frozen 443-game movement-mass
feature alone, not a refitted model.

### Did the training patterns repeat?

| Attribute | Winners | Misses | Higher for winner | 95% interval |
|---|---:|---:|---:|---:|
| movement mass | 0.0456 | 0.0293 | 70.6% | 68.8%–72.3% |
| forward displacement | 0.307 | -0.003 | 67.4% | 65.2%–69.5% |
| travel | 0.806 | 0.675 | 65.8% | 64.4%–67.1% |
| travel mismatch | 0.169 | 0.272 | 37.8% | 36.3%–39.2% |
| follow | 0.364 | -0.001 | 64.7% | 62.8%–66.6% |
| radial | 379.728 | 373.205 | 63.5% | 61.4%–65.6% |
| inward displacement | -0.244 | 0.000 | 36.7% | 34.6%–38.8% |
| cross | -0.029 | 0.000 | 48.9% | 47.0%–50.8% |
| unblocked center | 1.000 | 0.996 | 50.2% | 50.1%–50.3% |
| open area | 0.988 | 0.988 | 48.2% | 47.1%–49.2% |

They did for **ordinary winner-vs-miss pairs**. Higher historical
movement mass favored the winner 70.6% of the time, up from
68.8% in SP training. Winners tended to travel farther and
carry more of the last pull forward. Smaller travel mismatch
favored the winner 62.2% of the time. Signed left/right did
not show a clear overall preference. Static open area was
almost saturated for both groups. This says little about
which of several similarly plausible options will win.

Replaying the selector from its saved numeric trees reproduced the
selection hash. Scalar and vector IoU agreed within 1e−9 on
410,400 disks, with identical threshold labels. Scoring reproduced
the report digest. All earlier model and test records remain frozen.

Report SHA-256: `9347f8db5353f11003f124615f6480b036751fa2530391a20b4eeb263f8851c7`.

## Exploratory: what did the top misses look like?

This is a post-score breakdown, not a second selection rule.
Hold the chosen **distance** fixed and use the actual R5 only
to check whether another heading could have achieved 80% IoU.

| Of 705 missed first picks | Games |
|---|---:|
| Winning heading already in the 64 at that distance | 565 |
| Winning heading only in the larger 513 at that distance | 6 |
| A continuous angle could work, but no sampled heading did | 1 |
| Chosen distance too long even with perfect direction | 131 |
| Chosen distance too short even with perfect direction | 2 |

80.1% of misses had an available angle correction with no distance
change. This is hindsight opportunity, not estimated recovery.
The continuous check uses the equal-radius 80% IoU center-distance
limit, 0.174756 times R5 radius, since R5 is half R4 here.

Compare each wrong top pick on those 705 games to the average
of the winning options in its own shortlist:

| Attribute | Winning options | Arbiter's wrong first pick |
|---|---:|---:|
| Movement mass | 0.0411 | 0.0733 |
| Travel fraction | 0.797 | 0.874 |
| Heading alignment with previous pull | 0.289 | 0.763 |
| Absolute sideways heading component | 0.631 | 0.355 |
| Signed sideways heading component | −0.036 | −0.009 |

A winning option typically beat a **random** miss on historical
support but not the miss **selected by the model**. The top
misses favored continuing forward. These contrasts condition on
the model failing, so simply reversing that preference is not
a validated fix. A follow-up could train against top-ranked
mistakes from out-of-fold training predictions, counting how
many existing hits an override loses as well as rescues.
Keep the 648 unselected games out of that work.

Diagnostic replay used the scoring runner's two-thread numeric
settings to match its exact feature hash. An initial run under
default settings failed the alignment guard and produced no
diagnostic result. The two-thread run reproduced the digest below.
The local-clearance proxy uses a floating-point radius comparison;
neighbor counts at exactly the cutoff can vary by heading.

Diagnostic SHA-256: `a834a8644a82b0e894250cfeace95023ebe364a6749142ba58509284181d6f02`.
