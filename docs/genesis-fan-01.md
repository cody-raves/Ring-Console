# Genesis Fan 01 — keep four R5 headings per distance

[Duet](genesis-duet-01.md) reduced 510 games with an available
80% winner at these distances to 55 with one in the final pair.
Can a wider shortlist turn more opportunities into **first** hits?

## Registered before fitting

- Freeze Duet's two Genesis angle rules, its two-choice Arbiter,
  the [64 candidates](genesis-elimination-01.md), the 443-game
  reference bank and all existing models. No blind-test files or
  live calls. Use the map and R1–R4 only at prediction time.
- Keep Duet's first angle at each of 62.5% and 87.5% of available
  R4→R5 center travel. Continue down each frozen score order,
  skipping angles less than four of 64 heading ticks (22.5°)
  from an already retained angle **at that distance**. Stop at
  four per distance. Stable ties in original mass order. No new
  positions, no optimization on new outcomes.
- Train a new Arbiter to pick one of eight on the **spent**
  Stride (800) and Duet (556) games, separate from the 1,386
  games used for the angle fits. Use prefix context, position,
  movement, terrain, within-distance rank and distance. Start at
  the strongest fixed slot on development games. Run three waves
  of 64 × 128 proposals, with block and map stress, term removal
  and ±25% weight checks. Fall back to that slot if none pass.
  Train a matched two-choice control with the same data, features,
  seeds and search budget. No second tries.
- Freeze rules before taking the next 400 E-District games by
  pinned archive hash rank (2094–2493). No unused Storm Point
  or World's Edge games here. Same schedule, alias, opening,
  estimate and geometry checks. No replacements. Historical
  holdout only; not a live blind or future-season test.
- Seal shortlists and control predictions, then seal Arbiter
  choices before scoring. Count all accepted games. **Primary:**
  Fan vs frozen Duet on first R5 IoU ≥80%. Require positive lift,
  paired exact two-sided p < .05 and no mean IoU decline. Require
  a win on the same criteria against the matched pair to credit
  extra options, and against frozen movement mass and always
  taking the long specialist to support replacement. No automatic
  promotion. Report Wilson intervals and paired bootstrap intervals
  (10,000 resamples of the test panel).
- Separately report games with any hit at widths 1–4 per distance,
  and wins gained or lost by using extra angles. Show the same
  fitted eight-slot policy restricted to fewer options as a
  diagnostic, not a way to pick a post-test winner.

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

## Selector freeze before intake

Nine synthetic tests passed. The original two proposals and frozen
Duet choices reproduced on all 556 Duet games. Each new selector
tested 24,576 proposals and reproduced its training digest on replay.
Both start from the first long pick and learned five adjustments.

- Fan favors lower-ranked alternatives after a reversal but discounts
  them near the map edge. It weights movement mass after a tight pull,
  discounts shortlist priority after short movement and uses a
  lateral term specific to Storm Point (inactive on E-District).
- The matched pair considers open ground, short travel after a short
  movement, alignment after a tight pull, inward movement after
  a reversal and repeat-turn alignment after straighter pulls.

Development only (1,356 games): frozen Duet 112 first hits, matched
pair 117, Fan 123. Availability rose from 146 to 419 games, but
407 of 462 extra-angle choices landed on fourth-ranked headings.
This may reflect a preference for the end of the ranking rather
than reliable angle discrimination. No change after inspecting it.

Selectors SHA-256: `bd48bfcf7f36da109c284e4ee5e816b2d2c4b2a747228ed3df8eda0623ca8f6c`.

## Test roster

All 400 E-District games passed with no replacements. The
opening-distance check passed within the new set and against
earlier windows; no repeated keys or aliases. 992 remain unused.

Intake SHA-256: `1628f635b60d717bc6d75002715c0ca9c489c5245164332d8e8043c003b13068`.

## Eight proposals and frozen comparisons

At 2026-12-28T09:34:41.662804+00:00 all 3,200 proposed disks were
sealed along with the prior controls. Independently checked the
22.5° spacing including wraparound and the original first slot
at each distance on every game.

Shortlists SHA-256: `a89ae72777426fe18267cf4618b938eadc19a018e7dad7bdc31838e1d8d1c4da`.

## First choices before scoring

At 2026-12-28T09:35:13.679345+00:00 Fan, the matched pair and restricted
choices were sealed. Fan changed 123 picks relative to its
own first-pair-only ranking. Shortlists reproduced exactly.

Selections SHA-256: `267fb93f3a94ee05b282a0a71963c6f774d94345f317db0c2da9a2023823c65f`.

## Held-out results — E-District only

**More winners survived, but Fan did not pick more first than
frozen Duet.** It scored 15/400 versus 17/400. It beat the matched
pair by just one hit and had lower mean overlap than both pair
selectors. No registered comparison established a gain. No change
to existing models, no retuning, no promotion and no blind data.

| First pick | Hits /400 | Rate | Wilson 95% | Mean IoU |
|---|---:|---:|---:|---:|
| Fan (8 choices) | 15 | 3.75% | 2.29%–6.09% | 31.07% |
| Frozen Duet (2) | 17 | 4.25% | 2.67%–6.70% | 33.37% |
| Matched Arbiter (2) | 14 | 3.50% | 2.10%–5.79% | 32.02% |
| Frozen movement mass | 17 | 4.25% | 2.67%–6.70% | 31.01% |
| Genesis 87.5% | 13 | 3.25% | 1.91%–5.48% | 31.10% |
| Genesis 62.5% | 11 | 2.75% | 1.54%–4.86% | 35.89% |
| Movement mass at 62.5% | 15 | 3.75% | 2.29%–6.09% | 34.89% |
| Movement mass at 87.5% | 17 | 4.25% | 2.67%–6.70% | 31.01% |
| Arbiter 64 | 15 | 3.75% | 2.29%–6.09% | 31.07% |
| Original pick | 16 | 4.00% | 2.48%–6.40% | 28.50% |

Fan minus each control on the same games. Lift and paired bootstrap
intervals in percentage points; two-sided exact tests on discordant
pairs. Small numbers of changed hits leave considerable uncertainty.

| Control | Gained | Lost | Lift | 95% interval | p |
|---|---:|---:|---:|---:|---:|
| Frozen Duet (2) | 5 | 7 | -0.50 | -2.25 to 1.25 | 0.7744 |
| Matched Arbiter (2) | 6 | 5 | 0.25 | -1.25 to 1.75 | 1.0000 |
| Frozen movement mass | 9 | 11 | -0.50 | -2.75 to 1.75 | 0.8238 |
| Genesis 87.5% | 5 | 3 | 0.50 | -0.75 to 2.00 | 0.7266 |

### What the additional headings changed

At least one candidate in the frozen 64 reached 80% IoU in all 400
games. Restricting distance to these two retained at least one in
357 games (125 short, 283 long, 51 both). The middle columns below
count games with any hit after narrowing the angles. These are
hindsight ceilings. The last column is the actual first-pick count
for the **same** Fan policy restricted to that many angles.

| Per distance | Short available | Long available | Either | Fan first hits |
|---:|---:|---:|---:|---:|
| 1 | 11 | 13 | 23 | 13 |
| 2 | 13 | 33 | 44 | 14 |
| 3 | 21 | 55 | 73 | 14 |
| 4 | 35 | 74 | 104 | 15 |

The eight-angle set gave 81 games a winning option that neither
first angle offered. Fan captured five of these. Compared with
frozen Duet, the 123 picks from ranks 2–4 rescued five hits but
gave up six. Switching between the two first angles lost one more.
This differs from restricting Fan itself to its first pair: that
comparison gained five and lost three.

### Why investigate rank bias next?

Fan picked ranks 1/2/3/4 respectively 277/2/0/121 times, scoring
10/0/0/5 hits. It chose long 368 times and short 32 times.
A descriptive check of sealed picks against R1–R4 found that the
fourth-ranked choices exactly matched the 121 games where the
last two displacement vectors had negative dot product and the
R4 center was within 60% of the map half-width from center.
This is an observed **selector** behavior, not a ring-generation
rule. Its positive linear rank term on reversals favors rank four;
the negative edge term cancels that reward near the periphery.

A future test could remove numeric rank or treat ranks as separate
categories, holding these eight proposals fixed. Do not use these
400 games as a new holdout. No claims for other maps, seasons or
live blind accuracy.

All selector fits, shortlists, decisions and the report reproduced
their receipts. Independent scalar and vector IoU agreed to within
1e-9 on 25,600 candidates with identical 80% classifications.

Report SHA-256: `4ebf325d8e77cd3fc9049aab8303e8c1eb8a24b84f177669be31171e332c6b8c`.
