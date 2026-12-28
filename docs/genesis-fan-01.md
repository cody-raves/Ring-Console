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
