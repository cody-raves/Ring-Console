# Arbiter Merit 01 — can rank-free selection improve the first R5 pick?

[Fan](genesis-fan-01.md) kept eight options but chose rank four
on 121 of its 123 departures from rank one. This is a test of the
selector. Genesis still supplies exactly the same eight disks.

## Registered before training

- Freeze the two Genesis angle rules, Fan, Duet, the existing
  [64-candidate menu](genesis-elimination-01.md), reference bank,
  terrain and model checkpoints. Only map and R1–R4 as match
  inputs. Four spaced headings at 62.5% and four at 87.5% of
  available center travel. No new candidates, live calls or blind
  files. No edits to prior results.
- Give each disk its continuous movement mass as a starting score
  and apply one shared rule using distance, geometry, movement,
  terrain and prefix context. Exclude the four-angle rank, original
  shortlist priority, slot identity, fixed-slot bonus and Genesis
  scores. Canonicalize by physical disk (travel then absolute
  heading) for deterministic ties. Check invariance to permutations
  of both shortlists and the 64-candidate input. Record exact ties.
- Reuse Fan's 1,356 selector-development games (Stride and Duet)
  and seeds. Do not add Fan's 400 test games. Use three 64 × 128
  waves of Arbiter search, up to five terms, block and map checks,
  term removal and ±25% weight stress. If no challenger passes,
  keep the highest movement mass of eight. Train one matched
  comparator with **only** within-distance rank added back; same
  base, tie rule, search budget, seeds and games.
- Freeze both selectors before intake. Next 400 E-District games
  in the pinned hash order, ranks 2494–2893. Same identity, alias,
  opening, schedule, estimate and geometry exclusions. No replacements.
  Leave 592 records unused. No unused Storm Point or World's Edge
  games available here. Historical holdout only.
- Publish shortlist and control seal, then first-choice seal before
  grading. Primary: first-pick R5 IoU ≥80% on all accepted games,
  Merit vs frozen Fan. Require positive lift, paired two-sided
  exact p < .05 and no mean IoU decline. Require the same against
  the matched comparator to attribute gains to removing numerical
  rank, and against Duet and frozen movement mass to support
  replacement. Report Wilson intervals and paired 10,000-resample
  bootstrap lift intervals. No automatic promotion or retries.
- After sealing, report the eight-disk ceiling, rank and distance
  breakdowns, rescue and loss counts, and behavior after reversals
  away from the edge. These are diagnostics, not selection inputs.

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

## Freeze before intake

Seven synthetic selector tests passed, including exact ties,
priority perturbation and selecting any of the eight candidates.
Both 24,576-proposal searches reproduced exactly. The frozen Fan
training report matched on the same development games. Remapping
the 64 inputs and shuffling both lists preserved all eight Merit
scores in each of 1,356 games, with no ties at the top.

Development only: Merit 124 first hits, Fan 123, matched ranked
selector 119, highest mass among the eight 105. Neither the old
Fan holdout nor any new holdout games entered these fits.

Merit favored open centers on E-District, repeating the turn on
Storm Point, alignment after a tight pull, and proximity to the
64-candidate pool after a reversal. It also used a negative
follow-by-turn adjustment at the map edge. The matched selector
used rank on E-District and after reversals, with opposite signs.
These are learned associations, not rules of the game.

Selectors SHA-256: `7637d773b4cc7a8323cb484221358800525df3c7c78511deeebffd37b827f8b5`.

## Roster check

All 400 E-District games passed. No replacements, duplicate
identities, alias overlaps or opening vetoes. 592 remain reserved.

Intake SHA-256: `aa75b0e4566264c7177d8ad5753dd7a15c84671c68cc15df5ceccb34147e7aeb`.

## Same eight candidates

At 2026-12-28T18:01:07.105948+00:00 the 3,200 candidate disks and
frozen control predictions were sealed before applying Merit.

Shortlists SHA-256: `4cae28f258c059b2ebfb57d4ddecc3758873b2e7c5acecf15b8b18b2f9e4f759`.

## First choices before scoring

At 2026-12-28T18:01:27.898457+00:00 Merit, its rank-enabled comparator
and the mass-only choice among eight were sealed. On every game,
independently shuffling the two lists, remapping all 64 candidate
indices and replacing priority with noise left Merit scores and
physical picks unchanged. No top-score ties. Slate replay matched.

Selections SHA-256: `649a1452a7f71574842ac25b8fbe121d074eeddf2f618b2dd9dddc1cc759e084`.
