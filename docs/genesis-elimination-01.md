# Genesis Elimination 01 — how far can we cut 513 R5 options?

A shortlist succeeds if **at least one** disk at IoU ≥ 0.80 survives
in a match that started with one. Also count individual qualifying
disks retained. Neither measure means we picked the right disk first.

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

## Registered before fitting

- Use only the fixed 443 development games to estimate movement by
  map relative to the incoming heading. Leave Motion's first 900
  Placement games out of training and testing. Take the **next**
  300 per map by the same eligible hash order (301–600). Same pinned
  files, schedules, 6 px joint opening veto, alias, estimate, range
  and nesting checks. No replacement. This is a historical holdout
  from a known archive, not a live blind test or a future-season test.
- Input R1–R4. Same stay plus 8 distances × 64 headings, R5 radius
  half R4. Protect the frozen original first choice. Add candidates
  by how much **new** possible R5 area they cover at 80% IoU, with
  learned movement weights (Sieve) or uniform area (control).
  Test a shared geometric safety set designed without match outcomes.
  Check the equal-radius, fully nested idealization separately from
  actual measured retention. Also compare unrestricted geometric
  coverage, original score order, Motion order and random subsets.
- Seal complete nested permutations before grading. Report at
  513/256/128/96/64/48/32/24/16/12/8/5/3/1, and the smallest prefix
  with no observed loss. Report unreachable games separately.
  **Primary:** Sieve vs matched uniform-area control at 32. Require
  positive gains on each map and pooled paired exact two-sided
  p < .05 to credit learning. All other cuts and comparisons are
  descriptive. No tuning on these outcomes, model changes, blind
  files or automatic promotion. Only aggregate notes go to GitHub.
