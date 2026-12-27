# Origin 06 · Client connections and repeatable endings

Follow-up: [what the end-ring name and moving terrain actually connect to](origin-07.md).

**A real terrain connection, but no demonstrated BR selector.**
The local obstruction routine uses the same nearest-point search as
the three position helpers. We found no direct bridge from the generic
random-circle routines to those geometry checks. A separate historical
check did not support a small library of rigid late-ring templates.

## Scope and comparison fixed before counting repeats

Offline inspection of the same pinned build as [Origin 05](origin-05.md).
Ask whether a placement name is an actual routine, whether terrain and
random sampling have a demonstrated connection, and whether apparently
alternative point files are evidence of standard ring templates. No
runtime inspection, server interaction, changes to predictors, or access
to protected live / blind matches. Only aggregate results here.

**Do not infer a lack of templates from missing identical games.** The
archive builder deduplicates whole paths and flags near duplicates. For
a separate descriptive check on the previously studied historical set:

- Query each historical tournament match (73 WE, 69 SP) against other
  same-map public games (164 WE, 146 SP). Require R1–R2 center RMS
  separation >25 pixels on a 1,355-pixel map. Count queries once even
  if more than one match qualifies. No ED tournament comparison.
- Compare R5 only, R4–5 and R3–5 center sequences. Require every
  compared center to be within four pixels of the same reference;
  report exact and 2/8/16-pixel tolerances separately. A reused position
  alone is not evidence of a reused path.
- Also allow translation and a single common rotation of the three
  R2→3, R3→4 and R4→5 displacement vectors. Compare vector RMS errors
  at 2/4/8/16 px with and without a mirror. No rescaling, swapping or
  independent rotation of steps. Four pixels covers ideal grid
  rounding at 1,355/1,024 per pixel, not all measurement error.
- Count a deterministic, pairwise separated subset on each map in
  archived order (public then tournament). Use all same-map pairs for
  this check irrespective of opening. If each path were within two
  pixels RMS of a reusable shape, templates with fixed lengths would
  have to number at least as many as paths separated by >4 under
  rotation, translation and optional reflection. No population-rate
  inference. No training, model evaluation or claim of causality.

### Additional diagnostic after seeing the rotation counts

At four pixels, either rotation or reflection matched 11/73 WE and
20/69 SP queries. Before interpreting these matches, scramble just
the final step in the public reference paths within map. Transfer the
last shift length and signed turn together, relative to the recipient's
previous heading. Keep the first two steps, all query paths and eligible
openings unchanged. One common permutation per draw, 1,999 draws with
fixed seed; count queries with any match. Check 2, 4 and 8 px. Repeat
within halves of previous travel length by rank as a sensitivity. This
is a descriptive comparison, not a proof of randomness or an estimate
of template frequency. Geographic and between-step dependence can be
broken along with any templates.

## What the compiled evidence actually connects

Static, read-only inspection of the pinned Steam 26772072 client and
999 exported client scripts. These are inferences from observed direct
references, function behavior and independent script controls. They do
not cover indirect dispatch, stripped code, alternative builds or the server.

1. **The placement name is in a profiling list.** Each of the 30
   names had a literal reference in the same list builder. Only 13
   appeared as tokens in the exported client scripts. A confirmed
   ring-timer callback and the proposed end-ring suitability check
   have the same native literal-reference pattern. The former has an
   exported callback definition and registration; the latter has
   neither in the inspected scripts. This is why the reference count
   alone cannot tell us whether the suitability code runs.
2. **Shared terrain lookup.** The closest, no-fallback, list and
   pair-obstruction paths reach one nearest-position search. Obstruction
   asks for up to 128 points with fallback enabled. Seven direct calls
   to that search were identified, including non-ring uses. The
   minimum-height calculation uses the same sample grid, not the same
   pairwise measure. Each of the two random disk generators, the
   height query and the obstruction query had one observed direct
   call or jump into its implementation from its own wrapper. A shared
   numeric constant did not represent a call between them.
3. **File selection is mode-sensitive.** The inspected loader has a
   survival case, location-specific inputs and a retry with the survival
   key if the initial file lookup fails. In the staged playlist, 20 map
   location assignments give 16 distinct labels. Of 35 extra point-file
   entries, 31 matched a same-map location identifier, including 16 with
   a playlist label. There are 19 distinct payloads, not 35 independent
   ring sequences. Four file names remain unresolved. This is a point
   lookup, not evidence that the server selects locations in this order.
4. **Controls for misleading names.** A native loot-bin circle query is
   used to set an objective score from a circle that already exists.
   The 12 explicit spawn-culling circles in the inspected playlist
   concern other modes. All 241 values across seven ring-tuning blocks
   are scalar schedule or tuning settings. The five ordinary blocks
   agree on 33 of 37 fields including all R3–5 settings; no coordinate
   path was recovered from them. The UI supports an optional custom
   ending playlist, but no assignment of that variant was found in
   this playlist snapshot. None of these is a standard BR path library.

### Does local lookup change the earlier graph proxy?

Draw 2,048 static XYZ rows without replacement per map, resetting the
NumPy generator to 26772072. Include the center itself. Compare the
128 nearest XYZ samples globally to the initial 3×3 horizontal cell
window (approximately 984 units per cell). No simulation of hidden
sample exclusions, fallback, physics or collision. This is sample-weighted
map sensitivity, not match incidence or prediction performance.

| Map | Sites with a global neighbor outside | Outside slots | Affected sites with ≥128 local samples | Mean absolute change in connectivity / access on those sites |
|---|---:|---:|---:|---:|
| World's Edge | 130 | 684 | 128 | 1.82 / 1.50 pp |
| Storm Point | 375 | 6,212 | 310 | 2.20 / 1.31 pp |
| E-District | 231 | 1,549 | 227 | 1.99 / 1.29 pp |

736/6,144 sites (12.0%) had at least one neighbor outside, but only
8,445/786,432 slots (1.07%) did. On 665 sites with enough local samples,
60 changed graph connectivity by at least five points, three by at
least 25. For the remaining 71 affected sites, do not impute a fallback.
The [earlier graph check](origin-04.md) is a proxy, not an engine replica.

## Do patterns repeat after different openings?

11,939 qualifying cross-set pairs on WE and 10,060 on SP. The numbers
below count **query games with a match**, not pairs. A center match
compares XY only. An exact recorded position need not be the same true
position because the archive is quantized.

| Absolute center test | Exact | ≤2 px | ≤4 px | ≤8 px | ≤16 px |
|---|---:|---:|---:|---:|---:|
| WE R5 | 1 | 2 | 8 | 15 | 26 |
| SP R5 | 1 | 2 | 6 | 17 | 26 |
| WE R4–5 | 0 | 0 | 0 | 2 | 13 |
| SP R4–5 | 0 | 0 | 3 | 13 | 23 |
| WE R3–5 | 0 | 0 | 0 | 1 | 7 |
| SP R3–5 | 0 | 0 | 0 | 6 | 15 |

The two R5 coincidences are consistent with the [earlier fingerprint
audit](fingerprint-audit.md), not two new independent discoveries.

| Displacement RMS ≤4 px | Rotation only | Allow reflection too | Shuffled last turn, mean [central 95%] | Shuffle within previous length halves |
|---|---:|---:|---:|---:|
| WE | 4/73 | 11/73 | 7.17 [3–12] | 7.32 [4–11] |
| SP | 17/69 | 20/69 | 17.58 [12–23] | 19.59 [14–25] |

At 2 and 8 pixels, rotation or reflection matched 0 and 41 games on WE,
7 and 45 on SP, also inside both shuffle ranges. At 16 pixels it matched
72/73 and 69/69: loose resemblance is easy. At four pixels the unstratified
shuffle met or exceeded the observed counts in 123/1,999 and 534/1,999
draws. These observations do not require a small library of templates.

Greedy separation found **209 of 237 WE and 171 of 215 SP** histories
more than four pixels apart from every other selected history in shape
space. By the triangle inequality, under the stated two-pixel per-path
RMS error assumption, each needs a different rigid template within its
map even after mirroring. This is a conditional lower bound, not a size
estimate. Variable step lengths, noisy templates, procedural generation
and much larger libraries remain possible.

**Next question:** does the shared lookup add information when applied
to proposed sites under the same model and budget? Compare local and
global neighborhoods on the same supported cases, including low-density
cases as a separate missing-data category. Keep candidate generation,
acceptance and final ranking as separate claims.

### Verification

The historical checks re-read Origin 05's sealed receipts without
changing them. A separate singular-value calculation agreed on 150
synthetic rotation/reflection comparisons, and the two aggregate
digests below reproduced. The final-turn control used joint permutations
of public references (NumPy seed sequence 61227, map index, strata flag).

- Repeat check: `d5c75edbf588064d53d8b4754785550f9bde2a9bc881c2dae888dcf85cfe43de`
- Turn exchange: `3776103f7d2e1435fe1e993ad32ddbccece86d4a6929b22d39cd9849be65381c`
