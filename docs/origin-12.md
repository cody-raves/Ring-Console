# Origin 12 · Callers, center data and location validity

Offline mechanism audit, not a predictor run. Same local Steam build
26772072 as [Origin 07](origin-07.md). No client execution, process
inspection, server queries, match files, model changes or blind tests.
Static references show what code can do, not whether it ran in a match.

**Conclusion:** no verified caller or body for the named predicate.
There is a real 3D placement decision elsewhere, but the observed callers
point to entity movement. In ordinary presets HUD5 is not the final
stage. A check for the eventual ending need not be a check on R5.

## Following the reported end-ring name upstream

The only direct reference we identified to `IsPositionGoodForAnEndRing`
initializes one of 30 names for slow-script reporting. We traced the
caller of that initializer, accounting for split function ranges using
the executable's unwind metadata. Two incoming paths also handle level
asset caching and reconnect statistics. A third can switch between
initialization and a path handling network statistics. The same setup
uses the name count twice, sizing the collections reported as slow-call
maximum and count. This explains **who sets up the name**, not who calls
the predicate. No candidate coordinates or validity result were found
on that path.

The adjacent timer name is a useful control: it has the same profiling
pattern but also an independently visible script definition and listener.
The end-ring name lacks that second link in the inspected client scripts.
This does not rule out indirect calls, stripped code or a separate server
implementation. It also does not establish which round "end" refers to.

## Independent checks

Trace consumers of ring centers and radii separately from proposal
generation. Contrast script helpers with callable bindings, inspect the
compiled event schema against the installed text, and test whether
authored ending regions can all be used literally under exclusion rules.
Keep custom matches, training, generic placement and ordinary survival
separate. Do not infer a server decision from a visual overlay.

### A real 3D decision, but for what?

Following the shared terrain search in the opposite direction revealed
a useful comparison. One native path asks for up to **16** nearby
positions with fallback enabled. If none are returned, it copies the
original position. Otherwise it builds an ordered set of XYZ candidates:

- Two trace-style results are tested for completion and flags. Their
  combinations give priority levels 0 through 3. Passing both outranks
  either alone, and the two single successes are not treated equally.
- The comparator prefers higher priority, then smaller **squared 3D**
  displacement from the original position. The first sorted XYZ is
  returned. This is not simply "take the nearest point" or "reject
  everything that failed". The inspected ranking has no separate
  minimum-score cutoff before returning the first result.
- The upstream caller checks an entity's current position and uses the
  result to update it if changed. Its surrounding call chain references
  pushing and blocked traversal. This supports an entity relocation
  interpretation, **not** a standard BR ring call. The separate up-to-128
  sample obstruction query in [Origin 07](origin-07.md) returns a fraction;
  neither its purpose nor this 16-point budget should be transferred
  to BR without a caller.

The generic **32**-proposal script is different again. For each requested
point it shuffles a set of proposals and checks 2D spacing against prior
outputs. On the first output there are no earlier points. The first
shuffled proposal passes even with positive spacing. With default zero
spacing it never needs the fallback. The spacing step does not use
terrain or even read its circle-center and radius parameters. No call
to the top-level generator was found in the exported scripts. This is
not evidence that a single ring is the best of 32 locations.

### Observation versus selection

- The package inventories matched all **999 client and 676 UI** script
  paths after extension normalization. Neither contains a whole-token
  occurrence of the end-ring name, obstruction helper or minimum-height
  helper, ignoring case. The timer has two occurrences. Native-style
  death-field calls in client scripts comprise 10 inside tests, six
  active queries, three current-radius reads and three frontier-distance
  queries. None writes a new center. The explicit next-center field
  assignment found in the exported scripts is in training.
- In the native current-field path, the radius interpolates between
  stored start and end radii with a clamped time fraction. An inactive
  field can produce the maximum finite single-precision float rather
  than a measured radius. The inspected point test uses a strict XY
  interior comparison. This is containment in an existing circle, not
  whether a proposed location is valid.
- The closing events use the **current field entity** for center, not
  the target safe-zone entity. An invalid entity yields a zero vector
  in that getter. The start event has a target radius but no target
  center. The callback is time-triggered, not evidence of when the
  center was chosen. A survey overlay is a separate entity; its perk
  logic can use the following stage's radius. Survey and enemy-monitor
  overlays can share color, so hue alone cannot settle a disclosure.
- The three inspected standard presets for World's Edge, Storm Point
  and E-District each end in radii 4,000 → 2,000 → 1, then a negative
  stop. The title uses stage index plus one except at the last stage,
  which gets a final label. HUD5 corresponds to the 2,000 entry here.
  This is an indexing check, not a new prediction target.

### Does the compiled event schema contain more?

Yes: 106 top-level messages in the executable vs 77 in the installed
text, with all 77 names present. The two are not interchangeable. But
all 24 fields across match setup, both closing events and the end-region
exclusion request agree by name, field number and type. Across 458
compiled fields only one is typed as a map region: a restricted custom
match request. The text comments warn this setting can persist between
matches. That is a potential custom-lobby confound, not evidence that
ordinary matches avoid the previous region. The extra script-call
statistics type has a function name and count, not arguments, caller,
location or return value. A link to the 30-name list is not established.

### Could every authored marker be used literally?

Count authored records, not unique locations or observed matches. Use
the unscaled script radii, base survival samples and ordinary exclusions
only. E-District has no recovered equivalent layer here. A sample is
inside a marker at distance ≤ radius and excluded at distance < radius.
Apply the dimensional choice to **both** tests. "Covered" tests the
continuous XY disk against the union of exclusions, independent of
whether the terrain is sampled there.

| Map | Records | No XYZ sample in sphere | No clear XY sample | No clear XYZ sample | Fully covered XY disk |
|---|---:|---:|---:|---:|---:|
| World's Edge | 93 | 3 | 2 | 6 | 2 |
| Storm Point | 28 | 0 | 0 | 0 | 0 |
| Kings Canyon | 131 | 2 | 1 | 2 | 1 |
| Olympus | 69 | 6 | 0 | 6 | 0 |
| Broken Moon | 114 | 38 | 23 | 52 | 21 |
| Total | 435 | 49 | 26 | 66 | 24 |

All 435 disks have an XY sample before exclusions. Of the 26 without
an unexcluded XY sample, 22 are entirely covered by a single exclusion.
Two additional disks (Kings Canyon and Broken Moon) require multiple
exclusions to prove full coverage. The last two, both Broken Moon, have
uncovered space but no sampled point there. An empty sample result is
not the same as no valid area.

For coverage, recursively split the bounding square, discarding cells
outside the disk and certifying cells wholly inside any exclusion by
their farthest corner. For noncoverage, require an explicit point inside
the disk outside all exclusions. Stop with an error on unresolved
boundaries. A separate grid check with a distance margin agreed on the
two additional covered disks. Nine synthetic and regression tests passed.

These contradictions apply **only** if every marker must be usable
at its stored location and radius, and all exclusions apply together.
They do not reveal activation, projection onto terrain, priority or
fallback. The difference between 2D and 3D is concentrated on Broken
Moon, so extrapolating that rate to every map would be misleading.

## Evidence boundary and verification

The useful next distinction is **what position is tested**: a proposed
center, a ground-projected sample, or a later endpoint inside an earlier
ring. A direct caller passing one of these into a check and acting on
its return would discriminate them. A name, a static marker, an overlay
or an unrelated sorting routine does not. No thresholds or candidate
counts from this audit were added to a model.

The pinned executable matched before and after inspection. Local
read-only verification repeated the script inventory / event-field
comparison and the independent map geometry calculation. SHA-256 of
their aggregate outputs, not of the manual control-flow interpretation:

- Inventory and schema: `e30af7134720ba19b6b2d2d9c3a0c8a0831cf286c0695cc1329f9038fda482b3`
- Geometry: `656770c7d7093cba9412190f78fe21d51bb2b90a67f0cac94b7c69ca2d83ccaa`

Follow-up: [Origin 13 — which location matters?](origin-13.md)
