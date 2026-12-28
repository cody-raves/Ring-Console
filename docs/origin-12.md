# Origin 12 · Callers, center data and location validity

Offline mechanism audit, not a predictor run. Same local Steam build
26772072 as [Origin 07](origin-07.md). No client execution, process
inspection, server queries, match files, model changes or blind tests.
Static references show what code can do, not whether it ran in a match.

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
