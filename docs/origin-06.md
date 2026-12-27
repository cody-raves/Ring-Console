# Origin 06 · Client connections and repeatable endings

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
