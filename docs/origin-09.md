# Origin 09 · Where did the R5 winners rank?

## Diagnostic plan, before reconstructing ranks

Reuse [Origin 08](origin-08.md)'s sealed R5 fit, decisions and historical
transfer cohorts without fitting, threshold search, promotion or access to
live or reserved blind tests. Aggregate outcomes were already known. This
is retrospective diagnosis, not a new validation set. Report E-District
(133) and the WE/SP tournament group (142) separately. There were 265
**games** with at least one ≥80% IoU choice, not necessarily 265 circles.

1. Verify the previous receipt chain, prefix and inputs. Reconstruct the
   original mixed menu, 2D ordering, learned order and learned order after
   rejection. Use exactly the original tie rules. The full permutations
   were not originally saved. Check against saved decisions and seal the
   reconstructed orders before re-reading the R5 outcomes. Verify scores
   with both circle overlap formulas. Never call the training routine.
2. Count each game at its first qualifying position, 1-based. Keep no-hit
   games separate. Compare cumulative counts with a random ordering of
   the exact same menu (without replacement, conditional on its number of
   winners). Also trace the actual eight-check retry policy, including
   early stopping and restoration. Finding a winner in a prefix is not
   selecting it first.
3. For reachable misses, compare the first winner with the first pick in
   that same order. For the final retry choice use the first surviving
   winner. Measure candidate-to-candidate heading separation and distance
   differences. Exclude stationary options from angles. Decompose the
   frozen learned score gap exactly into travel, heading, openness and
   height/support terms. Report ties separately.
4. Picking a maximum creates differences mechanically. As a control,
   compare **all** winners with all misses in the same menu, first
   averaging separately within each game. Compare travel, heading
   alignment, openness and supported heights; check alignment again
   against nonwinners at identical travel. Report paired 95% descriptive
   intervals with 19,999 whole-game resamples. Check the 2D and learned
   order against the preexisting coverage order at small budgets. Do
   not infer causation or a new selector from these contrasts.

## Follow-up control after the first counts

The reconstructed ranker placed a winner in the top eight in 45 ED
and 53 tournament games, but only 6 and 8 at the top. Among its
reachable first-pick misses the first candidate always used 87.5%
travel. Before attributing the shortlist result to direction, hold
the distance of **every** list position fixed. Randomize the identities
of candidates within each game's travel levels without replacement.
For prefixes 1, 5, 8, 16 and 32, compute the exact expected count under
this control and compare it to wholly random ordering and the observed
count. Also measure which games cannot be solved at all within that
prefix without changing its mix of distances. Contrast the original
2D and learned first choices on the same games. Descriptive only.
