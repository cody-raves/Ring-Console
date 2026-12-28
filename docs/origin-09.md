# Origin 09 · Where did the R5 winners rank?

Follow-up: [Origin 10 · when to override the first R5 pick](origin-10.md).

**The learned score found a better shortlist than the 2D order, not a
better first pick.** In 265 games with an available winner, the first
winner's median learned rank was 13 of 64. The learned order had 98
games with a winner in the first eight vs 67 for 2D, but just 14 vs
23 at rank one. The actual retry policy finished on 19 winners.
These are historical diagnostics, not changes to live accuracy.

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

## First winning rank

There were 410 qualifying options in 275 menus: 147 games had one,
108 had two, eight had three, one had ten and one had thirteen. Ten
had none. Each row below counts **games**, once each, by the earliest
≥80% IoU option under the frozen learned ordering, before retries.

| First rank | ED | Tournament | Combined | Cumulative share of the 265 |
|---|---:|---:|---:|---:|
| 1 | 6 | 8 | 14 | 5.3% |
| 2–5 | 30 | 26 | 56 | 26.4% |
| 6–8 | 9 | 19 | 28 | 37.0% |
| 9–16 | 22 | 36 | 58 | 58.9% |
| 17–32 | 48 | 28 | 76 | 87.5% |
| 33–64 | 14 | 19 | 33 | 100% |
| No winner | 4 | 6 | 10 | — |

Median among reachable games: ED 15, tournament 11 (WE 11.5, SP 11).
The original mixed proposal order had medians 13 and 14; the 2D
ordering had 24 and 22.5. A high best-of-list count is not deployable
accuracy. The first pick of the original list is the 2D reference by
construction. Only five games were first-pick hits for both 2D and
learned order; 18 were 2D-only, nine learned-only.

### What if the list was merely sorted by distance?

Number of **games containing** a winner by rank k, ED / tournament.
Random expectations condition on the winner count of every menu;
distance-matched also preserves each position's travel, shuffling only
within each travel level. The final column is the upper bound if only
direction could change at those k distances.

| k | Proposal order | 2D order | Learned | Random | Distance-matched | Possible at these distances |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 12 / 11 | 12 / 11 | 6 / 8 | 3.2 / 3.2 | 5.3 / 5.6 | 94 / 105 |
| 5 | 33 / 25 | 25 / 26 | 36 / 34 | 15.1 / 15.7 | 25.0 / 26.7 | 94 / 106 |
| 8 | 48 / 38 | 34 / 33 | 45 / 53 | 23.6 / 24.6 | 37.9 / 41.9 | 95 / 108 |
| 16 | 76 / 74 | 54 / 55 | 67 / 89 | 44.4 / 46.6 | 64.6 / 71.7 | 113 / 119 |
| 32 | 104 / 103 | 78 / 85 | 115 / 117 | 79.9 / 84.1 | 105.8 / 112.4 | 127 / 133 |

At eight, distance alone raises the combined expectation from 48.2 to
79.7 games, vs 98 observed. Observed minus distance-matched in percentage
points: ED +5.36 (95% interval −1.71 to +12.54), tournament +7.85
(+0.72 to +14.97). At one the differences are only +0.50 (−2.60 to
+4.27) and +1.70 (−1.77 to +5.76). This compares against random
headings, not the original 2D pick. There is no clear first-place
advantage from direction here.

## What separated the misses from the winners?

The learned first pick used 87.5% of available travel in **all 275**
games even though the menu included many distances. Of 251 reachable
first-pick misses, 185 had a winner at that same distance (88 ED, 97
tournament). The other 66 required a shorter move **in this menu**.
Only 199/275 games could be solved at 87.5% with the available headings,
even with perfect hindsight. This is not a ceiling for other menus.

Compare each missed first pick with the highest-ranked winning option:

| Measure | ED (123 misses) | Tournament (128 misses) |
|---|---:|---:|
| Pick → winner, mean travel (% of available shift) | 87.5 → 77.6 | 87.5 → 79.4 |
| Median heading separation | 67.5° | 67.5° |
| Separation ≥90° (≥135° subset) | 51/122 (21) | 45/127 (23) |
| Continuation cosine, pick → winner | +.73 → +.22 | +.58 → +.22 |
| Outward cosine, pick → winner | +.75 → +.14 | +.73 → +.14 |
| Mean open fraction of disk | 98.9 → 98.1% | 99.6 → 99.0% |
| Supported local vertical range, world units | 86 → 176 | 89 → 161 |

One stationary winner in each group has no heading. Cosines run from
−1 (opposite) to +1 (aligned); outward is away from the map center.
After retries the two medians were 81.6° and 67.5° on reachable misses.
The 2D reference's corresponding medians were 67.5° in both groups.

For each raw learned miss, the nine signed feature differences times
their frozen coefficients reproduce the exact score gap. No top-vs-winner
ties at the policy's precision. Contributions to the **mean score gap**
were direction 49.5% / 49.9%, travel 25.7% / 24.9%, height and support
20.2% / 22.9%, openness 4.6% / 2.3%. Direction was the largest contributor
in 62/123 and 70/128 misses. These explain the model's preference, not
percentages of errors caused by each physical factor.

### Control for comparing a maximum against an ordinary winner

The model might simply be selecting extremes. Compare all winning vs all
nonwinning options in each reachable game, giving each game one vote.
For equal-travel alignment, compare within the same distance level, then
average qualifying levels once per game. Differences are winner minus
nonwinner. Whole-game 95% intervals, descriptive, no multiple-test claim.

| Contrast | ED | Tournament |
|---|---:|---:|
| Alignment with previous move, equal travel | +.229 (+.094, +.358) | +.255 (+.124, +.384) |
| Alignment outward, equal travel | +.162 (+.030, +.295) | +.160 (+.032, +.289) |
| Mean travel difference, pp | +21.5 (+18.4, +24.4) | +22.8 (+19.9, +25.5) |
| Local vertical range, world units | −64 (−101, −31) | −41 (−73, −10) |
| Median minus minimum height, world units | −11 (−49, +26) | +32 (−8, +72) |
| Disk openness, pp | +0.29 (−0.31, +0.91) | +0.19 (−0.38, +0.79) |

Equal-distance comparisons cover 128 ED and 136 tournament games;
supported height comparisons cover 129 and 134. A random winner outranks
a random nonwinner within a game 72.3% and 74.5% of the time, including
half credit for ties. That is **not** the probability of winning first.
There is useful ordering information. Winners tend toward continuation,
outward motion and flatter ground compared with ordinary alternatives,
yet not as strongly as the ranker's first choice on its misses. This
pattern warrants testing, not a conclusion about the game's mechanism.

## How retries ended

| Outcome | ED | Tournament | Combined |
|---|---:|---:|---:|
| Final pick won | 8 | 11 | 19 |
| Earliest surviving winner below rank 8 (rank 9 or later) | 84 | 83 | 167 |
| Within eight but stopped before reaching it | 28 | 30 | 58 |
| Reached a winner but finished on a miss | 9 | 12 | 21 |
| All winners removed by rejection | 0 | 0 | 0 |
| No winner in the 64 | 4 | 6 | 10 |

**Next experiment, not implemented here:** compare the existing score
with a shortlist that limits redundant headings and reserves shorter
travel options. Compare at equal budget against the original coverage
order and the 2D first choice. Test a separate first-choice rule that
can distinguish moderate from extreme alignment. Do not treat any
replay-based decision as a new blind result.

## Verification

[Diagnostic plan](https://github.com/cody-raves/Ring-Console/commit/35e0897ee3cbcf85f39a0c72756ab8bac89fcd52)
and [follow-up control](https://github.com/cody-raves/Ring-Console/commit/0182b90b36396c94c4b6bc1d51471a9123593cf6).
100 Origin checks passed. The original menu counts, all Origin 08 R5
calls, retries and scores reproduced. Forward prefix counts matched
inverse ranks at all 64 positions. The diagnostic replay reproduced
the same receipts using the stored fit, with no training.

- Reconstructed order seal: `b3563fd8845c9adcd8cb5a8e11a34168b701b82615fb9bd451c3e6f7fbd4cf8a`
- Diagnostic report: `b17cc1df725897b501e140192efa1ddfc7a5a697faef91dc0baacf2129f2689d`
- Distance control: `c6f322e07e526f4bd6d4604479210919e88d8498946b1bc86d76d97f74d78c51`
