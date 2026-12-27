# Screenshot detector V2: player borders and covered late rings

This is a local, measurement-only trial. It does not change the browser
predictor, the frozen live validator, past locks or any blind score.

## Why a visible ring can still fail

The player map can draw a pale stroke along the bottom and right borders.
The old detector sometimes read a 1357-pixel square instead of 1355. V2
checks the native 2560×1440 layout, both strokes, the opposite boundary
and the footer. It takes the original 1355-pixel grid without rescaling.
At least five of eight landmarks must align without a shift for this case.
There is no blanket acceptance of larger crops.

For R4 and R5, very bright text and colored icons can pull an edge search
away from a small pale rim. V2 checks local changes around the circle,
limits the influence of bright peaks and verifies stroke width and inner
fill. It estimates the edge using alternating samples and checks the
other half separately. Covered samples still count in the denominator.
Both rims must pass 55% support, angular coverage, size, nesting and
crop-shift checks. A competing rim or a wall that no longer matches
the preceding reveal is grounds for rejection.

## Retrospective checks

These were selected Storm Point failures, including frames used to develop
the change. The counts are not an accuracy estimate. Backups of the same
round are counted as frames, not as independent matches.

| Previously excluded images | Accepted in V2 review | What changed |
| --- | ---: | --- |
| Player HUD2 and HUD3 | 2 / 2 | Correct border registration, original rim checks |
| HUD4, two frames in each of two matches | 4 / 4 | Local edge and stroke checks |
| HUD5, one frame in each of two matches | 1 / 2 | One pale rim passed with either preceding frame; one remained unverified |

On the recovered HUD5, 65.6% of sampled points supported the pale edge.
That is edge support, **not** prediction coverage. Synthetic checks also
rejected thin antialiased icons, flat disks, partial arcs, competing
circles and displaced walls. All 28 targeted tests passed.

No score can be recovered by measuring a reveal after the fact. A future
prospective test still requires a pre-match freeze, an eligible input
and a verified pre-reveal lock.
