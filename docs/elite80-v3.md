# Elite80 v3: location, direction and distance through R5

Can the selector learn why one candidate beat another and still find a good
R5 when it has to predict every intermediate ring? This is an archive experiment.
It does not change the live predictor or any prospective scores.

## Comparison fixed before evaluation

Use the [v2 gen128 control](elite80-v2.md) on the same 149 targets across 65
matches. A hit means the **first** circle has at least 80% intersection over
union (IoU) with the measured ring. Mean IoU is a separate metric.

- **Measured prefix:** give both selectors the true preceding rings. This tests
  which of the same 513 candidates they put first.
- **Opening only:** start both at R2. Each selector takes its own unrounded R3
  and R4 picks as inputs. Recompute the terrain, bearing and travel features
  each time. Count every available reveal even if the earlier path left no
  winning candidate. Never substitute a later measurement into this path.

Train on sets of 80%+ winners, one vote per target, with separate learning
signals for heading and travel distance. Share evidence across maps and rounds
while allowing local differences. Withhold the entire example match when
building its winner-history features. Explain the top choice by its score
margin over the runner-up; also remove each feature group and its interactions
to test how first picks change. These checks explain the ranking, not the
game's internal algorithm.

Use nested five-fold splits of the 40 development matches. Choose among
1, 4, 16, 64, 128 and 256 updates by the most first-pick hits on inner
validation games, breaking ties toward fewer updates. Seal the final selector
before checking the other 25 historical matches. Both sets have been studied
before: neither is a new blind test.
