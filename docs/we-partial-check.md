# World’s Edge partial sequence: not a new complete match

The six folders contain 321 exports; snapshot counts are 306 retained,
14 duplicates and one rejection (Public S30 split 1). The lone rejection
has two concentric outer strokes of radius 442 and 432 export px instead
of a standard R1. Cause unknown. Do not infer R1 or score R3.

Private we_partial_check verifies the original hash and framing, proposes
six circles from random point triples and refines on stroke inliers.
R2–R5 each refit on the original white mask in all 180 angular bins,
including shared intersections; removing the two outer strokes first
had removed genuine intersecting pixels. The R5 marker check passed.
The smallest maximum four-center difference to a retained path was
42.61 panel px. This is geometric evidence, not verification of game mode.

Separate retrospective test with S30 split 1 public history only; no
close observed pair within 5 px on both inputs. R4 IoU 20.71%, heading
error 94.49° despite a training R3 center 10.67 px away. R5 IoU 62.59%,
heading error 9.32°, travel 18.03 vs 28.13 px. Preserve as a stress
case outside the canonical archive, training and blind results.
