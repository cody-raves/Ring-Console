# World’s Edge R3: does approach identify the correct side?

The previously identified south sector has 39/306 archive games.
Of 34 with measured horizontal displacement ≥10 px, the control got 22
signs right. Local historical votes got 19 from position, 20 adding
approach. On S31 all got 5/8. The 10 px filter is diagnostic only;
all 306 count in overlap. Reflecting the horizontal forecast on disagreement
with approach-weighted votes increased hits 126 to 128 but increased
severe misses 9 to 11 and lowered mean 71.82 to 71.56%. Reject.

Even replacing every southern prediction with truth would add only
4.67 points (76.49% total). At least 39 perfect replacements of the
worst calls across the archive would be needed to reach 80% with all
other predictions frozen. This is not a claim about attainable accuracy.

Map-wide follow-up: align terrain and playable-area signatures relative
to R1→R2, comparing 24 bearings at three radii to historical sites at
least 50 px away. Best alternate development setting (350 px, strength
5) was already below control; hand 67.73 → 67.59, S31 74.97 → 74.85,
mixed 71.82 → 71.77 with two fewer hits. Reject.

Private modules: we_south_sign and we_arc_match. No live change.
