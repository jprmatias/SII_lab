# Real camera frames (10/11/2026)

Stand camera (Innomaker, 1920x1080), saved with `live_test.py` (key `s`), raw (no drawings).
Camera NOT in its final position. Test objects: white box (same filament as the future cube),
fully colored toy cubes (no white border), black mat. iPhone 12 (146.7 x 71.5 mm, blue) lies flat
on the table to the right of the mat in every frame (rough scale: ~0.46 mm/px).

| File | Scene | Expected |
|---|---|---|
| live_20261110_125704.png | empty mat | no object |
| live_20261110_125730.png | empty mat | no object |
| live_20261110_125736.png | empty white box on the mat | INSUFFICIENT_EVIDENCE |
| live_20261110_125741.png | red cube in the box | OK red |
| live_20261110_125759.png | blue cube in the box | NOK blue |
| live_20261110_125806.png | green cube in the box | NOK green (fails with config ranges of 10/11: green H ~86 > 85) |
| live_20261110_125845.png | red in the box, green and blue cubes outside on the mat | OK red (outside cubes ignored) |
| live_20261110_125900.png | box with red cube on the table, no mat | CUBE_NOT_ISOLATED |
| live_20261110_125926.png | red in the box, other position (rotated) | OK red |
| live_20261110_125929.png | red in the box, other position | OK red |

Search zone used for the check: roi ≈ [0.297, 0.479, 0.541, 0.820] (inside the mat).
