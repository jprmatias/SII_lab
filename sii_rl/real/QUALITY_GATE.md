# Quality gate (colour check) on the real SO-101 cell

This explains how the colour detection package (`SII/color_detection/`) is used by the
real-robot program `real/executar_pick.py`: what it decides, when it runs, what you have to
do, and how to read the results.

## 1. What it decides

The cubes are **white, with ONE coloured square on one face** (a white border around it).

| Coloured face seen | Decision | Bin |
|---|---|---|
| red | **OK** | OK bin |
| green or blue | **REWORK** | Rework bin |
| no valid colour seen anywhere | **REWORK** (fallback) | Rework bin — a cube is never accepted without a confirmed red face |
| no cube in the gripper at the inspection | **PICK FAILED** | none: the pick-up failed, this is not a sorting decision |

These rules are in `color_detection/quality_gate.py`; the cell code does not change them.

## 2. How it works (in one minute)

The `QualityGate` looks at one camera image inside a **search zone** (a
rectangle of the image):
1. it finds the cube as **the white object** in the zone (saturation ≤ 60, brightness ≥ 110);
2. it keeps only the inner part of the cube (ignores the edges);
3. it counts how much of that is red, green or blue (`config.json`, H S V ranges);
4. one colour above 10 % of the cube → OK / NOK; nothing → `INSUFFICIENT_EVIDENCE`;
   two colours → `AMBIGUOUS`; white region too big → `CUBE_NOT_ISOLATED`.

**What we added** (`real/qualidade.py`, `real/inspecao.py`) — without changing `color_detection/`:
* **The search zones are computed automatically**, instead of drawn by hand every session
  with `color_detection/setup_zones.py`:
  * floor check: a square around the cube found on the card by our camera code;
  * inspection: a square around where the held cube must appear, predicted from the arm
    joint angles, then re-centred on the white cube found near that pixel.
  Zones are kept **inside the pink card** in the image: to the detector the beige table
  is also "white".
* **The arm movements that show the faces** of the cube to the camera (section 4).

## 3. When it runs (one cycle)

```
cube on the card, arm folded away
   │
   ├─ FLOOR CHECK  (before the torque is switched on)
   │     coloured face visible from the camera?  ── yes ──► decision made (OK / REWORK)
   │                                             ── no  ──► UNKNOWN: inspect after the pick
   ▼
RL pick-up (policy v7)  ── fails ──► stop, no decision on the bin
   │ success: cube held at the inspection point
   ▼
INSPECTION  (only if the floor check was UNKNOWN, or with --inspecionar-sempre)
   one arm move: cube at ~(29, 0, 17) cm over the card, fingers pointing toward the
   camera but tilted 45 deg away from it
   views "inclinada 1-3": wrist at +55 / -35 / -125 deg (one direction, 90 deg apart)
   each view shows the face that was on the table AND one side face, ~70 % each
   stops at the first view where a colour is seen
   │
   └─ no colour in any view ──► REWORK (fallback)
   ▼
==> QUALITY GATE DECISION: OK / REWORK      (bin drop: not implemented yet)
```

Which face can be seen where:

| Face of the cube | Seen at |
|---|---|
| top | floor check |
| side facing the camera | floor check (at an angle) |
| bottom (was on the table) | every tilted view |
| the 2 free side faces | tilted views (the wrist turn brings each one in front of the camera) |
| the 2 faces pressed by the fingers | only at the floor check, if one faces the camera |

Why tilted views (since 26/11/2026): with the fingers pointing down ("lado" views) the wrist
and the TPU fingers covered most of the cube, and with the fingertips straight at the camera
("ponta" view) a side face shows only as a thin strip — on 26/11 a green side face gave 5.6 %
green there, below the detector's 10 %. Tilted at 45 deg, the fingers stay BEHIND the cube.
The older views remain as a fallback if no tilted pose is reachable (`inspecao.py`).

So a cube whose coloured face is pressed by a finger AND not facing the camera on the floor
ends as REWORK (fallback). That is by design: never accept what was not confirmed.

## 4. How to use it

Everything is in the normal pick-up command. Nothing extra to start:

```bash
source ~/venvs/lerobot/bin/activate
cd /mnt/c/Users/<utilizador>/Desktop/SII_lab_75853_73842_75712/sii_rl
python real/executar_pick.py --port /dev/ttyACM0
```

Before running:
1. Pink card in place, **nothing on it except the cube** (no paper, no tools, no hands): on
   26/11 a clamp lying on the card (light-grey metal bar = "white" for the camera) gave
   false cube detections.
2. Camera not moved since the last `python real/camara.py --camera /dev/video0 --fixar-cartolina`.
   If it moved (or the card moved), run that command again with the card empty.
3. Cube in the pick zone (the 10 cm of the card farthest from the robot), arm folded.

Useful options:

| Option | What it does |
|---|---|
| `--inspecionar-sempre` | do the inspection views even if the floor check already decided (to test the views) |
| `--sem-inspecao` | no colour check at all (pick-up only) |
| `--vmax-inspecao 0.35` | speed of the inspection movements, rad/s (0.35 = 20 deg/s) |
| `--cubo X Y` | give the cube position measured with a ruler (cm) instead of the camera; the colour check still uses the camera |

## 4b. Live video in the browser

`executar_pick.py` serves the camera with overlays while it runs. Open in the Windows
browser: **http://localhost:8090** (disable with `--sem-video`, other port with
`--porta-video N`). Without the robot: `python real/video_ao_vivo.py --camera /dev/video0`.

| Overlay | Meaning |
|---|---|
| cyan outline | the pink card (saved corners) |
| magenta cross | the cube found by the camera |
| yellow / green circle | where the program thinks the cube is: on the table / HELD |
| coloured square + "live colour" | the colour check on the current frame: green = OK, red = REWORK, grey = no colour |
| top lines | phase, time, grasp state, grasps rejected by the camera |
| large text at the bottom | the final decision |

The video runs in its own thread at ~8 frames/s and never slows the 50 Hz control loop;
only one program can use the camera at a time.

## 5. What you get

In the terminal:
```
QUALITY GATE (floor): UNKNOWN (status INSUFFICIENT_EVIDENCE, colour None) | image ...
...
Inspection view 1/5: lado 3 (wrist roll +45 deg)
  -> REWORK (status NOK, colour green) | gate_<time>_1_view.png
...
==> QUALITY GATE DECISION: REWORK  (decided at: inspection: lado 3 ...)
Quality gate log: logs_real/gate_<time>.json
```

In `logs_real/`:
* `gate_<time>_0_floor.png`, `gate_<time>_<n>_view.png`: the image of each check, with the
  search zone drawn (green = OK, red = REWORK, yellow = undecided), the colour ratios, and a
  cross where the held cube was predicted;
* `gate_<time>.json`: floor result, every inspection view, final decision and where it was
  made — use these files for the evaluation (OK/REWORK accuracy, FAR/FRR).

## 5b. Missed grasps (the gripper closes but does not hold the cube)

The TPU fingers close fully with or without the cube, so the motor cannot tell. Two checks:
1. **During the pick-up** (`controlo.CubeEstimator`): after the arm lifts, every camera
   detection is compared with where the HELD cube must appear. If the camera keeps seeing a
   cube on the table near where it was grasped (3 detections that agree within 2.5 cm),
   the grasp is rejected and the policy grasps again ("Agarrares rejeitados pela câmara").
2. **At the inspection**: if no white cube is found where the held cube must be, the result
   is **PICK FAILED**, not REWORK.
Replayed on the 6 real runs of 26/11 (cube held in all): no false rejection; a simulated
missed grasp is rejected 1-2 s after the lift.

## 5c. Sorting into the bins (`--largada`)

After the decision the cube can go into the matching bin. The cycle is modular: the pick-up
is always the RL policy; the drop has a switch:

* `--largada nenhuma` (default): stop holding the cube, as before.
* `--largada programada`: no RL. Back to the pose where the pick ended, over the bin with
  the fingers down, down to the drop point, open, back up (inverse kinematics).
* `--largada rl`: the v8 policy carries the cube from the inspection point to the drop
  point; the script opens the gripper once the cube stays within 1 cm for 0.5 s.

How the bins are found: by their **black matte tape marks**, ~2 cm high, on the bin's front
wall (the one farthest from the robot, facing the camera): **REWORK = one ~8 cm strip**,
**OK = two ~3 cm strips with a ~2 cm gap**. The bins always stand inside the pink side
sheets, and the tape is only searched there. A strip must be a band of the right height,
along the wall, surrounded by white wall; cables, tools and shadows are rejected. The bin
centre is the mark centre moved half a bin away from the camera, so only the bin size is set
once (`python real/contentores.py --tamanho 12.5 4.4`); no positions are measured.
Fail-safe: exactly one REWORK mark and one OK mark, in the same place in at least 3 of 5
frames, inside the side sheets, found again right before the drop in the same place;
otherwise the arm keeps holding the cube. `python real/contentores.py` shows the result on
a photo (`logs_real/ultimos_contentores.png`).

## 6. If it goes wrong

| Symptom (status) | Meaning | Fix |
|---|---|---|
| `CUBE_NOT_ISOLATED` | something white touches the cube inside the zone | clear the card (paper, cables, hands); check the zone drawn in the image |
| `INSUFFICIENT_EVIDENCE` with the colour clearly visible | colour outside the HSV ranges, or the cube not inside the zone | look at the image; read the colour's H S V with `color_detection/live_test.py`; adjust the ranges in `color_detection/config.json` |
| cross far from the cube in inspection images | the camera model is approximate (focal length estimated from the card) | the zone re-centres on the white cube within 2 cube sizes; if not enough, calibrate the lens with `color_detection/calibration/calibrate_lens.py` |
| "Board corners not saved" / image size mismatch | camera resolution changed | `python real/camara.py --camera /dev/video0 --fixar-cartolina` |

## 7. Files

| File | Role |
|---|---|
| `color_detection/` | the detector and decision rules (separate package, with its own README and tests) |
| `real/qualidade.py` | uses the `QualityGate` with automatic search zones |
| `real/inspecao.py` | camera model in the robot frame + the arm poses of the inspection views (`python real/inspecao.py` prints them) |
| `real/executar_pick.py` | runs the whole cycle: floor check → pick → inspection → decision |
| `real/camara.py` | camera (1280×720), card corners, cube position on the card |
| `real/contentores.py` | finds the OK/REWORK bins from their tape marks, drop point, reach check |

## 8. Tested so far (24/11/2026)

* The `color_detection` tests in the robot environment: 30/30, 13/13, 28/28.
* Real camera frame, white cube with no colour visible → UNKNOWN (correct).
* Same frame with a painted square on the top face: green → REWORK, red → OK, blue → REWORK.
* The inspection views and the whole program run against a simulated arm.
* **Real robot, green cube (24/11/2026, `logs_real/gate_20261124_164544.json`)**: floor check
  UNKNOWN (green face hidden) → RL pick-up → side views 1-3 UNKNOWN → fingertip view
  **green 42 % → REWORK**. Full cycle correct.
  In the side views the fingers and wrist hide much of the cube (~500-2400 white pixels vs
  ~3300 in the fingertip view): the fingertip view is the most informative.
* 26/11/2026: green face toward the robot / to the robot's right: not seen with the old
  views (fallback REWORK) → tilted views implemented; to be tested on the robot.
* The wrist roll motor can only reach +88 deg (its zero is at 3056 ticks): goals are clamped
  to each motor's range (`so101_real.reachable_range`) and the views stay inside it.
