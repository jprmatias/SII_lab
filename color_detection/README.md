# Color detection — SII Lab 1, Scenario B

Decides from one camera image whether a cube passes the quality gate: red face = OK, green/blue face = NOK (→ Rework).
The decision uses the image only, never the ground truth of a simulator.

**What the scene must look like:** a **white** cube with one colored square on one face, surrounded by a **white border**; around the cube, inside the search zone, a **matte background that is clearly not white and not red/green/blue** (the cube is found as "the white object"). The cell uses a **pink/fuchsia card**: its hue must stay outside the red range (H 0–8 and 170–179; `setup_zones.py` measures the card and warns, see *Real cell: session setup*); a purple-ish pink is safer than a red-ish one. Nothing else white or red/green/blue inside the zone.

## Use it in your project (plug and play)

1. Copy the `color_detection/` folder into your project. Do not edit the `.py` files: everything tunable is in `config.json` (see *Parameters*). Needed: the `.py` files + `config.json`. Optional: `tests/` (~25 MB of test images), `calibration/`, `sessions/`.
   **Where:** Python finds it automatically only if it is in the **same folder as the script you run** (`python my_script.py`). If your script is in a subfolder (e.g. `project/sim/run.py` and the package in `project/color_detection/`), add these lines at the top of the script, before the import:
   ```python
   import sys
   from pathlib import Path
   sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # folder that CONTAINS color_detection/
   ```
   (`parents[1]` = one level up from the script; `parents[2]` = two levels up, and so on.) Without this you get `ModuleNotFoundError: No module named 'color_detection'`.
2. Install: `pip install numpy opencv-python` (MuJoCo only if you use `SimCamera`).
3. Check it works: `python color_detection/tests/test_package.py` (run in this repository: it copies the folder alone into an empty project and imports it from there).
4. Integrating in the real cell: go through the *Integration checklist* below (five points to find in your code).

```python
from color_detection import QualityGate

gate = QualityGate()                    # loads color_detection/config.json (simulation)
# real cell: config.json + the session zones drawn with setup_zones.py
import os, color_detection
gate = QualityGate(overrides_path=os.path.join(os.path.dirname(color_detection.__file__), "config_real.json"))
# (a plain "color_detection/config_real.json" works only if you run from the folder that contains color_detection/)

r = gate.check_floor(rgb)               # cube on the table, before the grasp
r = gate.check_inspection(rgb)          # cube shown to the camera after reorientation

r["decision"]       # "OK" | "REWORK" | "UNKNOWN"
r["face_visible"]   # True if one valid face color was seen
r["color"]          # "red" | "green" | "blue" | None
r["status"]         # detector status, for logs: OK, NOK, INSUFFICIENT_EVIDENCE, AMBIGUOUS, CUBE_NOT_ISOLATED
r["fallback"]       # True if REWORK only because nothing valid was seen at the final inspection
```

| Result | Floor check | Inspection check |
|---|---|---|
| red face | `OK` | `OK` |
| green / blue face | `REWORK` | `REWORK` |
| no valid color (face hidden, unclear, cube not isolated) | `UNKNOWN` → reorient and inspect | `REWORK` (never accept what was not confirmed). With `final=False` → `UNKNOWN` (e.g. RL that may try another reorientation) |

**Images:** H × W × 3 uint8, **RGB** (MuJoCo renderer is RGB). Frames read with OpenCV (`cv2.imread`, `VideoCapture`) are BGR: pass `bgr=True`.

**Baseline (your own robot code):**
```python
r = gate.check_floor(camera.get_frame())
if r["decision"] == "UNKNOWN":          # face not visible from above
    grasp_and_lift(); reorient()
    r = gate.check_inspection(camera.get_frame())
else:
    grasp_and_lift()
place_in_bin(r["decision"])             # "OK" or "REWORK"
```
Or let the package run the whole sequence with your motions:
```python
log = gate.run_cycle(camera.get_frame, {
    "grasp_and_lift": my_grasp,          # each returns True to continue, False to stop
    "reorient": my_reorient,
    "sort": my_place,                    # my_place(branch), branch = "OK" | "REWORK"
})
```
`log["branch"]` = bin used; `log["decided_at"]` = `floor` / `inspection` / `fallback` (no valid color → Rework); `log["status"]` = `sorted`, `unresolved_to_rework` or `stopped_during_grasp` / `_reorient` / `_sort` (a motion returned False); `log["floor"]`, `log["inspection"]` = detector results of the two checks. Optional `on_frame=f`: `f(stage, frame)` is called with every image used (e.g. to save it).

**RL:** the policy moves the robot, the gate judges the image: final sorting decision from `check_floor` / `check_inspection`; optionally `gate.check_inspection(frame, final=False)["face_visible"]` as a signal that the colored face is shown to the camera.

The vision never moves the robot: your code does. In the first example the order of the steps is in your code; with `run_cycle` the order is in this package, which calls the motion functions you pass to it. `QualityGate(..., verbose=False)` silences the one-line message printed when an overrides file is loaded.

**Cameras** (both give RGB frames with `get_frame()`):
```python
from color_detection import SimCamera, RealCamera, list_cameras
camera = SimCamera(model, data, camera="inspection_camera")   # MuJoCo, 640x480
camera = RealCamera(1)            # USB stand camera, 1920x1080 (Windows/macOS/Linux); list_cameras() to find the index
```
Use `RealCamera` only if your program does not already open the camera itself (see *Integration checklist*).

## Updating the folder

- **Replace:** the `.py` files, `README.md`, `tests/`, `calibration/`.
- **Do not overwrite:** `config_real.json` and `sessions/` (zones and records of *your* lab sessions).
- **`config.json`:** replace it if you did not change it. If you changed a threshold, report it to whoever maintains the folder, so the change goes into the shared version, not only into your copy.
- `setup_zones.py` is run by one person, on the computer connected to the robot camera: its `config_real.json` is the valid one.
- If something in the gate does not work, do not edit the code in your copy: report it, and the fix comes in the shared version.

## Integration checklist

Find these five points in your code; each has one rule.

| In your code, find… | Rule |
|---|---|
| **who opens the camera** | Your script opens it and passes frames to the gate. Do not create `RealCamera` in the same program: a USB camera can be opened by one program at a time (close your script while running `setup_zones.py` / `live_test.py`). **On Windows** open it as `setup_zones.py` does, `cv2.VideoCapture(index, cv2.CAP_DSHOW)`: with the default backend the same index can be another camera, or give different exposure and colors than the frames used for the setup (macOS/Linux: default backend is fine). |
| **the format of your frames** | OpenCV (`cv2.VideoCapture`, `cv2.imread`) gives **BGR** → `check_floor(frame, bgr=True)`, `check_inspection(frame, bgr=True)`. `run_cycle` has no `bgr` option: its `get_frame` must return **RGB** (`cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)`). Wrong format swaps red and blue: a blue cube would be accepted. |
| **when the cube lies still on the card, arm away from it** | Call `check_floor` there, before the pick-up starts. |
| **when the cube is held in the inspection pose** | Call `check_inspection` there. It must be the same pose used when drawing the inspection zone with `setup_zones.py`. With `run_cycle`, your `reorient` function must end in that pose (the frame is taken right after it). |
| **the capture resolution** | Same as in `setup_zones.py` (default 1920×1080), or run `setup_zones.py --width W --height H` with yours. Zones are fractions of the image: a different aspect ratio moves them. |

After the robot stops, use a **fresh frame**: OpenCV may return frames buffered while the arm was still moving (read a few frames and keep the last one).

Example for the SO-101 cell (pick-up by an RL policy, the rest by the baseline motions):
```python
import os
import color_detection
from color_detection import QualityGate

gate = QualityGate(overrides_path=os.path.join(os.path.dirname(color_detection.__file__), "config_real.json"))

r = gate.check_floor(read_frame(), bgr=True)          # cube on the card, arm away
run_pickup_policy()                                   # RL grasp and lift
if r["decision"] == "UNKNOWN":                        # colored face not visible from above
    move_to_inspection_pose()                         # baseline, same pose as in setup_zones.py
    r = gate.check_inspection(read_frame(), bgr=True)
place_in_bin(r["decision"])                           # "OK" or "REWORK"
```
`read_frame`, `run_pickup_policy`, `move_to_inspection_pose`, `place_in_bin` are your functions. `config_real.json` is created in the lab by `setup_zones.py` (see *Real cell: session setup*).

## Real cell: session setup (every lab session)

The search zones of `config.json` fit the simulated camera only. In the lab the zones are drawn on the live image at the start of each session, after placing robot, bins, background card and camera:

```
python color_detection/setup_zones.py --camera 1
```

| Key | Scene | What happens |
|---|---|---|
| `f` | **empty** background card | draw the floor zone (ENTER). It must lie entirely on the card and contain every position the cube can have. Warnings: > 2 % of it looks white (table, objects); > 0.5 % red / green / blue; card hue within 10 of the red range. The card color (median H S V) is printed. **Red on the card** (risk of false OK): `w` must be pressed twice to save |
| `c` | real cube on the card, in the zone | measures the cube in the image and sets the floor-zone parameters |
| `i` | robot in inspection pose holding the cube | draw the inspection zone around the cube; the cube is measured on the same image |
| `w` | — | writes `config_real.json` (previous one kept as `.bak`) and a session record in `sessions/<date_time>/` (clean frame, frame with zones, effective full config, card color) |
| `q` | — | quit (twice if unsaved) |

The live result of both zones is shown on the video while you work.

Draw **both** zones: a zone missing from `config_real.json` keeps its simulation position (wrong for the real camera, always UNKNOWN/REWORK); `QualityGate` prints a WARNING for it when it loads the file.

`config_real.json` contains **only the values that differ from `config.json`** (zones + `open_kernel_rel` + `max_cube_frac`); colors and thresholds stay in `config.json` (one place only). The two parameters are derived from the measured cube so the detector behaves as in simulation whatever the size of the drawn zone: `max_cube_frac` = 2 × cube area / zone area, `open_kernel_rel` = 6 % of the cube side. Until the cube is measured, fallback values are used (shown in red).

Redo the setup whenever camera, card or robot inspection pose move. Not covered by the zones: cube position in millimetres (needs camera calibration), inspection poses that change at every cycle (zone would need joint angles), HSV re-tuning on the real filaments.

## If you always get UNKNOWN / REWORK

Almost always the **search zone does not contain the cube** (different camera position, cube position or inspection pose than the ones `config.json` was tuned for), or the zone contains other white things.

1. Look at `r["status"]`: `INSUFFICIENT_EVIDENCE` with `cube_pixels` ≈ 0 → no white cube found in the zone; `CUBE_NOT_ISOLATED` → the white region is too big (the zone touches a light table or other white objects).
2. See the zone on your images: save one frame per situation (cube on the floor, cube in inspection) and draw the zone, e.g. with `cv2.rectangle` using `config["zones"][name]["roi"]` × image size; or run `python color_detection/live_test.py` (real camera, draw a zone with the mouse and see the result live).
3. Fix: change `roi` in `config.json` (fractions `[x0, y0, x1, y1]` of width/height) so that it contains the cube **with a margin** and only background card around it; with a real camera, `setup_zones.py` draws the zones and writes them for you.
4. Colors read wrong: `red` seen as `blue` → the image is BGR, pass `bgr=True`. A color not recognized → click on it in `live_test.py` to read its H S V and compare with `colors` in `config.json`.

## Parameters (`config.json`)

OpenCV HSV scale: **H 0–179**, S 0–255, V 0–255. Keys starting with `_` are notes, ignored.

| Key | Meaning | When to change it |
|---|---|---|
| `colors` | HSV ranges per color (`lower`, `upper`); a color can have several ranges (red wraps around H = 0/179) | a real color falls outside its range (read it with `live_test.py`). Keep gaps between colors: a pixel in no range counts for no color |
| `ok_colors` | colors that mean OK (default `["red"]`); all other colors → NOK | to change the accepted color |
| `min_color_ratio` | a color counts if it covers at least this fraction of the cube (default 0.10); two colors above it → `AMBIGUOUS` | colored face very small or partly hidden (lower), noise counted as color (raise) |
| `min_cube_pixels` | minimum size of the cube in pixels, below → `INSUFFICIENT_EVIDENCE` | very low resolution / very far camera |
| `white.s_max`, `white.v_min` | what counts as the white cube: saturation ≤ `s_max` and brightness ≥ `v_min` | cube too dark in the image (lower `v_min`), background taken as white (lower `s_max` / raise `v_min`, or use a more saturated or darker background) |
| `min_compactness` | white regions narrower than this width/height ratio are ignored (thin lines, edges) | rarely |
| `interior_erode_rel` | colors are counted only in the inner part of the cube (mask shrunk by this fraction of the cube size) | rarely |
| `zones.<name>.roi` | search zone `[x0, y0, x1, y1]`, fractions of image width/height (any resolution) | **whenever camera, cube position or inspection pose change** |
| `zones.<name>.open_kernel_rel` | cleaning step that removes thin structures, as a fraction of the zone height | when the zone size changes a lot relative to the cube (`setup_zones.py` computes it from the measured cube) |
| `zones.<name>.max_cube_frac` | white region larger than this fraction of the zone → `CUBE_NOT_ISOLATED` (cube merged with the background) | same as above (≈ 2 × cube area / zone area) |

New zone names can be added (`"zones": {"my_zone": {...}}`) and used with `gate.check(image, "my_zone")`. `config_real.json` (optional) contains only the values that differ from `config.json` and is applied on top of it (`QualityGate(overrides_path=...)`).

## Camera calibration (optional)

**Not needed for the color decision.** Only needed to convert pixels into millimetres in the robot frame (e.g. cube position on the table); not needed for the color decision.

| Tool | What | When | Output |
|---|---|---|---|
| `calibration/calibrate_lens.py` | lens (focal length, centre, distortion) from 15–20 views of a printed checkerboard; live coverage/tilt guidance; `--from-folder` recomputes from saved views | once per camera | `calibration/camera_lens.json`, views in `calibration/lens_views/` |
| `calibration/calibrate_camera_pose.py` | camera position from one view of the board flat on the table + tape measure of two board corners from the robot base (distance checked) | every time the camera moves | `calibration/camera_pose.json` (`T_robot_camera`), frame in `calibration/pose_views/` |

`calibrate_camera_pose.pixel_to_plane(u, v, K, dist, T_robot_camera, z_mm)` converts a pixel to (x, y) mm on a horizontal plane (`z_mm = 0` table, `25` top face of the cube). Tested on synthetic images with a known lens and camera (`tests/test_calibration.py`): with the estimated lens the error is ~0.2 mm; the real error is dominated by the tape measurements (±2 mm → ~±2 mm).

## Files
- `quality_gate.py` — `QualityGate`: the entry point described above; `merge_config()` applies `config_real.json` on top of `config.json`.
- `setup_zones.py` — session setup of the real cell (draw zones, measure cube, write `config_real.json`).
- `calibration/` — camera calibration tools (lens, camera position) and their results.
- `__init__.py` — makes the folder an importable package.
- `color_detector.py` — `detect(rgb, zone, config)`: isolates the cube (white body, inside a search zone), checks its size, then classifies the color in the inner part of the cube. Returns color + status (`OK` / `NOK` / `INSUFFICIENT_EVIDENCE` / `AMBIGUOUS` / `CUBE_NOT_ISOLATED`).
- `inspection_logic.py` — decision sequence, independent of MuJoCo: floor check → (reorient → inspection check) → sort. If there is still no valid color, the cube goes to **Rework** (status `unresolved_to_rework`, never accepted, counted apart from FAR/FRR).
- `frame_source.py` — image sources with the same `get_frame()` (RGB): `SimCamera` (MuJoCo, 640×480, `inspection_camera`), `RealCamera` (USB camera through OpenCV, right backend per OS), `list_cameras()`.
- `config.json` — all thresholds and search zones (simulation values). Never modified by the scripts.
- `config_real.json` — written by `setup_zones.py`: only the real-cell differences (zones). `sessions/` — one record per setup.
- `live_test.py` — live test with a real USB camera: draw the search zone with the mouse, see the result on the video, save raw frames (`s`). `python color_detection/live_test.py --camera 1` (`--list` to find the camera).
- `tests/` — `python color_detection/tests/test_detector.py [--debug]` (30 checks: synthetic + sim frames 640×480 + screenshots ~1370×1045); `python color_detection/tests/test_package.py` (13 checks: the folder copied alone into an empty project, imported as a package, no MuJoCo needed); `python color_detection/tests/test_setup_zones.py` (28 checks on real camera frames and synthetic cards: white check, background card colors, missing zones, cube measurement, detection with drawn zones, overrides); `python color_detection/tests/test_calibration.py` (27 checks on synthetic images with a known lens and camera pose: lens recovered, held-out views, camera position, pixel → mm, mistakes refused).

## Requirements
`numpy`, `opencv-python` (tested with Python 3.13/3.14, OpenCV 5.0). `mujoco` only for `SimCamera`. Input images RGB, or BGR with `bgr=True`.

## Known limits
- **Search zones** of `config.json` are valid only for the simulated camera, nominal cube start position and fixed `REORIENT` pose. Real cell: drawn every session with `setup_zones.py`.
- Relies on the **white border** around the colored face (sim: 20 mm color on 25 mm face). The real cube must keep a white border.
- Unresolved inspection → Rework: a cube is never accepted without a confirmed red face.
- Two protections against the cube merging with white things around it: (1) **size check** — isolated region larger than `max_cube_frac` of the zone → `CUBE_NOT_ISOLATED`, no decision; (2) **interior only** — colors are counted after shrinking the cube mask (`interior_erode_rel` × cube size), so thin background slivers at the edge do not count.
- Isolation relies on the cube being the only large white thing in the zone: a light table looks "white" to the camera, so a **matte, non-white background card** under the cube is needed and the search zone must lie entirely on it.

## Project context (SO-101 cell, this repository)
- In this repository the package is used by `../sii_lab1/run_baseline.py` (MuJoCo baseline, uses `run_cycle`). Lab procedure: `../LAB_CHECKLIST.md`; status and decisions: `../STATUS.md`.
- To do: HSV check on the final cube materials and on the background card.
