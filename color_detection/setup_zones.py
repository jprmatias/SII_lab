"""Session setup of the real cell: draw the search zones on the live camera image.

Run it at the start of every lab session, AFTER placing robot, bins, background card
and camera. It writes color_detection/config_real.json: ONLY the values that
differ from config.json (the two zones and the two parameters that depend on
the cube size in the image). Everything else (colors, thresholds) stays in
config.json. Use it with:

    gate = QualityGate(overrides_path="color_detection/config_real.json")

Usage (from the repository folder, environment active):
    python color_detection/setup_zones.py --camera 1
    python color_detection/setup_zones.py --list        # which cameras open

Keys (click on the video window first):
    f      EMPTY card: freeze the image and draw the FLOOR zone (then ENTER).
           The zone must lie entirely on the background card and contain every
           position the cube can have. A check warns if it contains white
           (light table, other objects) or face colors (red: w must then be
           pressed twice to save); the card color (median H S V) is printed.
    c      cube (the real one) on the card, inside the floor zone: measure its
           size in the image -> sets the floor-zone parameters.
    i      robot in INSPECTION pose holding the cube: freeze, draw the
           INSPECTION zone around the cube (ENTER); the cube is measured on
           the same image.
    w      write config_real.json (+ session record in color_detection/sessions/)
    click  print HSV of that pixel
    q      quit (press twice if there are unsaved changes)

While zones exist, the live result of both zones is shown on the video.
config.json is never modified.
"""
import argparse
import json
import math
import os
import shutil
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from color_detector import detect, isolate_cube, load_config  # noqa: E402
from frame_source import RealCamera, list_cameras  # noqa: E402
from quality_gate import merge_config  # noqa: E402

BASE_CONFIG = os.path.join(HERE, "config.json")
DEFAULT_OUT = os.path.join(HERE, "config_real.json")
SESSIONS = os.path.join(HERE, "sessions")
WIN = "setup_zones  (f floor, c measure cube, i inspection, w save, q quit)"

# Rules that keep the behaviour of the detector the same as in simulation,
# whatever the size of the zone drawn by hand (see README):
MAX_CUBE_FACTOR = 2.0       # size check: region > 2 x measured cube -> CUBE_NOT_ISOLATED
KERNEL_PER_CUBE_SIDE = 0.06 # cleaning step = 6 % of the cube side (sim: ~0.06 in both zones)
FALLBACK_MAX_CUBE_FRAC = 0.5  # used until the cube is measured
WHITE_WARN_FRAC = 0.02      # empty card: more than 2 % "white" in the floor zone -> warning
COLOR_WARN_FRAC = 0.005     # empty card: more than 0.5 % of a face color in the floor zone -> warning
NEAR_HUE = 10               # empty card: median hue within 10 of an OK-color range -> "near" warning


# ------------------------------------------------------------------ pure logic
def zone_pixels(roi, shape):
    """roi fractions -> (X0, Y0, X1, Y1) pixels for an image of this shape."""
    h, w = shape[:2]
    x0, y0, x1, y1 = roi
    return int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)


def white_fraction(rgb, roi, config):
    """Fraction of the zone that the detector would consider "white".

    On an EMPTY background card it must be ~0: if not, the zone touches the light
    table or contains other white objects, and the cube will not be isolated.
    """
    X0, Y0, X1, Y1 = zone_pixels(roi, rgb.shape)
    hsv = cv2.cvtColor(rgb[Y0:Y1, X0:X1], cv2.COLOR_RGB2HSV)
    white = (hsv[..., 1] <= config["white"]["s_max"]) & (hsv[..., 2] >= config["white"]["v_min"])
    return float(white.mean()) if white.size else 0.0


def _hue_distance(h, lo, hi):
    """Circular distance (OpenCV hue, 0-179) from hue h to the range [lo, hi]; 0 inside."""
    if lo <= h <= hi:
        return 0
    return min(min(abs(h - b), 180 - abs(h - b)) for b in (lo, hi))


def background_check(rgb, roi, config):
    """Colors of the EMPTY background card inside the zone (tasto f).

    Returns a dict:
        median_hsv : [H, S, V] median of the zone (the color of the card)
        fractions  : {color: fraction of the zone inside that color's HSV ranges}
        critical   : True if an OK color (red) covers > COLOR_WARN_FRAC of the
                     background: background pixels at the cube edge could be
                     counted as red -> risk of a false OK
        messages   : warnings to show (empty list = background fine)
    Uses the color ranges of config.json: no new color thresholds.
    """
    X0, Y0, X1, Y1 = zone_pixels(roi, rgb.shape)
    hsv = cv2.cvtColor(rgb[Y0:Y1, X0:X1], cv2.COLOR_RGB2HSV)
    fractions = {}
    for name, ranges in config["colors"].items():
        mask = np.zeros(hsv.shape[:2], dtype=bool)
        for r in ranges:
            mask |= cv2.inRange(hsv, np.array(r["lower"]), np.array(r["upper"])) > 0
        fractions[name] = float(mask.mean()) if mask.size else 0.0
    median = [int(np.median(hsv[..., i])) for i in range(3)] if hsv.size else [0, 0, 0]
    ok_colors = config.get("ok_colors", [])
    critical, messages = False, []
    for name, frac in fractions.items():
        if frac > COLOR_WARN_FRAC:
            if name in ok_colors:
                critical = True
                messages.append(f"background {frac:.1%} {name}: risk of false OK -> use another card "
                                f"(press w twice to save anyway)")
            else:
                messages.append(f"background {frac:.1%} {name}: wrong REWORK/AMBIGUOUS possible")
    h, sat = median[0], median[1]
    for name in ok_colors:
        if fractions.get(name, 0.0) > COLOR_WARN_FRAC:
            continue
        for r in config["colors"][name]:
            d = _hue_distance(h, r["lower"][0], r["upper"][0])
            if 0 < d <= NEAR_HUE and sat >= r["lower"][1]:
                messages.append(f"background H={h} is {d} from the {name} range: "
                                f"other light may make it {name} -> a card farther from {name} is safer")
                break
    return {"median_hsv": median, "fractions": {k: round(v, 4) for k, v in fractions.items()},
            "critical": critical, "messages": messages}


def cube_params(rgb, roi, config):
    """Measure the cube inside the zone and derive the zone parameters.

    Returns (params, cube_area_px, message). params is None if no plausible
    cube is found. The measurement uses the provisional cleaning step of the
    zone; the returned parameters are then:
        max_cube_frac   = MAX_CUBE_FACTOR * cube_area / zone_area   (capped at 0.9)
        open_kernel_rel = KERNEL_PER_CUBE_SIDE * sqrt(cube_area) / zone_height
    """
    X0, Y0, X1, Y1 = zone_pixels(roi, rgb.shape)
    zone_area = (X1 - X0) * (Y1 - Y0)
    probe = merge_config(config, {"zones": {"probe": {"roi": roi, "open_kernel_rel": 0.015,
                                                        "max_cube_frac": 1.0}}})
    area = int(np.count_nonzero(isolate_cube(rgb, "probe", probe)))
    if area < config["min_cube_pixels"]:
        return None, area, "no white cube found in the zone"
    if area > 0.5 * zone_area:
        return None, area, "white region larger than half the zone: zone too tight or touching white"
    params = {"max_cube_frac": round(min(0.9, MAX_CUBE_FACTOR * area / zone_area), 4),
              "open_kernel_rel": round(KERNEL_PER_CUBE_SIDE * math.sqrt(area) / (Y1 - Y0), 4)}
    return params, area, f"cube {area} px (side ~{math.sqrt(area):.0f} px)"


def new_zone(roi, params=None):
    """Zone entry for config_real.json (fallback parameters until the cube is measured)."""
    z = {"roi": [round(v, 4) for v in roi],
         "open_kernel_rel": 0.015, "max_cube_frac": FALLBACK_MAX_CUBE_FRAC, "_cube_measured": False}
    if params:
        z.update(params)
        z["_cube_measured"] = True
    return z


# ---------------------------------------------------------------- interactive
def draw_rect(bgr, roi, color):
    X0, Y0, X1, Y1 = zone_pixels(roi, bgr.shape)
    cv2.rectangle(bgr, (X0, Y0), (X1, Y1), color, 3)


def put(vis, text, row, color=(255, 255, 255)):
    y = 45 + 42 * row
    cv2.putText(vis, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 6)
    cv2.putText(vis, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)


def select_zone(bgr):
    x, y, w, h = cv2.selectROI(WIN, bgr, showCrosshair=False)
    if w <= 0 or h <= 0:
        return None
    H, W = bgr.shape[:2]
    return [x / W, y / H, (x + w) / W, (y + h) / H]


def main():
    ap = argparse.ArgumentParser(description="Draw the search zones of the real cell")
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--list", action="store_true", help="list cameras and exit")
    ap.add_argument("--out", default=DEFAULT_OUT, help="overrides file to write (default config_real.json)")
    args = ap.parse_args()
    if args.list:
        list_cameras()
        return

    base = load_config(BASE_CONFIG)
    overrides = {"zones": {}}
    if os.path.exists(args.out):  # start from the last session, if any
        with open(args.out, "r", encoding="utf-8") as f:
            overrides = json.load(f)
        overrides.setdefault("zones", {})
        print(f"Loaded existing {os.path.basename(args.out)}: zones {list(overrides['zones'])}")
    warnings = {}
    background = None   # colors of the empty card, measured when the floor zone is drawn (f)
    unsaved = False
    quit_armed = False
    save_armed = False

    try:
        cam = RealCamera(args.camera, args.width, args.height)
    except RuntimeError as exc:
        print(f"{exc}. Try --list.")
        return

    state = {"frame": None}

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and state["frame"] is not None:
            f = state["frame"]
            sx, sy = min(max(x, 0), f.shape[1] - 1), min(max(y, 0), f.shape[0] - 1)
            b, g, r = f[sy, sx]
            hh, ss, vv = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0, 0]
            print(f"pixel ({sx},{sy})  RGB=({r},{g},{b})  HSV: H={hh} S={ss} V={vv}")

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1280, 720)
    cv2.setMouseCallback(WIN, on_mouse)

    while True:
        try:
            bgr = cam.get_bgr()
        except RuntimeError as exc:
            print(exc)
            break
        state["frame"] = bgr
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cfg = merge_config(base, overrides)
        vis = bgr.copy()
        row = 0
        for zone, color in (("floor", (0, 255, 255)), ("inspection", (255, 255, 0))):
            z = overrides["zones"].get(zone)
            if not z:
                put(vis, f"{zone}: not set (press {'f' if zone == 'floor' else 'i'})", row, (180, 180, 180))
                row += 1
                continue
            draw_rect(vis, z["roi"], color)
            mask = isolate_cube(rgb, zone, cfg)
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, (255, 0, 255), 2)
            r = detect(rgb, zone, cfg)
            ratios = " ".join(f"{k}={v:.2f}" for k, v in r["ratios"].items())
            put(vis, f"{zone}: {r['status']} {r['color']}  {ratios}", row, color)
            row += 1
            if not z.get("_cube_measured"):
                put(vis, f"  {zone}: cube NOT measured (fallback parameters)", row, (0, 0, 255))
                row += 1
            if warnings.get(zone):
                put(vis, f"  {warnings[zone]}", row, (0, 0, 255))
                row += 1
            if zone == "floor" and background is not None:
                for m in background["messages"]:
                    put(vis, f"  {m}", row, (0, 0, 255))
                    row += 1
        record = vis.copy()   # what is saved in the session record (without the "unsaved" line)
        if unsaved:
            put(vis, "unsaved changes (w = save)", row, (0, 165, 255))

        cv2.imshow(WIN, vis)
        key = cv2.waitKey(1) & 0xFF
        # 255 = no key in this frame: a double press (q q, w w) is reset only by ANOTHER key
        if key != 255 and key != ord("q"):
            quit_armed = False
        if key != 255 and key != ord("w"):
            save_armed = False

        if key == ord("f"):
            roi = select_zone(bgr)
            if roi:
                overrides["zones"]["floor"] = new_zone(roi)
                wf = white_fraction(rgb, roi, base)
                warnings["floor"] = (f"zone {wf:.0%} white: touches the table or white objects -> redraw inside the card"
                                     if wf > WHITE_WARN_FRAC else "")
                print(f"floor zone {overrides['zones']['floor']['roi']}  white fraction {wf:.1%}")
                background = background_check(rgb, roi, base)
                h, s_, v = background["median_hsv"]
                print(f"background card: H={h} S={s_} V={v}  color fractions {background['fractions']}")
                for m in background["messages"]:
                    print(f"WARNING: {m}")
                unsaved = True
        elif key == ord("c"):
            z = overrides["zones"].get("floor")
            if not z:
                print("draw the floor zone first (f)")
            else:
                params, area, msg = cube_params(rgb, z["roi"], base)
                print(f"floor: {msg}")
                if params:
                    overrides["zones"]["floor"] = new_zone(z["roi"], params)
                    print(f"floor parameters: {params}")
                    unsaved = True
                else:
                    warnings["floor"] = f"measure failed: {msg}"
        elif key == ord("i"):
            roi = select_zone(bgr)
            if roi:
                params, area, msg = cube_params(rgb, roi, base)
                overrides["zones"]["inspection"] = new_zone(roi, params)
                warnings["inspection"] = "" if params else f"measure failed: {msg}"
                print(f"inspection zone {overrides['zones']['inspection']['roi']}  {msg}  {params}")
                unsaved = True
        elif key == ord("w"):
            if background is not None and background["critical"] and not save_armed:
                print("WARNING: the background contains red (risk of false OK). "
                      "Press w again to save anyway, or redraw the zone / change the card.")
                save_armed = True
            else:
                save(args.out, overrides, base, bgr, record, args, background)
                unsaved = False
                save_armed = False
        elif key == ord("q"):
            if unsaved and not quit_armed:
                print("unsaved changes: press q again to quit without saving, w to save")
                quit_armed = True
            else:
                break

    cam.close()
    cv2.destroyAllWindows()


def save(out_path, overrides, base, bgr, vis, args, background=None):
    stamp = time.strftime("%Y%m%d_%H%M%S")
    h, w = bgr.shape[:2]
    overrides["_meta"] = {"written_by": "setup_zones.py", "date": stamp, "camera_index": args.camera,
                          "resolution": [w, h],
                          "note": "Only values that differ from config.json. Redo at every session "
                                  "or whenever the camera, background card or robot inspection pose moves."}
    if background is not None:   # color of the card, measured on the empty floor zone (f)
        overrides["_meta"]["background"] = {k: background[k] for k in ("median_hsv", "fractions", "messages")}
    if os.path.exists(out_path):
        shutil.copy2(out_path, out_path + ".bak")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(overrides, f, indent=2)
    sess = os.path.join(SESSIONS, stamp)
    os.makedirs(sess, exist_ok=True)
    cv2.imwrite(os.path.join(sess, "setup.png"), bgr)
    cv2.imwrite(os.path.join(sess, "setup_zones.png"), vis)
    with open(os.path.join(sess, "effective_config.json"), "w", encoding="utf-8") as f:
        json.dump(merge_config(base, overrides), f, indent=2)
    shutil.copy2(out_path, os.path.join(sess, os.path.basename(out_path)))
    print(f"saved {out_path} and session record {sess}")


if __name__ == "__main__":
    main()
