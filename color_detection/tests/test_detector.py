"""Run all checks of the color detector and print PASS/FAIL for each.

Usage (from the SII or color_detection folder, with the environment active):
    python tests/test_detector.py            # run the tests
    python tests/test_detector.py --debug    # also save overlay images in tests/debug/<set>/

Part 1: synthetic scenes -> classify_color
Part 2: real images -> detect (isolation + classification), two sets with the SAME config:
        tests/sim_frames/  MuJoCo renderer frames 640x480 (main set, what the system sees)
        tests/images/      João's screenshots ~1370x1045 (second scale, robustness check)
        Expected result is read from the file name: <zone>_<color>[_anything].<ext>
        zone: floor | insp      color: red | green | blue | white (= no color)
"""

import argparse
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)   # to import color_detector.py
sys.path.insert(0, HERE)   # to import make_synthetic.py

from color_detector import load_config, classify_color, isolate_cube, detect  # noqa: E402
from make_synthetic import make_scene  # noqa: E402

ZONE_FROM_PREFIX = {"floor": "floor", "insp": "inspection"}
EXT = (".png", ".jpg", ".jpeg")


def check(name, got, expected, results, extra=""):
    ok = got == expected
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:28s} got={str(got):24s} "
          f"expected={str(expected):24s} {extra}")


def fmt(ratios):
    return " ".join(f"{k}={v:.2f}" for k, v in ratios.items())


def synthetic_tests(cfg, results):
    print("\nPart 1 - synthetic scenes (classify_color)")
    for face, exp_color, exp_status in [
        ("red", "red", "OK"),
        ("red_wrap", "red", "OK"),
        ("green", "green", "NOK"),
        ("blue", "blue", "NOK"),
        (None, None, "INSUFFICIENT_EVIDENCE"),
    ]:
        rgb, mask = make_scene(face)
        r = classify_color(rgb, mask, cfg)
        check(f"face={face}", (r["color"], r["status"]),
              (exp_color, exp_status), results, fmt(r["ratios"]))

    # BGR passed by mistake: red must turn into blue (documents the risk).
    rgb, mask = make_scene("red")
    r = classify_color(rgb[..., ::-1].copy(), mask, cfg)
    check("BGR mistake (red->blue)", r["color"], "blue", results)

    # Cube too small.
    rgb, _ = make_scene("red")
    tiny = np.zeros(rgb.shape[:2], np.uint8)
    tiny[100:105, 140:145] = 255
    check("tiny cube", classify_color(rgb, tiny, cfg)["status"],
          "INSUFFICIENT_EVIDENCE", results)

    # No isolation (mask = whole image): the blue floor wins -> wrong answer.
    full = np.full(rgb.shape[:2], 255, np.uint8)
    check("no isolation (red->NOK)", classify_color(rgb, full, cfg)["status"],
          "NOK", results)

    # Whole zone white (cube merged with a white/light background): the size
    # check must refuse to decide, in both zones.
    white = np.full((480, 640, 3), 235, np.uint8)
    white[200:260, 300:360] = (220, 30, 30)   # a red patch inside
    for zone in ("floor", "inspection"):
        check(f"all white ({zone})", detect(white, zone, cfg)["status"],
              "CUBE_NOT_ISOLATED", results)


IMAGE_SETS = [
    ("sim_frames", "MuJoCo renderer frames 640x480 (main set)"),
    ("images", "screenshots ~1370x1045 (second scale)"),
]


def real_image_tests(cfg, results, debug):
    for folder, label in IMAGE_SETS:
        image_set_tests(cfg, results, debug, folder, label)


def image_set_tests(cfg, results, debug, folder, label):
    img_dir = os.path.join(HERE, folder)
    if not os.path.isdir(img_dir):
        print(f"\nPart 2 - tests/{folder}/ not found, skipped")
        return
    files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(EXT))
    print(f"\nPart 2 - tests/{folder}/: {label} ({len(files)} files, detect)")
    if debug:
        dbg_dir = os.path.join(HERE, "debug", folder)
        os.makedirs(dbg_dir, exist_ok=True)

    for f in files:
        stem = os.path.splitext(f)[0]
        try:
            prefix, color = stem.split("_")[:2]
            zone = ZONE_FROM_PREFIX[prefix]
        except (ValueError, KeyError):
            print(f"  [SKIP] {f}: name must be <floor|insp>_<color>[_anything]")
            continue

        bgr = cv2.imread(os.path.join(img_dir, f))
        if bgr is None:
            print(f"  [SKIP] {f}: cannot be read")
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)   # imread gives BGR

        r = detect(rgb, zone, cfg)
        if color == "white":
            expected = (None, "INSUFFICIENT_EVIDENCE")
        else:
            expected = (color, "OK" if color in cfg["ok_colors"] else "NOK")
        check(stem, (r["color"], r["status"]), expected, results,
              f"cube_px={r['cube_pixels']} {fmt(r['ratios'])}")

        if debug:
            save_overlay(bgr, rgb, zone, cfg, os.path.join(dbg_dir, stem + ".png"))


def save_overlay(bgr, rgb, zone, cfg, path):
    """Yellow = search zone, magenta = cube mask found."""
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = cfg["zones"][zone]["roi"]
    vis = bgr.copy()
    cv2.rectangle(vis, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)),
                  (0, 255, 255), 2)
    mask = isolate_cube(rgb, zone, cfg)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (255, 0, 255), 2)
    cv2.imwrite(path, vis)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", action="store_true",
                    help="save overlay images in tests/debug/<set>/")
    args = ap.parse_args()

    cfg = load_config(os.path.join(ROOT, "config.json"))
    results = []
    synthetic_tests(cfg, results)
    real_image_tests(cfg, results, args.debug)

    print(f"\n{sum(results)}/{len(results)} passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
