"""Check that color_detection works as a stand-alone, plug-and-play package.

The folder is copied into an empty temporary project and imported from there
(`from color_detection import QualityGate`), exactly as a teammate would do
after copying the folder into their own code. Nothing outside the folder is used.

Usage (from anywhere, environment active):
    python color_detection/tests/test_package.py
Needs only numpy + opencv-python (MuJoCo is NOT needed).
"""
import os
import shutil
import sys
import tempfile

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)            # .../color_detection
FRAMES = os.path.join(HERE, "sim_frames")


def check(name, got, expected, results):
    ok = got == expected
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:46s} got={got!s:28s} expected={expected!s}")


def main():
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        # Fresh "teammate project": only the color_detection folder, no tests, no repo.
        shutil.copytree(PKG, os.path.join(tmp, "color_detection"),
                        ignore=shutil.ignore_patterns("tests", "__pycache__"))
        sys.path.insert(0, tmp)
        from color_detection import QualityGate, run_cycle, SimCamera  # noqa: F401
        import color_detection
        print(f"package imported from: {os.path.dirname(color_detection.__file__)}")

        gate = QualityGate()

        def rgb(name):
            return cv2.cvtColor(cv2.imread(os.path.join(FRAMES, name)), cv2.COLOR_BGR2RGB)

        print("\nFloor check (cube on the table)")
        for f, exp in [("floor_red.png", "OK"), ("floor_green.png", "REWORK"),
                       ("floor_blue.png", "REWORK"), ("floor_white.png", "UNKNOWN")]:
            check(f, gate.check_floor(rgb(f))["decision"], exp, results)
        check("floor_white.png face_visible", gate.check_floor(rgb("floor_white.png"))["face_visible"],
              False, results)

        print("\nInspection check (cube shown to the camera)")
        for f, exp in [("insp_red.png", "OK"), ("insp_green.png", "REWORK"), ("insp_blue.png", "REWORK")]:
            check(f, gate.check_inspection(rgb(f))["decision"], exp, results)
        r = gate.check_inspection(rgb("insp_white_redcube.png"))
        check("insp hidden face, final -> REWORK", (r["decision"], r["fallback"]), ("REWORK", True), results)
        r = gate.check_inspection(rgb("insp_white_redcube.png"), final=False)
        check("insp hidden face, final=False -> UNKNOWN", (r["decision"], r["fallback"]), ("UNKNOWN", False), results)

        print("\nInput formats")
        bgr = cv2.imread(os.path.join(FRAMES, "floor_red.png"))
        check("BGR frame with bgr=True", gate.check_floor(bgr, bgr=True)["decision"], "OK", results)
        check("BGR frame passed as RGB (mistake)", gate.check_floor(bgr)["color"], "blue", results)

        print("\nFull sequence with fake robot motions")
        frames = iter([rgb("floor_white.png"), rgb("insp_green.png")])
        calls = []
        actions = {"grasp_and_lift": lambda: calls.append("grasp") or True,
                   "reorient": lambda: calls.append("reorient") or True,
                   "sort": lambda b: calls.append(f"sort:{b}") or True}
        log = gate.run_cycle(lambda: next(frames), actions)
        check("hidden face -> reorient -> green", (calls, log["branch"], log["decided_at"]),
              (["grasp", "reorient", "sort:REWORK"], "REWORK", "inspection"), results)

    print(f"\n{sum(results)}/{len(results)} passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
