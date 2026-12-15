"""Check the session-setup logic (setup_zones.py) and the config overrides,
on the REAL camera frames of 10/11 (tests/live/). No camera, no MuJoCo needed.

Usage: python color_detection/tests/test_setup_zones.py

The test object of 10/11 is a white box (same filament as the future cube)
with colored toy cubes inside: here the "cube" measured by setup_zones is the
box. What is tested is the mechanism, not the final thresholds.
"""
import json
import os
import sys
import tempfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import setup_zones as sz  # noqa: E402
from color_detector import detect, load_config  # noqa: E402
from quality_gate import QualityGate, merge_config  # noqa: E402

LIVE = os.path.join(HERE, "live")
INSIDE_MAT = [570 / 1920, 517 / 1080, 1039 / 1920, 885 / 1080]   # floor zone fully on the mat
OVER_TABLE = [0.20, 0.40, 0.65, 0.95]                            # zone larger than the mat


def rgb(name):
    return cv2.cvtColor(cv2.imread(os.path.join(LIVE, f"live_20261110_{name}.png")), cv2.COLOR_BGR2RGB)


def check(name, ok, detail, results):
    results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:52s} {detail}")


def main():
    base = load_config(os.path.join(ROOT, "config.json"))
    base_copy = json.dumps(base, sort_keys=True)
    results = []

    print("\nWhite check on the EMPTY mat (tasto f)")
    wf = sz.white_fraction(rgb("125704"), INSIDE_MAT, base)
    check("zone inside the mat -> no warning", wf <= sz.WHITE_WARN_FRAC, f"white={wf:.2%}", results)
    wf = sz.white_fraction(rgb("125704"), OVER_TABLE, base)
    check("zone over the table -> warning", wf > sz.WHITE_WARN_FRAC, f"white={wf:.2%}", results)

    print("\nBackground card colors on the EMPTY zone (tasto f)")
    def card(h, s_=180, v=170):   # uniform synthetic card of hue h (OpenCV scale)
        hsv = np.full((300, 400, 3), (h, s_, v), dtype=np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    whole = [0.0, 0.0, 1.0, 1.0]
    bg = sz.background_check(card(150), whole, base)
    check("purple-pink card H150 -> no warning", not bg["messages"] and not bg["critical"],
          f"median={bg['median_hsv']} {bg['fractions']}", results)
    bg = sz.background_check(card(174), whole, base)
    check("red-ish card H174 -> red warning, w twice", bg["critical"] and bg["fractions"]["red"] > 0.9,
          f"red={bg['fractions']['red']:.2f} {bg['messages']}", results)
    bg = sz.background_check(card(165), whole, base)
    check("card H165 -> 'near red' warning only", not bg["critical"] and len(bg["messages"]) == 1
          and "from the red range" in bg["messages"][0], f"{bg['messages']}", results)
    bg = sz.background_check(card(165, s_=60), whole, base)
    check("card H165 low saturation -> no warning", not bg["messages"], f"{bg['messages']}", results)
    bg = sz.background_check(card(60), whole, base)
    check("green card -> warning, not critical", not bg["critical"] and len(bg["messages"]) == 1,
          f"{bg['messages']}", results)
    bg = sz.background_check(rgb("125704"), INSIDE_MAT, base)
    # The black mat of 10/11 is dark blue for the camera (median H~118 S~71 V~53): part of it
    # falls in the blue range -> blue warning, never critical (blue cannot give a false OK).
    check("real black mat of 10/11 -> not critical (blue note)", not bg["critical"]
          and bg["fractions"]["red"] == 0.0, f"median={bg['median_hsv']} {bg['fractions']}", results)

    print("\nCube measurement (tasto c)")
    params, area, msg = sz.cube_params(rgb("125741"), INSIDE_MAT, base)
    check("white object on the mat is measured", params is not None, f"{msg} {params}", results)
    p2, _, msg2 = sz.cube_params(rgb("125900"), INSIDE_MAT, base)
    check("object on the light table is refused", p2 is None, msg2, results)
    p3, _, msg3 = sz.cube_params(rgb("125704"), INSIDE_MAT, base)
    check("empty mat is refused", p3 is None, msg3, results)

    print("\nDetection with the drawn zone + measured parameters")
    cfg = merge_config(base, {"zones": {"floor": sz.new_zone(INSIDE_MAT, params)}})
    for name, exp, what in [("125741", "OK", "red in the box"), ("125759", "NOK", "blue in the box"),
                            ("125806", "NOK", "green (toy cube H~86) in the box"),
                            ("125736", "INSUFFICIENT_EVIDENCE", "empty box"),
                            ("125845", "OK", "red inside, green+blue outside"),
                            ("125926", "OK", "red, other position"), ("125929", "OK", "red, other position"),
                            ("125900", "CUBE_NOT_ISOLATED", "box on the table, no mat")]:
        st = detect(rgb(name), "floor", cfg)["status"]
        check(f"{what}", st == exp, f"got={st} expected={exp}", results)

    print("\nOverrides file (config_real.json) on top of config.json")
    overrides = {"_meta": {"date": "test"}, "zones": {"floor": sz.new_zone(INSIDE_MAT, params)}}
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "config_real.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(overrides, f)
        gate = QualityGate(overrides_path=path)
        check("floor zone comes from the overrides",
              gate.config["zones"]["floor"]["roi"] == overrides["zones"]["floor"]["roi"], "", results)
        check("inspection zone still from config.json",
              gate.config["zones"]["inspection"] == base["zones"]["inspection"], "", results)
        check("missing inspection zone reported", gate.missing_zones == ["inspection"],
              f"missing={gate.missing_zones}", results)
        both = {"zones": {"floor": sz.new_zone(INSIDE_MAT, params), "inspection": sz.new_zone(INSIDE_MAT, params)}}
        path2 = os.path.join(tmp, "config_real_both.json")
        with open(path2, "w", encoding="utf-8") as f:
            json.dump(both, f)
        check("both zones drawn -> nothing reported",
              QualityGate(overrides_path=path2, verbose=False).missing_zones == [], "", results)
        check("simulation (no overrides) -> nothing reported", QualityGate(verbose=False).missing_zones == [],
              "", results)
        check("colors still from config.json", gate.config["colors"] == base["colors"], "", results)
        check("metadata (_meta, _cube_measured) not applied",
              "_meta" not in gate.config and "_cube_measured" not in gate.config["zones"]["floor"], "", results)
        r = gate.check_floor(cv2.imread(os.path.join(LIVE, "live_20261110_125741.png")), bgr=True)
        check("QualityGate decision with overrides", r["decision"] == "OK", f"got={r['decision']}", results)
    check("config.json dict not modified", json.dumps(base, sort_keys=True) == base_copy, "", results)

    print(f"\n{sum(results)}/{len(results)} passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
