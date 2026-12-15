# Part of the color_detection package. Do not edit: thresholds and zones are tuned in
# config.json (real cell: config_real.json, written by setup_zones.py). See README.md.
"""QualityGate: the single entry point of the color_detection package.

Use this from any project (baseline, RL, real camera) without knowing the
internals of the detector:

    from color_detection import QualityGate

    gate = QualityGate()                       # loads color_detection/config.json (simulation)
    gate = QualityGate(overrides_path=path_to_config_real_json)   # real cell:
                                               # config.json + session differences (setup_zones.py)
                                               # (README: path built from color_detection.__file__)
    r = gate.check_floor(rgb)                  # cube on the table
    r = gate.check_inspection(rgb)             # cube shown to the camera after reorientation

    r["decision"]      "OK" | "REWORK" | "UNKNOWN"
    r["face_visible"]  True if a single valid face color was seen
    r["color"]         "red" | "green" | "blue" | None
    r["status"]        detector status (OK, NOK, INSUFFICIENT_EVIDENCE,
                       AMBIGUOUS, CUBE_NOT_ISOLATED)

Integration rules (README "Integration checklist"): your program opens the
camera and passes frames here; OpenCV frames are BGR -> bgr=True; call
check_floor when the cube lies still and the arm is away, check_inspection in
the same inspection pose used in setup_zones.py; same capture resolution as
in setup_zones.py; use a fresh frame after the robot stops.

Decision rules (agreed with the group):
    red                          -> "OK"
    green or blue                -> "REWORK"
    no valid color on the floor  -> "UNKNOWN"  (the face is hidden: reorient and inspect)
    no valid color at inspection -> "REWORK"   (never accept what was not confirmed;
                                                r["fallback"] = True, logged apart from FAR/FRR)

The ground-truth color of a simulated cube must never be passed here: the
decision comes from the image only.
"""
import copy
import json
import os

import cv2

try:  # imported as part of the color_detection package
    from .color_detector import detect, load_config
    from .inspection_logic import run_cycle as _run_cycle
except ImportError:  # folder added to sys.path
    from color_detector import detect, load_config
    from inspection_logic import run_cycle as _run_cycle

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(HERE, "config.json")
DECISION_FROM_STATUS = {"OK": "OK", "NOK": "REWORK"}


def merge_config(base, overrides):
    """Return base with overrides applied on top (nested dicts merged key by key).

    Only the keys present in overrides change; everything else (e.g. color
    thresholds) stays as in base, so thresholds live in one place only.
    Keys starting with "_" in overrides (metadata, notes) are not applied.
    """
    out = copy.deepcopy(base)
    for key, value in overrides.items():
        if key.startswith("_"):
            continue
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge_config(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def overridden_keys(overrides, prefix=""):
    """List the leaf keys an overrides dict changes, e.g. ['zones.floor.roi', ...]."""
    keys = []
    for key, value in overrides.items():
        if key.startswith("_"):
            continue
        if isinstance(value, dict):
            keys += overridden_keys(value, prefix + key + ".")
        else:
            keys.append(prefix + key)
    return keys


def _check_image(image):
    """Refuse inputs that are not a camera frame, with the reason and the fix."""
    if image is None:
        raise ValueError("image is None: the camera read failed (check the camera index and "
                         "that no other program has the camera open)")
    shape = getattr(image, "shape", None)
    if shape is None or len(shape) != 3 or shape[2] != 3 or str(image.dtype) != "uint8":
        raise ValueError(f"expected an H x W x 3 uint8 image (RGB, or BGR with bgr=True), got "
                         f"{type(image).__name__} with shape {shape} and dtype "
                         f"{getattr(image, 'dtype', None)}")


class QualityGate:
    """Color quality gate: image in, decision out.

    config_path    : JSON file with thresholds and search zones (default:
                     config.json next to this file, simulation values).
    config         : an already loaded config dict (replaces config_path).
    overrides_path : optional JSON file with ONLY the values that differ in
                     the real cell (written by setup_zones.py, normally
                     color_detection/config_real.json). Applied on top of the
                     config; the keys it changes are printed once. A zone of
                     config.json missing from it is reported (gate.missing_zones
                     + a printed WARNING): it would keep its simulation position.
    """

    def __init__(self, config_path=None, config=None, overrides_path=None, verbose=True):
        base = config if config is not None else load_config(config_path or DEFAULT_CONFIG)
        self.overrides = {}
        if overrides_path is not None:
            if not os.path.isfile(overrides_path):
                raise FileNotFoundError(
                    f"overrides file not found: {overrides_path}. It is created in the lab by "
                    "'python color_detection/setup_zones.py --camera N' (draw the zones, then 'w'); "
                    "do not write it by hand. For simulation use QualityGate() without overrides_path.")
            with open(overrides_path, "r", encoding="utf-8") as f:
                self.overrides = json.load(f)
            if verbose:
                print(f"[QualityGate] from {os.path.basename(overrides_path)}: "
                      + ", ".join(overridden_keys(self.overrides)))
        self.config = merge_config(base, self.overrides)
        # Real cell: a zone not drawn in the lab silently keeps its SIMULATION position
        # (wrong place in the real image -> always UNKNOWN/REWORK). Always warn, even with
        # verbose=False.
        self.missing_zones = []
        if overrides_path is not None:
            drawn = self.overrides.get("zones", {})
            self.missing_zones = [z for z in base.get("zones", {}) if z not in drawn]
            for z in self.missing_zones:
                print(f"[QualityGate] WARNING: zone '{z}' is not in {os.path.basename(overrides_path)}: "
                      f"using its simulation position, wrong for the real camera -> run "
                      f"setup_zones.py and draw it ({'f' if z == 'floor' else 'i' if z == 'inspection' else z})")

    # ----------------------------------------------------------------- checks
    def check(self, image, zone, final=False, bgr=False):
        """Run the detector on one image and return a decision dict.

        image : H x W x 3 uint8 array. RGB by default (MuJoCo renderer);
                pass bgr=True for frames read with OpenCV (cv2.imread, VideoCapture).
        zone  : a search zone name from config.json ("floor", "inspection").
        final : True if no further inspection is possible: an undecided
                result then becomes "REWORK" (fallback) instead of "UNKNOWN".
        """
        _check_image(image)
        if zone not in self.config["zones"]:
            raise ValueError(f"unknown zone '{zone}': valid zones are {list(self.config['zones'])} "
                             "(zones are defined in config.json under 'zones')")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if bgr else image
        res = detect(rgb, zone, self.config)
        decision = DECISION_FROM_STATUS.get(res["status"])
        fallback = decision is None and final
        if decision is None:
            decision = "REWORK" if final else "UNKNOWN"
        return {
            "decision": decision,
            "face_visible": res["status"] in DECISION_FROM_STATUS,
            "fallback": fallback,
            "color": res["color"],
            "status": res["status"],
            "ratios": {k: round(v, 3) for k, v in res["ratios"].items()},
            "cube_pixels": res["cube_pixels"],
            "zone": zone,
        }

    def check_floor(self, image, bgr=False):
        """Cube on the table, before the grasp. "UNKNOWN" = face not visible."""
        return self.check(image, "floor", final=False, bgr=bgr)

    def check_inspection(self, image, final=True, bgr=False):
        """Cube shown to the camera after reorientation.

        final=True (default): last chance, undecided -> "REWORK".
        final=False: e.g. an RL episode that may still try another
        reorientation; undecided -> "UNKNOWN".
        """
        return self.check(image, "inspection", final=final, bgr=bgr)

    # --------------------------------------------------------- whole sequence
    def run_cycle(self, get_frame, actions, on_frame=None):
        """Full decision sequence with the caller's robot motions.

        get_frame : callable() -> RGB frame.
        actions   : {"grasp_and_lift": f() -> bool,
                     "reorient":       f() -> bool,
                     "sort":           f(branch) -> bool}   # branch "OK" | "REWORK"
        Returns a log dict (see inspection_logic.run_cycle).
        get_frame must return RGB: there is no bgr option here. With OpenCV
        frames convert them first (cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
        otherwise red and blue are swapped and a blue cube is accepted.
        """
        missing = [k for k in ("grasp_and_lift", "reorient", "sort") if k not in actions]
        if missing:
            raise KeyError(f"run_cycle: actions is missing {missing}; required keys: "
                           "'grasp_and_lift' f() -> bool, 'reorient' f() -> bool "
                           "(must end in the inspection pose), 'sort' f(branch) -> bool")
        return _run_cycle(get_frame, actions, self.config, on_frame=on_frame)
