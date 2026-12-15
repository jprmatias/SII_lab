# Part of the color_detection package. Do not edit: thresholds and zones are tuned in
# config.json (real cell: config_real.json, written by setup_zones.py). See README.md.
"""Decision sequence of the quality gate, independent of MuJoCo and of the robot.

    floor frame -> detect("floor")
      color found    -> grasp & lift -> sort
      no color       -> grasp & lift -> reorient -> inspection frame
                        -> detect("inspection")
                           color found -> sort
                           no color    -> sort to REWORK ("unresolved_to_rework")

A cube whose color could not be confirmed is never accepted: it goes to
Rework (fail-safe, keeps the False Accept Rate low) and is logged separately,
so it does not count as a vision decision in FAR/FRR.

The robot is driven through three callables supplied by the caller
(simulation now, LeRobot on the physical arm later). Each returns True to
continue or False to stop the cycle (failure or interruption):

    actions = {
        "grasp_and_lift": callable() -> bool,
        "reorient":       callable() -> bool,
        "sort":           callable(branch) -> bool,   # branch: "OK" | "REWORK"
    }
"""

try:  # imported as part of the color_detection package
    from .color_detector import detect
except ImportError:  # folder added to sys.path (run_baseline.py, tests)
    from color_detector import detect

BRANCH_FROM_STATUS = {"OK": "OK", "NOK": "REWORK"}


def _summary(result):
    """Compact, JSON-friendly copy of a detect() result."""
    return {
        "color": result["color"],
        "status": result["status"],
        "ratios": {k: round(v, 3) for k, v in result["ratios"].items()},
        "cube_pixels": result["cube_pixels"],
    }


def run_cycle(get_frame, actions, config, manual_branch=None, on_frame=None):
    """Run one inspection-and-sorting cycle and return a log dict.

    get_frame     : callable() -> RGB frame.
    actions       : dict of robot callables (see module docstring).
    config        : detector config (load_config()).
    manual_branch : "OK"/"REWORK" to bypass vision (testing). Vision is still
                    run and logged, but the decision comes from this value and
                    the reorientation is always executed (original baseline).
    on_frame      : optional callable(stage, frame), e.g. to save frames.

    log["status"] is one of: "sorted", "unresolved_to_rework",
    "stopped_during_grasp", "stopped_during_reorient", "stopped_during_sort".
    log["decided_at"] is "floor", "inspection", "manual" or "fallback"
    (= no valid color, sent to Rework without a vision decision).
    """
    log = {"mode": "manual" if manual_branch else "vision",
           "floor": None, "inspection": None,
           "decided_at": None, "branch": None, "status": None}

    def look(stage, zone):
        frame = get_frame()
        if on_frame is not None:
            on_frame(stage, frame)
        result = _summary(detect(frame, zone, config))
        log[stage] = result
        return BRANCH_FROM_STATUS.get(result["status"])

    # 1. Cube on the floor.
    branch = look("floor", "floor")
    if branch is not None:
        log["decided_at"] = "floor"

    # 2. Grasp and lift (always needed to move the cube).
    if not actions["grasp_and_lift"]():
        log["status"] = "stopped_during_grasp"
        return log

    # 3. Active inspection if the face was not seen (always in manual mode).
    if branch is None or manual_branch:
        if not actions["reorient"]():
            log["status"] = "stopped_during_reorient"
            return log
        inspected = look("inspection", "inspection")
        if branch is None and inspected is not None:
            branch = inspected
            log["decided_at"] = "inspection"

    if manual_branch:
        branch = manual_branch
        log["decided_at"] = "manual"

    # 4. No valid color evidence: do not guess, never accept -> Rework.
    fallback = branch is None
    if fallback:
        branch = "REWORK"
        log["decided_at"] = "fallback"

    # 5. Sort.
    log["branch"] = branch
    if not actions["sort"](branch):
        log["status"] = "stopped_during_sort"
        return log
    log["status"] = "unresolved_to_rework" if fallback else "sorted"
    return log
