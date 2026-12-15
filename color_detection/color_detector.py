# Part of the color_detection package. Do not edit: thresholds and zones are tuned in
# config.json (real cell: config_real.json, written by setup_zones.py). See README.md.
import json

import cv2
import numpy as np


def load_config(path):
    """Read the thresholds from a JSON file and return them as a dict."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _check_rgb(rgb):
    """Fail early with a clear message if the image is not H x W x 3 uint8."""
    if (not isinstance(rgb, np.ndarray) or rgb.ndim != 3
            or rgb.shape[2] != 3 or rgb.dtype != np.uint8):
        raise ValueError("rgb must be an H x W x 3 uint8 NumPy array")


def classify_color(rgb, cube_mask, config):
    """Decide the color of the cube using only the pixels inside cube_mask.
    rgb       : H x W x 3 uint8 array, RGB order.
    cube_mask : H x W array, non-zero = cube pixel.
    config    : dict from load_config().
    Returns a dict with keys: color, status, ratios, cube_pixels.
    """
    _check_rgb(rgb)
    if cube_mask.shape != rgb.shape[:2]:
        raise ValueError("cube_mask must have the same height and width as rgb")

    cube = cube_mask > 0
    cube_pixels = int(np.count_nonzero(cube))

    # Explicit RGB to HSV (bc OpenCV default order is BGR).
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    ratios = {}
    for name, ranges in config["colors"].items():
        color_mask = np.zeros(rgb.shape[:2], dtype=bool)
        for r in ranges:  # union of ranges (needed for red)
            lower = np.array(r["lower"], dtype=np.uint8)
            upper = np.array(r["upper"], dtype=np.uint8)
            color_mask |= cv2.inRange(hsv, lower, upper) > 0
        count = int(np.count_nonzero(color_mask & cube))
        ratios[name] = count / cube_pixels if cube_pixels > 0 else 0.0

    result = {"color": None, "status": None,
              "ratios": ratios, "cube_pixels": cube_pixels}

    if cube_pixels < config["min_cube_pixels"]:
        result["status"] = "INSUFFICIENT_EVIDENCE"
        return result

    above = [name for name, r in ratios.items()
             if r >= config["min_color_ratio"]]

    if len(above) == 0:
        result["status"] = "INSUFFICIENT_EVIDENCE"
    elif len(above) == 1:
        result["color"] = above[0]
        result["status"] = "OK" if above[0] in config["ok_colors"] else "NOK"
    else:
        result["status"] = "AMBIGUOUS"

    return result


def isolate_cube(rgb, zone, config):
    """Return a mask (H x W, uint8, 255 = cube) of the cube inside the given zone.
    zone : name of a zone in config["zones"] ("floor" or "inspection").
    The cube is found by its WHITE body (not by color: the blue floor would be
    taken for a blue cube). The white region is then filled with its convex
    hull, so the colored face framed by the white edges is included.
    An empty mask is returned if no plausible cube is found.
    """
    _check_rgb(rgb)
    h, w = rgb.shape[:2]
    zcfg = config["zones"][zone]

    # zone, relative coordinates -> pixels.
    x0, y0, x1, y1 = zcfg["roi"]
    X0, Y0, X1, Y1 = int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)
    crop = rgb[Y0:Y1, X0:X1]

    # white pixels: low saturation, high value.
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    white = ((hsv[..., 1] <= config["white"]["s_max"]) &
             (hsv[..., 2] >= config["white"]["v_min"])).astype(np.uint8) * 255

    # opening: removes structures thinner than the kernel (floor lines).
    # kernel size is a fraction of the zone height, so it scales with resolution
    # (floor lines, cube white border and zone all scale together).
    k = max(1, int(round(zcfg["open_kernel_rel"] * (Y1 - Y0))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, kernel)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(white)

    # pick the largest compact component (thin/elongated leftovers rejected).
    best_area, best_hull = 0.0, None
    for i in range(1, n):  # label 0 is the background
        bw = stats[i, cv2.CC_STAT_WIDTH]
        bh = stats[i, cv2.CC_STAT_HEIGHT]
        if min(bw, bh) / max(bw, bh) < config["min_compactness"]:
            continue
        comp = (labels == i).astype(np.uint8)
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.convexHull(np.vstack(contours))
        area = cv2.contourArea(hull)
        if area > best_area:
            best_area, best_hull = area, hull

    mask = np.zeros((h, w), dtype=np.uint8)
    if best_hull is None:
        return mask

    # fill the hull (includes the colored face) and place it in the full image.
    crop_mask = np.zeros(white.shape, dtype=np.uint8)
    cv2.drawContours(crop_mask, [best_hull], -1, 255, thickness=-1)
    mask[Y0:Y1, X0:X1] = crop_mask
    return mask


def interior(mask, config):
    """Shrink the cube mask so only its inner part is used to count colors.
    The erosion radius is a fraction of the cube size (sqrt of its area), so it
    scales with distance/resolution. It removes thin slivers of background that
    the convex hull can include at the cube edges (e.g. a floor line touching
    the cube), while the colored face (20 mm inside a 25 mm face) is kept.
    """
    area = int(np.count_nonzero(mask))
    r = int(round(config["interior_erode_rel"] * np.sqrt(area)))
    if r < 1:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.erode(mask, kernel)


def detect(rgb, zone, config):
    """Main entry point: isolate the cube in the zone, then classify its color.
    rgb    : H x W x 3 uint8 array, RGB order (e.g. mujoco.Renderer output).
    zone   : "floor" (cube on the ground) or "inspection" (cube shown to camera).
    config : dict from load_config().
    Returns the same dict as classify_color():
      color  -> "red" / "green" / "blue" / None
      status -> "OK" / "NOK" / "INSUFFICIENT_EVIDENCE" / "AMBIGUOUS"
                / "CUBE_NOT_ISOLATED" (white region much larger than a cube:
                  the cube merged with something white around it -> no decision)
    cube_pixels is the size of the isolated region (before the interior step).
    """
    if zone not in config["zones"]:
        raise ValueError(f"unknown zone '{zone}', expected one of "
                         f"{list(config['zones'])}")
    mask = isolate_cube(rgb, zone, config)

    # Protection 1: size check. Region too large for one cube = not isolated.
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = config["zones"][zone]["roi"]
    zone_area = (int(x1 * w) - int(x0 * w)) * (int(y1 * h) - int(y0 * h))
    cube_pixels = int(np.count_nonzero(mask))
    if cube_pixels > config["zones"][zone]["max_cube_frac"] * zone_area:
        return {"color": None, "status": "CUBE_NOT_ISOLATED",
                "ratios": {name: 0.0 for name in config["colors"]},
                "cube_pixels": cube_pixels}

    # Protection 2: count colors only in the inner part of the cube.
    result = classify_color(rgb, interior(mask, config), config)
    result["cube_pixels"] = cube_pixels
    return result
