"""Lens calibration of the stand camera (done ONCE per camera).

Why: the camera is wide-angle and bends straight lines near the image borders.
To convert pixels into millimetres (cube position for RL) the lens must be
known: focal length, image centre and distortion. Moving the stand does NOT
change them, so this is done once (unlike the camera position).

Usage (from the repository folder, environment active):
    python color_detection/calibration/calibrate_lens.py --camera 1
    python color_detection/calibration/calibrate_lens.py --from-folder <folder with saved .png>
Options: --cols 9 --rows 6 (INNER corners of the checkerboard), --square-mm 25
         (measure a printed square with a ruler and pass the real value).

Live keys (click on the video window first):
    SPACE  save this view (only if the whole board is found and the view is
           different enough from the previous ones)
    u      undo the last saved view
    c      compute the calibration (needs >= 10 views; 15-20 recommended)
    d      after c: toggle the corrected (undistorted) preview -> straight lines
           of the table / board must look straight, also at the borders
    q      quit

Good views: the WHOLE board visible and sharp (hold it still), near and far,
in the centre AND near every border/corner of the image, and TILTED (about
20-45 deg) in different directions. The coloured grid shows the covered areas.

Output:
    color_detection/calibration/camera_lens.json   (the result)
    color_detection/calibration/lens_views/<date_time>/view_XX.png   (raw views,
        kept so the calibration can be recomputed offline with --from-folder)
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)

OUT_JSON = os.path.join(HERE, "camera_lens.json")
VIEWS_DIR = os.path.join(HERE, "lens_views")
WIN = "calibrate_lens  (SPACE save, u undo, c compute, d corrected view, q quit)"

MIN_VIEWS = 10            # calibration refused below this
GOOD_VIEWS = 15           # recommended
MIN_TILTED = 5            # views with visible perspective
TILT_THRESHOLD = 0.06     # |1 - ratio of opposite board sides| above this = tilted view (~20 deg)
NEW_VIEW_MIN_SHIFT = 0.01 # a view is "the same" if its corners moved less than this (fraction of the
NEW_VIEW_MIN_TILT = 0.03  # image diagonal) AND its tilt changed less than this, vs a saved view
COVER_GRID = (4, 3)       # image split in 4 x 3 cells for the coverage check
GOOD_RMS_PX = 0.5         # reprojection error considered good
OUTLIER_FACTOR = 2.5      # view error > factor * median (and > 1 px) -> reported as outlier


# ------------------------------------------------------------------ pure logic
def board_points(cols, rows, square_mm):
    """3D positions (mm) of the inner corners in the board's own frame (z = 0)."""
    obj = np.zeros((rows * cols, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    return obj


def find_board(gray, cols, rows, fast=False):
    """Inner corners (N x 1 x 2 float32, sub-pixel) or None if the whole board is not found."""
    pattern = (cols, rows)
    if not fast and hasattr(cv2, "findChessboardCornersSB"):
        ok, corners = cv2.findChessboardCornersSB(gray, pattern, flags=cv2.CALIB_CB_EXHAUSTIVE
                                                  | cv2.CALIB_CB_ACCURACY)
        if ok:
            return corners.astype(np.float32)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    if fast:
        flags |= cv2.CALIB_CB_FAST_CHECK
    ok, corners = cv2.findChessboardCorners(gray, pattern, flags=flags)
    if not ok:
        return None
    if not fast:
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                   (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3))
    return corners.astype(np.float32)


def tilt_score(corners, cols, rows):
    """How much perspective a view has: 0 = board parallel to the image, > ~0.12 = tilted."""
    c = corners.reshape(rows, cols, 2)
    top, bottom = np.linalg.norm(c[0, -1] - c[0, 0]), np.linalg.norm(c[-1, -1] - c[-1, 0])
    left, right = np.linalg.norm(c[-1, 0] - c[0, 0]), np.linalg.norm(c[-1, -1] - c[0, -1])
    return float(max(abs(1 - top / bottom), abs(1 - left / right)))


def coverage(corner_sets, image_size, grid=COVER_GRID):
    """Boolean grid (rows x cols) of image cells that contain corners of saved views."""
    w, h = image_size
    gx, gy = grid
    cov = np.zeros((gy, gx), bool)
    for corners in corner_sets:
        p = corners.reshape(-1, 2)
        ix = np.clip((p[:, 0] / w * gx).astype(int), 0, gx - 1)
        iy = np.clip((p[:, 1] / h * gy).astype(int), 0, gy - 1)
        cov[iy, ix] = True
    return cov


def is_new_view(corners, saved, image_size, cols, rows):
    """False if the board is almost in the same place AND with the same tilt as in a saved view
    (e.g. SPACE pressed twice). A view that only changes the tilt counts as new: tilt is useful."""
    diag = float(np.hypot(*image_size))
    tilt = tilt_score(corners, cols, rows)
    for s in saved:
        shift = np.mean(np.linalg.norm(corners.reshape(-1, 2) - s.reshape(-1, 2), axis=1))
        if shift < NEW_VIEW_MIN_SHIFT * diag and abs(tilt - tilt_score(s, cols, rows)) < NEW_VIEW_MIN_TILT:
            return False
    return True


def calibrate(corner_sets, image_size, cols, rows, square_mm):
    """Run the calibration. Returns a dict with the result and the per-view errors."""
    obj = board_points(cols, rows, square_mm)
    objpoints = [obj] * len(corner_sets)
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, corner_sets, tuple(image_size), None, None)
    per_view = []
    for o, c, r, t in zip(objpoints, corner_sets, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, r, t, K, dist)
        per_view.append(float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - c.reshape(-1, 2)) ** 2, axis=1)))))
    med = float(np.median(per_view))
    outliers = [i for i, e in enumerate(per_view) if e > OUTLIER_FACTOR * med and e > 1.0]
    return {"rms_px": float(rms), "camera_matrix": K.tolist(), "dist_coeffs": dist.ravel().tolist(),
            "per_view_error_px": [round(e, 3) for e in per_view], "outlier_views": outliers}


def check_result(res, image_size):
    """Plain-language warnings about a calibration result (empty list = looks fine)."""
    warn = []
    K = np.array(res["camera_matrix"])
    w, h = image_size
    if res["rms_px"] > GOOD_RMS_PX:
        warn.append(f"error {res['rms_px']:.2f} px > {GOOD_RMS_PX}: blurred or bent views? remove the worst (u) and retake")
    if abs(K[0, 2] - w / 2) > 0.15 * w or abs(K[1, 2] - h / 2) > 0.15 * h:
        warn.append("image centre far from the middle: add views near the borders and tilted views")
    if abs(K[0, 0] / K[1, 1] - 1) > 0.05:
        warn.append("fx and fy differ by > 5 %: unusual for this camera, retake with more tilted views")
    if res["outlier_views"]:
        warn.append(f"views with high error: {res['outlier_views']} (numbering from 0)")
    return warn


def result_json(res, image_size, cols, rows, square_mm, n_views, source):
    return {
        "_what": "Lens of the stand camera (intrinsics). Valid for this camera at this resolution; "
                 "moving the stand does not change it.",
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "image_size": list(image_size),
        "board": {"inner_corners_cols": cols, "inner_corners_rows": rows, "square_mm": square_mm},
        "n_views": n_views,
        **res,
    }


def load_folder(folder, cols, rows):
    """Detect the board in every .png/.jpg of a folder. Returns (corner_sets, image_size, files_used)."""
    files = sorted(glob.glob(os.path.join(folder, "*.png")) + glob.glob(os.path.join(folder, "*.jpg")))
    sets, used, size = [], [], None
    for f in files:
        gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        if size is None:
            size = (gray.shape[1], gray.shape[0])
        elif (gray.shape[1], gray.shape[0]) != size:
            print(f"skip {os.path.basename(f)}: different resolution")
            continue
        c = find_board(gray, cols, rows)
        if c is None:
            print(f"skip {os.path.basename(f)}: board not found")
            continue
        sets.append(c)
        used.append(os.path.basename(f))
    return sets, size, used


def save_result(data, path=OUT_JSON):
    if os.path.exists(path):
        os.replace(path, path + ".bak")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"saved {path}")


def print_result(res, image_size):
    K = np.array(res["camera_matrix"])
    print(f"\nreprojection error: {res['rms_px']:.3f} px  (good < {GOOD_RMS_PX})")
    print(f"fx={K[0, 0]:.1f} fy={K[1, 1]:.1f}  cx={K[0, 2]:.1f} cy={K[1, 2]:.1f}  "
          f"(image {image_size[0]}x{image_size[1]})")
    print("distortion k1 k2 p1 p2 k3:", [round(v, 4) for v in res["dist_coeffs"]])
    print("error per view (px):", res["per_view_error_px"])
    for w in check_result(res, image_size):
        print("WARNING:", w)


# ---------------------------------------------------------------- interactive
def put(img, text, row, color=(255, 255, 255)):
    y = 40 + 38 * row
    cv2.putText(img, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 6)
    cv2.putText(img, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)


def draw_coverage(img, cov):
    h, w = img.shape[:2]
    gy, gx = cov.shape
    over = img.copy()
    for iy in range(gy):
        for ix in range(gx):
            x0, y0 = int(ix * w / gx), int(iy * h / gy)
            x1, y1 = int((ix + 1) * w / gx), int((iy + 1) * h / gy)
            cv2.rectangle(over, (x0, y0), (x1, y1), (0, 200, 0) if cov[iy, ix] else (0, 0, 200), -1)
    cv2.addWeighted(over, 0.18, img, 0.82, 0, img)


def live(args):
    from frame_source import RealCamera  # imported here: not needed with --from-folder
    try:
        cam = RealCamera(args.camera, args.width, args.height)
    except RuntimeError as exc:
        print(f"{exc}. Try: python color_detection/live_test.py --list")
        return
    session = os.path.join(VIEWS_DIR, time.strftime("%Y%m%d_%H%M%S"))
    saved, tilts, files = [], [], []
    result, undist_maps, show_undist = None, None, False
    message, msg_color = "", (255, 255, 255)

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1280, 720)
    while True:
        try:
            bgr = cam.get_bgr()
        except RuntimeError as exc:
            print(exc)
            break
        h, w = bgr.shape[:2]
        size = (w, h)

        if show_undist and undist_maps is not None:
            vis = cv2.remap(bgr, *undist_maps, cv2.INTER_LINEAR)
            put(vis, "CORRECTED view: straight lines must look straight (d = back)", 0, (0, 255, 0))
        else:
            vis = bgr.copy()
            # fast preview detection on a half-size image
            small = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (w // 2, h // 2))
            prev = find_board(small, args.cols, args.rows, fast=True)
            draw_coverage(vis, coverage(saved, size))
            if prev is not None:
                cv2.drawChessboardCorners(vis, (args.cols, args.rows), prev * 2, True)
            n_tilted = sum(t > TILT_THRESHOLD for t in tilts)
            cells = int(coverage(saved, size).sum())
            put(vis, f"views {len(saved)} (need {MIN_VIEWS}, better {GOOD_VIEWS})   tilted {n_tilted}/{MIN_TILTED}"
                     f"   covered cells {cells}/{COVER_GRID[0] * COVER_GRID[1]}", 0)
            put(vis, "board found - SPACE to save" if prev is not None else "board NOT found (whole board visible?)",
                1, (0, 255, 0) if prev is not None else (0, 0, 255))
            if result is not None:
                put(vis, f"calibrated: error {result['rms_px']:.2f} px  (d = corrected view)", 2, (0, 255, 255))
        if message:
            put(vis, message, 3, msg_color)
        cv2.imshow(WIN, vis)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(" ") and not show_undist:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            corners = find_board(gray, args.cols, args.rows)          # full resolution, sub-pixel
            if corners is None:
                message, msg_color = "not saved: board not found at full resolution (hold it still)", (0, 0, 255)
            elif not is_new_view(corners, saved, size, args.cols, args.rows):
                message, msg_color = "not saved: too similar to a saved view - move or tilt the board", (0, 165, 255)
            else:
                os.makedirs(session, exist_ok=True)
                path = os.path.join(session, f"view_{len(saved):02d}.png")
                cv2.imwrite(path, bgr)
                saved.append(corners)
                tilts.append(tilt_score(corners, args.cols, args.rows))
                files.append(path)
                message, msg_color = f"saved view {len(saved)} (tilt {tilts[-1]:.2f})", (0, 255, 0)
        elif key == ord("u") and saved:
            saved.pop()
            tilts.pop()
            os.replace(files.pop(), os.path.join(session, f"_removed_{time.strftime('%H%M%S')}.png"))
            message, msg_color = f"removed last view, {len(saved)} left", (255, 255, 255)
        elif key == ord("c"):
            if len(saved) < MIN_VIEWS:
                message, msg_color = f"need at least {MIN_VIEWS} views ({len(saved)} now)", (0, 0, 255)
            else:
                result = calibrate(saved, size, args.cols, args.rows, args.square_mm)
                print_result(result, size)
                save_result(result_json(result, size, args.cols, args.rows, args.square_mm, len(saved),
                                        f"live camera {args.camera}, views in {session}"), args.out)
                K = np.array(result["camera_matrix"])
                dist = np.array(result["dist_coeffs"])
                newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, size, 1, size)
                undist_maps = cv2.initUndistortRectifyMap(K, dist, None, newK, size, cv2.CV_16SC2)
                warns = check_result(result, size)
                message, msg_color = ((f"saved, but: {warns[0]}", (0, 165, 255)) if warns
                                      else ("calibration saved - looks good (d = check corrected view)", (0, 255, 0)))
        elif key == ord("d") and undist_maps is not None:
            show_undist = not show_undist
        elif key == ord("q"):
            break
    cam.close()
    cv2.destroyAllWindows()


def offline(args):
    sets, size, used = load_folder(args.from_folder, args.cols, args.rows)
    print(f"{len(sets)} views with the board found")
    if len(sets) < MIN_VIEWS:
        print(f"need at least {MIN_VIEWS} views")
        return None
    res = calibrate(sets, size, args.cols, args.rows, args.square_mm)
    print_result(res, size)
    data = result_json(res, size, args.cols, args.rows, args.square_mm, len(sets), f"folder {args.from_folder}")
    data["views_used"] = used
    save_result(data, args.out)
    return data


def main(argv=None):
    ap = argparse.ArgumentParser(description="Lens calibration with a printed checkerboard")
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--cols", type=int, default=9, help="INNER corners along the long side (default 9)")
    ap.add_argument("--rows", type=int, default=6, help="INNER corners along the short side (default 6)")
    ap.add_argument("--square-mm", type=float, default=25.0, help="side of one printed square, measured (mm)")
    ap.add_argument("--from-folder", help="compute from saved images instead of the live camera")
    ap.add_argument("--out", default=OUT_JSON, help="output file (default calibration/camera_lens.json)")
    args = ap.parse_args(argv)
    if args.from_folder:
        return offline(args)
    live(args)


if __name__ == "__main__":
    main()
