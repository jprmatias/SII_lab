"""Camera position relative to the table and the robot (redo when the camera moves).

Why: the lens (calibrate_lens.py) says how the camera sees; this step says
WHERE the camera is. Together they turn a pixel into a point on the table in
millimetres, in the robot's frame (needed for the cube position in RL).

How it works:
  1. The checkerboard lies FLAT on the table (on the mat, near where the cube
     will be). The program knows the corners' positions on the board (squares
     of known size) and sees them in the image -> computes the camera pose
     relative to the board (OpenCV solvePnP, with the lens of camera_lens.json).
  2. To link the board to the robot you measure, with a tape, the position of
     TWO corners in the robot frame (x forward from the base centre, y to the
     robot's left, mm): the ORIGIN corner (red dot on screen) and the END of
     the X axis (blue dot). Their distance must equal (cols-1) x square: it is
     checked, so a wrong measurement is caught.

Usage (from the repository folder, environment active):
    python color_detection/calibration/calibrate_camera_pose.py --camera 1
    python color_detection/calibration/calibrate_camera_pose.py --from-image <saved frame.png>
    # link to the robot, now or later (no new photo needed):
    python color_detection/calibration/calibrate_camera_pose.py --robot-origin-mm 180 -95 --robot-xend-mm 380 -95

Live keys: SPACE freeze and compute (again = back to live), w save, q quit.
The overlay draws a 5 cm grid ON THE TABLE PLANE: its lines must run exactly
along the board squares and look straight and regular. If they do not, the
lens or the pose is wrong.

Output:
    color_detection/calibration/camera_pose.json
    color_detection/calibration/pose_views/<date_time>.png   (the frame used)
"""
import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)
sys.path.insert(0, HERE)
from calibrate_lens import board_points, find_board  # noqa: E402

LENS_JSON = os.path.join(HERE, "camera_lens.json")
OUT_JSON = os.path.join(HERE, "camera_pose.json")
VIEWS_DIR = os.path.join(HERE, "pose_views")
WIN = "calibrate_camera_pose  (SPACE compute/live, w save, q quit)"
GOOD_POSE_RMS_PX = 1.0       # reprojection error of the board corners
MEASURE_TOL_MM = 5.0         # tolerated error on the measured distance origin -> X end


# ------------------------------------------------------------------ pure logic
def load_lens(path=LENS_JSON):
    with open(path, encoding="utf-8") as f:
        lens = json.load(f)
    return np.array(lens["camera_matrix"]), np.array(lens["dist_coeffs"]), tuple(lens["image_size"]), lens


def board_pose(corners, K, dist, cols, rows, square_mm):
    """Pose of the board in the camera (board -> camera) and its reprojection error (px)."""
    obj = board_points(cols, rows, square_mm)
    ok, rvec, tvec = cv2.solvePnP(obj, corners, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - corners.reshape(-1, 2)) ** 2, axis=1))))
    R, _ = cv2.Rodrigues(rvec)
    cam_in_board = (-R.T @ tvec).ravel()
    return {"rvec": rvec.ravel().tolist(), "tvec_mm": tvec.ravel().tolist(), "reproj_error_px": err,
            "camera_in_board_mm": cam_in_board.tolist(),
            "camera_height_mm": float(abs(cam_in_board[2])),
            "camera_distance_mm": float(np.linalg.norm(cam_in_board))}


def board_to_robot(origin_mm, xend_mm, pose, cols, square_mm):
    """4x4 transform board -> robot from two measured corners (robot frame, table plane z = 0).

    The board Z axis points up or down depending on how the corners were
    detected; this is resolved from where the camera is (always above the table).
    Returns (T, info) and raises ValueError if the measurement is inconsistent.
    """
    o, e = np.array(origin_mm, float), np.array(xend_mm, float)
    measured = float(np.linalg.norm(e - o))
    expected = (cols - 1) * square_mm
    if abs(measured - expected) > MEASURE_TOL_MM:
        raise ValueError(f"measured origin -> X end = {measured:.1f} mm, but on the board it is "
                         f"{expected:.1f} mm: re-measure (tolerance {MEASURE_TOL_MM} mm)")
    th = math.atan2(e[1] - o[1], e[0] - o[0])
    u = np.array([math.cos(th), math.sin(th), 0.0])                 # board X in robot frame
    s = 1.0 if pose["camera_in_board_mm"][2] > 0 else -1.0           # board Z up (+1) or down (-1)
    z = np.array([0, 0, s])
    y = np.cross(z, u)                                               # board Y = Z x X
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = u, y, z, [o[0], o[1], 0.0]
    return T, {"measured_xaxis_mm": measured, "expected_xaxis_mm": expected,
               "board_x_angle_deg": math.degrees(th), "board_z_up": s > 0}


def camera_to_robot(pose, T_robot_board):
    """4x4 transform camera -> robot (a point in camera coordinates expressed in the robot frame)."""
    R, _ = cv2.Rodrigues(np.array(pose["rvec"]))
    T_cam_board = np.eye(4)
    T_cam_board[:3, :3], T_cam_board[:3, 3] = R, np.array(pose["tvec_mm"])
    return T_robot_board @ np.linalg.inv(T_cam_board)


def pixel_to_plane(u, v, K, dist, T_frame_cam, z_mm=0.0):
    """Pixel (u, v) -> point (x, y) on the plane z = z_mm of a frame (board or robot), in mm.

    T_frame_cam: 4x4 camera -> frame. Corrects the lens distortion first.
    z_mm = 0 is the table; for the top face of the 25 mm cube use z_mm = 25.
    """
    n = cv2.undistortPoints(np.array([[[u, v]]], np.float64), K, dist).reshape(2)
    d = T_frame_cam[:3, :3] @ np.array([n[0], n[1], 1.0])
    c = T_frame_cam[:3, 3]
    s = (z_mm - c[2]) / d[2]
    p = c + s * d
    return float(p[0]), float(p[1])


def plane_to_pixel(points_xyz, K, dist, T_frame_cam):
    """Points in a frame (N x 3, mm) -> pixels (N x 2)."""
    T_cam_frame = np.linalg.inv(T_frame_cam)
    R, t = T_cam_frame[:3, :3], T_cam_frame[:3, 3]
    rvec, _ = cv2.Rodrigues(R)
    p, _ = cv2.projectPoints(np.asarray(points_xyz, np.float64), rvec, t, K, dist)
    return p.reshape(-1, 2)


def board_frame_cam(pose):
    """4x4 camera -> board."""
    R, _ = cv2.Rodrigues(np.array(pose["rvec"]))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.array(pose["tvec_mm"])
    return np.linalg.inv(T)


# ---------------------------------------------------------------- drawing
def draw_overlay(img, corners, pose, K, dist, cols, rows, square_mm):
    """Board axes (red origin -> blue X end, green Y) and a 5 cm grid on the table plane (board frame)."""
    T = board_frame_cam(pose)
    lo = np.floor((np.array([(cols - 1) * square_mm / 2, (rows - 1) * square_mm / 2]) - 200) / 50) * 50
    for k in range(9):                               # 5 cm grid, 40 x 40 cm around the board
        a, b = lo[0] + 50 * k, lo[1] + 50 * k
        for line in (np.array([[a, lo[1] + t, 0] for t in np.linspace(0, 400, 40)]),
                     np.array([[lo[0] + t, b, 0] for t in np.linspace(0, 400, 40)])):
            px = plane_to_pixel(line, K, dist, T).astype(np.int32)
            cv2.polylines(img, [px], False, (0, 255, 255), 1, cv2.LINE_AA)
    c = corners.reshape(-1, 2)
    o, xe, ye = (tuple(int(v) for v in c[i]) for i in (0, cols - 1, (rows - 1) * cols))
    cv2.arrowedLine(img, o, xe, (0, 0, 255), 3)
    cv2.arrowedLine(img, o, ye, (0, 200, 0), 3)
    cv2.circle(img, o, 10, (0, 0, 255), -1)          # origin = RED
    cv2.circle(img, xe, 10, (255, 0, 0), -1)         # X end = BLUE


def put(img, text, row, color=(255, 255, 255)):
    y = 40 + 38 * row
    cv2.putText(img, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 6)
    cv2.putText(img, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)


# ---------------------------------------------------------------- save / load
def save(path, data):
    if os.path.exists(path):
        os.replace(path, path + ".bak")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"saved {path}")


def pose_record(pose, lens_meta, cols, rows, square_mm, frame_file, image_size):
    return {"_what": "Camera position relative to the table (board on the table) and, if measured, the robot. "
                     "Redo whenever the camera moves.",
            "date": time.strftime("%Y-%m-%d %H:%M:%S"), "image_size": list(image_size),
            "lens": {"file": "camera_lens.json", "date": lens_meta.get("date")},
            "board": {"inner_corners_cols": cols, "inner_corners_rows": rows, "square_mm": square_mm},
            "frame": frame_file, "board_pose": pose}


def add_robot_link(rec, origin_mm, xend_mm):
    b = rec["board"]
    T_rb, info = board_to_robot(origin_mm, xend_mm, rec["board_pose"], b["inner_corners_cols"], b["square_mm"])
    T_rc = camera_to_robot(rec["board_pose"], T_rb)
    rec["robot_link"] = {"origin_corner_robot_mm": list(origin_mm), "xend_corner_robot_mm": list(xend_mm),
                         **info, "T_robot_board": T_rb.tolist(), "T_robot_camera": T_rc.tolist(),
                         "camera_in_robot_mm": T_rc[:3, 3].tolist()}
    return rec


def print_pose(pose):
    print(f"board corners reprojection error: {pose['reproj_error_px']:.2f} px (good < {GOOD_POSE_RMS_PX})")
    print(f"camera height above the table: {pose['camera_height_mm']:.0f} mm, "
          f"distance from the board origin: {pose['camera_distance_mm']:.0f} mm "
          f"(check the height with a tape: a big difference = wrong square size or lens)")


# ---------------------------------------------------------------- modes
def compute_from_image(bgr, K, dist, args):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    corners = find_board(gray, args.cols, args.rows)
    if corners is None:
        return None, None
    return corners, board_pose(corners, K, dist, args.cols, args.rows, args.square_mm)


def check_size(bgr, lens_size):
    if (bgr.shape[1], bgr.shape[0]) != tuple(lens_size):
        raise SystemExit(f"image {bgr.shape[1]}x{bgr.shape[0]} but the lens was calibrated at "
                         f"{lens_size[0]}x{lens_size[1]}: use the same resolution")


def live(args, K, dist, lens_size, lens_meta):
    from frame_source import RealCamera
    try:
        cam = RealCamera(args.camera, lens_size[0], lens_size[1])
    except RuntimeError as exc:
        print(f"{exc}. Try: python color_detection/live_test.py --list")
        return
    frozen, corners, pose = None, None, None
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1280, 720)
    while True:
        bgr = frozen if frozen is not None else cam.get_bgr()
        check_size(bgr, lens_size)
        vis = bgr.copy()
        if frozen is None:
            put(vis, "board FLAT on the table, near the cube area - SPACE to compute", 0)
        elif pose is None:
            put(vis, "board NOT found - SPACE to go back to live", 0, (0, 0, 255))
        else:
            draw_overlay(vis, corners, pose, K, dist, args.cols, args.rows, args.square_mm)
            ok = pose["reproj_error_px"] < GOOD_POSE_RMS_PX
            put(vis, f"error {pose['reproj_error_px']:.2f} px   camera height {pose['camera_height_mm']:.0f} mm",
                0, (0, 255, 0) if ok else (0, 0, 255))
            put(vis, "grid (5 cm) must follow the board squares. w = save, SPACE = live", 1)
            put(vis, "then measure RED corner (origin) and BLUE corner (X end) in the robot frame", 2, (0, 255, 255))
        cv2.imshow(WIN, vis)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            if frozen is None:
                frozen = bgr
                corners, pose = compute_from_image(bgr, K, dist, args)
                if pose:
                    print_pose(pose)
            else:
                frozen, corners, pose = None, None, None
        elif key == ord("w") and pose is not None:
            os.makedirs(VIEWS_DIR, exist_ok=True)
            frame_file = os.path.join(VIEWS_DIR, time.strftime("%Y%m%d_%H%M%S") + ".png")
            cv2.imwrite(frame_file, frozen)
            vis_file = frame_file.replace(".png", "_overlay.png")
            cv2.imwrite(vis_file, vis)
            rec = pose_record(pose, lens_meta, args.cols, args.rows, args.square_mm,
                              os.path.relpath(frame_file, HERE), lens_size)
            save(args.out, rec)
            print("next: measure the RED and BLUE corners from the robot base, then run with "
                  "--robot-origin-mm X Y --robot-xend-mm X Y")
        elif key == ord("q"):
            break
    cam.close()
    cv2.destroyAllWindows()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Camera position relative to the table / robot")
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--cols", type=int, default=9, help="INNER corners along the long side")
    ap.add_argument("--rows", type=int, default=6, help="INNER corners along the short side")
    ap.add_argument("--square-mm", type=float, default=25.0, help="measured side of a printed square")
    ap.add_argument("--lens", default=LENS_JSON, help="lens file from calibrate_lens.py")
    ap.add_argument("--from-image", help="compute from a saved frame instead of the live camera")
    ap.add_argument("--robot-origin-mm", type=float, nargs=2, metavar=("X", "Y"),
                    help="RED corner in the robot frame (x forward, y left, mm)")
    ap.add_argument("--robot-xend-mm", type=float, nargs=2, metavar=("X", "Y"),
                    help="BLUE corner in the robot frame (x forward, y left, mm)")
    ap.add_argument("--out", default=OUT_JSON)
    args = ap.parse_args(argv)

    # robot measurements without --from-image: add / update the robot link of the saved pose (no new photo)
    link_only = bool(args.robot_origin_mm or args.robot_xend_mm) and not args.from_image
    if link_only:  # add / update the robot link on the saved pose, no new photo
        if not (args.robot_origin_mm and args.robot_xend_mm):
            raise SystemExit("give both --robot-origin-mm and --robot-xend-mm")
        if not os.path.exists(args.out):
            raise SystemExit(f"{args.out} not found: first compute the pose (live or --from-image)")
        with open(args.out, encoding="utf-8") as f:
            rec = json.load(f)
        rec = add_robot_link(rec, args.robot_origin_mm, args.robot_xend_mm)
        save(args.out, rec)
        print("camera in robot frame (mm):", [round(v, 1) for v in rec["robot_link"]["camera_in_robot_mm"]])
        return rec

    K, dist, lens_size, lens_meta = load_lens(args.lens)
    if args.from_image:
        bgr = cv2.imread(args.from_image)
        check_size(bgr, lens_size)
        corners, pose = compute_from_image(bgr, K, dist, args)
        if pose is None:
            raise SystemExit("board not found in the image")
        print_pose(pose)
        rec = pose_record(pose, lens_meta, args.cols, args.rows, args.square_mm, args.from_image, lens_size)
        if args.robot_origin_mm and args.robot_xend_mm:
            rec = add_robot_link(rec, args.robot_origin_mm, args.robot_xend_mm)
        save(args.out, rec)
        return rec
    live(args, K, dist, lens_size, lens_meta)


if __name__ == "__main__":
    main()
