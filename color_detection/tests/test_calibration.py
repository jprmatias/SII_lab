"""Check the calibration tools WITHOUT a camera, on synthetic images.

A checkerboard is "photographed" by a simulated camera whose lens is KNOWN
(focal length, centre, distortion chosen here), from many positions. The
images are given to the calibration code exactly as real camera frames would
be. The test passes only if the code finds again the lens it was not told.
This checks the method and the code, not the real camera.

Usage: python color_detection/tests/test_calibration.py     (no camera, no MuJoCo)
"""
import json
import os
import sys
import tempfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CAL = os.path.join(os.path.dirname(HERE), "calibration")
sys.path.insert(0, CAL)
import calibrate_lens as cl  # noqa: E402
import calibrate_camera_pose as cp  # noqa: E402

# ------------------------------------------------------------ synthetic camera
W, H = 960, 540                       # half of 1920x1080, to keep the test fast
K_TRUE = np.array([[700.0, 0, 486.0], [0, 703.0, 266.0], [0, 0, 1]])
DIST_TRUE = np.array([-0.28, 0.09, 0.0010, -0.0006, -0.012])   # wide-angle barrel distortion
COLS, ROWS, SQ = 9, 6, 25.0


def board_texture(px_per_mm=6):
    """Printed board: (COLS+1) x (ROWS+1) squares + 15 mm white margin. Origin = first inner corner."""
    margin = 15.0
    w_mm, h_mm = (COLS + 1) * SQ + 2 * margin, (ROWS + 1) * SQ + 2 * margin
    tex = np.full((int(h_mm * px_per_mm), int(w_mm * px_per_mm)), 255, np.uint8)
    for j in range(ROWS + 1):
        for i in range(COLS + 1):
            if (i + j) % 2 == 0:
                x0, y0 = int((margin + i * SQ) * px_per_mm), int((margin + j * SQ) * px_per_mm)
                tex[y0:y0 + int(SQ * px_per_mm), x0:x0 + int(SQ * px_per_mm)] = 0
    # board coordinate (mm) of texture pixel (0,0): first inner corner is at (margin+SQ, margin+SQ)
    return tex, px_per_mm, margin + SQ


def undistort_pixels(u, v, K, dist, iters=30):
    """Ideal normalized coordinates of distorted pixels (fixed-point inversion, precise)."""
    k1, k2, p1, p2, k3 = dist
    xd = (u - K[0, 2]) / K[0, 0]
    yd = (v - K[1, 2]) / K[1, 1]
    x, y = xd.copy(), yd.copy()
    for _ in range(iters):
        r2 = x * x + y * y
        rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x, y = (xd - dx) / rad, (yd - dy) / rad
    return x, y


_U, _V = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
_XN, _YN = undistort_pixels(_U, _V, K_TRUE, DIST_TRUE)


def render(rvec, tvec, tex, ppm, origin_mm, rng):
    """Image of the board seen by the true camera from pose (rvec, tvec) [board -> camera, mm]."""
    R, _ = cv2.Rodrigues(rvec)
    o = -R.T @ tvec.reshape(3)                       # camera centre in board frame
    d = np.stack([_XN, _YN, np.ones_like(_XN)], -1) @ R  # ray directions in board frame (R.T @ d)
    s = -o[2] / d[..., 2]
    X, Y = o[0] + s * d[..., 0], o[1] + s * d[..., 1]
    mapx = ((X + origin_mm) * ppm).astype(np.float32)
    mapy = ((Y + origin_mm) * ppm).astype(np.float32)
    img = cv2.remap(tex, mapx, mapy, cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=150)
    img = cv2.GaussianBlur(img, (3, 3), 0.7)
    img = np.clip(img + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def random_views(n, rng):
    """Varied poses with the WHOLE board inside the image (like a good real session)."""
    obj = cl.board_points(COLS, ROWS, SQ)
    views = []
    while len(views) < n:
        rvec = np.radians(rng.uniform([-40, -40, -25], [40, 40, 25]))
        tvec = np.array([rng.uniform(-300, 150), rng.uniform(-200, 120), rng.uniform(350, 700)])
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K_TRUE, DIST_TRUE)
        p = proj.reshape(-1, 2)
        if p[:, 0].min() > 25 and p[:, 0].max() < W - 25 and p[:, 1].min() > 25 and p[:, 1].max() < H - 25:
            views.append((rvec, tvec))
    return views


# --------------------------------------------------------------------- checks
def check(name, ok, detail, results):
    results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:58s} {detail}")


def heldout_error_px(K, dist, views, tex, ppm, origin, rng):
    """Generalization: on NEW views (not used to calibrate), find the board pose with the estimated
    lens and measure how well the lens model re-projects its corners (px, RMS over all views)."""
    obj = cl.board_points(COLS, ROWS, SQ)
    errs = []
    for r, t in views:
        c = cl.find_board(cv2.cvtColor(render(r, t, tex, ppm, origin, rng), cv2.COLOR_BGR2GRAY), COLS, ROWS)
        ok, rv, tv = cv2.solvePnP(obj, c, K, dist)
        proj, _ = cv2.projectPoints(obj, rv, tv, K, dist)
        errs.append(np.sum((proj.reshape(-1, 2) - c.reshape(-1, 2)) ** 2, axis=1))
    return float(np.sqrt(np.mean(np.concatenate(errs))))


def main():
    rng = np.random.default_rng(1)
    tex, ppm, origin = board_texture()
    obj = cl.board_points(COLS, ROWS, SQ)
    results = []

    print("\nHelpers")
    rv0, tv0 = np.zeros(3), np.array([-100.0, -60.0, 500.0])
    front = cl.find_board(cv2.cvtColor(render(rv0, tv0, tex, ppm, origin, rng), cv2.COLOR_BGR2GRAY), COLS, ROWS)
    check("board found in a synthetic frontal view", front is not None, "", results)
    tilted = cl.find_board(cv2.cvtColor(render(np.radians([35, 0, 0]), tv0, tex, ppm, origin, rng),
                                        cv2.COLOR_BGR2GRAY), COLS, ROWS)
    if front is not None and tilted is not None:
        check("frontal view -> low tilt score", cl.tilt_score(front, COLS, ROWS) < cl.TILT_THRESHOLD,
              f"{cl.tilt_score(front, COLS, ROWS):.3f}", results)
        check("view tilted 35 deg -> high tilt score", cl.tilt_score(tilted, COLS, ROWS) > cl.TILT_THRESHOLD,
              f"{cl.tilt_score(tilted, COLS, ROWS):.3f}", results)
        check("same view twice -> refused as not new", not cl.is_new_view(front, [front], (W, H), COLS, ROWS),
              "", results)
        check("same place but tilted -> accepted as new", cl.is_new_view(tilted, [front], (W, H), COLS, ROWS),
              "", results)
    blank = np.full((H, W), 150, np.uint8)
    check("no board in the image -> None", cl.find_board(blank, COLS, ROWS) is None, "", results)

    print("\nCalibration on 18 synthetic views of a KNOWN lens")
    views = random_views(18, rng)
    with tempfile.TemporaryDirectory() as tmp:
        for i, (r, t) in enumerate(views):
            cv2.imwrite(os.path.join(tmp, f"view_{i:02d}.png"), render(r, t, tex, ppm, origin, rng))
        out = os.path.join(tmp, "camera_lens.json")
        data = cl.main(["--from-folder", tmp, "--out", out, "--cols", str(COLS), "--rows", str(ROWS),
                        "--square-mm", str(SQ)])
        check("all 18 views used", data is not None and data["n_views"] == 18,
              f"{data and data['n_views']}", results)
        K = np.array(data["camera_matrix"])
        dist = np.array(data["dist_coeffs"])
        check("reprojection error < 0.5 px", data["rms_px"] < 0.5, f"{data['rms_px']:.3f} px", results)
        check("focal length fx within 1 %", abs(K[0, 0] / K_TRUE[0, 0] - 1) < 0.01,
              f"{K[0, 0]:.1f} vs {K_TRUE[0, 0]:.1f}", results)
        check("focal length fy within 1 %", abs(K[1, 1] / K_TRUE[1, 1] - 1) < 0.01,
              f"{K[1, 1]:.1f} vs {K_TRUE[1, 1]:.1f}", results)
        check("image centre within 5 px", np.hypot(K[0, 2] - K_TRUE[0, 2], K[1, 2] - K_TRUE[1, 2]) < 5,
              f"({K[0, 2]:.1f},{K[1, 2]:.1f}) vs ({K_TRUE[0, 2]:.0f},{K_TRUE[1, 2]:.0f})", results)
        e = heldout_error_px(K, dist, random_views(6, rng), tex, ppm, origin, rng)
        check("6 NEW views (not used to calibrate) fit the lens < 0.5 px", e < 0.5, f"{e:.3f} px", results)
        e0 = heldout_error_px(K, np.zeros(5), random_views(6, rng), tex, ppm, origin, rng)
        check("control: same views with distortion IGNORED fit badly (> 1 px)", e0 > 1.0,
              f"{e0:.2f} px -> the check above can detect a wrong lens", results)
        check("no warnings on a good session", not cl.check_result(data, (W, H)),
              str(cl.check_result(data, (W, H))), results)
        with open(out, encoding="utf-8") as f:
            saved = json.load(f)
        check("json written with image size and board", saved["image_size"] == [W, H]
              and saved["board"]["square_mm"] == SQ, "", results)

        print("\nA wrong square size must not change the lens, only the scale (it is the next step's job)")
        data2 = cl.main(["--from-folder", tmp, "--out", out, "--square-mm", str(SQ * 1.02)])
        K2 = np.array(data2["camera_matrix"])
        check("lens unchanged with square size off by 2 %", abs(K2[0, 0] / K[0, 0] - 1) < 0.002,
              f"fx {K2[0, 0]:.1f} vs {K[0, 0]:.1f}", results)

    camera_pose_tests(results, tex, ppm, origin, rng, K, dist)

    print(f"\n{sum(results)}/{len(results)} passed")
    sys.exit(0 if all(results) else 1)


# ------------------------------------------------------- camera pose (step 3)
def look_at(cam_pos, target):
    """4x4 robot -> camera for a camera at cam_pos looking at target (OpenCV axes: z forward, y down)."""
    z = (target - cam_pos) / np.linalg.norm(target - cam_pos)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])                       # rows = camera axes in robot frame
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, -R @ cam_pos
    return T


def board_in_robot(origin_xy, theta_deg, z_up=True):
    """4x4 board -> robot for a board lying on the table (z = 0)."""
    th = np.radians(theta_deg)
    u = np.array([np.cos(th), np.sin(th), 0])
    z = np.array([0, 0, 1.0 if z_up else -1.0])
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = u, np.cross(z, u), z, [origin_xy[0], origin_xy[1], 0]
    return T


def camera_pose_tests(results, tex, ppm, origin, rng, K_est, dist_est):
    print("\nCamera position (step 3): board on the table, camera like the lab stand")
    cam_pos = np.array([450.0, 110.0, 457.0])              # robot frame, mm
    T_cam_robot = look_at(cam_pos, np.array([260.0, 0.0, 0.0]))
    obj = cl.board_points(COLS, ROWS, SQ)
    with tempfile.TemporaryDirectory() as tmp:
        lens_file = os.path.join(tmp, "camera_lens.json")
        with open(lens_file, "w", encoding="utf-8") as f:
            json.dump({"camera_matrix": K_TRUE.tolist(), "dist_coeffs": DIST_TRUE.tolist(),
                       "image_size": [W, H], "date": "synthetic"}, f)
        for label, org_xy, theta, z_up in [("board aligned, Z up", (170, -110), 4.0, True),
                                           ("board turned 180 deg", (370, 70), 183.0, True),
                                           ("board Z down (mirrored corner order)", (170, 70), 2.0, False)]:
            T_rb = board_in_robot(org_xy, theta, z_up)
            T_cb = T_cam_robot @ T_rb                      # board -> camera
            rvec, _ = cv2.Rodrigues(T_cb[:3, :3])
            img = render(rvec, T_cb[:3, 3], tex, ppm, origin, rng)
            path = os.path.join(tmp, "frame.png")
            cv2.imwrite(path, img)
            corners = cl.find_board(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), COLS, ROWS)
            if corners is None:
                check(f"{label}: board found", False, "", results)
                continue
            # what the user does: measure the corners shown RED (first) and BLUE (X end) in the robot frame
            true_px = cv2.projectPoints(obj, rvec, T_cb[:3, 3], K_TRUE, DIST_TRUE)[0].reshape(-1, 2)
            obj_robot = (T_rb @ np.c_[obj, np.ones(len(obj))].T).T[:, :3]
            red = obj_robot[np.argmin(np.linalg.norm(true_px - corners.reshape(-1, 2)[0], axis=1))]
            blue = obj_robot[np.argmin(np.linalg.norm(true_px - corners.reshape(-1, 2)[COLS - 1], axis=1))]
            out = os.path.join(tmp, "camera_pose.json")
            rec = cp.main(["--from-image", path, "--lens", lens_file, "--out", out,
                           "--robot-origin-mm", str(red[0]), str(red[1]),
                           "--robot-xend-mm", str(blue[0]), str(blue[1])])
            cam_est = np.array(rec["robot_link"]["camera_in_robot_mm"])
            check(f"{label}: camera position within 5 mm", np.linalg.norm(cam_est - cam_pos) < 5,
                  f"error {np.linalg.norm(cam_est - cam_pos):.1f} mm", results)
            T_rc = np.array(rec["robot_link"]["T_robot_camera"])
            errs = []
            for z in (0.0, 25.0):                          # table and top face of the cube
                for _ in range(20):
                    p = np.array([rng.uniform(200, 340), rng.uniform(-70, 70), z])
                    px = cp.plane_to_pixel(p[None], K_TRUE, DIST_TRUE, np.linalg.inv(T_cam_robot))[0]
                    est = cp.pixel_to_plane(px[0], px[1], K_TRUE, DIST_TRUE, T_rc, z_mm=z)
                    errs.append(np.hypot(est[0] - p[0], est[1] - p[1]))
            check(f"{label}: pixel -> robot mm (40 points, table + cube top) < 1.5 mm", max(errs) < 1.5,
                  f"max {max(errs):.2f} mm, mean {np.mean(errs):.2f} mm", results)

        print("\nRealistic chain: lens ESTIMATED by step 2 (not the true one) + tape errors")
        lens_est = os.path.join(tmp, "camera_lens_est.json")
        with open(lens_est, "w", encoding="utf-8") as f:
            json.dump({"camera_matrix": K_est.tolist(), "dist_coeffs": list(dist_est), "image_size": [W, H],
                       "date": "synthetic estimate"}, f)
        T_rb = board_in_robot((170, -110), 4.0, True)
        T_cb = T_cam_robot @ T_rb
        rvec, _ = cv2.Rodrigues(T_cb[:3, :3])
        img = render(rvec, T_cb[:3, 3], tex, ppm, origin, rng)
        cv2.imwrite(path, img)
        corners = cl.find_board(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), COLS, ROWS)
        true_px = cv2.projectPoints(obj, rvec, T_cb[:3, 3], K_TRUE, DIST_TRUE)[0].reshape(-1, 2)
        obj_robot = (T_rb @ np.c_[obj, np.ones(len(obj))].T).T[:, :3]
        red = obj_robot[np.argmin(np.linalg.norm(true_px - corners.reshape(-1, 2)[0], axis=1))]
        blue = obj_robot[np.argmin(np.linalg.norm(true_px - corners.reshape(-1, 2)[COLS - 1], axis=1))]
        for tape_err in (0.0, 2.0):
            r_m = red[:2] + rng.uniform(-tape_err, tape_err, 2)
            b_m = blue[:2] + rng.uniform(-tape_err, tape_err, 2)
            rec = cp.main(["--from-image", path, "--lens", lens_est, "--out", out,
                           "--robot-origin-mm", str(r_m[0]), str(r_m[1]),
                           "--robot-xend-mm", str(b_m[0]), str(b_m[1])])
            T_rc = np.array(rec["robot_link"]["T_robot_camera"])
            errs = []
            for z in (0.0, 25.0):
                for _ in range(20):
                    p = np.array([rng.uniform(200, 340), rng.uniform(-70, 70), z])
                    px = cp.plane_to_pixel(p[None], K_TRUE, DIST_TRUE, np.linalg.inv(T_cam_robot))[0]
                    est = cp.pixel_to_plane(px[0], px[1], K_est, dist_est, T_rc, z_mm=z)
                    errs.append(np.hypot(est[0] - p[0], est[1] - p[1]))
            limit = 2.0 + 2 * tape_err
            check(f"estimated lens, tape error +-{tape_err:.0f} mm: pixel -> robot < {limit:.0f} mm",
                  max(errs) < limit, f"max {max(errs):.2f} mm, mean {np.mean(errs):.2f} mm", results)

        print("\nMistakes that must be caught")
        try:
            cp.board_to_robot((170, -110), (170 + 180, -110), rec["board_pose"], COLS, SQ)
            caught = False
        except ValueError:
            caught = True
        check("measured corner distance 180 mm instead of 200 -> refused", caught, "", results)
        small = cv2.resize(cv2.imread(path), (W // 2, H // 2))
        cv2.imwrite(os.path.join(tmp, "small.png"), small)
        try:
            cp.main(["--from-image", os.path.join(tmp, "small.png"), "--lens", lens_file, "--out", out])
            caught = False
        except SystemExit:
            caught = True
        check("image resolution different from the lens -> refused", caught, "", results)
        rec2 = cp.main(["--out", out, "--robot-origin-mm", str(red[0]), str(red[1]),
                        "--robot-xend-mm", str(blue[0]), str(blue[1])])
        check("robot link can be added later without a new photo", "robot_link" in rec2, "", results)


if __name__ == "__main__":
    main()
