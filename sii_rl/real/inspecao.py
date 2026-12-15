"""Inspection after the pick-up: show the faces of the held cube to the fixed camera.

The cubes are WHITE with ONE coloured face (red = OK, green/blue = REWORK). The colour is
read by the quality gate (qualidade.py -> SII/color_detection). This file
only moves the arm so that the faces of the cube come in front of the camera:

  views "inclinada 1..3" (default, since 26/11/2026): the fingers point TOWARD the
      camera but tilted ~45 deg away from it, with the cube over the card. The camera
      then sees, at the same time, the face at the fingertips (the one that was AGAINST
      THE TABLE) and one side face, both at ~70 %, with the fingers BEHIND the cube.
      The wrist is turned to 3 angles 90 deg apart: each turn brings another side face
      in front of the camera. One big arm move, then only wrist turns.
      (On 26/11 a green side face showed up only as a 5.6 % strip in the old fingertip
      view, at 23 deg, next to a finger: below the detector's 10 %.)

  fallback, only if no tilted pose is reachable with its search zone on the card:
  view "ponta": fingertips at the camera; views "lado 1..4": fingers down, low over the
  card, wrist turned 90 deg apart (the fingers then hide much of the cube).

Not visible after the grasp: the top face (against the palm; the floor check saw it) and
the two faces pressed by the fingers.

All poses come from inverse kinematics with the camera position estimated from the card
(camara.py); every pose keeps the gripper well above the table, and the line of sight
behind the cube must hit the pink card (no white things behind the cube).

  python real/inspecao.py            # compute and print the views (no robot)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camara  # noqa: E402
import so101_real as r  # noqa: E402

geo = r.geo
HELD_OFFSET_EE = np.array([-0.0022, 0.0, -0.0081])   # cube centre in the gripperframe (m)
CUBE = 0.025
TIP_CANDIDATES = [(x, 0.0, z) for x in (0.22, 0.25, 0.28, 0.31) for z in (0.11, 0.14, 0.17, 0.20, 0.23)]
SIDE_CANDIDATES = [(x, 0.0, z) for x in (0.17, 0.20, 0.23, 0.26) for z in (0.05, 0.07, 0.09)]
ZONE_SIDES = 1.8          # inspection search zone: cube sizes on each side (qualidade.py)
TILTS = (45.0, 40.0, 50.0, 35.0, 55.0)  # deg between the fingers and the line of sight, best first
TILT_CANDIDATES = [(x, 0.0, z) for x in (0.20, 0.23, 0.26, 0.29, 0.31)
                   for z in (0.08, 0.11, 0.14, 0.17, 0.20)]
ROLL_STEP = np.radians(90.0)  # side views: wrist roll angles 90 deg apart...
ROLL_MARGIN = np.radians(8.0)  # ...inside the reachable roll range, with this margin
MIN_LOW = 0.03            # lowest gripper point above the table in any view (m)


# ------------------------------------------------------------------- camera ----
class CameraModel:
  """Pinhole model of the fixed camera, placed in the ROBOT frame via the card."""

  def __init__(self, cal, cam_cal=None):
    self.cal = cal
    self.cam_cal = cam_cal or camara.load_cam_calib()
    if self.cam_cal.get("corners_px") is None:
      raise SystemExit("Board corners not saved: python real/camara.py --fixar-cartolina")
    corners = np.array(self.cam_cal["corners_px"], float)
    self.size = tuple(self.cam_cal.get("image_size", (1280, 720)))
    self.k, self.rot, self.t, self.focal = camara.camera_pose(corners, self.size)
    self.centre = self.board_to_robot3(-self.rot.T @ self.t)

  def robot_to_board3(self, p):
    dx, dy = self.cal.get("board_offset_m", [0.0, 0.0])
    x_ruler, y_ruler = p[0] - geo.BASE_FRONT_X - dx, p[1] - dy
    u = camara.BOARD_U - (self.cam_cal["far_edge_from_base_front_m"] - x_ruler) * 1000
    v = (y_ruler - self.cam_cal["centre_y_m"]) * 1000 + camara.BOARD_V / 2
    return np.array([u, v, p[2] * 1000])

  def board_to_robot3(self, b):
    x, y, _ = camara.board_to_robot(b[0], b[1], self.cam_cal, self.cal)
    return np.array([x, y, b[2] / 1000])

  def project(self, p_robot):
    """Pixel of a robot-frame point, and its depth (mm)."""
    cam = self.rot @ self.robot_to_board3(p_robot) + self.t
    px = self.k @ cam
    return px[:2] / px[2], float(cam[2])

  def table_projection(self, p_robot, z=None):
    """Where the camera code (which assumes cubes lie on the table) puts a cube whose
    centre is really at p_robot: the line of sight cut at the cube-centre height."""
    z = geo.CUBE_HALF_NOMINAL if z is None else z
    p = np.asarray(p_robot, float)
    s = (self.centre[2] - z) / (self.centre[2] - p[2])
    return self.centre + (p - self.centre) * s

  def cube_px(self, depth_mm):
    return self.focal * CUBE * 1000 / depth_mm

  def zone_on_card(self, p_robot, sides=ZONE_SIDES, margin_px=4):
    """Is the whole inspection search zone around the cube inside the card in the image?
    (their detector takes the table as 'white': the zone must contain only card.)
    Returns the smallest distance (px) from the zone corners to the card edge, or -1."""
    import cv2
    px, depth = self.project(p_robot)
    half = sides * self.cube_px(depth)
    card = np.array(self.cam_cal["corners_px"], np.float32).reshape(-1, 1, 2)
    corners = [(px[0] + sx * half, px[1] + sy * half) for sx in (-1, 1) for sy in (-1, 1)]
    dist = min(cv2.pointPolygonTest(card, (float(x), float(y)), True) for x, y in corners)
    return dist - margin_px if dist > margin_px else -1.0

  def background_on_card(self, p_robot):
    """Does the line of sight camera -> p continue onto the pink card?"""
    d = np.asarray(p_robot) - self.centre
    if d[2] >= 0:
      return False
    hit = self.centre + d * (self.centre[2] / -d[2])
    x_ruler = hit[0] - geo.BASE_FRONT_X - self.cal.get("board_offset_m", [0, 0])[0]
    far = self.cam_cal["far_edge_from_base_front_m"]
    near = far - geo.BOARD_LENGTH_X + 0.03      # skip the strip under the robot base
    return near < x_ruler < far - 0.01 and abs(hit[1]) < geo.BOARD_WIDTH_Y / 2 - 0.01


# --------------------------------------------------------------- kinematics ----
def cube_and_axis(model, data, q):
  """Held cube centre (m) and finger direction (unit, gripperframe x), robot frame."""
  r.set_pose(model, data, q)
  site = data.site(r.EE_SITE)
  mat = site.xmat.reshape(3, 3)
  return site.xpos + mat @ HELD_OFFSET_EE, mat[:, 0].copy()


def ik(model, data, q_start, point, toward=None, direction=None, dir_weight=0.05,
       iters=200, restarts=12, seed=0, limits=None):
  """Cube at `point` with the fingers pointing at `toward` (a point) or along `direction`
  (a unit vector). Levenberg-Marquardt on pan, lift, elbow and wrist flex, 6 degrees away
  from their limits; the wrist roll stays as given in q_start. Returns (q, pos_err, deg)."""
  idx = [0, 1, 2, 3]
  margin = np.radians(6)
  lo = np.array([model.joint(r.ARM[i]).range[0] for i in idx]) + margin
  hi = np.array([model.joint(r.ARM[i]).range[1] for i in idx]) - margin
  if limits is not None:
    # What the real motors accept (so101_real.reachable_range): can be tighter than the
    # model, e.g. wrist_flex +87 deg on the lab arm (11/12/2026) vs +89 here.
    lim = np.asarray(limits, float)[idx]
    lo, hi = np.maximum(lo, lim[:, 0]), np.minimum(hi, lim[:, 1])
  rng = np.random.default_rng(seed)

  def want_dir(cube):
    if direction is not None:
      return np.asarray(direction, float) / np.linalg.norm(direction)
    v = np.asarray(toward) - cube
    return v / np.linalg.norm(v)

  def residual(qq):
    cube, axis = cube_and_axis(model, data, qq)
    return np.r_[cube - point, dir_weight * (axis - want_dir(cube))]

  def solve(q):
    lam = 1e-3
    res = residual(q)
    cost = res @ res
    for _ in range(iters):
      jac = np.empty((6, len(idx)))
      for c, k in enumerate(idx):
        dq = np.zeros(6)
        dq[k] = 1e-6
        jac[:, c] = (residual(q + dq) - res) / 1e-6
      step = np.linalg.solve(jac.T @ jac + lam * np.eye(len(idx)), -jac.T @ res)
      q_new = q.copy()
      q_new[idx] = np.clip(q[idx] + step, lo, hi)
      res_new = residual(q_new)
      if res_new @ res_new < cost:
        q, res, cost, lam = q_new, res_new, res_new @ res_new, max(lam / 3, 1e-7)
        if cost < 1e-10:
          break
      else:
        lam *= 4
        if lam > 1e4:
          break
    return q, cost

  q0 = np.array(q_start, float)
  q0[idx] = np.clip(q0[idx], lo, hi)
  starts = [q0] + [np.r_[rng.uniform(lo, hi), q0[4:]] for _ in range(restarts)]
  q, _ = min((solve(s) for s in starts), key=lambda qc: qc[1])
  cube, axis = cube_and_axis(model, data, q)
  angle = float(np.degrees(np.arccos(np.clip(axis @ want_dir(cube), -1, 1))))
  return q, float(np.linalg.norm(cube - point)), angle


def side_rolls(roll_range):
  """Wrist roll angles 90 deg apart that fit inside roll_range (rad, from
  so101_real.reachable_range: the motor cannot turn past its encoder ends)."""
  lo, hi = roll_range[0] + ROLL_MARGIN, roll_range[1] - ROLL_MARGIN
  n = int(np.floor((hi - lo) / ROLL_STEP)) + 1
  start = lo + ((hi - lo) - (n - 1) * ROLL_STEP) / 2     # centre the set in the range
  return [start + k * ROLL_STEP for k in range(min(n, 4))]


def tilted_direction(cam, point, tilt_deg):
  """Unit finger direction: from `point` toward the camera, turned DOWN by tilt_deg in the
  vertical plane that contains both (so the fingers stay in front of the arm)."""
  v = cam.centre - np.asarray(point, float)
  v /= np.linalg.norm(v)
  horiz = np.array([v[0], v[1], 0.0]) / np.linalg.norm(v[:2])
  elevation = np.arcsin(np.clip(v[2], -1, 1)) - np.radians(tilt_deg)
  return np.cos(elevation) * horiz + np.array([0.0, 0.0, np.sin(elevation)])


def view_ok(model, data, q, cam):
  """A view pose is usable: gripper well above the table, search zone on the card."""
  cube, _ = cube_and_axis(model, data, q)
  return r.lowest_gripper_z(model, data, q) > MIN_LOW and cam.zone_on_card(cube) > 0


def plan_views(model, data, q_start, cam, roll_range=None, limits=None):
  """The inspection views [(name, q)]: tilted views (see the module docstring); if none
  is reachable, the older fingertip + fingers-down views. Prints what it does."""
  if roll_range is None:
    roll_range = model.joint("wrist_roll").range
  rolls = side_rolls(roll_range)
  for tilt in TILTS:
    best = None
    for point in TILT_CANDIDATES:
      q, err, angle = ik(model, data, q_start, np.array(point),
                         direction=tilted_direction(cam, point, tilt), limits=limits)
      if err > 0.01 or angle > 8:
        continue
      # The same arm pose must work at EVERY wrist angle (the roll moves the cube a bit).
      poses = []
      for roll in rolls:
        qr = q.copy()
        qr[4] = roll
        poses.append(qr)
      if not all(view_ok(model, data, qr, cam) for qr in poses):
        continue
      room = min(cam.zone_on_card(cube_and_axis(model, data, qr)[0]) for qr in poses)
      if best is None or room > best[0]:
        best = (room, poses)
    if best is not None:
      # Sweep the wrist in ONE direction, starting from the end nearest to the current
      # angle: no 180-deg turn back between views.
      poses = sorted(best[1], key=lambda qr: qr[4])
      if abs(poses[-1][4] - q_start[4]) < abs(poses[0][4] - q_start[4]):
        poses = poses[::-1]
      views = [(f"inclinada {k} (fingers {tilt:.0f} deg from the camera, wrist "
                f"{np.degrees(qr[4]):+.0f} deg)", qr) for k, qr in enumerate(poses, 1)]
      for _, qv in views:
        qv[5] = -0.174533        # keep the gripper closed on the cube
      return views
  print("  [inspection] no tilted view reachable with its zone on the card: older views")
  return plan_views_fingers_down(model, data, q_start, cam, roll_range, limits)


def plan_views_fingers_down(model, data, q_start, cam, roll_range, limits=None):
  """Fallback (the views used until 26/11/2026)."""
  views = []
  # Tip view: fingertips at the camera; the whole search zone must lie on the card.
  best = None
  for point in TIP_CANDIDATES:
    q, err, angle = ik(model, data, q_start, np.array(point), toward=cam.centre,
                       limits=limits)
    cube, _ = cube_and_axis(model, data, q)
    if err > 0.01 or angle > 35 or r.lowest_gripper_z(model, data, q) < MIN_LOW:
      continue
    room = cam.zone_on_card(cube)
    if room > 0 and (best is None or angle < best[1]):
      best = (q, angle)
  if best is None:
    print("  [inspection] no reachable tip view with its search zone on the card: skipped")
  else:
    views.append((f"ponta (fingertips {best[1]:.0f} deg from the camera)", best[0]))
  # Side views: fingers down, wrist roll sweep; pick the point whose zone is most inside
  # the card.
  best = None
  for point in SIDE_CANDIDATES:
    q, err, angle = ik(model, data, q_start, np.array(point), direction=(0, 0, -1),
                       limits=limits)
    cube, _ = cube_and_axis(model, data, q)
    if err > 0.01 or angle > 15:
      continue
    room = cam.zone_on_card(cube)
    if room > 0 and (best is None or room > best[1]):
      best = (q, room)
  if best is None:
    print("  [inspection] no reachable side view with its search zone on the card: skipped")
  else:
    for k, roll in enumerate(side_rolls(roll_range), 1):
      qs = best[0].copy()
      qs[4] = roll
      if r.lowest_gripper_z(model, data, qs) > MIN_LOW:
        views.append((f"lado {k} (wrist roll {np.degrees(qs[4]):+.0f} deg)", qs))
  for name, qv in views:
    qv[5] = -0.174533          # keep the gripper closed on the cube
  return views


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  p.add_argument("--calib", default=str(r.CALIBRATION))
  args = p.parse_args()
  cal = r.load_calibration(args.calib)
  cam = CameraModel(cal)
  model, data = r.load_model(with_board=False)
  print(f"Camera in the robot frame: {np.round(cam.centre * 100, 1)} cm, image {cam.size}, "
        f"focal {cam.focal:.0f} px (estimated)")
  held = np.array([0.0, -0.45, 0.55, 1.05, 0.08, -0.16])
  # Same wrist range as executar_pick.py: what the motor reaches AND the model range.
  reach, model_roll = r.reachable_range(cal)[4], model.joint("wrist_roll").range
  roll_range = (max(reach[0], model_roll[0]), min(reach[1], model_roll[1]))
  print(f"Wrist roll range: {np.degrees(roll_range[0]):+.0f} .. {np.degrees(roll_range[1]):+.0f} deg")
  for name, q in plan_views(model, data, held, cam, roll_range):
    cube, _ = cube_and_axis(model, data, q)
    px, depth = cam.project(cube)
    print(f"  {name:38s} cube at {np.round(cube * 100, 1)} cm -> pixel {np.round(px)}, "
          f"~{cam.cube_px(depth):.0f} px wide | joints (deg) {np.round(np.degrees(q[:5]))}")


if __name__ == "__main__":
  main()
