"""Control logic shared by the real robot and the sim-in-the-loop test (numpy only).

  CubeEstimator  where the cube is: locked from the camera before the episode, then,
                 once the gripper holds it, carried with the end-effector.
  SafetyFilter   limits every joint target: speed (rad/s), joint range, and how far
                 the gripper may be commanded below the table.
  Controller     one control step: observation -> policy -> safe absolute targets.

Nothing here talks to hardware; executar_pick.py does that.
"""
import numpy as np

import politica

# Gripper angles (model rad). Fully closed with nothing inside is -0.17; holding the
# 25 mm cube in sim it stops at ~+0.10.
GRIPPER_CLOSED = -0.174533
GRIPPER_OPEN = 1.7453292


class CubeEstimator:
  """Cube position (and gripper reading) for the policy.

  On the table: the camera position, updated whenever the camera sees the cube (the
  gripper often pushes it a few cm while approaching; a position fixed at the start then
  goes stale and the policy keeps grasping at the old spot). Held: carried with the ee.

  soft_gripper=True (the group's TPU "fin-ray" fingers): the motor always closes fully,
  with or without the cube (measured 24/11/2026: 1913 ticks both ways, same load), so the
  joint angle cannot tell a grasp. The training sim has a RIGID gripper that stops at
  +0.10 rad on the cube, and the policy reads "fully closed" as "missed, open again".
  So, when the gripper closes with the fingertips on the cube, the policy is shown the
  rigid-gripper value (+0.10, HOLD_SIM) while it holds it. The camera checks it: if, with
  the arm already up, the cube is still seen on the table, the grasp failed and the real
  reading is shown again (the policy then re-grasps).
  """

  ATTACH_DIST = 0.04      # rigid: ee within 4 cm (horizontally) of the cube...
  HOLD_MIN = GRIPPER_CLOSED + 0.12   # ...jaws stopped by something: between ~-0.05
  HOLD_MAX = 0.45                    #    and ~0.45 rad (25 mm cube: ~+0.10 in sim)...
  SQUEEZE = 0.15          # ...while commanded at least this much more closed...
  STILL = 0.3             # ...and no longer closing (closing speed below this, rad/s).
  STILL_STEPS = 1         # The policy lifts right away, so one step must be enough.
  LOST = GRIPPER_CLOSED + 0.06       # rigid: jaws (almost) fully closed: nothing inside
  # Where a held cube sits in the gripperframe (m), measured in sim over 64 episodes
  # (median; p10..p90 is about +-5 mm). Physical: the cube is between the jaws.
  HELD_OFFSET_EE = np.array([-0.0022, 0.0, -0.0081])
  CAM_GATE = 0.06         # ignore camera positions more than 6 cm from the estimate
  CAM_ALPHA = 0.5         # smoothing of camera updates
  # Soft gripper
  HOLD_SIM = 0.102        # rad, where the rigid sim gripper stops on the cube
  GRASP_RADIUS = 0.025    # m, ee (fingertip frame) to cube centre when the fingers close
  RELEASE = 0.30          # rad above HOLD_SIM: the policy opened the gripper on purpose
  CHECK_LIFT = 0.04       # m above the grasp height before the camera may veto a grasp
  # Veto of a grasp by the camera (26/11/2026). Once the arm is up, a detection is:
  #  - the HELD cube, if it is close to where the held cube projects onto the table
  #    (the camera code assumes cubes lie on the table, so a lifted cube shows up
  #    displaced along the line of sight: 6-7 cm from the grasp spot in the real runs);
  #  - the cube LEFT ON THE TABLE, if it is far from that projection but close to where
  #    the cube was grasped (a missed grasp pushes it a few cm, not more).
  # Three such table detections that agree with each other => the grasp failed.
  HELD_MATCH = 0.05       # m, detection this close to the held-cube projection = held
  # m, a missed cube stays this close to the grasp spot. Was 0.08: on 11/12/2026 a missed
  # grasp pushed the cube 8.3 cm sideways, the camera saw it still on the table for 7 s,
  # and the grasp was NOT vetoed (the arm went to inspection with nothing). The detector
  # only searches the pick card, and held-cube detections are excluded by HELD_MATCH.
  TABLE_NEAR = 0.15
  TABLE_AGREE = 0.025     # m, the table detections must agree within this
  TABLE_HITS = 3

  def __init__(self, cube_pos, dt=0.02, soft_gripper=False):
    self.locked = np.asarray(cube_pos, float).copy()
    self.dt = dt
    self.soft = soft_gripper
    self.attached = False
    self.lost = False
    self.offset_ee = None  # cube position in the ee frame while attached
    self.prev_grip = None
    self.still = 0
    self.grip_obs = None   # gripper angle shown to the policy
    self.grasp_at = None   # (cube position, ee height) when the grasp was declared
    self.failed_grasps = 0
    self.table_hits = []   # recent detections that look like a cube left on the table
    self.held_seen = 0     # detections that matched the held cube (for the logs)

  def observe(self, cube_pos, ee_pos=None, held_proj=None):
    """A new camera position of the cube (robot frame, computed as if on the table), or
    None. held_proj: where the HELD cube would show up in that computation (or None)."""
    if cube_pos is None:
      return
    cube_pos = np.asarray(cube_pos, float)
    if self.attached:
      if not (self.soft and ee_pos is not None and self.grasp_at is not None
              and ee_pos[2] > self.grasp_at[1] + self.CHECK_LIFT):
        return
      if held_proj is not None and np.linalg.norm(cube_pos[:2] - held_proj[:2]) < self.HELD_MATCH:
        self.held_seen += 1
        self.table_hits.clear()          # the camera sees the cube in the gripper
        return
      if np.linalg.norm(cube_pos[:2] - self.grasp_at[0][:2]) > self.TABLE_NEAR:
        return                           # something else (not where the cube was)
      self.table_hits = (self.table_hits + [cube_pos[:2]])[-self.TABLE_HITS:]
      hits = np.array(self.table_hits)
      if (len(hits) == self.TABLE_HITS
          and np.max(np.linalg.norm(hits[:, None] - hits[None], axis=-1)) < self.TABLE_AGREE):
        # Arm is up but the cube is still on the table: the grasp failed.
        self.attached = False
        self.locked = np.r_[hits.mean(0), self.locked[2]]
        self.failed_grasps += 1
        self.table_hits = []
      return
    if np.linalg.norm(cube_pos[:2] - self.locked[:2]) < self.CAM_GATE:
      self.locked[:2] += self.CAM_ALPHA * (cube_pos[:2] - self.locked[:2])

  def _held_position(self, ee_pos, ee_xmat):
    return np.asarray(ee_pos) + ee_xmat.reshape(3, 3) @ self.offset_ee

  def update(self, ee_pos, ee_xmat, grip_meas, grip_cmd):
    ee_pos = np.asarray(ee_pos, float)
    grip_vel = 0.0 if self.prev_grip is None else (grip_meas - self.prev_grip) / self.dt
    self.prev_grip = grip_meas
    self.grip_obs = grip_meas
    if self.soft:
      if not self.attached:
        # Commanded closed AND the fingers already past where a rigid jaw would stop on
        # the cube, with the fingertips at the cube.
        closing_on_cube = (grip_meas < self.HOLD_SIM and grip_cmd < self.HOLD_SIM
                           and np.linalg.norm(ee_pos - self.locked) < self.GRASP_RADIUS)
        if closing_on_cube:
          self.attached = True
          self.table_hits = []
          self.offset_ee = self.HELD_OFFSET_EE.copy()
          self.grasp_at = (self.locked.copy(), float(ee_pos[2]))
      elif grip_cmd > self.HOLD_SIM + self.RELEASE and grip_meas > self.HOLD_SIM + 0.15:
        # The policy opened the gripper: the cube drops where it is.
        dropped = self._held_position(ee_pos, ee_xmat)
        self.attached = False
        self.locked = np.r_[dropped[:2], self.locked[2]]
      if self.attached:
        self.grip_obs = max(grip_meas, self.HOLD_SIM)
        return self._held_position(ee_pos, ee_xmat)
      return self.locked
    # Rigid gripper (the sim, or real rigid jaws)
    if not self.attached:
      # Horizontal distance only: by the time the jaws have stopped, the arm may already
      # be lifting, so the height difference grows quickly.
      near = (np.linalg.norm(ee_pos[:2] - self.locked[:2]) < self.ATTACH_DIST
              and ee_pos[2] - self.locked[2] < 0.10)
      holding = (self.HOLD_MIN < grip_meas < self.HOLD_MAX and grip_cmd < grip_meas - self.SQUEEZE
                 and grip_vel > -self.STILL)
      self.still = self.still + 1 if (near and holding) else 0
      if self.still >= self.STILL_STEPS:
        self.attached = True
        self.offset_ee = self.HELD_OFFSET_EE.copy()
    elif grip_meas < self.LOST:
      self.lost = True  # closed on nothing: the cube fell or slipped out
    if self.attached and not self.lost:
      return self._held_position(ee_pos, ee_xmat)
    return self.locked


class SafetyFilter:
  """Clamp targets: max speed per joint, joint range, floor."""

  def __init__(self, dt, joint_range, vmax_arm=1.0, vmax_gripper=4.0, margin=0.0,
               floor_fn=None, floor_min=-0.010):
    self.dt = dt
    self.lo = np.asarray(joint_range)[:, 0] + margin
    self.hi = np.asarray(joint_range)[:, 1] - margin
    self.lo[5], self.hi[5] = GRIPPER_CLOSED, GRIPPER_OPEN  # gripper: its full range
    self.vmax = np.array([vmax_arm] * 5 + [vmax_gripper])
    self.floor_fn = floor_fn    # q -> z of the lowest gripper point (m), or None
    self.floor_min = floor_min
    self.prev = None
    self.events = {"speed": 0, "range": 0, "floor": 0}

  def reset(self, q_now):
    self.prev = np.asarray(q_now, float).copy()

  def __call__(self, target):
    target = np.asarray(target, float)
    clipped = np.clip(target, self.lo, self.hi)
    self.events["range"] += int(np.any(np.abs(clipped[:5] - target[:5]) > 1e-9))
    step = self.vmax * self.dt
    limited = np.clip(clipped, self.prev - step, self.prev + step)
    self.events["speed"] += int(np.any(np.abs(limited - clipped) > 1e-9))
    if self.floor_fn is not None and self.floor_fn(limited) < self.floor_min:
      # Go only as far toward the new target as the floor allows (bisection).
      lo_f, hi_f = 0.0, 1.0
      for _ in range(12):
        mid = (lo_f + hi_f) / 2
        if self.floor_fn(self.prev + mid * (limited - self.prev)) < self.floor_min:
          hi_f = mid
        else:
          lo_f = mid
      arm = self.prev + lo_f * (limited - self.prev)
      limited = np.r_[arm[:5], limited[5]]  # the gripper may still close
      self.events["floor"] += 1
    self.prev = limited
    return limited


class Controller:
  """observation -> policy -> safe absolute joint targets, one step at a time."""

  def __init__(self, policy: politica.Policy, safety: SafetyFilter, target_pos,
               soft_gripper=False):
    self.policy = policy
    self.soft_gripper = soft_gripper
    self.safety = safety
    self.target = np.asarray(target_pos, float)
    self.prev_q = None
    self.last_action = np.zeros(6)

  def reset(self, q_now, cube_pos):
    self.prev_q = np.asarray(q_now, float).copy()
    self.last_action = np.zeros(6)
    self.cube = CubeEstimator(cube_pos, self.policy.dt, soft_gripper=self.soft_gripper)
    self.safety.reset(q_now)
    self.last_cmd = np.asarray(q_now, float).copy()

  def step(self, q, ee_pos, ee_xmat, cube_override=None, qd_override=None, cube_seen=None,
           held_proj=None):
    """q: measured joints (model rad). Returns (safe target, info).

    cube_seen: the latest camera position of the cube (robot frame) or None.
    The overrides are only for tests (true cube position / true joint velocity)."""
    self.cube.observe(cube_seen, ee_pos, held_proj)
    q = np.asarray(q, float)
    cube = self.cube.update(ee_pos, ee_xmat, q[5], self.last_cmd[5])
    if cube_override is not None:
      cube = np.asarray(cube_override, float)
    q_obs = q.copy()
    q_obs[5] = self.cube.grip_obs   # soft gripper: the rigid-gripper reading while holding
    qd = (q_obs - self.prev_q) / self.policy.dt  # finite difference, like the official deploy
    self.prev_q = q_obs
    if qd_override is not None:
      qd = np.asarray(qd_override, float)
    obs = self.policy.observation(q_obs, qd, self.policy.home, ee_pos, cube, self.target,
                                  self.last_action)
    action = self.policy.action(obs)
    target = self.policy.to_ctrl(action)
    safe = self.safety(target)
    # In training, last_action is the policy's own (raw) action (ActionHistory records
    # the "actions" command before any processor), also with the rate limiter of v6.
    self.last_action = action
    self.last_cmd = safe
    return safe, {"cube": cube, "attached": self.cube.attached, "lost": self.cube.lost,
                  "raw_target": target, "action": action, "grip_obs": q_obs[5],
                  "failed_grasps": self.cube.failed_grasps}
