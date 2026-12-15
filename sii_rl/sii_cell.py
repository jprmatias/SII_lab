"""SII quality-gate cell: SO-101 pick task adapted from MuJoCo Playground SO101PickCube.

Geometry (robot base frame, metres; x forward from the base, y left/right):
  * Pink board (cartolina) A4: 297 mm along y (across the robot) x 210 mm along x
    (away from the robot), centred on the robot.
  * In the lab the board is clamped UNDER the robot base so it cannot move. Its near
    297 mm edge is therefore under the base, ~2 cm behind the base front face
    (front face at x = 0.065 m in the model). BOARD_NEAR_X is that edge; it was read
    from the group's annotated screenshot and should be confirmed with a ruler.
  * Pick zone: from the far edge of the board up to 10 cm towards the robot, across the
    whole board width. The cube spawn range is padded by PICK_PAD for placement error.
  * Cube: 25 mm.
  * After the grasp the policy brings the cube to a fixed inspection point and holds it.
    Inspection rotation and bin drop stay scripted (not learned).
  * The wrist camera mount of the Menagerie SO-101 model is removed: the cell uses a
    fixed camera and the physical arm has no wrist camera.
"""
import math

import mujoco
from mujoco_playground._src.rl import env_registry
from mujoco_playground._src.rl.rsl_rl import env_rl_config
from mujoco_playground.robots.so101.sim import constant as sim_constant
from mujoco_playground.robots.so101.sim import scene as so101_scene
from mujoco_playground.tasks.manipulation.pick_cube.so101 import task as so101_task
from reaf.simulation.torch import flat_scene as config
from reaf.simulation.torch import noise
from reaf.simulation.torch import processors
import torch

ENV_ID = "SIIPickCube"

# ---- Cell parameters ----------------------------------------------------------------
# Board, pick zone, margins and inspection point live in cell_geometry.py (shared with
# the real-robot scripts). Edit them there, then retrain.
# Cube yaw is already fully random (-180..180 deg) in the stock resetter.
from cell_geometry import (BOARD_LENGTH_X, BOARD_NEAR_X, BOARD_WIDTH_Y,  # noqa: E402
                           CUBE_HALF_RANGE, INSPECT, INSPECT_JITTER, PICK_DEPTH,
                           PICK_X, PICK_Y)

# Spawn height = largest half-extent, so no cube starts inside the table.
SPAWN_Z = CUBE_HALF_RANGE[1]
# Height above which the cube counts as "lifted" in the rewards. It must be above the
# resting centre of the LARGEST cube, otherwise a cube lying on the table already earns
# lift/bring reward (bug found in the first run: the policy learned to push the cube).
LIFT_TABLE_Z = 0.016
# Motion penalties: stock values. Speed on the real arm is capped in the deploy loop.
MAX_JOINT_VEL = 0.4                      # rad/s before the hinge penalty starts
JOINT_VEL_PENALTY = -0.015
ACTION_RATE_PENALTY = -0.02

SHOW_BOARD = True                        # visual only, no collision
REMOVE_WRIST_CAMERA = True


def add_board_visuals(spec):
  """Pink board, darker pick zone (far 10 cm) and the inspection point marker."""
  hx, hy = BOARD_LENGTH_X / 2, BOARD_WIDTH_Y / 2
  board = spec.worldbody.add_body(name="sii_board", pos=[BOARD_NEAR_X + hx, 0.0, 0.0])
  visual = dict(contype=0, conaffinity=0, group=0, density=0)
  board.add_geom(name="sii_board_sheet", type=mujoco.mjtGeom.mjGEOM_BOX,
                 size=[hx, hy, 0.0004], pos=[0, 0, 0.0004],
                 rgba=[1.0, 0.25, 0.65, 1.0], **visual)
  half_zone = PICK_DEPTH / 2
  board.add_geom(name="sii_pick_zone", type=mujoco.mjtGeom.mjGEOM_BOX,
                 size=[half_zone, hy, 0.0005], pos=[hx - half_zone, 0, 0.0006],
                 rgba=[0.85, 0.10, 0.45, 1.0], **visual)
  for i, (px, py, sx, sy) in enumerate([(hx, 0, 0.002, hy), (-hx, 0, 0.002, hy),
                                        (0, hy, hx, 0.002), (0, -hy, hx, 0.002)]):
    board.add_geom(name=f"sii_board_edge_{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=[sx, sy, 0.0006], pos=[px, py, 0.0007],
                   rgba=[0.2, 0.9, 0.95, 1.0], **visual)
  spec.worldbody.add_geom(name="sii_inspect_marker", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                          size=[0.006, 0, 0], pos=list(INSPECT),
                          rgba=[0.1, 0.6, 1.0, 0.5], **visual)


_menagerie_so101 = so101_scene.so101


def so101_without_wrist_camera():
  """Menagerie SO-101 without the wrist camera mount (13 g, two collision boxes)."""
  spec = _menagerie_so101()
  mount = spec.body("camera_mount")
  if mount is not None:
    spec.delete(mount)
  return spec


def sii_pick_cube_env():
  if REMOVE_WRIST_CAMERA:
    # The stock config attaches `so101_scene.so101` by name lookup at call time.
    so101_scene.so101 = so101_without_wrist_camera
    try:
      cfg = so101_task.so101_pick_cube_env()
    finally:
      so101_scene.so101 = _menagerie_so101
    prefix = sim_constant.ATTACHMENT_PREFIX
    cfg.device_layer.devices["floor_contact"].configure_spec(
        objname=(f"{prefix}gripper", f"{prefix}moving_jaw_so101_v1"))
  else:
    cfg = so101_task.so101_pick_cube_env()
  if SHOW_BOARD:
    add_board_visuals(cfg.base_scene)

  dr_terms = cfg.resetters["domain_randomization"].runtime_params["terms"]
  dr_terms["geom_size"].params["noise"] = noise.uniform(*CUBE_HALF_RANGE, op="replace")

  reset = cfg.resetters["pick_cube"].runtime_params
  reset["object_pos_range"] = (PICK_X, PICK_Y, (SPAWN_Z, SPAWN_Z))
  reset["target_pos_range"] = tuple(
      (c - j, c + j) for c, j in zip(INSPECT, INSPECT_JITTER)
  )
  # The hold point does not move during an episode.
  reset["resampling_time_range"] = (1000.0, 1000.0)

  rewards = cfg.task_layer.rewards
  rewards["lift"].params["table_z"] = LIFT_TABLE_Z
  rewards["bringing"].params["table_z"] = LIFT_TABLE_Z
  rewards["joint_vel_hinge"].params["max_vel"] = MAX_JOINT_VEL
  rewards["joint_vel_hinge"].params["penalty_scale"] = JOINT_VEL_PENALTY
  rewards["action_rate"].params["penalty_scale"] = ACTION_RATE_PENALTY
  return cfg


if ENV_ID not in env_registry._REGISTRY:
  env_registry.register(
      ENV_ID,
      env_rl_config.PickCubeRslRlOnPolicyRunnerCfg(),
      env_cfg_fn=sii_pick_cube_env,
  )


# ---- v5: the same task, but the policy sees the errors it will have on the real arm ---
# The sim-in-the-loop test of the real control code (testar_controlo_sim.py) showed that
# v4, trained with a perfect cube position, drops from ~97% to ~72% lifts with a +-8 mm
# camera error and a cube position estimated from the gripper after the grasp. Here each
# episode gets a fixed (per-episode) error on what the policy observes:
DEPLOY_ENV_ID = "SIIPickCubeDeploy"
CUBE_OBS_BIAS = 0.012     # m, cube position (camera +-1 cm, held-cube estimate +-5 mm)
GOAL_OBS_BIAS = 0.010     # m, cube-to-goal (same cube error, sampled independently)
JOINT_OBS_BIAS = 0.015    # rad (~0.9 deg), zero calibration error left after the touches


# Speed limit on the joint TARGETS, identical to real/controlo.SafetyFilter (clip to the
# joint range, then move at most vmax*dt per step). v5 was trained without it; slowed down
# on the real arm it closed the gripper too early (it had learned the timing of a fast
# arm). v6/v7 learn with the same limit the real arm will use.
# env id -> (arm rad/s, gripper rad/s, episode seconds)
RATE_LIMITS = {
    "SIIPickCubeDeploySlow": (1.0, 4.0, 20.0),          # v6: 57 deg/s
    "SIIPickCubeDeploy10dps": (0.1745, 1.0, 30.0),      # v7: 10 deg/s, first real tests
}
SLOW_ENV_ID = "SIIPickCubeDeploySlow"
RATE_LIMIT_ARM, RATE_LIMIT_GRIPPER, _ = RATE_LIMITS[SLOW_ENV_ID]


class RateLimitedActions(processors.DeltaActions):
  """ctrl_t = prev + clamp(clip(offset + scale*action) - prev, -max_step, +max_step).

  Reuses DeltaActions for the per-world state (starts at `offset` = hover pose, reset per
  episode) and the clip bounds; only the update rule changes."""

  def __init__(self, name="RateLimitedActions", *, max_step, **kwargs):
    super().__init__(name, **kwargs)
    self._max_step = torch.as_tensor(max_step, dtype=torch.float32, device=self._xpu_device)

  def process_commands(self, consumed_commands):
    action = consumed_commands[self._input_key]
    target = action * self._scale + self._initial_pos
    if self._clip_min is not None or self._clip_max is not None:
      target = target.clamp(min=self._clip_min, max=self._clip_max)
    step = (target - self._current_pos).clamp(min=-self._max_step, max=self._max_step)
    self._current_pos = self._current_pos + step
    return {self._output_key: self._current_pos}


def sii_pick_cube_deploy_env(rate_limit=None, cube_bias=CUBE_OBS_BIAS,
                             goal_bias=GOAL_OBS_BIAS, joint_bias=JOINT_OBS_BIAS):
  """rate_limit: None, or an env id of RATE_LIMITS."""
  cfg = sii_pick_cube_env()
  terms = cfg.observation_adapter["policy"].terms   # the critic keeps the true state
  for name, bias in (("ee_to_object", cube_bias), ("object_to_goal", goal_bias),
                     ("joint_pos", joint_bias)):
    terms[name].configure(bias=noise.Noise(dist=noise.Uniform(low=-bias, high=bias), op="add"))
  if rate_limit:
    arm, grip, episode = RATE_LIMITS[rate_limit]
    cfg.episode_length_secs = episode
    old = cfg.task_layer.command_processors["action_scale"].runtime_params
    model = so101_without_wrist_camera().compile()
    ranges = [model.joint(j).range for j in ("shoulder_pan", "shoulder_lift", "elbow_flex",
                                             "wrist_flex", "wrist_roll", "gripper")]
    dt = cfg.sim.control_timestep
    cfg.task_layer.command_processors = {
        "action_scale": config.Component(
            RateLimitedActions,
            output_key="robot/ctrl",
            scale=list(old["scale"]),
            offset=list(old["offset"]),
            clip=([float(lo) for lo, _ in ranges], [float(hi) for _, hi in ranges]),
            max_step=[arm * dt] * 5 + [grip * dt],
        ),
    }
  return cfg


if DEPLOY_ENV_ID not in env_registry._REGISTRY:
  env_registry.register(
      DEPLOY_ENV_ID,
      env_rl_config.PickCubeRslRlOnPolicyRunnerCfg(),
      env_cfg_fn=sii_pick_cube_deploy_env,
  )

for _env_id in RATE_LIMITS:
  if _env_id not in env_registry._REGISTRY:
    env_registry.register(
        _env_id,
        env_rl_config.PickCubeRslRlOnPolicyRunnerCfg(),
        env_cfg_fn=lambda _id=_env_id: sii_pick_cube_deploy_env(rate_limit=_id),
    )


# ---- v8: carry the held cube to a bin -------------------------------------------------
# Same task and 10 deg/s limit as v7, but the target moves once mid-episode, as in the real
# cycle: first the inspection point (pick + hold, exactly like v7), then a drop point above
# one of the two bins (either side), then possibly another drop point. The policy never
# sees a bin: it only gets target - cube, so the bin size does not enter training. Opening
# the gripper over the bin is scripted on the real arm (cube within BIN_RELEASE_TOL).
# A tighter "precise" reward and success radius push the hold error below ~1 cm, which a
# 9.5 cm bin needs (the cube may land at most ~1.9 cm from the bin centre).
from cell_geometry import BIN_DROP_ABS_Y, BIN_DROP_X, BIN_DROP_Z  # noqa: E402
from mujoco_playground.tasks.manipulation.pick_cube import reset as pick_reset  # noqa: E402

BIN_ENV_ID = "SIIPickCubeBins10dps"
RATE_LIMITS[BIN_ENV_ID] = (0.1745, 1.0, 45.0)
BIN_ENV_IDS = {BIN_ENV_ID}
BIN_SWITCH_TIME = (10.0, 24.0)    # s, inspection target -> first drop point
BIN_RESAMPLE_TIME = (8.0, 14.0)   # s, then a new drop point
PRECISE_STD = 0.02                # m
PRECISE_WEIGHT = 2.0
SUCCESS_RADIUS = 0.03             # m (v7: 0.05)


class BinTargetResetter(pick_reset.PickCubeResetter):
  """PickCubeResetter whose first target is the inspection point and whose mid-episode
  targets are drop points above either bin (random side)."""

  def __init__(self, *, drop_x, drop_abs_y, drop_z, switch_time_range, **kwargs):
    super().__init__(**kwargs)
    self._drop = (drop_x, drop_abs_y, drop_z)
    self._switch_time_range = switch_time_range

  def _sample_drop(self, nworld, device):
    p = pick_reset._sample_pos_3d(nworld, device, self._drop)
    side = torch.where(torch.rand(nworld, device=device) < 0.5, -1.0, 1.0)
    p[:, 1] = p[:, 1] * side
    return p

  def on_reset(self, config, env_mask):
    super().on_reset(config, env_mask)   # target = inspection point (+ jitter)
    nworld, device = self._env.nworld, self._env.xpu_device
    self._next_resample_time[:] = torch.where(
        env_mask, pick_reset._sample_resample_times(nworld, device, self._switch_time_range),
        self._next_resample_time)

  def on_step(self):
    if self._time_since_resample is None:
      return
    dt = self._env.device_layer.control_timestep
    self._time_since_resample += dt
    mask = self._time_since_resample >= self._next_resample_time
    nworld, device = self._env.nworld, self._env.xpu_device
    self._env.device_layer.get_device("target").set_pos(mask, self._sample_drop(nworld, device))
    self._time_since_resample[:] = torch.where(mask, 0.0, self._time_since_resample)
    self._next_resample_time[:] = torch.where(
        mask, pick_reset._sample_resample_times(nworld, device, self._resampling_time_range),
        self._next_resample_time)


def reward_precise(features, cube_xpos_key="object/xpos", target_xpos_key="target/mocap_pos",
                   table_z=LIFT_TABLE_Z, std=PRECISE_STD, **kwargs):
  """Like the stock "bringing" reward, with a narrow kernel: pays for the last centimetre."""
  del kwargs
  cube, target = features[cube_xpos_key], features[target_xpos_key]
  lifted = (cube[..., 2] > table_z).float()
  return lifted * torch.exp(-torch.sum(torch.square(target - cube), dim=-1) / std**2)


def add_bin_visuals(spec):
  """Two translucent bins (visual only, no collision) at a nominal place on each side card."""
  visual = dict(contype=0, conaffinity=0, group=0, density=0)
  cx = 0.19                       # nominal bin centre, 12.5 cm forward of the base front
  half, h, wall = 0.055, 0.044 / 2, 0.004
  for side in (1, -1):
    cy = side * 0.215
    spec.worldbody.add_geom(name=f"sii_side_card_{side:+d}", type=mujoco.mjtGeom.mjGEOM_BOX,
                            size=[0.1485, 0.105, 0.0004], pos=[0.185, side * 0.2535, 0.0004],
                            rgba=[0.95, 0.95, 0.93, 1.0], **visual)
    for i, (dx, dy, sx, sy) in enumerate([(half, 0, wall, half), (-half, 0, wall, half),
                                          (0, half, half, wall), (0, -half, half, wall)]):
      spec.worldbody.add_geom(name=f"sii_bin_{side:+d}_{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                              size=[sx, sy, h], pos=[cx + dx, cy + dy, h],
                              rgba=[1.0, 1.0, 1.0, 0.45], **visual)


def add_bins(cfg):
  c = cfg.resetters["pick_cube"]
  c.component_type = BinTargetResetter
  c.runtime_params.update(drop_x=BIN_DROP_X, drop_abs_y=BIN_DROP_ABS_Y, drop_z=BIN_DROP_Z,
                          switch_time_range=BIN_SWITCH_TIME,
                          resampling_time_range=BIN_RESAMPLE_TIME)
  rewards = cfg.task_layer.rewards
  rewards["precise"] = config.Reward(reward_precise, cube_xpos_key="object/xpos",
                                     target_xpos_key="target/mocap_pos", table_z=LIFT_TABLE_Z,
                                     std=PRECISE_STD, weight=PRECISE_WEIGHT)
  rewards["success"].params["distance_threshold"] = SUCCESS_RADIUS
  if SHOW_BOARD:
    add_bin_visuals(cfg.base_scene)
  return cfg


if BIN_ENV_ID not in env_registry._REGISTRY:
  env_registry.register(
      BIN_ENV_ID,
      env_rl_config.PickCubeRslRlOnPolicyRunnerCfg(),
      env_cfg_fn=lambda: add_bins(sii_pick_cube_deploy_env(rate_limit=BIN_ENV_ID)),
  )


# ---- v7.1: a more robust pick (11/12/2026) ---------------------------------------------
# Real-arm data (metricas.py; photos checked by hand): first try 10 of 14 on 26/11 and, after
# the re-calibration of 11/12, 5 of 11 with v7. Those 6 misses were 3 near the corners of the
# pick zone and 3 near its centre, so the corners are NOT shown to be the cause; v7.1 trains
# on them more as a precaution, and has not improved the first-try rate (2 of 4).
# Also, the joint zeros drifted ~6 deg on 11/12 and the residual after re-calibration was
# up to ~2.6 deg (wrist): v7 had only +-0.9 deg of zero error in training.
# v7.1 = v7 fine-tuned with half of the cubes in the corner bands and +-2 deg zero error.
ROBUST_ENV_ID = "SIIPickCubeRobust10dps"
RATE_LIMITS[ROBUST_ENV_ID] = (0.1745, 1.0, 30.0)
CORNER_FRACTION = 0.5
CORNER_X_BANDS = ((PICK_X[0], PICK_X[0] + 0.05), (PICK_X[1] - 0.045, PICK_X[1]))
CORNER_ABS_Y = (0.06, PICK_Y[1])
ROBUST_JOINT_BIAS = 0.035       # rad, ~2 deg
ROBUST_CUBE_BIAS = 0.015        # m


class CornerPickResetter(pick_reset.PickCubeResetter):
  """PickCubeResetter that puts a fraction of the cubes in the corners of the pick zone."""

  def __init__(self, *, corner_fraction, corner_x_bands, corner_abs_y, **kwargs):
    super().__init__(**kwargs)
    self._corner_fraction = corner_fraction
    self._corner_x_bands = corner_x_bands
    self._corner_abs_y = corner_abs_y

  def on_reset(self, config, env_mask):
    super().on_reset(config, env_mask)   # uniform spawn, as in v7
    nworld, device = self._env.nworld, self._env.xpu_device
    corner = env_mask & (torch.rand(nworld, device=device) < self._corner_fraction)
    (n0, n1), (f0, f1) = self._corner_x_bands
    far = torch.rand(nworld, device=device) < 0.5
    u = torch.rand(nworld, device=device)
    x = torch.where(far, f0 + u * (f1 - f0), n0 + u * (n1 - n0))
    side = torch.where(torch.rand(nworld, device=device) < 0.5, -1.0, 1.0)
    y0, y1 = self._corner_abs_y
    y = side * (y0 + torch.rand(nworld, device=device) * (y1 - y0))
    z = torch.full((nworld,), SPAWN_Z, device=device)
    self._env.device_layer.get_device("object").set_pos(corner, torch.stack([x, y, z], dim=-1))


def sii_pick_cube_robust_env():
  cfg = sii_pick_cube_deploy_env(rate_limit=ROBUST_ENV_ID, cube_bias=ROBUST_CUBE_BIAS,
                                 joint_bias=ROBUST_JOINT_BIAS)
  c = cfg.resetters["pick_cube"]
  c.component_type = CornerPickResetter
  c.runtime_params.update(corner_fraction=CORNER_FRACTION, corner_x_bands=CORNER_X_BANDS,
                          corner_abs_y=CORNER_ABS_Y)
  return cfg


if ROBUST_ENV_ID not in env_registry._REGISTRY:
  env_registry.register(
      ROBUST_ENV_ID,
      env_rl_config.PickCubeRslRlOnPolicyRunnerCfg(),
      env_cfg_fn=sii_pick_cube_robust_env,
  )
