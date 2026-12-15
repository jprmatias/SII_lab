"""Shared helpers for the real SO-101 follower: read-only bus access, unit conversion
and forward kinematics with the SAME MuJoCo model the policy was trained on.

Units (identical to MuJoCo Playground's SO-101 sim2real code):
  arm joints:  rad = (raw_ticks - zero_ticks) * 2*pi / 4096, no sign flips,
               zero_ticks = raw reading in the "middle pose" (docs/middle_pose.png).
  gripper:     0..100 % between fully closed and fully open, then mapped linearly to
               the model range [-0.174533, 1.7453292] rad.

Nothing here writes positions or calibration to the motors. The only write possible is
Torque_Enable = 0 (torque OFF), and only when a script is called with --torque-off.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cell_geometry as geo  # noqa: E402

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
ARM = JOINTS[:5]
MOTOR_IDS = {name: i + 1 for i, name in enumerate(JOINTS)}
TICKS = 4096
RAD_PER_TICK = 2 * math.pi / TICKS
GRIPPER_RAD = (-0.174533, 1.7453292)
MODEL_XML = ROOT / "models" / "so101_menagerie" / "so101.xml"
CALIBRATION = ROOT / "calibration" / "follower_zero.json"
# The motors' own position limits (EEPROM), as last read from the arm: lets checks made
# before the bus is open (bins, drop poses) use the real reach.
MOTOR_LIMITS = ROOT / "calibration" / "limites_motores.json"
EE_SITE = "gripperframe"


# --------------------------------------------------------------------------- bus ----
class RealBus:
  """Read-only Feetech bus for the follower, built like MuJoCo Playground does."""

  def __init__(self, port):
    try:
      from lerobot import motors as motors_mod
      from lerobot.motors import feetech
    except ImportError:  # older LeRobot layout
      from lerobot.common import motors as motors_mod
      from lerobot.common.motors import feetech
    norm = {n: (motors_mod.MotorNormMode.RANGE_0_100 if n == "gripper"
                else motors_mod.MotorNormMode.DEGREES) for n in JOINTS}
    self.bus = feetech.FeetechMotorsBus(
        port=port,
        motors={n: motors_mod.Motor(MOTOR_IDS[n], "sts3215", norm[n]) for n in JOINTS})
    self.port = port

  def __enter__(self):
    self.bus.connect()
    return self

  def __exit__(self, *_):
    try:
      self.bus.disconnect(disable_torque=False)
    except TypeError:
      self.bus.disconnect()

  # A late reply to an earlier request (USB/IP or the adapter stalling) can be taken as the
  # reply to the next one: the positions read are then garbage and the arm jumps. Seen on
  # 11/12/2026 (bad readings in ~40% of reads for a while). So: drop stale bytes before each
  # request, and reject a reading that implies a move faster than the motors can do.
  MAX_SPEED_TICKS = 3900      # ~6 rad/s, above the STS3215's no-load speed
  JUMP_MARGIN_TICKS = 40

  def _read_positions(self):
    try:
      self.bus.port_handler.ser.reset_input_buffer()
    except Exception:  # noqa: BLE001
      pass
    values = self.bus.sync_read("Present_Position", normalize=False, num_retry=3)
    return np.array([float(values[n]) for n in JOINTS])

  def raw(self):
    """Present_Position in raw ticks, as a float array in JOINTS order (checked)."""
    now = time.monotonic()
    last = getattr(self, "_last", None)
    prev = None
    for _ in range(3):
      v = self._read_positions()
      if last is None:
        ok = True
      else:
        jump = np.abs((v - last[0] + TICKS / 2) % TICKS - TICKS / 2)
        ok = jump.max() <= self.JUMP_MARGIN_TICKS + self.MAX_SPEED_TICKS * (now - last[1])
      # Two readings in a row that agree are trusted (e.g. the arm was moved by hand).
      if ok or (prev is not None and np.abs(v - prev).max() <= 20):
        self._last = (v, time.monotonic())
        return v
      prev = v
    raise ConnectionError("leituras dos motores incoerentes (respostas atrasadas ou "
                          "corrompidas): verifiquem o cabo USB/alimentação do braço")

  def torque_states(self):
    values = self.bus.sync_read("Torque_Enable", normalize=False, num_retry=3)
    return {n: int(values[n]) for n in JOINTS}

  def position_limits(self):
    """{joint: (min, max)} goal ticks allowed by each motor (EEPROM, read only)."""
    try:
      lo = self.bus.sync_read("Min_Position_Limit", normalize=False, num_retry=3)
      hi = self.bus.sync_read("Max_Position_Limit", normalize=False, num_retry=3)
    except Exception as error:  # noqa: BLE001
      print(f"(could not read the motors' position limits: {error}; using 0..4095)")
      return {}
    out = {}
    for n in ARM:
      a, b = int(lo[n]), int(hi[n])
      if 0 <= a < b <= TICKS - 1:
        out[n] = (a, b)
    return out

  def torque_off(self):
    """Torque_Enable = 0, then verify by reading it back."""
    self.bus.disable_torque(num_retry=3)
    still_on = [n for n, v in self.torque_states().items() if v != 0]
    if still_on:
      raise RuntimeError(f"Torque ainda ligado em: {still_on}. Desliguem e liguem a "
                         "alimentação do braço e repitam.")

  # ---- writes used ONLY by executar_pick.py (the calibration scripts never call them) --
  def write_goal_ticks(self, ticks):
    """Goal_Position in raw ticks (JOINTS order). RAM register, nothing goes to EEPROM."""
    goals = {n: int(round(t)) for n, t in zip(JOINTS, ticks)}
    self.bus.sync_write("Goal_Position", goals, normalize=False, num_retry=1)

  def torque_on_here(self):
    """Enable torque WITHOUT a jump: first make the goal equal to the present position."""
    self.write_goal_ticks(self.raw())
    self.bus.enable_torque(num_retry=3)

  def gripper_torque(self, on):
    """Torque on/off for the GRIPPER motor only (goal = present first, no jump)."""
    if on:
      self.write_goal_ticks(self.raw())
      self.bus.enable_torque("gripper", num_retry=3)
    else:
      self.bus.disable_torque("gripper", num_retry=3)


class FakeBus:
  """Simulated bus for testing the scripts without hardware (--simulado)."""

  def __init__(self, calibration=None, pose_rad=None):
    self.port = "SIMULADO"
    self.zero = np.full(6, 2048.0)
    self.closed, self.opened = 1400.0, 2800.0
    if calibration:
      self.zero = np.array([calibration["zero_ticks"][n] for n in ARM] + [2048.0])
      self.closed = calibration["gripper_closed_ticks"]
      self.opened = calibration["gripper_open_ticks"]
    self.cal = calibration
    self.pose = np.zeros(6) if pose_rad is None else np.asarray(pose_rad, float)
    self.t0 = time.monotonic()

  def __enter__(self):
    return self

  def __exit__(self, *_):
    pass

  def raw(self):
    pose = self.pose.copy()
    if pose.ndim == 2:  # a list of poses: cycle every 2 s
      pose = pose[int((time.monotonic() - self.t0) / 2) % len(pose)]
    if self.cal:
      ticks = rad_to_ticks(pose, self.cal)
    else:
      ticks = self.zero + np.r_[pose[:5] / RAD_PER_TICK, 0.0]
      pct = (pose[5] - GRIPPER_RAD[0]) / (GRIPPER_RAD[1] - GRIPPER_RAD[0])
      ticks[5] = self.closed + pct * (self.opened - self.closed)
    return ticks + np.random.normal(0, 0.3, 6)

  def torque_states(self):
    return {n: 0 for n in JOINTS}

  def position_limits(self):
    return {}

  def torque_off(self):
    pass

  def write_goal_ticks(self, ticks):
    """Simulated: the arm reaches the goal instantly (enough to test the scripts)."""
    ticks = np.asarray(ticks, float)
    if self.cal:
      self.pose = ticks_to_rad(ticks, self.cal)
      return
    arm = relative_ticks(ticks[:5], self.zero[:5]) * RAD_PER_TICK
    pct = (ticks[5] - self.closed) / (self.opened - self.closed)
    grip = GRIPPER_RAD[0] + pct * (GRIPPER_RAD[1] - GRIPPER_RAD[0])
    self.pose = np.r_[arm, grip]

  def torque_on_here(self):
    pass

  def gripper_torque(self, on):
    pass


def open_bus(args, calibration=None, pose_rad=None):
  if args.simulado:
    return FakeBus(calibration, pose_rad)
  return RealBus(args.port)


def prepare_passive(bus, args):
  """Make sure the arm is passive (torque off) before anyone moves it by hand."""
  states = bus.torque_states()
  if all(v == 0 for v in states.values()):
    print("Torque já está DESLIGADO em todos os motores.")
    return
  if not args.torque_off:
    raise SystemExit(f"Torque ligado em {[n for n, v in states.items() if v]}. "
                     "Voltem a correr com --torque-off (SEGUREM o braço: vai cair).")
  input("ATENÇÃO: o braço vai ficar solto. Segurem-no e carreguem ENTER...")
  bus.torque_off()
  print("Torque DESLIGADO e verificado.")


def add_common_args(parser):
  parser.add_argument("--port", default="COM6", help="Porta do Follower (Windows: COMx)")
  parser.add_argument("--simulado", action="store_true",
                      help="Testar sem robô: usa um barramento simulado")
  parser.add_argument("--torque-off", action="store_true",
                      help="Desligar o torque se estiver ligado (segurar o braço!)")
  parser.add_argument("--calib", default=str(CALIBRATION),
                      help="Ficheiro de calibração (por defeito calibration/follower_zero.json)")


# ------------------------------------------------------------------ calibration ----
def load_calibration(path=CALIBRATION):
  path = Path(path)
  if not path.exists():
    raise SystemExit(f"Falta {path}. Corram primeiro medir_zero.py.")
  return json.loads(path.read_text(encoding="utf-8"))


def ruler_to_robot(x_from_base_front_m, y_from_centreline_m, cal):
  """Board/ruler coordinates -> robot frame, with the measured board offset (if any).

  "board_offset_m" (from ajustar_zero.py) is where the ruler origin (front of the base,
  robot centreline) really sits in the model, relative to cell_geometry.BASE_FRONT_X.
  The deploy code must use this same function for the camera's cube positions.
  """
  x, y = geo.board_to_robot(x_from_base_front_m, y_from_centreline_m)
  dx, dy = cal.get("board_offset_m", [0.0, 0.0])
  return x + dx, y + dy


def relative_ticks(raw, zero):
  """Signed ticks from zero, unwrapped across the encoder boundary."""
  return (raw - zero + TICKS / 2) % TICKS - TICKS / 2


# Gripper angle at which the 25 mm cube stops the jaws in the training sim (median over 64
# episodes, rad). The real TPU-padded jaws stop ~0.1 rad more closed; calibrar_garra.py
# measures where, and the mapping below makes that reading equal to this sim value, so the
# policy recognises "I am holding the cube".
GRIPPER_HOLD_SIM = 0.102


def gripper_knots(cal):
  """Piecewise-linear gripper map, ticks -> model rad, as increasing tick knots.
  closed -> GRIPPER_RAD[0], (cube -> GRIPPER_HOLD_SIM, if measured), open -> GRIPPER_RAD[1]."""
  ticks = [cal["gripper_closed_ticks"], cal["gripper_open_ticks"]]
  rads = [GRIPPER_RAD[0], GRIPPER_RAD[1]]
  if "gripper_cube_ticks" in cal:
    ticks.insert(1, cal["gripper_cube_ticks"])
    rads.insert(1, GRIPPER_HOLD_SIM)
  ticks, rads = np.array(ticks, float), np.array(rads, float)
  order = np.argsort(ticks)
  return ticks[order], rads[order]


def ticks_to_rad(raw, cal):
  """Raw ticks (JOINTS order) -> model joint angles in rad (JOINTS order)."""
  zero = np.array([cal["zero_ticks"][n] for n in ARM])
  signs = np.array([cal.get("signs", {}).get(n, 1) for n in ARM], float)
  arm = signs * relative_ticks(np.asarray(raw[:5], float), zero) * RAD_PER_TICK
  ticks, rads = gripper_knots(cal)
  return np.r_[arm, float(np.interp(raw[5], ticks, rads))]


# A motor measures 0..4095 ticks, ONE turn, and cannot wrap: a goal past 4095 (or below 0)
# must never be wrapped around, or the motor travels the long way at full speed. That
# happened on 24/11/2026 with the wrist roll (zero at 3056 ticks: only +91 deg available).
TICK_MARGIN = 40          # ~3.5 deg away from the ends of the encoder / position limits


def tick_limits(cal):
  """Usable goal ticks per arm joint: the motor's own position limits if they were read at
  start-up (cal["_tick_limits"], RealBus.position_limits), else the whole encoder."""
  limits = cal.get("_tick_limits")
  if not limits and MOTOR_LIMITS.exists():
    limits = {n: tuple(v) for n, v in json.loads(MOTOR_LIMITS.read_text()).items()}
  limits = limits or {}
  return np.array([limits.get(n, (0, TICKS - 1)) for n in ARM], float) + [TICK_MARGIN, -TICK_MARGIN]


def save_motor_limits(limits):
  if limits:
    MOTOR_LIMITS.write_text(json.dumps({n: list(map(int, v)) for n, v in limits.items()},
                                       indent=2), encoding="utf-8")


def reachable_range(cal):
  """(5, 2) array: joint angles (rad) the arm joints can reach without leaving their ticks."""
  zero = np.array([cal["zero_ticks"][n] for n in ARM])
  signs = np.array([cal.get("signs", {}).get(n, 1) for n in ARM], float)
  ends = (tick_limits(cal) - zero[:, None]) * RAD_PER_TICK * signs[:, None]
  return np.sort(ends, axis=1)


def rad_to_ticks(q, cal):
  """Inverse of ticks_to_rad: model joint angles (rad) -> raw goal ticks (JOINTS order).
  Clamped to the usable ticks (never wrapped)."""
  q = np.asarray(q, float)
  zero = np.array([cal["zero_ticks"][n] for n in ARM])
  signs = np.array([cal.get("signs", {}).get(n, 1) for n in ARM], float)
  lim = tick_limits(cal)
  arm = np.clip(zero + q[:5] / (signs * RAD_PER_TICK), lim[:, 0], lim[:, 1])
  ticks, rads = gripper_knots(cal)
  order = np.argsort(rads)
  return np.r_[arm, float(np.interp(q[5], rads[order], ticks[order]))]


# ----------------------------------------------------------------------- model ----
def load_model(with_board=True):
  """The Menagerie SO-101 used in training (no wrist camera) + optional board visuals."""
  import mujoco
  spec = mujoco.MjSpec.from_file(str(MODEL_XML))
  mount = spec.body("camera_mount")
  if mount is not None:
    spec.delete(mount)
  if with_board:
    _add_board(spec)
  model = spec.compile()
  return model, mujoco.MjData(model)


def _add_board(spec):
  import mujoco
  hx, hy = geo.BOARD_LENGTH_X / 2, geo.BOARD_WIDTH_Y / 2
  visual = dict(contype=0, conaffinity=0, group=0)
  board = spec.worldbody.add_body(name="sii_board", pos=[geo.BOARD_NEAR_X + hx, 0, 0])
  board.add_geom(name="sii_board_sheet", type=mujoco.mjtGeom.mjGEOM_BOX,
                 size=[hx, hy, 0.0004], pos=[0, 0, 0.0004], rgba=[1, .25, .65, 1], **visual)
  half_zone = geo.PICK_DEPTH / 2
  board.add_geom(name="sii_pick_zone", type=mujoco.mjtGeom.mjGEOM_BOX,
                 size=[half_zone, hy, 0.0005], pos=[hx - half_zone, 0, 0.0006],
                 rgba=[.85, .1, .45, 1], **visual)
  spec.worldbody.add_geom(name="sii_floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                          size=[0.5, 0.5, 0.01], rgba=[.3, .3, .3, 1], **visual)
  spec.worldbody.add_geom(name="sii_inspect_marker", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                          size=[0.006, 0, 0], pos=list(geo.INSPECT),
                          rgba=[.1, .6, 1, .5], **visual)


def set_pose(model, data, q_rad):
  import mujoco
  for name, value in zip(JOINTS, q_rad):
    data.qpos[model.joint(name).qposadr[0]] = value
  mujoco.mj_kinematics(model, data)


def tip_position(model, data, q_rad):
  """Forward kinematics: the policy's end-effector point (site 'gripperframe')."""
  set_pose(model, data, q_rad)
  return data.site(EE_SITE).xpos.copy()


GRIPPER_BODIES = ("gripper", "moving_jaw_so101_v1")


def lowest_gripper_point(model, data, q_rad):
  """World position of the lowest point of the gripper (jaws/housing) for pose q.

  This is the point that touches the board, so its z must be ~0 m (board < 1 mm) and its
  xy is what a ruler measures. It is NOT the 'gripperframe' site: with the gripper turned
  sideways the two can be ~2 cm apart.
  """
  import mujoco
  set_pose(model, data, q_rad)
  lowest = None
  for i in range(model.ngeom):
    if (model.body(model.geom_bodyid[i]).name not in GRIPPER_BODIES
        or model.geom_type[i] != mujoco.mjtGeom.mjGEOM_MESH):
      continue
    mesh = model.geom_dataid[i]
    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    verts = model.mesh_vert[start:start + count]
    world = verts @ data.geom_xmat[i].reshape(3, 3).T + data.geom_xpos[i]
    k = int(world[:, 2].argmin())
    if lowest is None or world[k, 2] < lowest[2]:
      lowest = world[k].copy()
  return lowest


def lowest_gripper_z(model, data, q_rad):
  """Height of the lowest point of the gripper for pose q (see lowest_gripper_point)."""
  return float(lowest_gripper_point(model, data, q_rad)[2])


def read_stable(bus, samples=15, period=0.03, max_spread_ticks=4):
  """Average several readings; refuse if the arm is moving."""
  rows = []
  for _ in range(samples):
    rows.append(bus.raw())
    time.sleep(period)
  rows = np.array(rows)
  spread = rows.max(0) - rows.min(0)
  if np.any(spread[:5] > max_spread_ticks):
    moving = [JOINTS[i] for i in np.where(spread[:5] > max_spread_ticks)[0]]
    raise RuntimeError(f"O braço mexeu-se durante a leitura ({moving}). "
                       "Mantenham-no parado e repitam.")
  return rows.mean(0)
