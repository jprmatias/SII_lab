"""Classical automation vs RL on the pick-up, IN SIMULATION (Lab 1 proposal, section 10.3).

Three controllers, same physics, speed limit (10 deg/s), time limit and cube poses:
  fixo     fixed taught trajectory for the nominal cube position; never looks at the cube
  camara   the same scripted motion, planned (IK) at the cube position given by the camera;
           if the camera still sees the cube on the table after the lift, it tries again
  rl       the learned policy through the real-robot control code (real/controlo.py)
"camara" and "rl" get the same camera position with the same error.

Success (fixed before running): cube in the air (> 4 cm) and within 5 cm of the inspection
point for 2 s in a row. Strict: within 2 cm (what executar_pick.py asks of its estimate).

  python comparar_metodos.py --mode=tune  --seed=100            # classical parameters
  python comparar_metodos.py --mode=run   --seed=1 --trials=34  # one npz per seed
Run in the WSL Playground venv. Nothing here touches the robot.
"""
import itertools
import json
import sys
import time
from pathlib import Path

from absl import app, flags
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "real"))
import sii_cell  # noqa: E402,F401
import controlo  # noqa: E402
try:
  import cv2  # noqa: F401
except ImportError:                       # the training venv has no OpenCV; only the IK is used
  import types
  sys.modules["cv2"] = types.ModuleType("cv2")
import inspecao  # noqa: E402
import politica  # noqa: E402
import so101_real as r  # noqa: E402
from mujoco_playground._src.rl import env_registry  # noqa: E402

_MODE = flags.DEFINE_enum("mode", "run", ["tune", "run"], "")
_SEED = flags.DEFINE_integer("seed", 1, "")
_TRIALS = flags.DEFINE_integer("trials", 34, "Trials per condition and controller")
_JOINT_ERR = flags.DEFINE_float("joint_err_deg", 0.0, "Joint zero error (not for 'fixo': a "
                                "taught trajectory is replayed on the same joints)")
_CAM = flags.DEFINE_float("cam_err_mm", 8.0, "")
_SECONDS = flags.DEFINE_float("seconds", 29.0, "")
_OUT = flags.DEFINE_string("out", "", "npz")

geo = r.geo
ENV = "SIIPickCubeRobust10dps"            # physics only; its own spawn is overwritten below
NOMINAL = np.array([0.205, 0.0])          # centre of the pick zone (robot frame, m)
INSPECT = np.array(geo.INSPECT)
DT, VMAX, VMAX_G = 0.02, 0.1745, 1.0
PARAMS = HERE / "resultados" / "classico_params.json"
CONDITIONS = ("nominal", "desvio_10mm", "desvio_20mm", "rodado_15", "rodado_30", "zona_toda")
METHODS = ("fixo", "camara", "rl")


def cube_pose(cond, k, rng):
  """Cube xy and yaw of trial k. Offsets go along +x, -x, +y, -y in turn."""
  xy, yaw = NOMINAL.copy(), 0.0
  side = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])[k % 4]
  if cond == "desvio_10mm":
    xy += 0.010 * side
  elif cond == "desvio_20mm":
    xy += 0.020 * side
  elif cond.startswith("rodado"):
    yaw = np.radians(float(cond.split("_")[1])) * (1 if k % 2 else -1)
  elif cond == "zona_toda":
    xy = np.array([rng.uniform(0.155, 0.255), rng.uniform(-0.13, 0.13)])
    yaw = rng.uniform(-np.pi, np.pi)
  return xy, yaw


def meas(env, device, suffix):
  m = env.device_layer.get_device(device).get_measurements(env.device_layer.sim)
  for k, v in m.items():
    if k.endswith(suffix):
      return v.detach().cpu().numpy().astype(np.float64)
  raise KeyError(f"{device}/{suffix}")


class Scripted:
  """Open, go above the cube, straight down, close, lift, go to the inspection point."""

  def __init__(self, model, data, params, home):
    self.model, self.data, self.p, self.home = model, data, params, np.asarray(home, float)
    self.attempts = 0

  def _pose(self, seed, cube_xy, z, restarts=2):
    """Fingers down, jaws turned like at the nominal position whatever the base angle is."""
    q = np.asarray(seed, float).copy()
    for _ in range(2):
      pan = q[0]
      q[4] = self.p["roll"] + self.p["pan_sign"] * pan
      r.set_pose(self.model, self.data, q)
      mat = self.data.site(r.EE_SITE).xmat.reshape(3, 3)
      off = mat[:, 1] * self.p["gap_y"] + mat[:, 2] * self.p["gap_z"]
      off[2] = 0.0
      q, err, ang = inspecao.ik(self.model, self.data, q, np.r_[cube_xy, z] + off,
                                direction=(0, 0, -1), restarts=restarts)
    self.err = (err, ang)
    return q

  def plan(self, q_now, cube_xy, retry=False):
    self.attempts += 1
    p, opened, closed = self.p, self.p["open"], controlo.GRIPPER_CLOSED
    above = self._pose(self.home, cube_xy, p["z"] + 0.055, restarts=6)
    mid = self._pose(above, cube_xy, p["z"] + 0.025, restarts=0)
    down = self._pose(mid, cube_xy, p["z"], restarts=0)
    insp, _, _ = inspecao.ik(self.model, self.data, above, INSPECT, direction=(0, 0, -1),
                             restarts=2)
    self.way = [(above, opened, 0.0), (mid, opened, 0.0), (down, opened, 0.3),
                (down, closed, 0.4), (mid, closed, 0.0), (above, closed, 0.0),
                (insp, closed, 1e9)]
    self.i, self.wait = 0, 0.0
    self.cmd = np.asarray(q_now, float).copy()

  @property
  def lifted_once(self):
    return self.i >= 6

  def step(self):
    q, grip, dwell = self.way[self.i]
    d = q[:5] - self.cmd[:5]
    big = np.abs(d).max()
    self.cmd[:5] += d * min(1.0, VMAX * DT / big) if big > 1e-9 else 0.0
    self.cmd[5] += np.clip(grip - self.cmd[5], -VMAX_G * DT, VMAX_G * DT)
    if np.abs(q[:5] - self.cmd[:5]).max() < 1e-6 and abs(grip - self.cmd[5]) < 1e-6:
      self.wait += DT
      if self.wait >= dwell and self.i < len(self.way) - 1:
        self.i, self.wait = self.i + 1, 0.0
    return self.cmd.copy()


def simulate(jobs, seconds, seed):
  """jobs: dicts with method, xy, yaw, cam (2,), jerr (6,), params. Returns result dicts."""
  torch.manual_seed(seed)
  rng = np.random.default_rng(seed + 12345)
  n = len(jobs)
  pol = politica.Policy(str(politica.DEFAULT_POLICY))
  env = env_registry.get(ENV).env_builder(nworld=n, device="cuda:0")
  env.reset()
  (action_key,) = env.action_spec().keys()
  model, data = r.load_model(with_board=False)
  jr = np.array([model.joint(j).range for j in r.JOINTS])
  jr[4, 1] = min(jr[4, 1], np.radians(88))
  obj = env.device_layer.get_device("object")
  every = torch.ones(n, dtype=torch.bool, device="cuda:0")
  pos = np.array([np.r_[j["xy"], geo.CUBE_HALF_RANGE[1]] for j in jobs])
  yaw = np.array([j["yaw"] for j in jobs])
  quat = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], -1)
  obj.set_pos(every, torch.as_tensor(pos, dtype=torch.float32, device="cuda:0"))
  obj.set_quat(every, torch.as_tensor(quat, dtype=torch.float32, device="cuda:0"))
  obj.set_vel(every, torch.zeros(n, 6, device="cuda:0"))
  q0 = meas(env, "robot_state", "joint_pos")
  ctrls = []
  for w, j in enumerate(jobs):
    est = np.r_[np.asarray(j["xy"]) + j["cam"], geo.CUBE_HALF_NOMINAL]
    if j["method"] == "rl":
      sf = controlo.SafetyFilter(DT, jr, vmax_arm=VMAX, vmax_gripper=VMAX_G, floor_min=-0.030,
                                 floor_fn=lambda q: r.lowest_gripper_z(model, data, q))
      c = controlo.Controller(pol, sf, INSPECT, soft_gripper=True)
      c.reset(q0[w] + j["jerr"], est)
    else:
      c = Scripted(model, data, j["params"], pol.home)
      c.plan(q0[w] + j["jerr"], NOMINAL if j["method"] == "fixo" else est[:2])
    ctrls.append(c)
  is_rl = np.array([j["method"] == "rl" for j in jobs])
  jerr = np.array([j["jerr"] for j in jobs])
  hold = np.zeros((n, 2))
  done = np.full((n, 2), np.nan)                 # time when held 2 s (5 cm, 2 cm)
  lifted = np.zeros(n, bool)
  grasps = np.zeros(n, int)
  was = np.zeros(n, bool)
  need = int(round(2.0 / DT))
  for t in range(int(round(seconds / DT))):
    q = meas(env, "robot_state", "joint_pos")
    cube = meas(env, "object", "xpos")
    cmd = np.empty((n, 6))
    for w, c in enumerate(ctrls):
      if is_rl[w]:
        qm = q[w] + jerr[w]
        if c.last_cmd[5] < qm[5] < 0.3:            # TPU fingers: reads closed on the cube too
          qm[5] = max(c.last_cmd[5], -0.158)
        r.set_pose(model, data, qm)
        site = data.site(r.EE_SITE)
        ee, xm = site.xpos.copy(), site.xmat.copy()
        seen = None
        if cube[w, 2] < 0.02 and rng.random() < 0.3:
          seen = cube[w].copy()
          seen[:2] += jobs[w]["cam"] + rng.normal(0, 0.002, 2)
        cmd[w], info = c.step(qm, ee, xm, cube_seen=seen)
        grasps[w] += info["attached"] and not was[w]
        was[w] = info["attached"]
      else:
        if jobs[w]["method"] == "camara" and c.lifted_once and cube[w, 2] < 0.02:
          seen = cube[w, :2] + jobs[w]["cam"] + rng.normal(0, 0.002, 2)
          if 0.12 < seen[0] < 0.29 and abs(seen[1]) < 0.17:
            c.plan(c.cmd, seen)
        cmd[w] = c.step()
    act = (cmd - jerr - pol.offset) / pol.scale
    env.step({action_key: torch.as_tensor(act, dtype=torch.float32, device="cuda:0")})
    cube = meas(env, "object", "xpos")
    up = cube[:, 2] > 0.04
    lifted |= up
    dist = np.linalg.norm(cube - INSPECT, axis=1)
    for k, tol in enumerate((0.05, 0.02)):
      hold[:, k] = np.where(up & (dist < tol), hold[:, k] + 1, 0)
      new = (hold[:, k] >= need) & np.isnan(done[:, k])
      done[new, k] = (t + 1) * DT
  out = []
  for w, j in enumerate(jobs):
    att = int(grasps[w]) if is_rl[w] else ctrls[w].attempts
    out.append(dict(method=j["method"], cond=j.get("cond", ""), x=float(j["xy"][0]),
                    y=float(j["xy"][1]), yaw=float(j["yaw"]), lifted=bool(lifted[w]),
                    ok=bool(~np.isnan(done[w, 0])), strict=bool(~np.isnan(done[w, 1])),
                    t=float(done[w, 0]), attempts=att, key=j.get("key", "")))
  return out


def tune():
  """Grid search with other seeds than the test. A first coarse grid on the nominal position
  gave 100% for every roll = 0 setting, so this one breaks the tie
  where it is hard: cubes over the whole zone (yaw +-30 deg) with the camera error."""
  rng = np.random.default_rng(_SEED.value)
  jobs, reps = [], 24
  poses = [(np.array([rng.uniform(0.155, 0.255), rng.uniform(-0.13, 0.13)]),
            float(rng.uniform(-0.52, 0.52)), rng.uniform(-1, 1, 2) * _CAM.value / 1000)
           for _ in range(reps)]
  for gz, z, op, ps in itertools.product((-0.016, -0.008, 0.0, 0.008), (0.009, 0.014),
                                         (0.9, 1.3), (-1.0, 0.0, 1.0)):
    p = dict(roll=0.0, gap_y=0.0, gap_z=gz, z=z, open=op, pan_sign=ps)
    for xy, yaw, cam in poses:
      jobs.append(dict(method="camara", xy=xy, yaw=yaw, cam=cam, jerr=np.zeros(6), params=p,
                       key=json.dumps(p)))
  score = {}
  for x in simulate(jobs, 29.0, _SEED.value):
    score.setdefault(x["key"], []).append((x["ok"], x["ok"] and x["attempts"] == 1, x["strict"]))
  best = sorted(score.items(), key=lambda kv: -np.mean(kv[1], axis=0)[:2].sum())
  for k, v in best[:12] + best[-3:]:
    print(np.round(np.mean(v, axis=0), 2), k)
  PARAMS.write_text(best[0][0])


def run():
  rng = np.random.default_rng(_SEED.value)
  params = json.loads(PARAMS.read_text())
  jobs = []
  for cond in CONDITIONS:
    for k in range(_TRIALS.value):
      xy, yaw = cube_pose(cond, k, rng)
      cam = rng.uniform(-1, 1, 2) * _CAM.value / 1000
      err = np.r_[rng.uniform(-1, 1, 5) * np.radians(_JOINT_ERR.value), 0.0]
      for m in METHODS:
        jobs.append(dict(method=m, cond=cond, xy=xy, yaw=yaw, cam=cam, params=params,
                         jerr=np.zeros(6) if m == "fixo" else err))
  t0 = time.time()
  res = simulate(jobs, _SECONDS.value, _SEED.value)
  Path(_OUT.value).write_text(json.dumps(dict(seed=_SEED.value, joint_err=_JOINT_ERR.value,
                                              policy=politica.DEFAULT_POLICY.name, params=params,
                                              results=res)))
  print(f"{len(res)} episódios em {time.time() - t0:.0f} s -> {_OUT.value}")


def main(_):
  tune() if _MODE.value == "tune" else run()


if __name__ == "__main__":
  app.run(main)
