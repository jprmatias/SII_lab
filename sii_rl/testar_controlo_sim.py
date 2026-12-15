"""Sim-in-the-loop test of the REAL-robot control code (real/controlo.py + real/politica.py).

The official SIIPickCube env is used only as the physics. Everything the robot sees is
built by our deploy code instead of the env:
  - joint velocity by finite differences (like the real arm),
  - the cube position from a "camera" estimate taken once at the start (with an error),
    then carried with the gripper once it holds the cube (CubeEstimator),
  - joint targets limited by the SafetyFilter (speed, range, floor).

Run in the WSL Playground venv:
  python testar_controlo_sim.py --worlds=64 --vmax=1.0 --cam_err_mm=8

Bins (v8, --drop): after the 2 s hold at the inspection point the controller target jumps
to a drop point above a bin (random side, inside the v8 training zone, at the drop height
of a 4.4 cm bin), exactly like executar_pick.py --largada rl. Once the cube estimate stays
within BIN_RELEASE_TOL for 0.5 s the gripper is opened and the cube falls (there is no bin
in the physics, it lands on the table). Reported: where it landed vs the drop point, and
how often that is inside a 9.5 cm and a 12.5 cm bin.
  python testar_controlo_sim.py --env=SIIPickCubeBins10dps --seconds=44 --soft_gripper \
      --cam_rate=0.3 --roll_max_deg=88 --drop --policy=policies/<v8>.deploy.npz
"""
import dataclasses
import sys
from pathlib import Path

from absl import app, flags
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "real"))
import sii_cell  # noqa: E402,F401
import controlo  # noqa: E402
import politica  # noqa: E402
import so101_real as r  # noqa: E402
from mujoco_playground._src.rl import env_registry  # noqa: E402

_WORLDS = flags.DEFINE_integer("worlds", 64, "Parallel episodes")
_SECONDS = flags.DEFINE_float("seconds", 10.0, "Episode length (s)")
_ENV = flags.DEFINE_string("env", "SIIPickCube",
                           "Physics env (its episode must last >= --seconds). Its own "
                           "observations are not used; a rate limiter in it is idempotent "
                           "with the SafetyFilter.")
_VMAX = flags.DEFINE_float("vmax", -1.0, "Max joint target speed for the arm (rad/s); "
                           "0 = none; -1 = the one the policy was trained with")
_CAM = flags.DEFINE_float("cam_err_mm", 8.0, "Camera error on the cube xy (uniform +-, mm)")
_FLOOR = flags.DEFINE_bool("floor", True, "Floor check on the commanded pose")
_SEED = flags.DEFINE_integer("seed", 0, "Random seed")
_ROLL_MAX = flags.DEFINE_float("roll_max_deg", 999.0, "Upper wrist roll limit (deg), e.g. 88 "
                               "= what the real wrist motor can reach with its zero at 3056")
_POLICY = flags.DEFINE_string("policy", str(politica.DEFAULT_POLICY), "deploy .npz")
_FLOOR_MIN = flags.DEFINE_float("floor_min", -0.030, "Floor limit (m), as executar_pick.py")
_CAM_RATE = flags.DEFINE_float("cam_rate", 0.0, "Probability per step that the camera sees "
                                "the cube on the table (0 = only at the start)")
_SOFT = flags.DEFINE_bool("soft_gripper", False,
                          "Emulate the real TPU fingers: the gripper READING goes to fully "
                          "closed even when it holds the cube (physics stays rigid), and the "
                          "controller uses its soft-gripper mode")
_JOINT_ERR = flags.DEFINE_float("joint_err_deg", 0.0, "Zero-calibration error per arm joint "
                                 "(uniform +-, deg, fixed per episode): the controller reads "
                                 "q + err and its targets land err off, as on the real arm")
_CUBE_TRUTH = flags.DEFINE_bool("cube_truth", False, "Test only: give the policy the true cube")
_VEL_TRUTH = flags.DEFINE_bool("vel_truth", False, "Test only: true joint velocity")
_DROP = flags.DEFINE_bool("drop", False, "After the hold, carry the cube to a bin and drop it")
_DROP_POLICY = flags.DEFINE_string("drop_policy", "", "deploy .npz for the transport "
                                   "(default: --policy)")
_DROP_SECONDS = flags.DEFINE_float("drop_seconds", 25.0, "Max transport time (s)")


def meas(env, device, suffix):
  m = env.device_layer.get_device(device).get_measurements(env.device_layer.sim)
  for k, v in m.items():
    if k.endswith(suffix):
      return v.detach().cpu().numpy().astype(np.float64)
  raise KeyError(f"{device}/{suffix}: {list(m)}")


def main(_):
  rng = np.random.default_rng(_SEED.value)
  joint_err = np.zeros((_WORLDS.value, 6))
  joint_err[:, :5] = rng.uniform(-1, 1, (_WORLDS.value, 5)) * np.radians(_JOINT_ERR.value)
  n = _WORLDS.value
  pol = politica.Policy(_POLICY.value)
  drop_pol = politica.Policy(_DROP_POLICY.value) if _DROP_POLICY.value else pol
  dt = pol.dt
  entry = env_registry.get(_ENV.value)
  env = entry.env_builder(nworld=n, device="cuda:0")
  env.reset()
  (action_key,) = env.action_spec().keys()
  model, data = r.load_model(with_board=False)
  joint_range = np.array([model.joint(j).range for j in r.JOINTS])
  joint_range[4, 1] = min(joint_range[4, 1], np.radians(_ROLL_MAX.value))
  floor_fn = (lambda q: r.lowest_gripper_z(model, data, q)) if _FLOOR.value else None
  trained = pol.meta.get("rate_limit")
  if _VMAX.value < 0:
    vmax, vmax_g = (trained["arm"], trained["gripper"]) if trained else (1e9, 1e9)
  else:
    vmax = _VMAX.value if _VMAX.value > 0 else 1e9
    # The gripper keeps the speed the policy was trained with (4 rad/s broke v7's timing).
    vmax_g = (trained["gripper"] if trained else 4.0) if _VMAX.value > 0 else 1e9

  q0 = meas(env, "robot_state", "joint_pos")
  cube0 = meas(env, "object", "xpos")
  target = meas(env, "target", "mocap_pos")
  cam_err = rng.uniform(-1, 1, (n, 2)) * _CAM.value / 1000
  ctrls = []
  for w in range(n):
    sf = controlo.SafetyFilter(dt, joint_range, vmax_arm=vmax, vmax_gripper=vmax_g,
                               floor_fn=floor_fn, floor_min=_FLOOR_MIN.value)
    c = controlo.Controller(pol, sf, target[w] if target.ndim == 2 else target,
                            soft_gripper=_SOFT.value)
    est = cube0[w].copy()
    est[:2] += cam_err[w]
    c.reset(q0[w], est)
    ctrls.append(c)

  steps = int(round(_SECONDS.value / dt))
  # --drop: per-world phase 0 pick, 1 transport, 2 released (gripper open), 3 landed
  import contentores
  geo = r.geo
  phase = np.zeros(n, int)
  drop_p = np.zeros((n, 3))
  drop_p[:, 0] = rng.uniform(*geo.BIN_DROP_X, n)
  drop_p[:, 1] = rng.uniform(*geo.BIN_DROP_ABS_Y, n) * rng.choice([-1, 1], n)
  drop_p[:, 2] = 0.044 + geo.BIN_WALL_CLEARANCE + geo.CUBE_HALF_NOMINAL
  t_phase = np.zeros(n)
  near = np.zeros(n, int)
  release_err = np.full(n, np.nan)     # estimate vs drop point when the gripper opens
  land_err = np.full(n, np.nan)        # where the cube landed vs the drop point (xy)
  true_err = np.full(n, np.nan)        # TRUE cube vs drop point (xy) when the gripper opens
  transport_time = np.full(n, np.nan)
  low_over_bin = np.zeros(n, bool)     # cube or fingers below a 4.4 cm wall near the bin
  held_q = np.zeros((n, 6))
  hold = np.zeros(n)
  best = np.zeros(n)
  lifted = np.zeros(n, bool)
  peak_qd = np.zeros(n)
  attached_at = np.full(n, np.nan)
  for t in range(steps):
    q = meas(env, "robot_state", "joint_pos")
    if _SOFT.value:
      # Real fin-ray fingers: when commanded closed, the reading goes to ~fully closed even
      # on the cube (-0.158 rad measured), no matter where the rigid sim jaws stopped.
      cmd_g = np.array([c.last_cmd[5] for c in ctrls])
      closing = cmd_g < q[:, 5]
      q[:, 5] = np.where(closing & (q[:, 5] < 0.3), np.maximum(cmd_g, -0.158), q[:, 5])
    ee = meas(env, "ee", "xpos")
    xmat = meas(env, "ee", "xmat")
    if _JOINT_ERR.value > 0:
      # Wrong zeros: the controller sees q + err, and the forward kinematics of that.
      q = q + joint_err
      for w in range(n):
        r.set_pose(model, data, q[w])
        site = data.site(r.EE_SITE)
        ee[w], xmat[w] = site.xpos, site.xmat.reshape(xmat[w].shape)
    qd = meas(env, "robot_state", "joint_vel")
    peak_qd = np.maximum(peak_qd, np.abs(qd[:, :5]).max(1))
    cube_now = meas(env, "object", "xpos")
    seen = rng.random(n) < _CAM_RATE.value
    seen &= cube_now[:, 2] < 0.02   # the camera model only gives positions on the table
    safe = np.empty((n, 6))
    for w, c in enumerate(ctrls):
      if phase[w] >= 2:                 # released: hold the arm, gripper open
        safe[w] = held_q[w]
        continue
      cam = None
      if seen[w]:
        cam = cube_now[w].copy()
        cam[:2] += cam_err[w] + rng.normal(0, 0.002, 2)
      safe[w], info = c.step(q[w], ee[w], xmat[w], cube_seen=cam,
                             cube_override=cube_now[w] if _CUBE_TRUTH.value else None,
                             qd_override=qd[w] if _VEL_TRUTH.value else None)
      if info["attached"] and np.isnan(attached_at[w]):
        attached_at[w] = t * dt
      if phase[w] == 1:
        bins_w = [{"name": "bin", "centre": drop_p[w, :2], "side": 0.125, "height": 0.044}]
        if t % 5 == 0 and contentores.bin_violation(
            cube_now[w], r.lowest_gripper_z(model, data, safe[w]), bins_w):
          low_over_bin[w] = True
        dist = np.linalg.norm(info["cube"] - drop_p[w])
        near[w] = near[w] + 1 if dist < geo.BIN_RELEASE_TOL else 0
        if near[w] >= int(round(0.5 / dt)):
          phase[w], t_phase[w] = 2, t * dt
          release_err[w] = dist
          true_err[w] = np.linalg.norm(cube_now[w, :2] - drop_p[w, :2])
          transport_time[w] = t * dt - transport_time[w]
          held_q[w] = safe[w].copy()
          held_q[w, 5] = 0.8
        elif t * dt - transport_time[w] > _DROP_SECONDS.value:
          phase[w] = 4                  # timed out: no release
    if _JOINT_ERR.value > 0:
      safe = safe - joint_err        # the motors reach target - err in the true angles
    action = (safe - pol.offset) / pol.scale
    env.step({action_key: torch.as_tensor(action, dtype=torch.float32, device="cuda:0")})
    cube = meas(env, "object", "xpos")
    # The controllers' own targets (the env may move its target: the bins env does).
    tgt = np.array([c.target for c in ctrls])
    dist = np.linalg.norm(cube - tgt, axis=-1)
    up = cube[:, 2] > 0.04
    lifted |= up
    in_hold = up & (dist < 0.02) & (phase == 0)
    hold = np.where(in_hold, hold + 1, np.where(phase == 0, 0, hold))
    best = np.maximum(best, hold)
    if _DROP.value:
      start = (phase == 0) & (hold >= int(round(2.0 / dt)))
      for w in np.where(start)[0]:
        phase[w] = 1
        transport_time[w] = t * dt      # start time for now, duration once released
        ctrls[w].policy = drop_pol
        ctrls[w].target = drop_p[w]
      for w in np.where((phase == 2) & (t * dt - t_phase > 1.5))[0]:
        phase[w] = 3
        land_err[w] = np.linalg.norm(cube[w, :2] - drop_p[w, :2])

  ok = best >= int(round(2.0 / dt))
  ev = {k: sum(c.safety.events[k] for c in ctrls) / n for k in ("speed", "range", "floor")}
  lost = np.mean([c.cube.lost for c in ctrls]) * 100
  print(f"{Path(_POLICY.value).name}: vmax={vmax if vmax < 1e8 else 0} rad/s, erro da câmara ±{_CAM.value:.0f} mm, chão={_FLOOR.value}, "
        f"cubo verdadeiro={_CUBE_TRUTH.value}, câmara em {_CAM_RATE.value*100:.0f}% dos passos, "
        f"{n} episódios de {_SECONDS.value:.0f} s")
  print(f"  levantou o cubo: {lifted.mean()*100:.1f}% | sucesso estrito (<2 cm, 2 s): "
        f"{ok.mean()*100:.1f}% | cubo ainda no ar no fim: {up.mean()*100:.1f}%")
  print(f"  agarrou (estimador) em média aos {np.nanmean(attached_at):.2f} s; "
        f"agarrado em {np.isfinite(attached_at).mean()*100:.0f}%; perdido {lost:.0f}%")
  print(f"  velocidade máx. das juntas (mediana dos episódios): {np.median(peak_qd):.2f} rad/s")
  print(f"  passos limitados por episódio: velocidade {ev['speed']:.0f}, gama {ev['range']:.0f}, "
        f"chão {ev['floor']:.0f} (de {steps})")
  # By where the cube started (robot frame): the real arm missed mostly in the corners.
  fails = np.array([c.cube.failed_grasps for c in ctrls])
  first = lifted & (fails == 0)
  x0, ay0 = cube0[:, 0], np.abs(cube0[:, 1])
  zones = {"centro (|y| < 5 cm)": ay0 < 0.05,
           "cantos (x < 18,5 ou > 23 cm, |y| > 6 cm)": ((x0 < 0.185) | (x0 > 0.23)) & (ay0 > 0.06)}
  zones["resto"] = ~(zones["centro (|y| < 5 cm)"] | zones["cantos (x < 18,5 ou > 23 cm, |y| > 6 cm)"])
  for name, m in zones.items():
    if m.any():
      print(f"  {name}: n={m.sum()}, levantou {lifted[m].mean()*100:.0f}%, à primeira "
            f"{first[m].mean()*100:.0f}%, sucesso estrito {ok[m].mean()*100:.0f}%")
  if _DROP.value:
    started = phase >= 1
    landed = phase == 3
    print(f"\nLARGADA ({drop_pol.path.name}), dos {started.sum()} episódios que chegaram à inspeção:")
    print(f"  largou (estimativa < {geo.BIN_RELEASE_TOL*100:.0f} cm durante 0,5 s): "
          f"{landed.sum()} | tempo esgotado: {(phase == 4).sum()} | ainda a caminho: "
          f"{(phase == 1).sum()} | a largar no fim: {(phase == 2).sum()}")
    if landed.any():
      le = land_err[landed] * 100
      print(f"  tempo de transporte: mediana {np.nanmedian(transport_time[landed]):.1f} s, "
            f"máx {np.nanmax(transport_time[landed]):.1f} s")
      te = true_err[landed] * 100
      print(f"  cubo VERDADEIRO ao abrir vs ponto de largada (xy): mediana {np.median(te):.1f} cm, "
            f"p90 {np.percentile(te, 90):.1f} cm  (a estimativa dizia < 1 cm)")
      print(f"  onde caiu vs ponto de largada: mediana {np.median(le):.1f} cm, p90 "
            f"{np.percentile(le, 90):.1f} cm, máx {le.max():.1f} cm")
      for side in (0.095, 0.125):
        b = {"side": side}
        radius = contentores.opening_half(b) - geo.CUBE_HALF_NOMINAL
        print(f"  dentro de um contentor de {side*100:.1f} cm (até {radius*100:.1f} cm do centro): "
              f"{np.mean(land_err[landed] <= radius)*100:.0f}% dos largados, "
              f"{np.sum(land_err[landed] <= radius) / max(started.sum(), 1) * 100:.0f}% dos que "
              f"chegaram à inspeção")
    print(f"  passou abaixo da parede perto do contentor: {low_over_bin[started].mean()*100:.0f}%")


if __name__ == "__main__":
  app.run(main)
