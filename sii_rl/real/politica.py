"""The trained policy, standalone (numpy only): observation, actor and action mapping.

Loads the file written by export_policy.py (policies/<name>.deploy.npz). The observation
is built exactly like the SIIPickCube training env (24 values, in this order):
  joint_pos - home (6) | joint_vel (6) | object - ee (3) | target - object (3) | last_action (6)
and the action is mapped to ABSOLUTE joint targets like the env does:
  ctrl = offset + scale * action      (rad, gripper included, model units)

`python real/politica.py` checks this file against the golden episode recorded in the
official training env (<name>.golden.npz): observations and actions must match.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# v7: trained with the deploy errors and the 10 deg/s speed limit of the first real tests.
# v7.1 (11/12/2026): v7 fine-tuned with more corner cubes and +-2 deg zero error. In sim
# with +-2 deg calibration error it holds the cube at the inspection point in 77% vs 68%
# (v7). The previous one: policies/sii_pick_cube_v7_model1600.deploy.npz.
DEFAULT_POLICY = ROOT / "policies" / "sii_pick_cube_v71_model2500.deploy.npz"


class Policy:
  def __init__(self, path=DEFAULT_POLICY):
    f = np.load(path)
    self.path = Path(path)
    self.layers = [(f[f"mlp_{i}_weight"], f[f"mlp_{i}_bias"]) for i in (0, 2, 4, 6)]
    self.mean = f["obs_mean"].reshape(-1)
    self.std = f["obs_std"].reshape(-1)
    self.eps = float(f["normalizer_eps"])
    self.scale = f["action_scale"]
    self.offset = f["action_offset"]
    self.dt = float(f["control_timestep"])
    self.home = f["home_qpos"]
    self.target = f["target"]
    self.meta = json.loads(str(f["meta"]))

  @staticmethod
  def observation(joint_pos, joint_vel, home, ee, cube, target, last_action):
    return np.concatenate([np.asarray(joint_pos) - home, joint_vel, np.asarray(cube) - ee,
                           np.asarray(target) - cube, last_action], axis=-1)

  def action(self, obs):
    """Deterministic action (the mean of the Gaussian), shape (..., 6)."""
    x = (np.asarray(obs, np.float64) - self.mean) / (self.std + self.eps)
    for i, (w, b) in enumerate(self.layers):
      x = x @ w.T + b
      if i < len(self.layers) - 1:
        x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))  # ELU
    return x

  def to_ctrl(self, action):
    return self.offset + self.scale * np.asarray(action)


def check_golden(policy_path=DEFAULT_POLICY):
  """Compare with the official training env. Returns True if everything matches."""
  pol = Policy(policy_path)
  g = dict(np.load(str(policy_path).replace(".deploy.npz", ".golden.npz")))
  shape = g["action"].shape[:2]
  for k, v in g.items():  # some measurements are shared by all worlds: (steps, d)
    if v.ndim == 2:
      g[k] = np.broadcast_to(v[:, None, :], shape + v.shape[-1:])
    elif v.ndim == 3 and v.shape[1] == 1:
      g[k] = np.broadcast_to(v, shape + v.shape[-1:])
  obs = pol.observation(g["joint_pos"], g["joint_vel"], g["home"], g["ee"], g["object"],
                        g["target"], g["last_action"])
  err_obs = np.abs(obs - g["obs_critic"]).max()
  # The actor consumed the "policy" group (training noise on), so feed it that one.
  act = pol.action(g["obs_policy"])
  err_act = np.abs(act - g["action"]).max()
  # The env applies the action of step t, so ctrl recorded after step t = to_ctrl(action t).
  ctrl = pol.to_ctrl(g["action"])
  err_ctrl = np.nanmax(np.abs(ctrl - g["ctrl"])) if not np.isnan(g["ctrl"]).all() else np.nan
  steps, worlds = g["action"].shape[:2]
  print(f"golden: {steps} passos x {worlds} episódios, dt = {pol.dt*1000:.0f} ms")
  print(f"  observação (24): erro máx {err_obs:.2e}")
  print(f"  ação da política: erro máx {err_act:.2e}   (gama das ações: "
        f"{g['action'].min():.2f} .. {g['action'].max():.2f})")
  print(f"  alvos das juntas (ctrl): erro máx {err_ctrl:.2e}")
  ok = err_obs < 1e-4 and err_act < 1e-3 and (np.isnan(err_ctrl) or err_ctrl < 1e-4)
  print("OK: igual ao ambiente de treino." if ok else "DIFERENTE do ambiente de treino!")
  return ok


if __name__ == "__main__":
  sys.exit(0 if check_golden(*sys.argv[1:]) else 1)
