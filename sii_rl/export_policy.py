"""Export a SIIPickCube policy for the real robot (no MuJoCo Playground needed there).

Run in the WSL Playground venv:
  python export_policy.py --resume_path=policies/sii_pick_cube_v4_model900.pt

Writes next to the checkpoint:
  <name>.deploy.npz   actor weights, observation normalizer, action scale/offset,
                      control timestep, hover pose, inspection target
  <name>.golden.npz   a recorded simulated episode: raw measurements, the observation
                      the training env computed (without noise) and the action of the
                      official inference policy. real/politica.py must reproduce both.
"""
import dataclasses
import json
import sys
from pathlib import Path

from absl import app, flags
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sii_cell  # noqa: E402,F401  (registers SIIPickCube)
from mujoco_playground._src.rl import env_registry  # noqa: E402
from mujoco_playground._src.rl.rsl_rl import checkpoint, vecenv_wrapper  # noqa: E402
from rsl_rl import runners  # noqa: E402

_RESUME = flags.DEFINE_string("resume_path", None, "Policy checkpoint (.pt)", required=True)
_STEPS = flags.DEFINE_integer("golden_steps", 120, "Steps per golden episode")
_TRAIN_ENV = flags.DEFINE_string("train_env", "SIIPickCube",
                                 "Env the policy was trained in (only recorded in meta)")
_WORLDS = flags.DEFINE_integer("golden_worlds", 4, "Parallel golden episodes")


def measurement(env, device, suffix):
  meas = env.device_layer.get_device(device).get_measurements(env.device_layer.sim)
  for key, value in meas.items():
    if key.endswith(suffix):
      return value.detach().cpu().numpy().astype(np.float64)
  raise KeyError(f"{device}: no '{suffix}' in {list(meas)}")


def main(_):
  ckpt_path = Path(_RESUME.value).resolve()
  entry = env_registry.get("SIIPickCube")
  env_cfg = sii_cell.sii_pick_cube_env()

  # ---- constants from the training config ------------------------------------------
  proc = env_cfg.task_layer.command_processors["action_scale"].runtime_params
  scale = np.asarray(proc["scale"], np.float64)
  offset = np.asarray(proc["offset"], np.float64)
  dt = float(env_cfg.sim.control_timestep)
  home = np.asarray(env_cfg.device_layer.devices["robot_state"].runtime_params["home_qpos"],
                    np.float64)

  # ---- weights ------------------------------------------------------------------------
  sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["actor_state_dict"]
  weights = {k.replace(".", "_"): v.detach().cpu().numpy().astype(np.float64)
             for k, v in sd.items() if k.startswith("mlp.")}

  # ---- official env + inference policy, to record golden data -------------------------
  n = _WORLDS.value
  cfg = entry.runner_cfg
  cfg.nworld = n
  env = entry.env_builder(nworld=n, device="cuda:0")
  wrapped = vecenv_wrapper.RslRlVecEnvWrapper(env, clip_actions=cfg.clip_actions,
                                              cfg=cfg.vecenv_wrapper_cfg)
  runner = runners.OnPolicyRunner(wrapped, dataclasses.asdict(cfg), device="cuda:0")
  runner.load(checkpoint.read_checkpoint(str(ckpt_path)), map_location="cuda:0")
  policy = runner.get_inference_policy(device="cuda:0")
  actor = runner.alg.actor if hasattr(runner.alg, "actor") else None
  norm = None
  for module in ([actor] if actor is not None else []) + [getattr(runner.alg, "policy", None)]:
    if module is not None and hasattr(module, "obs_normalizer"):
      norm = module.obs_normalizer
      break
  eps = float(getattr(norm, "eps", 1e-2)) if norm is not None else 1e-2
  print("normalizer:", type(norm).__name__ if norm is not None else None, "eps", eps)

  rec = {k: [] for k in ("joint_pos", "joint_vel", "home", "ee", "object", "target",
                          "last_action", "obs_critic", "obs_policy", "action", "ctrl")}
  obs = wrapped.get_observations()
  with torch.inference_mode():
    for _ in range(_STEPS.value):
      rec["joint_pos"].append(measurement(env, "robot_state", "joint_pos"))
      rec["joint_vel"].append(measurement(env, "robot_state", "joint_vel"))
      rec["home"].append(measurement(env, "robot_state", "home_qpos"))
      rec["ee"].append(measurement(env, "ee", "xpos"))
      rec["object"].append(measurement(env, "object", "xpos"))
      rec["target"].append(measurement(env, "target", "mocap_pos"))
      rec["obs_critic"].append(obs["critic"].detach().cpu().numpy().astype(np.float64))
      rec["obs_policy"].append(obs["policy"].detach().cpu().numpy().astype(np.float64))
      action = policy(obs)
      rec["action"].append(action.detach().cpu().numpy().astype(np.float64))
      obs, *_ = wrapped.step(action)
      ctrl = None
      try:
        ctrl = env.device_layer.sim.data.ctrl  # absolute joint targets sent to the sim
        ctrl = ctrl.detach().cpu().numpy().astype(np.float64)
      except Exception:  # noqa: BLE001
        ctrl = np.full((n, 6), np.nan)
      rec["ctrl"].append(ctrl)
  # last_action observed at step t = action applied at step t-1 (0 at the start)
  acts = np.array(rec["action"])
  rec["last_action"] = np.concatenate([np.zeros_like(acts[:1]), acts[:-1]])
  golden = {k: np.array(v) for k, v in rec.items()}

  out = ckpt_path.with_suffix("")
  meta = {"checkpoint": ckpt_path.name, "env": "SIIPickCube", "control_timestep": dt,
          "obs_order": ["joint_pos - home (6)", "joint_vel (6)", "object - ee (3)",
                        "target - object (3)", "last_action (6)"],
          "action_to_ctrl": "ctrl = offset + scale * action (absolute joint targets, rad)",
          "normalizer_eps": eps, "train_env": _TRAIN_ENV.value,
          # Joint target speed limit used in training (rad/s): the real arm must use the
          # same one (executar_pick.py reads it). None = trained without a limit.
          "rate_limit": ({"arm": sii_cell.RATE_LIMITS[_TRAIN_ENV.value][0],
                          "gripper": sii_cell.RATE_LIMITS[_TRAIN_ENV.value][1]}
                         if _TRAIN_ENV.value in sii_cell.RATE_LIMITS else None)}
  np.savez(str(out) + ".deploy.npz", **weights,
           obs_mean=sd["obs_normalizer._mean"].cpu().numpy().astype(np.float64),
           obs_std=sd["obs_normalizer._std"].cpu().numpy().astype(np.float64),
           normalizer_eps=eps, action_scale=scale, action_offset=offset,
           control_timestep=dt, home_qpos=home,
           target=golden["target"][0, 0], meta=json.dumps(meta))
  np.savez(str(out) + ".golden.npz", **golden)
  print(json.dumps(meta, indent=2))
  print("scale", np.round(scale, 4).tolist(), "\noffset", np.round(offset, 4).tolist())
  print("ctrl recorded:", not np.isnan(golden["ctrl"]).all())
  print("wrote", str(out) + ".deploy.npz", "and .golden.npz")


if __name__ == "__main__":
  app.run(main)
