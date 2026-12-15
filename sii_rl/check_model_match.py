"""Prove that the robot model used by the real-robot scripts (models/so101_menagerie)
is the same one the policy was trained with (MuJoCo Playground SO-101, wrist camera
removed, as built by sii_cell.py). Run in the WSL venv:  python check_model_match.py
Exit status 1 if anything differs by more than 0.01 mm.
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "real"))
import sii_cell  # noqa: E402
import so101_real as r  # noqa: E402

mt = sii_cell.so101_without_wrist_camera().compile()
dt = mujoco.MjData(mt)
ml, dl = r.load_model(with_board=False)

problems = []
for name in r.JOINTS:
  a, b = mt.joint(name), ml.joint(name)
  if not (np.allclose(a.range, b.range) and np.allclose(mt.jnt_axis[a.id], ml.jnt_axis[b.id])):
    problems.append(f"joint {name}")
for i in range(mt.nbody):
  name = mt.body(i).name
  b = ml.body(name)
  if not (np.allclose(mt.body(i).pos, b.pos, atol=1e-6) and np.allclose(mt.body(i).quat, b.quat, atol=1e-6)):
    problems.append(f"body {name}")
if not np.allclose(mt.site(r.EE_SITE).pos, ml.site(r.EE_SITE).pos, atol=1e-6):
  problems.append("site gripperframe")

rng = np.random.default_rng(0)
worst = 0.0
for _ in range(2000):
  q = np.array([rng.uniform(*mt.joint(n).range) for n in r.JOINTS])
  for m, d in ((mt, dt), (ml, dl)):
    for n, v in zip(r.JOINTS, q):
      d.qpos[m.joint(n).qposadr[0]] = v
    mujoco.mj_kinematics(m, d)
  worst = max(worst, np.linalg.norm(dt.site(r.EE_SITE).xpos - dl.site(r.EE_SITE).xpos))

print(f"bodies {mt.nbody} vs {ml.nbody}, joints {mt.njnt} vs {ml.njnt}")
print(f"FK of '{r.EE_SITE}' over 2000 random poses: worst difference {worst * 1000:.4f} mm")
if problems or worst > 1e-5:
  print("DIFERENTE:", problems)
  sys.exit(1)
print("OK: o modelo local é idêntico ao do treino.")
