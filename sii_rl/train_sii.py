"""Train the SII cell task with MuJoCo Playground's RSL-RL trainer.

Run inside the WSL venv (see README.md):
  python train_sii.py --env=SIIPickCube --logdir=$HOME/sii_playground/logs/sii_pick_cube
"""
from absl import app

import sii_cell  # noqa: F401  (registers SIIPickCube)
from mujoco_playground.rl.rsl_rl import train

if __name__ == "__main__":
  app.run(train.main)
