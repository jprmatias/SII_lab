"""Open the MuJoCo web viewer with a trained SII policy (see README.md)."""
from absl import app

import sii_cell  # noqa: F401  (registers SIIPickCube)
from mujoco_playground.rl.rsl_rl import play

if __name__ == "__main__":
  app.run(play.main)
