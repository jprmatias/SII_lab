"""Geometry of the SII cell, shared by training (sii_cell.py) and the real-robot scripts.

Pure constants, no MuJoCo Playground import, so the lab PC can use it too.
Robot base frame of the SO-101 model (metres): x forward, y left, z up.
"""

# Board (cartolina) A4: 297 mm across the robot (y) x 210 mm away from the robot (x).
BOARD_LENGTH_X = 0.210
BOARD_WIDTH_Y = 0.297
# In the lab the board is clamped UNDER the robot base. Its near 297 mm edge is ~2 cm
# behind the base front face (front face at x = 0.065 m in the model).
BASE_FRONT_X = 0.065
BOARD_UNDER_BASE = 0.02
BOARD_UNDER_BASE_TOL = 0.01             # +-1 cm: uncertainty of that measurement
BOARD_NEAR_X = BASE_FRONT_X - BOARD_UNDER_BASE       # 0.045
BOARD_FAR_X = BOARD_NEAR_X + BOARD_LENGTH_X          # 0.255

# Cube: 25 mm with +-2 mm size randomisation in training.
CUBE_HALF_RANGE = (0.0115, 0.0135)
CUBE_HALF_NOMINAL = 0.0125

# Pick zone: the far 10 cm of the board, whole width, plus error margins.
PICK_DEPTH = 0.10
DETECTION_TOL = 0.01                    # +-1 cm: cube placement / colour detection
PICK_PAD = BOARD_UNDER_BASE_TOL + DETECTION_TOL      # 0.02 (x margin, each side)
PICK_PAD_Y = 0.015                      # y margin beyond the board side edges
PICK_X = (BOARD_FAR_X - PICK_DEPTH - PICK_PAD, BOARD_FAR_X + PICK_PAD)   # 0.135-0.275
_HALF_Y = BOARD_WIDTH_Y / 2 - CUBE_HALF_RANGE[1] + PICK_PAD_Y            # 0.15
PICK_Y = (-_HALF_Y, _HALF_Y)

# Fixed inspection/hold point, with jitter used in training.
INSPECT = (0.17, 0.0, 0.12)
INSPECT_JITTER = (0.015, 0.015, 0.01)

# ---- Bins (v8 transport) ------------------------------------------------------------
# Two white bins, one on each side card (A4 portrait, touching the pink card). Measured
# print: 9.5-12.5 cm outside, at most 4.4 cm high. The policy never sees the bins: it gets
# a drop point (cube centre) chosen by the camera inside the bin opening, and the real
# script opens the gripper once the cube is within BIN_RELEASE_TOL of it.
# Where the side cards really are (measured through the camera on 11/12/2026): A4 portrait,
# but each slides ~4 cm under the pick card (only ~17 cm of its width shows) and they sit
# ~3 cm further from the robot than first assumed (was |y| 14.85-35.85, x -2.85..26.85 cm
# from the base front). Only the bin search and drawings use these, not the training.
SIDE_CARD_Y = (0.1485, 0.32)            # |y| of the visible side cards
SIDE_CARD_X = (BASE_FRONT_X + 0.005, BASE_FRONT_X + 0.285)     # 0.5-28.5 cm from the base front
BIN_OUTER_RANGE = (0.095, 0.125)        # m, outside side of the printed bins
BIN_WALL_HEIGHT = 0.044                 # m, tallest print
BIN_WALL_CLEARANCE = 0.025              # m, cube bottom above the wall top when dropping
# Drop points (cube centre) the v8 policy is trained to reach, both sides (sign of y).
# x/|y|: where the bin-centre reach analysis (26/11 calibration, pan -63..+73 deg) found
# feasible drop points, padded by 1 cm. z: lowest = wall + clearance + half cube.
BIN_DROP_X = (0.14, 0.25)
BIN_DROP_ABS_Y = (0.14, 0.23)
BIN_DROP_Z = (0.08, 0.12)
BIN_RELEASE_TOL = 0.01                  # m, cube-to-drop-point distance before opening


def board_to_robot(x_from_base_front_m, y_from_centreline_m):
  """Point measured with a ruler -> robot frame.

  x: distance from the FRONT FACE of the robot base, along the robot centreline.
  y: distance from the centreline (+ to the robot's left, - to its right).
  """
  return BASE_FRONT_X + x_from_base_front_m, y_from_centreline_m
