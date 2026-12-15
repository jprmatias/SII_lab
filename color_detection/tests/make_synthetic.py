"""Synthetic test scenes for classify_color (no MuJoCo needed).

Each scene mimics João's simulation: blue floor, yellow arm, white cube with
one colored face. Images are RGB uint8 arrays; the cube mask is exact.
"""

import numpy as np

FLOOR_BLUE = (40, 90, 200)
ARM_YELLOW = (240, 200, 20)
CUBE_WHITE = (235, 235, 235)

FACE_COLORS = {
    "red": (220, 30, 30),
    "red_wrap": (220, 20, 45),   # red with hue near 179 (tests the 2nd red range)
    "green": (30, 200, 40),
    "blue": (30, 40, 220),
}


def make_scene(face=None, size=(240, 320)):
    """Return (rgb, cube_mask). face = key of FACE_COLORS or None (all white)."""
    h, w = size
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:] = FLOOR_BLUE
    rgb[20:80, 20:120] = ARM_YELLOW
    rgb[100:160, 140:200] = CUBE_WHITE
    if face is not None:
        rgb[100:125, 140:200] = FACE_COLORS[face]
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[100:160, 140:200] = 255
    return rgb, mask
