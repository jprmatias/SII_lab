"""The quality gate (SII/color_detection) applied to the SO-101 cell.

Their package is used UNCHANGED (their rule: never edit its .py files): colours,
thresholds and decision rules come from color_detection/config.json. What this file adds
is the SEARCH ZONE of each check, computed automatically instead of drawn by hand with
setup_zones.py:
  * floor check: around the cube found on the card by camara.py;
  * inspection: around the held cube, predicted by the arm kinematics and refined by
    looking for the white cube near that pixel (the camera model is approximate).
That way the zones follow the cube wherever it is and whatever pose shows it.

Their decision rules (quality_gate.py): red face = OK, green/blue face = REWORK; no
valid colour on the floor = UNKNOWN (inspect); no valid colour at the FINAL inspection
= REWORK (a cube is never accepted without a confirmed red face).
"""
import sys
from pathlib import Path

import cv2
import numpy as np

SII = Path(__file__).resolve().parents[2]          # the folder that contains color_detection/
sys.path.insert(0, str(SII))
from color_detection import QualityGate  # noqa: E402

ZONE_SIDES = 2.5        # floor search zone = this many cube sizes on each side of the cube
ZONE_SIDES_INSPECTION = 1.8   # inspection: tighter, so it stays on the card (inspecao.py)
WHITE_SEARCH = 2.0      # inspection: look for the white cube this many cube sizes around
                        # the predicted pixel (the projection can be off)


class Gate:
  def __init__(self, card_corners_px=None):
    self.gate = QualityGate(verbose=False)   # their config.json; zones are set per check
    self.white = self.gate.config["white"]
    # Zones are clipped to the card: their detector takes the beige table as "white".
    self.card = None
    if card_corners_px is not None:
      c = np.asarray(card_corners_px, float)
      # Largest axis-aligned box inside the (slightly trapezoidal) card, minus 6 px.
      xs, ys = np.sort(c[:, 0]), np.sort(c[:, 1])
      self.card = (xs[1] + 6, ys[1] + 6, xs[2] - 6, ys[2] - 6)

  # ---------------------------------------------------------------- zones ----
  def _set_zone(self, name, centre_px, cube_px, shape, sides=ZONE_SIDES):
    """Square zone of ZONE_SIDES cube sizes around centre_px, with the two size-dependent
    parameters derived from the cube like their setup_zones.py does."""
    h, w = shape[:2]
    half = sides * cube_px
    bx0, by0, bx1, by1 = self.card if self.card is not None else (0, 0, w, h)
    x0, y0 = max(bx0, centre_px[0] - half) / w, max(by0, centre_px[1] - half) / h
    x1, y1 = min(bx1, centre_px[0] + half) / w, min(by1, centre_px[1] + half) / h
    zone_h = (y1 - y0) * h
    zone_area = (x1 - x0) * w * zone_h
    visible = (1.4 * cube_px) ** 2          # a cube seen at an angle shows 2-3 faces
    self.gate.config["zones"][name] = {
        "roi": [x0, y0, x1, y1],
        "open_kernel_rel": max(0.06 * cube_px / zone_h, 1.0 / zone_h),   # 6 % of the cube side
        "max_cube_frac": min(0.9, 2 * visible / zone_area),
    }
    return (int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))

  def _white_near(self, bgr, centre_px, cube_px):
    """Centre of the white cube nearest to centre_px (inspection), or centre_px."""
    h, w = bgr.shape[:2]
    r = WHITE_SEARCH * cube_px
    x0, y0 = int(max(0, centre_px[0] - r)), int(max(0, centre_px[1] - r))
    x1, y1 = int(min(w, centre_px[0] + r)), int(min(h, centre_px[1] + r))
    if x1 <= x0 or y1 <= y0:
      return np.asarray(centre_px, float)
    hsv = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    white = ((hsv[..., 1] <= self.white["s_max"]) & (hsv[..., 2] >= self.white["v_min"]))
    white = cv2.morphologyEx(white.astype(np.uint8) * 255, cv2.MORPH_OPEN,
                             np.ones((3, 3), np.uint8))
    n, _, stats, cents = cv2.connectedComponentsWithStats(white)
    best, best_score = None, 0.0
    for i in range(1, n):
      area = stats[i, cv2.CC_STAT_AREA]
      bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
      if not 0.2 * cube_px ** 2 <= area <= 4 * cube_px ** 2 or min(bw, bh) < 0.5 * max(bw, bh):
        continue
      c = cents[i] + [x0, y0]
      score = area / (1.0 + (np.linalg.norm(c - centre_px) / cube_px) ** 2)
      if score > best_score:
        best, best_score = c, score
    return np.asarray(centre_px, float) if best is None else best

  # --------------------------------------------------------------- checks ----
  def floor(self, bgr, centre_px, cube_px):
    """Cube lying on the card, arm away. Returns their result dict (+ 'box')."""
    box = self._set_zone("sii_floor", centre_px, cube_px, bgr.shape)
    res = self.gate.check(bgr, "sii_floor", final=False, bgr=True)
    res["box"] = box
    return res

  def inspection(self, bgr, predicted_px, cube_px, final=False):
    """Cube held and shown to the camera. final=True: undecided -> REWORK."""
    centre = self._white_near(bgr, np.asarray(predicted_px, float), cube_px)
    box = self._set_zone("sii_inspection", centre, cube_px, bgr.shape, ZONE_SIDES_INSPECTION)
    res = self.gate.check(bgr, "sii_inspection", final=final, bgr=True)
    res["box"] = box
    res["predicted_px"] = [float(v) for v in predicted_px]
    return res


def vote(results):
    """Several frames of the same view -> one result: the majority among frames that saw a
    valid face colour (at least half of the frames), else the first undecided result."""
    seen = [r for r in results if r["face_visible"]]
    if len(seen) * 2 >= len(results) and seen:
      colours = [r["color"] for r in seen]
      colour = max(set(colours), key=colours.count)
      return next(r for r in seen if r["color"] == colour)
    return results[0]


def annotate(bgr, res, title):
  img = bgr.copy()
  x0, y0, x1, y1 = res["box"]
  colour = {"OK": (0, 200, 0), "REWORK": (0, 0, 255)}.get(res["decision"], (0, 200, 255))
  cv2.rectangle(img, (x0, y0), (x1, y1), colour, 2)
  if "predicted_px" in res:
    cv2.drawMarker(img, tuple(int(v) for v in res["predicted_px"]), (255, 255, 0),
                   cv2.MARKER_CROSS, 14, 2)
  ratios = " ".join(f"{k[0]}={v:.2f}" for k, v in res["ratios"].items())
  text = f"{title}: {res['decision']} ({res['status']}, {res['color']}) {ratios}"
  cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
  cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
  return img
