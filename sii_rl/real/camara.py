"""Fixed camera: find the pink board, then the cube on it, in ROBOT coordinates.

Uso (WSL ou Windows):
  python real/camara.py --camera /dev/video0            # uma foto, deteção, imagem anotada
  python real/camara.py --camera 0 --ao-vivo            # janela ao vivo (se houver ecrã)

What it does, every frame:
  1. Pink board: the largest pink region -> its 4 corners -> homography image <-> board.
     The corners are matched to the board by position: the edge closest to the top of
     the image is the edge under the robot (camera in front of the robot, facing it).
  2. Camera pose from that homography (focal length estimated from the homography
     itself), so a pixel can be turned into a ray.
  3. Cube: the largest blob inside the far part of the board that is not pink and has a
     cube colour (red, green, blue, yellow or white). Its centre pixel -> ray ->
     intersection with the plane z = cube half height. This avoids the parallax error of
     projecting the top of the cube onto the table (~2 cm with an oblique camera).
  4. Board -> ruler -> robot: x_ruler = FAR_EDGE - (210 mm - u), y = v - 148.5 mm + CENTRE_Y,
     then so101_real.ruler_to_robot (includes the board offset fitted from the touches).

FAR_EDGE (distance from the FRONT OF THE BASE to the far board edge) and CENTRE_Y are
measured once with a ruler and saved in calibration/camara.json (--medir-cartolina).
Read-only for the robot: this file never talks to the motors.
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import so101_real as r  # noqa: E402

geo = r.geo
CAM_CALIB = r.ROOT / "calibration" / "camara.json"
BOARD_U, BOARD_V = geo.BOARD_LENGTH_X * 1000, geo.BOARD_WIDTH_Y * 1000   # 210 x 297 mm

PINK = ((135, 70, 90), (174, 255, 255))   # OpenCV HSV: H 0..179
COLOURS = {  # name: list of (lo, hi) HSV ranges
    "vermelho": [((0, 110, 70), (7, 255, 255)), ((176, 110, 70), (179, 255, 255))],
    "verde": [((38, 70, 50), (88, 255, 255))],
    "azul": [((92, 80, 40), (132, 255, 255))],
    "amarelo": [((18, 90, 90), (36, 255, 255))],
    # Same "white" as the quality gate (color_detection/config.json: S <= 60,
    # V >= 110). The table is also this "white", but the search is limited to the card.
    "branco": [((0, 0, 110), (179, 60, 255))],
}
SEARCH_U_MIN = 70.0          # mm from the edge under the base: ignore the robot's area
EDGE_PAD_MM = 6.0            # the cube may overhang the board edge a little
PINK_AROUND_MIN = 0.45       # a cube on the board is mostly surrounded by pink
MAX_ELONGATION = 2.2         # a cube seen from any side is compact; table strips are long
# Blob area / its convex hull. A cube is a solid blob (~0.9); the strips of table between
# the board and the side sheets form thin "L" shapes (~0.1-0.3) that are mostly pink-ringed.
MIN_BLOB_SOLIDITY = 0.7
CORNER_MOVED_PX = 10.0       # saved board corners vs live ones: camera or board moved
# The side sheets (bins) touch the pick-up board, so the largest pink region can be all
# three sheets at once. Its corners are then NOT the board's corners:
MERGED_AREA_RATIO = 1.4      # live quad this much bigger than the saved one -> merged
MIN_SOLIDITY = 0.83          # pink area / its convex hull: one sheet 0.87-0.96, three 0.79
EDGE_SEARCH_PX = 40          # search the pink/table boundary this far around the far edge
EDGE_MOVED_MM = 5.0          # far edge this far from where it was saved -> moved
CUBE_SIZE_MM = (14.0, 48.0)  # accepted blob size on the board (sqrt of area)


def default_cam_calib():
  far = geo.BOARD_FAR_X - geo.BASE_FRONT_X   # 0.19 m nominal
  return {"far_edge_from_base_front_m": round(far, 4), "centre_y_m": 0.0, "measured": False}


def load_cam_calib(path=CAM_CALIB):
  path = Path(path)
  if path.exists():
    return json.loads(path.read_text(encoding="utf-8"))
  return default_cam_calib()


# ------------------------------------------------------------------- capture ----
WARMUP_S = 1.5   # seconds after opening before frames are trusted


class Camera:
  """OpenCV camera in a background thread; MJPG (YUYV gives green frames over usbipd)."""

  # 1280x720: the full (16:9) field of view at 24 fps through WSL. 640x480 is a cropped
  # 4:3 view with half the resolution (the colored face of the cube was ~10-20 px);
  # 1920x1080 only gives ~5 fps through WSL's USB/IP.
  def __init__(self, source, width=1280, height=720):
    src = int(source) if str(source).isdigit() else source
    backend = cv2.CAP_V4L2 if isinstance(src, str) and src.startswith("/dev/") else cv2.CAP_ANY
    self.cap = cv2.VideoCapture(src, backend)
    self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not self.cap.isOpened():
      raise RuntimeError(f"Não consegui abrir a câmara {source}")
    self.frame, self.stamp = None, 0.0
    self._stop = False
    self._lock = threading.Lock()
    self._thread = threading.Thread(target=self._run, daemon=True)
    self._thread.start()
    t0 = time.monotonic()
    while self.frame is None and time.monotonic() - t0 < 5:
      time.sleep(0.05)
    if self.frame is None:
      raise RuntimeError("A câmara abriu mas não deu imagens")
    # The first ~1 s of frames still adjust exposure/white balance: edges and colours move.
    time.sleep(max(0.0, WARMUP_S - (time.monotonic() - t0)))

  def _run(self):
    while not self._stop:
      ok, frame = self.cap.read()
      if ok:
        with self._lock:
          self.frame, self.stamp = frame, time.monotonic()

  def read(self):
    with self._lock:
      return None if self.frame is None else self.frame.copy(), self.stamp

  def close(self):
    self._stop = True
    self._thread.join(timeout=1)
    self.cap.release()


# ---------------------------------------------------------------- geometry ----
def find_board(bgr):
  """4 image corners of the pink board, ordered as board corners
  (u, v) = (0, 0), (210, 0), (210, 297), (0, 297) in mm, or None."""
  hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
  mask = cv2.inRange(hsv, *PINK)
  mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
  contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
  if not contours:
    return None, mask
  big = max(contours, key=cv2.contourArea)
  if cv2.contourArea(big) < 0.03 * bgr.shape[0] * bgr.shape[1]:
    return None, mask
  hull = cv2.convexHull(big)
  quad = None
  for eps in np.linspace(0.01, 0.08, 15):
    approx = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
    if len(approx) == 4:
      quad = approx.reshape(4, 2).astype(np.float64)
      break
  if quad is None:
    return None, mask
  # Order: the two corners highest in the image are the edge under the robot (u = 0).
  quad = quad[np.argsort(quad[:, 1])]
  near, far = quad[:2], quad[2:]
  near = near[np.argsort(near[:, 0])]   # image left = robot's right = v 0
  far = far[np.argsort(far[:, 0])]
  # (u, v): (0,0)=near-left, (210,0)=far-left, (210,297)=far-right, (0,297)=near-right
  return np.array([near[0], far[0], far[1], near[1]]), mask


def pink_solidity(mask):
  """Area of the largest pink region / area of its convex hull (1 = one clean sheet)."""
  contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
  if not contours:
    return 0.0
  big = max(contours, key=cv2.contourArea)
  hull = cv2.contourArea(cv2.convexHull(big))
  return float(cv2.contourArea(big) / hull) if hull > 0 else 0.0


def quad_area(corners):
  return float(cv2.contourArea(np.asarray(corners, np.float32)))


def far_edge_offset_mm(mask, corners):
  """Where the pink really ends, along the saved far edge (the edge with table beyond it).

  Works even when the side sheets touch the board. Returns mm along the board depth:
  0 = the pink ends exactly at the saved far edge; negative = it ends before (closer to
  the robot); positive = beyond. None if the edge cannot be seen."""
  c = np.asarray(corners, float)          # near-left, far-left, far-right, near-right
  down = (c[1] - c[0]) + (c[2] - c[3])
  down /= np.linalg.norm(down)
  to_board, _ = cv2.findHomography(c, BOARD_MM)
  h, w = mask.shape
  found = []
  for f in np.linspace(0.2, 0.8, 9):      # away from the corners and the side sheets
    p0 = c[1] + f * (c[2] - c[1])
    steps = np.arange(-EDGE_SEARCH_PX, EDGE_SEARCH_PX + 1)
    pts = np.round(p0 + steps[:, None] * down).astype(int)
    if pts[:, 0].min() < 0 or pts[:, 1].min() < 0 or pts[:, 0].max() >= w or pts[:, 1].max() >= h:
      continue
    vals = mask[pts[:, 1], pts[:, 0]] > 0
    if not vals[:5].all():                # must start on pink (inside the board)
      continue
    off = np.flatnonzero(~vals)
    if off.size == 0:
      continue
    edge = p0 + (steps[off[0]] - 0.5) * down
    u = cv2.perspectiveTransform(edge.reshape(1, 1, 2), to_board)[0, 0, 0]
    found.append(u - BOARD_U)
  return float(np.median(found)) if len(found) >= 3 else None


BOARD_MM = np.array([[0, 0], [BOARD_U, 0], [BOARD_U, BOARD_V], [0, BOARD_V]], np.float64)


def camera_pose(corners_px, image_size):
  """K, R, t with board frame X = u (away from robot), Y = v (robot's left), Z up (mm)."""
  w, h = image_size
  hom, _ = cv2.findHomography(BOARD_MM, corners_px)
  cx, cy = w / 2, h / 2
  g1 = hom[:, 0] - np.array([cx, cy, 0]) * hom[2, 0]
  g2 = hom[:, 1] - np.array([cx, cy, 0]) * hom[2, 1]
  estimates = []
  den = g1[2] * g2[2]
  if abs(den) > 1e-12:
    estimates.append(-(g1[0] * g2[0] + g1[1] * g2[1]) / den)
  den = g1[2] ** 2 - g2[2] ** 2
  if abs(den) > 1e-12:
    estimates.append(-(g1[0] ** 2 + g1[1] ** 2 - g2[0] ** 2 - g2[1] ** 2) / den)
  # A typical USB webcam has f ~ 0.7..1.4 x the image width. The estimate from a single board
  # view is noisy when the board is seen nearly face-on, so keep it in a sane range.
  f = [np.sqrt(e) for e in estimates if e > 0]
  focal = float(np.clip(np.median(f), 0.6 * w, 1.6 * w)) if f else 0.9 * w
  k = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]])
  obj = np.c_[BOARD_MM, np.zeros(4)]
  ok, rvec, tvec = cv2.solvePnP(obj, corners_px, k, None, flags=cv2.SOLVEPNP_IPPE)
  rot, _ = cv2.Rodrigues(rvec)
  return k, rot, tvec.reshape(3), focal


def pixel_to_board(px, k, rot, t, z_mm):
  """Intersect the ray through pixel px with the plane Z = z_mm (board frame)."""
  ray_cam = np.linalg.solve(k, np.array([px[0], px[1], 1.0]))
  centre = -rot.T @ t
  ray = rot.T @ ray_cam
  s = (z_mm - centre[2]) / ray[2]
  return centre + s * ray


def board_to_robot(u_mm, v_mm, cam_cal, cal):
  x_ruler = cam_cal["far_edge_from_base_front_m"] - (BOARD_U - u_mm) / 1000
  y_ruler = (v_mm - BOARD_V / 2) / 1000 + cam_cal["centre_y_m"]
  x, y = r.ruler_to_robot(x_ruler, y_ruler, cal)
  return np.array([x, y, geo.CUBE_HALF_NOMINAL])


def find_cube(bgr, corners_px, k, rot, t):
  """Largest cube-coloured blob in the far part of the board -> (u, v) mm, colour, info."""
  hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
  hom_to_img, _ = cv2.findHomography(BOARD_MM, corners_px)
  e = EDGE_PAD_MM
  region = np.array([[SEARCH_U_MIN, -e], [BOARD_U + e, -e], [BOARD_U + e, BOARD_V + e],
                     [SEARCH_U_MIN, BOARD_V + e]], np.float64)
  pink = cv2.inRange(hsv, *PINK)
  region_px = cv2.perspectiveTransform(region[None], hom_to_img)[0]
  roi = np.zeros(bgr.shape[:2], np.uint8)
  cv2.fillConvexPoly(roi, region_px.astype(np.int32), 255)
  best = None
  for name, ranges in COLOURS.items():
    m = np.zeros_like(roi)
    for lo, hi in ranges:
      m |= cv2.inRange(hsv, lo, hi)
    m &= roi
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
      area_px = cv2.contourArea(c)
      if area_px < 30:
        continue
      mom = cv2.moments(c)
      centre_px = np.array([mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]])
      on_board = pixel_to_board(centre_px, k, rot, t, geo.CUBE_HALF_NOMINAL * 1000)
      # Blob size on the board: area in px scaled by the local mm-per-px.
      p2 = pixel_to_board(centre_px + [1, 0], k, rot, t, geo.CUBE_HALF_NOMINAL * 1000)
      p3 = pixel_to_board(centre_px + [0, 1], k, rot, t, geo.CUBE_HALF_NOMINAL * 1000)
      a, b = (p2 - on_board)[:2], (p3 - on_board)[:2]
      mm2_per_px = abs(a[0] * b[1] - a[1] * b[0])
      size_mm = float(np.sqrt(area_px * mm2_per_px))
      if not CUBE_SIZE_MM[0] <= size_mm <= CUBE_SIZE_MM[1]:
        continue
      # Ring around the blob: on the board it is mostly pink; the table is not.
      blob = np.zeros_like(roi)
      cv2.drawContours(blob, [c], -1, 255, -1)
      ring = cv2.dilate(blob, np.ones((11, 11), np.uint8)) & ~blob
      pink_around = float((pink[ring > 0] > 0).mean()) if np.any(ring) else 0.0
      if pink_around < PINK_AROUND_MIN:
        continue
      hull_area = cv2.contourArea(cv2.convexHull(c))
      if hull_area <= 0 or area_px / hull_area < MIN_BLOB_SOLIDITY:
        continue
      (_, _), (rw, rh), _ = cv2.minAreaRect(c)
      if max(rw, rh) / max(min(rw, rh), 1.0) > MAX_ELONGATION:
        continue
      if best is None or area_px > best["area_px"]:
        best = {"colour": name, "area_px": area_px, "size_mm": size_mm,
                "pink_around": pink_around,
                "centre_px": centre_px, "uv_mm": on_board[:2], "contour": c}
  return best


class CubeLocator:
  """Board + cube detection on camera frames, returning ROBOT coordinates."""

  def __init__(self, cal, cam_cal=None):
    self.cal = cal
    self.cam_cal = cam_cal or load_cam_calib()

  def detect(self, bgr):
    live, mask = find_board(bgr)
    saved = self.cam_cal.get("corners_px")
    size = self.cam_cal.get("image_size")
    if saved is not None and size is not None and tuple(size) != (bgr.shape[1], bgr.shape[0]):
      raise RuntimeError(f"A cartolina foi fixada a {size[0]}x{size[1]} mas a imagem tem "
                         f"{bgr.shape[1]}x{bgr.shape[0]}: corram camara.py --fixar-cartolina")
    out = {"board": live is not None or saved is not None, "cube": None, "moved_px": None,
           "merged": False, "edge_ok": None}
    if saved is not None:
      corners = np.array(saved, float)   # camera is fixed: use the corners saved unoccluded
      if live is not None and quad_area(live) > MERGED_AREA_RATIO * quad_area(corners):
        # The side sheets joined the board: the live corners mean nothing. Check instead
        # that the saved far edge still sits on the pink/table boundary.
        out["merged"] = True
        off = far_edge_offset_mm(mask, corners)
        out["edge_mm"] = off
        out["edge_ok"] = None if off is None else abs(off) <= EDGE_MOVED_MM
      elif live is not None:
        out["moved_px"] = float(np.abs(live - corners).max())
    else:
      corners = live
    if corners is None:
      return out
    k, rot, t, focal = camera_pose(corners, (bgr.shape[1], bgr.shape[0]))
    out.update(corners=corners, focal=focal, cam_height_mm=float((-rot.T @ t)[2]))
    cube = find_cube(bgr, corners, k, rot, t)
    if cube is not None:
      cube["robot_m"] = board_to_robot(*cube["uv_mm"], self.cam_cal, self.cal)
      out["cube"] = cube
    return out

  def locate(self, camera, seconds=1.0, max_spread_m=0.004):
    """Average the cube position over a short time; refuse if it jumps around."""
    pts, colours, last = [], [], None
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
      frame, _ = camera.read()
      det = self.detect(frame)
      last = (frame, det)
      if det["cube"] is not None:
        pts.append(det["cube"]["robot_m"])
        colours.append(det["cube"]["colour"])
      time.sleep(0.03)
    if len(pts) < 5:
      return None, last
    pts = np.array(pts)
    spread = float(np.linalg.norm(pts.std(0)[:2]) * 2)
    if spread > max_spread_m:
      return None, last
    colour = max(set(colours), key=colours.count)
    return {"robot_m": np.median(pts, 0), "colour": colour, "spread_m": spread,
            "n": len(pts)}, last


class CubeTracker:
  """Runs the detection continuously in a background thread during an episode.

  latest() returns (robot position of the cube, its timestamp) or (None, 0). Only
  positions on the table make sense (the ray is intersected with z = cube half height);
  the control code ignores them once the cube is held."""

  def __init__(self, camera, locator):
    self.camera, self.locator = camera, locator
    self._pos, self._stamp = None, 0.0
    self._stop = False
    self._lock = threading.Lock()
    self.frames = self.hits = 0
    self._thread = threading.Thread(target=self._run, daemon=True)
    self._thread.start()

  def _run(self):
    last = 0.0
    while not self._stop:
      frame, stamp = self.camera.read()
      if frame is None or stamp == last:
        time.sleep(0.005)
        continue
      last = stamp
      det = self.locator.detect(frame)
      self.frames += 1
      if det["cube"] is not None:
        self.hits += 1
        with self._lock:
          self._pos, self._stamp = det["cube"]["robot_m"], stamp

  def latest(self):
    with self._lock:
      return self._pos, self._stamp

  def close(self):
    self._stop = True
    self._thread.join(timeout=1)


def annotate(bgr, det):
  img = bgr.copy()
  if det.get("corners") is not None:
    c = det["corners"].astype(int)
    cv2.polylines(img, [c], True, (255, 255, 0), 2)
    cv2.putText(img, "base", tuple(((c[0] + c[3]) // 2 + [-20, -6]).tolist()),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
  cube = det.get("cube")
  if cube is not None:
    cv2.drawContours(img, [cube["contour"]], -1, (0, 255, 255), 2)
    x, y = cube["robot_m"][:2]
    label = f"{cube['colour']} x={x*100:.1f} y={y*100:.1f} cm ({cube['size_mm']:.0f} mm)"
    p = tuple(cube["centre_px"].astype(int) + [8, -8])
    cv2.putText(img, label, p, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
    cv2.putText(img, label, p, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
  return img


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  p.add_argument("--camera", default="/dev/video0", help="/dev/videoN (WSL) ou índice (Windows)")
  p.add_argument("--calib", default=str(r.CALIBRATION))
  p.add_argument("--ao-vivo", action="store_true", help="Janela ao vivo (precisa de ecrã)")
  p.add_argument("--imagem", help="Usar uma imagem gravada em vez da câmara")
  p.add_argument("--fixar-cartolina", action="store_true",
                 help="Gravar os cantos da cartolina (sem mãos nem cubo por cima)")
  p.add_argument("--medir-cartolina", nargs=2, type=float, metavar=("BORDA_CM", "CENTRO_Y_CM"),
                 help="Gravar a distância da frente da base à borda de cima da cartolina e "
                      "o desvio lateral do centro da cartolina (cm)")
  args = p.parse_args()

  if args.medir_cartolina:
    data = load_cam_calib()
    data.update({"far_edge_from_base_front_m": args.medir_cartolina[0] / 100,
                 "centre_y_m": args.medir_cartolina[1] / 100, "measured": True})
    CAM_CALIB.parent.mkdir(parents=True, exist_ok=True)
    CAM_CALIB.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Gravado em {CAM_CALIB}: {data}")
    return
  if args.fixar_cartolina:
    cam = Camera(args.camera)
    try:
      found = []
      t0 = time.monotonic()
      while time.monotonic() - t0 < 2.0:
        frame, _ = cam.read()
        corners, _ = find_board(frame)
        if corners is not None:
          found.append(corners)
        time.sleep(0.05)
    finally:
      cam.close()
    if len(found) < 10:
      raise SystemExit("Não vi a cartolina inteira. Tirem as mãos e objetos e repitam.")
    solidity = pink_solidity(find_board(frame)[1])
    old = load_cam_calib().get("corners_px")
    if solidity < MIN_SOLIDITY or (old is not None and quad_area(np.median(found, 0))
                                   > MERGED_AREA_RATIO * quad_area(old)):
      raise SystemExit("A mancha rosa não é só a cartolina do pick-up (as cartolinas laterais "
                       "estão encostadas a ela?). Para fixar os cantos, tirem ou afastem as "
                       "cartolinas laterais, repitam, e depois voltem a pô-las. NÃO gravei nada.")
    found = np.array(found)
    spread = float(np.abs(found - np.median(found, 0)).max())
    if spread > 4:
      raise SystemExit(f"Os cantos oscilam {spread:.0f} px. Há algo a tapar a cartolina?")
    data = load_cam_calib()
    data["corners_px"] = np.median(found, 0).round(1).tolist()
    data["image_size"] = [int(frame.shape[1]), int(frame.shape[0])]
    CAM_CALIB.parent.mkdir(parents=True, exist_ok=True)
    CAM_CALIB.write_text(json.dumps(data, indent=2), encoding="utf-8")
    det = CubeLocator(r.load_calibration(args.calib), data).detect(frame)
    cv2.imwrite(str(r.ROOT / "calibration" / "camara_anotada.png"), annotate(frame, det))
    print(f"Cantos gravados em {CAM_CALIB}. Vejam calibration/camara_anotada.png: o "
          "contorno azul tem de coincidir com a cartolina.")
    return

  cal = r.load_calibration(args.calib)
  cam_cal = load_cam_calib()
  if not cam_cal.get("measured"):
    print("AVISO: a posição da cartolina não foi medida; uso o valor nominal "
          f"(borda de cima a {cam_cal['far_edge_from_base_front_m']*100:.1f} cm da frente da "
          "base). Meçam-na e corram: python real/camara.py --medir-cartolina BORDA CENTRO")
  loc = CubeLocator(cal, cam_cal)
  out_dir = r.ROOT / "calibration"

  if args.imagem:
    frame = cv2.imread(args.imagem)
    det = loc.detect(frame)
    cv2.imwrite(str(out_dir / "camara_anotada.png"), annotate(frame, det))
    print(det["cube"]["robot_m"] if det["cube"] else "sem cubo", "| cartolina:", det["board"])
    return

  cam = Camera(args.camera)
  try:
    if args.ao_vivo:
      while True:
        frame, _ = cam.read()
        det = loc.detect(frame)
        cv2.imshow("camara (q para sair)", annotate(frame, det))
        if cv2.waitKey(30) & 0xFF == ord("q"):
          break
      return
    result, (frame, det) = loc.locate(cam, seconds=1.0)
    path = out_dir / "camara_anotada.png"
    cv2.imwrite(str(path), annotate(frame, det))
    print(f"Imagem anotada: {path}")
    if not det["board"]:
      print("Não encontrei a cartolina rosa. Vejam a imagem anotada.")
      return
    print(f"Cartolina OK. Câmara a ~{det['cam_height_mm']/10:.0f} cm de altura, "
          f"focal estimada {det['focal']:.0f} px.")
    if cam_cal.get("corners_px") is None:
      print("AVISO: cantos da cartolina não gravados; corram --fixar-cartolina sem nada por "
            "cima da cartolina.")
    elif det["merged"]:
      print("(As cartolinas laterais estão encostadas à do pick-up: o programa vê-as como uma "
            "só mancha rosa e usa os cantos gravados.)")
      if det["edge_ok"] is None:
        print("AVISO: não consegui ver a borda de cima da cartolina para confirmar que nada "
              "mexeu. Confirmem o cubo com a régua.")
      elif det["edge_ok"]:
        print(f"Borda de cima da cartolina no sítio gravado ({det['edge_mm']:+.0f} mm): OK.")
      else:
        print(f"AVISO: a borda de cima da cartolina está a {det['edge_mm']:+.0f} mm de onde foi "
              "gravada: a câmara ou a cartolina mexeram e as posições do cubo saem erradas. "
              "Tirem as cartolinas laterais, corram --fixar-cartolina, meçam de novo a "
              "cartolina à régua (--medir-cartolina) e voltem a pô-las.")
    elif det["moved_px"] is not None and det["moved_px"] > CORNER_MOVED_PX:
      print(f"AVISO: a cartolina/câmara parece ter mexido {det['moved_px']:.0f} px desde "
            "--fixar-cartolina. Se sim, repitam-no.")
    if result is None:
      print("Cubo: não encontrado (ou a posição oscila). Vejam a imagem anotada.")
      return
    x, y, _ = result["robot_m"]
    xr = x - geo.BASE_FRONT_X - cal.get("board_offset_m", [0, 0])[0]
    yr = y - cal.get("board_offset_m", [0, 0])[1]
    print(f"Cubo {result['colour']}: robô x={x*100:.1f} y={y*100:.1f} cm | régua: "
          f"{xr*100:.1f} cm da frente da base, {yr*100:+.1f} cm da linha central "
          f"(oscilação {result['spread_m']*1000:.1f} mm, {result['n']} imagens)")
    in_x = geo.PICK_X[0] <= x <= geo.PICK_X[1]
    in_y = geo.PICK_Y[0] <= y <= geo.PICK_Y[1]
    print("Dentro da zona de pick." if in_x and in_y else
          "FORA da zona de pick (a política só foi treinada lá).")
  finally:
    cam.close()


if __name__ == "__main__":
  main()
