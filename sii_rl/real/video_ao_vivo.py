"""Live camera view in the browser, with what the program sees and decides.

executar_pick.py starts it automatically (disable with --sem-video). Open in the browser of
the Windows PC (WSL forwards localhost):   http://localhost:8090

Overlays:
  * cyan outline        the pink card (saved corners)
  * magenta cross       the cube found by the camera (computed as if lying on the table)
  * yellow circle       where the program thinks the cube is (on the table)
  * green circle        ... and that it is HELD (after the grasp is declared)
  * coloured square     the colour check, live, around the cube:
                        green = OK (red face), red = REWORK (green/blue face), grey = no colour
  * top lines           phase, time, grasp state; at the end the decision in large letters
  * zones (show_zones)  blue: pick zone the policy was trained on (cube centre); green: where
                        it grasps best at the first try; orange: where the CENTRE of each bin
                        top may be for the v8 drop; white dashes: side cards (bin search)
  * bottom-left list    set by preparar_celula.py: what is OK (green) / to fix (red)

It is also a standalone viewer (no robot, nothing moves):
  python real/video_ao_vivo.py --camera /dev/video0
"""
import argparse
import sys
import threading
import time
import unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import so101_real as r  # noqa: E402

PAGE = b"""<!doctype html><html><head><meta charset="utf-8"><title>SO-101 live</title>
<style>body{margin:0;background:#111;color:#ddd;font-family:sans-serif}
img{display:block;max-width:100%;margin:0 auto}p{text-align:center;margin:6px}</style></head>
<body><p>SO-101 cell &mdash; live camera (executar_pick.py)</p><img src="/stream"></body></html>"""

COLOURS = {"OK": (0, 200, 0), "REWORK": (0, 0, 255), "PICK FAILED": (0, 140, 255)}
ZONE_PICK, ZONE_BEST, ZONE_BIN, ZONE_CARD = (255, 140, 0), (80, 220, 80), (0, 165, 255), (255, 255, 255)
# Where the real arm grasped best at the first try (11/12/2026: centre line, x 18.8-25.8 cm).
BEST_X, BEST_ABS_Y = (0.185, 0.26), 0.05


def zone_polygons(cam_model, bin_height=0.0375):
  """[(kind, polygon px int32)] of the zones, projected once (the camera is fixed)."""
  import cell_geometry as geo

  def quad(x0, x1, y0, y1, z, n=16):
    pts = []
    for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)),
                 ((x0, y1), (x0, y0))):
      for k in range(n):
        f = k / n
        pts.append(cam_model.project(np.r_[a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), z])[0])
    return np.round(pts).astype(np.int32)

  out = [("pick", quad(*geo.PICK_X, *geo.PICK_Y, 0.0)),
         ("best", quad(*BEST_X, -BEST_ABS_Y, BEST_ABS_Y, 0.0))]
  for side in (1, -1):
    ys = sorted(side * v for v in geo.BIN_DROP_ABS_Y)
    out.append(("bin", quad(*geo.BIN_DROP_X, *ys, bin_height)))
    cy = sorted(side * v for v in geo.SIDE_CARD_Y)
    out.append(("card", quad(*geo.SIDE_CARD_X, *cy, 0.0)))
  return out


class LiveView:
  def __init__(self, camera, cam_model, port=8090, fps=8.0, width=960, live_gate=True,
               show_zones=True):
    self.camera, self.cam_model = camera, cam_model
    self.zones = None
    if show_zones:
      try:
        import contentores
        size = contentores.load_size()
        self.zones = zone_polygons(cam_model, size["height"] if size else 0.0375)
      except Exception as error:  # noqa: BLE001  (zones are only a drawing)
        print(f"(zonas não desenhadas: {error})")
    self.fps, self.width = fps, width
    self.state = {"phase": "à espera", "t0": time.monotonic()}
    self._lock = threading.Lock()
    self._jpeg = None
    self._stop = False
    self.gate = None
    if live_gate:
      import qualidade   # its own Gate: the main program's gate keeps its zones to itself
      self.gate = qualidade.Gate(cam_model.cam_cal.get("corners_px"))
    self._render = threading.Thread(target=self._render_loop, daemon=True)
    self._render.start()
    view = self

    class Handler(BaseHTTPRequestHandler):
      def log_message(self, *args):
        pass

      def do_GET(self):
        if self.path == "/stream":
          self.send_response(200)
          self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
          self.end_headers()
          try:
            while not view._stop:
              jpeg = view._jpeg
              if jpeg is not None:
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
              time.sleep(1.0 / view.fps)
          except (BrokenPipeError, ConnectionResetError):
            pass
        else:
          self.send_response(200)
          self.send_header("Content-Type", "text/html")
          self.end_headers()
          self.wfile.write(PAGE)

    self.server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    self.server.daemon_threads = True
    threading.Thread(target=self.server.serve_forever, daemon=True).start()
    self.url = f"http://localhost:{port}"

  def update(self, **kw):
    with self._lock:
      self.state.update(kw)

  def close(self):
    self._stop = True
    self.server.shutdown()

  # --------------------------------------------------------------------- drawing ----
  def _px(self, p):
    px, depth = self.cam_model.project(np.asarray(p, float))
    return tuple(int(v) for v in px), depth

  def _render_loop(self):
    while not self._stop:
      t0 = time.monotonic()
      frame, _ = self.camera.read()
      if frame is not None:
        with self._lock:
          st = dict(self.state)
        try:
          img = self._draw(frame, st)
          h, w = img.shape[:2]
          if w > self.width:
            img = cv2.resize(img, (self.width, int(h * self.width / w)), interpolation=cv2.INTER_AREA)
          ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
          if ok:
            self._jpeg = buf.tobytes()
        except Exception as error:  # noqa: BLE001  (never let the viewer stop the robot)
          self.state["phase"] = f"(viewer error: {error})"
      time.sleep(max(0.0, 1.0 / self.fps - (time.monotonic() - t0)))

  def _draw_zones(self, img):
    over = img.copy()
    for kind, poly in self.zones:
      if kind in ("best", "bin"):
        cv2.fillPoly(over, [poly], ZONE_BEST if kind == "best" else ZONE_BIN)
    cv2.addWeighted(over, 0.22, img, 0.78, 0, img)
    for kind, poly in self.zones:
      if kind == "card":
        for i in range(0, len(poly) - 1, 2):
          cv2.line(img, tuple(poly[i]), tuple(poly[i + 1]), ZONE_CARD, 1, cv2.LINE_AA)
      else:
        colour = {"pick": ZONE_PICK, "best": ZONE_BEST, "bin": ZONE_BIN}[kind]
        cv2.polylines(img, [poly], True, colour, 2, cv2.LINE_AA)

  def _draw(self, bgr, st):
    img = bgr.copy()
    if self.zones is not None:
      self._draw_zones(img)
    corners = self.cam_model.cam_cal.get("corners_px")
    if corners is not None:
      cv2.polylines(img, [np.array(corners, np.int32)], True, (255, 255, 0), 2)
    if st.get("bins") is not None:      # set by executar_pick --largada (contentores.py)
      import contentores
      for s in st["bins"]["spots"]:
        top, _ = contentores.outline_px(self.cam_model, s)
        role = ("REWORK" if st["bins"]["REWORK"] is s else "OK" if st["bins"]["OK"] is s
                else s.get("state", "?"))
        colour = COLOURS.get(role, (0, 200, 255))
        cv2.polylines(img, [np.round(top).astype(np.int32)], True, colour, 2)
        self._text(img, f"bin {role}", tuple(np.round(np.mean(top, axis=0)).astype(int) + [-40, 0]),
                   colour, 0.6)
    if st.get("seen") is not None:
      p, _ = self._px(st["seen"])
      cv2.drawMarker(img, p, (255, 0, 255), cv2.MARKER_CROSS, 22, 2)
    cube, held = st.get("cube"), bool(st.get("attached"))
    if cube is not None:
      p, depth = self._px(cube)
      rad = max(8, int(self.cam_model.cube_px(depth) * 0.8))
      cv2.circle(img, p, rad, (0, 220, 0) if held else (0, 220, 255), 2)
      if self.gate is not None and not st.get("gate"):
        self._live_colour(img, bgr, p, self.cam_model.cube_px(depth), held)
    gate = st.get("gate")
    if gate is not None:
      x0, y0, x1, y1 = gate["box"]
      colour = COLOURS.get(gate["decision"], (160, 160, 160))
      cv2.rectangle(img, (x0, y0), (x1, y1), colour, 3)
      self._text(img, f"{gate.get('title', 'check')}: {gate['decision']} ({gate['status']}, "
                      f"{gate['color']})", (x0, max(20, y0 - 10)), colour, 0.6)
    elapsed = time.monotonic() - st["t0"]
    lines = [f"{st.get('phase', '')}", f"t = {elapsed:5.1f} s"]
    if st.get("grasp_info"):
      lines.append(st["grasp_info"])
    for i, line in enumerate(lines):
      self._text(img, line, (12, 32 + 30 * i), (255, 255, 255), 0.8)
    checklist = st.get("checklist") or []
    for i, (ok, text) in enumerate(checklist):
      y = img.shape[0] - 20 - 30 * (len(checklist) - 1 - i)
      self._text(img, ("[OK] " if ok else "[!!] ") + text, (12, y),
                 (0, 210, 0) if ok else (0, 0, 255), 0.65)
    if st.get("decision"):
      colour = COLOURS.get(st["decision"], (255, 255, 255))
      self._text(img, f"DECISION: {st['decision']}", (12, img.shape[0] - 24), colour, 1.4, 3)
      if st.get("decided_at"):
        self._text(img, str(st["decided_at"]), (12, img.shape[0] - 70), colour, 0.7)
    return img

  def _live_colour(self, img, bgr, centre, cube_px, held):
    """The colour check around the cube, on this frame (display only)."""
    if held:
      res = self.gate.inspection(bgr, centre, cube_px, final=False)
    else:
      res = self.gate.floor(bgr, centre, cube_px)
    x0, y0, x1, y1 = res["box"]
    colour = COLOURS.get(res["decision"], (160, 160, 160))
    cv2.rectangle(img, (x0, y0), (x1, y1), colour, 2)
    ratios = " ".join(f"{k[0]}={v:.2f}" for k, v in res["ratios"].items())
    self._text(img, f"live colour: {res['color'] or '-'}  {ratios}", (x0, y1 + 22), colour, 0.55)

  @staticmethod
  def _text(img, text, org, colour, scale, thick=2):
    # OpenCV draws ASCII only: "câmara" -> "camara"
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick)


def main():
  """Standalone: camera + card + cube + live colour, no robot."""
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  p.add_argument("--camera", default="/dev/video0")
  p.add_argument("--porta", type=int, default=8090)
  args = p.parse_args()
  import camara
  import inspecao
  cal = r.load_calibration()
  cam = camara.Camera(args.camera)
  loc = camara.CubeLocator(cal)
  view = LiveView(cam, inspecao.CameraModel(cal), port=args.porta)
  view.update(phase="só câmara (sem robô)")
  print(f"Vídeo ao vivo: {view.url}   (Ctrl+C para sair)")
  try:
    while True:
      frame, _ = cam.read()
      det = loc.detect(frame)
      if det["cube"] is not None:
        view.update(seen=det["cube"]["robot_m"], cube=det["cube"]["robot_m"])
      else:
        view.update(seen=None, cube=None)
      time.sleep(0.2)
  except KeyboardInterrupt:
    pass
  finally:
    view.close()
    cam.close()


if __name__ == "__main__":
  main()
