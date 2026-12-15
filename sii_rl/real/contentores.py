"""The two bins (OK and REWORK), found by the camera from their black tape marks.

Each bin carries black matte tape, ~2 cm high, centred on its FRONT wall (the wall
farthest from the robot, on the camera side), half-way up, with ~1 cm of white around it:
  * REWORK: ONE strip, ~8 cm long.
  * OK:     TWO short strips, ~3 cm each, with a ~2 cm gap between them (same ~8 cm total).
The bins are white like the side sheets and the table, so the camera does not look for
the bins themselves: it looks for these marks, then the bin centre is the mark centre
moved half a bin side away from the camera. Nothing is measured with a ruler; only the
bin SIZE is given once (--tamanho), because it sets that offset and the drop margin.

How a mark is recognised (each frame, only beside the pink card, on the side sheets):
  dark pixels (HSV V < DARK_V) -> blobs -> each blob is cut by the plane half-way up the
  wall: a tape strip is a band of the right height in the image (about 2 cm on a vertical
  wall), lying along the wall and 1.5-11 cm long. Cables and shadows fail these tests.
  One long strip = REWORK; two short strips side by side on the same wall = OK.
Fail-safe: exactly one REWORK mark and one OK mark, found in most of the frames, in the
same place; otherwise there is no result and the robot does not drop the cube.

Uso (WSL, venv do robô; não mexe nos motores):
  python real/contentores.py --tamanho 12.5 4.4          # uma vez: lado e altura (cm)
  python real/contentores.py                             # foto: onde estão OK e REWORK
  python real/contentores.py --imagem logs_real/foto.png # o mesmo numa imagem gravada
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import so101_real as r  # noqa: E402

geo = r.geo
BINS_CALIB = r.ROOT / "calibration" / "contentores.json"
WALL_FRACTION = 8.0 / 130.0     # wall thickness / outer side (the STL: 8 mm on 130 mm)
DROP_MARGIN = 0.010             # m: the cube must land this far inside the opening
DARK_V = 80                     # HSV V below this = tape
DARK_RATIO = 0.5          # ...or below half the white of the bins in the same image
DARK_V_MAX = 115          # never call brighter than this 'dark'
TAPE_HEIGHT = 0.02              # m
STRIP_LONG = (0.055, 0.11)      # m, REWORK strip length (along the wall)
STRIP_SHORT = (0.015, 0.045)    # m, each OK strip
PAIR_PITCH = (0.035, 0.075)     # m, centre-to-centre distance of the two OK strips
SAME_WALL = 0.02                # m, the two OK strips: this close across the wall
BAND_HEIGHT_RATIO = (0.45, 2.2) # measured / expected image height of a 2 cm band
ALONG_WALL_DEG = 25.0           # strip direction in the image vs the wall direction
FILL_MIN = 0.55                 # blob area / its rotated bounding box (a band is full)
WHITE_AROUND = 0.6              # fraction of the ring around a strip that is white (wall)
WHITE_S, WHITE_V = 60, 100      # "white" (HSV), as the colour gate (V a bit lower: shade)
# The bins always stand INSIDE the two pink side sheets (A4 portrait, touching the pick
# sheet, cell_geometry.SIDE_CARD_X/Y). The tape is searched only there (its front wall can
# be up to half a bin past the sheet's front edge) and a bin whose outline leaves the
# sheet by more than SHEET_TOL is refused (sheets placed by hand: a few cm of slack).
SHEET_TOL = 0.04
SEARCH_X = (geo.SIDE_CARD_X[0] - SHEET_TOL, geo.SIDE_CARD_X[1] + SHEET_TOL)
SEARCH_ABS_Y = (geo.SIDE_CARD_Y[0] - SHEET_TOL / 2, geo.SIDE_CARD_Y[1] + SHEET_TOL)
MIN_FRACTION = 0.6              # a mark must be found in this fraction of the frames
MAX_SPREAD = 0.015              # m, and its centre must agree across frames
TOO_CLOSE = 0.06                # m, the two bins cannot be closer than this


# ------------------------------------------------------------------ settings ----
def load_size(path=BINS_CALIB):
  """{'side': m, 'height': m} or None."""
  if not Path(path).exists():
    return None
  data = json.loads(Path(path).read_text(encoding="utf-8"))
  if "side_cm" not in data:
    return None
  return {"side": data["side_cm"] / 100, "height": data["height_cm"] / 100}


def save_size(side_cm, height_cm, path=BINS_CALIB):
  data = {"side_cm": side_cm, "height_cm": height_cm,
          "saved": datetime.now().isoformat(timespec="seconds"),
          "note": "Outer side and wall height of the bins (cm). Their positions are found "
                  "by the camera from the tape marks (REWORK: one strip; OK: two)."}
  Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


# ------------------------------------------------------------------ geometry ----
def opening_half(b):
  return b["side"] / 2 * (1 - 2 * WALL_FRACTION)


def safe_radius(b):
  """How far from the bin centre the cube centre may be when it is released (m)."""
  return opening_half(b) - geo.CUBE_HALF_NOMINAL - DROP_MARGIN


def drop_point(b):
  """Cube-centre target above the bin: wall top + clearance + half a cube."""
  z = b["height"] + geo.BIN_WALL_CLEARANCE + geo.CUBE_HALF_NOMINAL
  return np.array([b["centre"][0], b["centre"][1], max(z, geo.BIN_DROP_Z[0])])


def in_v8_zone(p):
  """Is the drop point inside the region the v8 policy was trained on?"""
  return (geo.BIN_DROP_X[0] <= p[0] <= geo.BIN_DROP_X[1]
          and geo.BIN_DROP_ABS_Y[0] <= abs(p[1]) <= geo.BIN_DROP_ABS_Y[1]
          and geo.BIN_DROP_Z[0] <= p[2] <= geo.BIN_DROP_Z[1])


def facing_normal(cam_model, xy):
  """Outward normal (xy) of the wall that carries the tape: the FRONT wall, the one
  farthest from the robot (+x), which always faces the camera (in front of the robot).
  A fixed wall, not "the one most facing the camera": from the camera, a bin on a side
  sheet shows its front and its inner walls at ~45 deg, and that choice would flip."""
  del cam_model, xy
  return np.array([1.0, 0.0])


def to_ruler_cm(xy, cal):
  dx, dy = cal.get("board_offset_m", [0.0, 0.0])
  return ((xy[0] - geo.BASE_FRONT_X - dx) * 100, (xy[1] - dy) * 100)


def outline_px(cam_model, b):
  """Image polygons of the bin: top rim and the camera-facing wall (for drawing)."""
  c, h, s = b["centre"], b["height"], b["side"] / 2
  top = [np.r_[c + [dx, dy], h] for dx, dy in ((-s, -s), (s, -s), (s, s), (-s, s))]
  n = facing_normal(cam_model, c)
  wc, t = c + n * s, np.array([-n[1], n[0]])
  wall = [np.r_[wc + k * s * t, z] for k, z in ((-1, 0), (1, 0), (1, h), (-1, h))]
  return ([cam_model.project(p)[0] for p in top], [cam_model.project(p)[0] for p in wall])


def pixel_to_robot(cam_model, px, z):
  """Robot-frame point where the ray through pixel px crosses the plane at height z (m)."""
  import camara
  b = camara.pixel_to_board(px, cam_model.k, cam_model.rot, cam_model.t, z * 1000)
  return cam_model.board_to_robot3(b)


# ----------------------------------------------------------------- detection ----
def search_mask(shape, cam_model, z):
  import cv2
  mask = np.zeros(shape[:2], np.uint8)
  for sign in (1, -1):
    poly = [cam_model.project(np.array([x, sign * y, z]))[0]
            for x, y in ((SEARCH_X[0], SEARCH_ABS_Y[0]), (SEARCH_X[1], SEARCH_ABS_Y[0]),
                         (SEARCH_X[1], SEARCH_ABS_Y[1]), (SEARCH_X[0], SEARCH_ABS_Y[1]))]
    cv2.fillConvexPoly(mask, np.round(poly).astype(np.int32), 255)
  return mask


def strips(bgr, cam_model, size):
  """Tape strips in one image: list of dicts (centre xy at mid-wall height, length m,
  wall normal, contour) and the rejected blobs (for the annotated image)."""
  import cv2
  z = size["height"] / 2
  hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
  v = hsv[..., 2]
  white = (hsv[..., 1] <= WHITE_S) & (v >= WHITE_V)
  search = search_mask(bgr.shape, cam_model, z)
  # "Dark" relative to the white bins in this image: with more light the matte tape reads
  # brighter (11/12/2026 afternoon: V 81-82 for the OK strips, over the fixed 80).
  ref = v[white & (search > 0)]
  dark_v = DARK_V if ref.size < 200 else float(np.clip(DARK_RATIO * np.median(ref), DARK_V,
                                                         DARK_V_MAX))
  dark = ((v < dark_v).astype(np.uint8) * 255) & search
  dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
  # A thin glare line can split a strip in two short pieces (seen on 11/12/2026: a 3 cm OK
  # strip read as 1.3 + 1.5 cm, both rejected). Close gaps of a few px along the wall; the
  # 2 cm gap between the two OK strips (~15-20 px) stays open.
  dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 7), np.uint8))
  contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
  found, rejected = [], []
  for c in contours:
    area = cv2.contourArea(c)
    if area < 40:
      continue
    m = cv2.moments(c)
    cpx = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])
    centre = pixel_to_robot(cam_model, cpx, z)
    n = facing_normal(cam_model, centre[:2])
    t = np.array([-n[1], n[0]])
    # Expected image of the strip: direction of the wall and height of a 2 cm band.
    p0, _ = cam_model.project(centre)
    pt, _ = cam_model.project(centre + np.r_[t * 0.01, 0])
    pz_hi, _ = cam_model.project(centre + [0, 0, TAPE_HEIGHT / 2])
    pz_lo, _ = cam_model.project(centre - [0, 0, TAPE_HEIGHT / 2])
    wall_dir = (pt - p0) / np.linalg.norm(pt - p0)
    expected_h = abs(np.cross(wall_dir, pz_hi - pz_lo))
    (_, _), (rw, rh), _ = cv2.minAreaRect(c)
    pts = c.reshape(-1, 2).astype(float)
    along = (pts - cpx) @ wall_dir
    across = (pts - cpx) @ np.array([-wall_dir[1], wall_dir[0]])
    meas_h = np.percentile(across, 95) - np.percentile(across, 5)
    # Length along the wall, in metres, from the two ends of the blob along wall_dir.
    ends = [cpx + wall_dir * np.percentile(along, q) for q in (2, 98)]
    a, b = (pixel_to_robot(cam_model, e, z)[:2] for e in ends)
    length = float(abs((b - a) @ t))
    pca = np.linalg.svd(pts - pts.mean(0), full_matrices=False)[2][0]
    angle = np.degrees(np.arccos(min(1.0, abs(pca @ wall_dir))))
    fill = area / max(rw * rh, 1.0)
    # The tape sits on a white wall: a ring around it must be mostly white.
    blob = np.zeros(dark.shape, np.uint8)
    cv2.drawContours(blob, [c], -1, 255, -1)
    k = int(max(3, round(0.5 * expected_h))) * 2 + 1
    ring = (cv2.dilate(blob, np.ones((k, k), np.uint8)) > 0) & (blob == 0)
    white_around = float(white[ring].mean()) if ring.any() else 0.0
    info = {"centre": centre[:2], "length": length, "normal": n, "contour": c,
            "height_ratio": meas_h / max(expected_h, 1e-6), "angle": angle, "fill": fill,
            "white_around": white_around}
    ok = (BAND_HEIGHT_RATIO[0] <= info["height_ratio"] <= BAND_HEIGHT_RATIO[1]
          and angle <= ALONG_WALL_DEG and fill >= FILL_MIN and white_around >= WHITE_AROUND
          and STRIP_SHORT[0] <= length <= STRIP_LONG[1])
    (found if ok else rejected).append(info)
  return found, rejected


def marks(found):
  """Strips -> marks: one long strip = REWORK; two short ones on one wall = OK."""
  out, used = [], set()
  for i, s in enumerate(found):
    if STRIP_LONG[0] <= s["length"] <= STRIP_LONG[1]:
      out.append({"role": "REWORK", "centre": s["centre"], "normal": s["normal"],
                  "strips": [s]})
      used.add(i)
  short = [i for i, s in enumerate(found)
           if i not in used and STRIP_SHORT[0] <= s["length"] <= STRIP_SHORT[1]]
  for a_i in short:
    for b_i in short:
      if b_i <= a_i or a_i in used or b_i in used:
        continue
      a, b = found[a_i], found[b_i]
      if not np.allclose(a["normal"], b["normal"]):
        continue
      n = a["normal"]
      t = np.array([-n[1], n[0]])
      d = b["centre"] - a["centre"]
      if PAIR_PITCH[0] <= abs(d @ t) <= PAIR_PITCH[1] and abs(d @ n) <= SAME_WALL:
        out.append({"role": "OK", "centre": (a["centre"] + b["centre"]) / 2, "normal": n,
                    "strips": [a, b]})
        used.update((a_i, b_i))
  return out


def find_bins(bgrs, cam_model, size, cal):
  """Where the OK and REWORK bins are. bgrs: one image or a list (5 is good).

  Returns {"ok", "reason", "OK": bin or None, "REWORK": bin or None, "spots": [bins],
           "per_frame": [...]}; a bin is {name, role, centre (m, robot xy), side, height,
           ruler_cm, mark_centre, normal}."""
  if isinstance(bgrs, np.ndarray):
    bgrs = [bgrs]
  per_frame = []
  for img in bgrs:
    found, rejected = strips(img, cam_model, size)
    per_frame.append({"marks": marks(found), "strips": found, "rejected": rejected})
  out = {"ok": False, "OK": None, "REWORK": None, "spots": [], "per_frame": per_frame,
         "reason": ""}
  problems = []
  for role in ("REWORK", "OK"):
    counts = [sum(m["role"] == role for m in f["marks"]) for f in per_frame]
    good = [f for f, c in zip(per_frame, counts) if c == 1]
    if len(good) < MIN_FRACTION * len(per_frame):
      many = max(counts) if counts else 0
      problems.append(f"{role}: " + ("mark not found" if many == 0 else
                                     f"{many} marks (need exactly 1)"))
      continue
    centres = np.array([next(m["centre"] for m in f["marks"] if m["role"] == role)
                        for f in good])
    mid = np.median(centres, axis=0)
    if np.max(np.linalg.norm(centres - mid, axis=1)) > MAX_SPREAD:
      problems.append(f"{role}: mark position not stable between frames")
      continue
    n = next(m["normal"] for m in good[0]["marks"] if m["role"] == role)
    centre = mid - n * size["side"] / 2
    half = size["side"] / 2
    on_sheet = (geo.SIDE_CARD_X[0] - SHEET_TOL <= centre[0] - half
                and centre[0] + half <= geo.SIDE_CARD_X[1] + SHEET_TOL
                and geo.SIDE_CARD_Y[0] - SHEET_TOL <= abs(centre[1]) - half
                and abs(centre[1]) + half <= geo.SIDE_CARD_Y[1] + SHEET_TOL)
    if not on_sheet:
      rc = to_ruler_cm(centre, cal)
      problems.append(f"{role}: bin at ruler ({rc[0]:.0f}, {rc[1]:+.0f}) cm is not inside a "
                      "pink side sheet")
      continue
    b = {"name": role, "role": role, "centre": centre, "side": size["side"],
         "height": size["height"], "ruler_cm": to_ruler_cm(centre, cal),
         "mark_centre": mid, "normal": n, "frames": f"{len(good)}/{len(per_frame)}"}
    out[role] = b
    out["spots"].append(b)
  if not problems and np.linalg.norm(out["OK"]["centre"] - out["REWORK"]["centre"]) < TOO_CLOSE:
    problems.append("the two marks are on the same bin?")
  if problems:
    out["reason"] = "; ".join(problems)
    out["OK"] = out["REWORK"] = None
  else:
    out.update(ok=True, reason="ok")
  return out


def same_place(a, b, tol=0.02):
  """Two find_bins results: same bins in the same places (within tol, m)?"""
  return all(a[k] is not None and b[k] is not None
             and np.linalg.norm(a[k]["centre"] - b[k]["centre"]) <= tol
             for k in ("OK", "REWORK"))


def annotate(bgr, cam_model, result):
  import cv2
  img = bgr.copy()
  last = result["per_frame"][0] if result.get("per_frame") else {"strips": [], "rejected": []}
  for s in last["rejected"]:
    cv2.drawContours(img, [s["contour"]], -1, (0, 200, 255), 1)
  for s in last["strips"]:
    cv2.drawContours(img, [s["contour"]], -1, (255, 0, 255), 2)
  for b in result["spots"]:
    top, wall = outline_px(cam_model, b)
    colour = (0, 0, 255) if b["role"] == "REWORK" else (0, 200, 0)
    cv2.polylines(img, [np.round(top).astype(np.int32)], True, colour, 2)
    cv2.polylines(img, [np.round(wall).astype(np.int32)], True, colour, 1)
    org = tuple(np.round(np.mean(top, axis=0)).astype(int) + [-40, -10])
    cv2.putText(img, b["role"], org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
  msg = "BINS OK" if result["ok"] else f"BINS NOT OK: {result['reason']}"
  cv2.putText(img, msg[:100], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
              (0, 200, 0) if result["ok"] else (0, 0, 255), 2)
  return img


# ---------------------------------------------------------- arm and bin walls ----
BIN_CLEARANCE = 0.008   # m: cube bottom / fingertips above any bin wall while near a bin


def bin_violation(cube, lowest_z, bins):
  """None if the held cube and the gripper are clear of every bin, else a message.
  'Near a bin' = within 2 cm of its outline (horizontally)."""
  for b in bins:
    if np.abs(np.asarray(cube[:2]) - b["centre"]).max() < b["side"] / 2 + 0.02:
      floor = b["height"] + BIN_CLEARANCE
      if cube[2] - geo.CUBE_HALF_NOMINAL < floor or lowest_z < floor:
        return (f"perto do contentor ({b['name']}): cubo a {(cube[2] - geo.CUBE_HALF_NOMINAL)*100:.1f} cm, "
                f"garra a {lowest_z*100:.1f} cm, parede a {b['height']*100:.1f} cm")
  return None


def path_clear(model, data, qa, qb, bins, steps=24):
  """Check a cosine joint-space move qa -> qb (what executar_pick.move_to does)."""
  import inspecao
  for k in range(steps + 1):
    q = qa + (qb - qa) * (1 - np.cos(np.pi * k / steps)) / 2
    cube, _ = inspecao.cube_and_axis(model, data, q)
    bad = bin_violation(cube, r.lowest_gripper_z(model, data, q), bins)
    if bad:
      return bad
  return None


def drop_plan(model, data, q_start, p, reach=None):
  """Fingers-down IK for the cube at p, inside `reach` (so101_real.reachable_range: what
  the motors accept) if given. Returns (q, position error m, angle deg)."""
  import inspecao
  return inspecao.ik(model, data, q_start, p, direction=(0, 0, -1), restarts=6,
                     limits=reach)


def report(cal, result):
  model, data = r.load_model(with_board=False)
  start = np.array([0.0, -0.45, 0.55, 1.05, 0.08, -0.16])
  reach = r.reachable_range(cal)
  for b in result["spots"]:
    p = drop_point(b)
    q, err, ang = drop_plan(model, data, start, p, reach)
    in_reach = bool(np.all((q[:5] >= reach[:, 0]) & (q[:5] <= reach[:, 1])))
    print(f"{b['role']}: centro (régua) x={b['ruler_cm'][0]:.1f} y={b['ruler_cm'][1]:+.1f} cm, "
          f"marca vista em {b['frames']} imagens")
    print(f"  ponto de largada (centro do cubo, robô): x={p[0]*100:.1f} y={p[1]*100:+.1f} "
          f"z={p[2]*100:.1f} cm; o cubo pode cair até {safe_radius(b)*100:.1f} cm do centro")
    ok_ik = err < 0.008 and ang < 20 and in_reach
    print(f"  largada programada (garra para baixo): {'OK' if ok_ik else 'NÃO ALCANÇA'} "
          f"(erro {err*1000:.0f} mm, {ang:.0f} graus, motores {'ok' if in_reach else 'fora'})")
    print(f"  política v8: {'dentro' if in_v8_zone(p) else 'FORA'} da zona de treino "
          f"(x {geo.BIN_DROP_X[0]*100:.0f}-{geo.BIN_DROP_X[1]*100:.0f}, |y| "
          f"{geo.BIN_DROP_ABS_Y[0]*100:.0f}-{geo.BIN_DROP_ABS_Y[1]*100:.0f} cm, robô)")


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  p.add_argument("--camera", default="/dev/video0")
  p.add_argument("--calib", default=str(r.CALIBRATION))
  p.add_argument("--imagem", help="Usar uma imagem gravada em vez da câmara")
  p.add_argument("--tamanho", nargs=2, type=float, metavar=("LADO_CM", "ALTURA_CM"),
                 help="Gravar o tamanho dos contentores (lado exterior e altura da parede)")
  args = p.parse_args()
  cal = r.load_calibration(args.calib)
  if args.tamanho:
    save_size(*args.tamanho)
    print(f"Gravado em {BINS_CALIB}: lado {args.tamanho[0]} cm, altura {args.tamanho[1]} cm")
  size = load_size()
  if size is None:
    raise SystemExit("Primeiro o tamanho dos contentores: python real/contentores.py "
                     "--tamanho LADO_CM ALTURA_CM")
  import cv2
  import inspecao
  cam_model = inspecao.CameraModel(cal)
  if args.imagem:
    frames = [cv2.imread(args.imagem)]
    if frames[0] is None:
      raise SystemExit(f"Não consegui ler {args.imagem}")
  else:
    import camara
    cam = camara.Camera(args.camera)
    try:
      frames, last, t0 = [], None, time.monotonic()
      while len(frames) < 5 and time.monotonic() - t0 < 5.0:
        frame, stamp = cam.read()
        if frame is not None and stamp != last:
          frames.append(frame)
          last = stamp
        time.sleep(0.05)
    finally:
      cam.close()
    if not frames:
      raise SystemExit("A câmara não deu imagens.")
  result = find_bins(frames, cam_model, size, cal)
  out = r.ROOT / "logs_real" / "ultimos_contentores.png"
  out.parent.mkdir(exist_ok=True)
  cv2.imwrite(str(out), annotate(frames[0], cam_model, result))
  f0 = result["per_frame"][0]
  print(f"\nContentores: {'OK' if result['ok'] else 'NÃO OK: ' + result['reason']}")
  print(f"  (1ª imagem: {len(f0['strips'])} tiras de fita aceites, {len(f0['rejected'])} "
        f"manchas escuras rejeitadas)")
  print()
  report(cal, result)
  print(f"\nImagem anotada: {out}  (rosa = fita aceite, laranja = mancha rejeitada)")


if __name__ == "__main__":
  main()
