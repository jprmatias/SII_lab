"""Preparar a célula ANTES de correr o ciclo: só a câmara, o braço não é ligado.

  python real/preparar_celula.py            (e abram http://localhost:8090 no browser)

Mostra ao vivo as zonas e uma lista do que está bem (verde) e do que falta ajustar
(vermelho), a cada ~1 s:
  - cartolina do pick-up no sítio gravado (senão: --fixar-cartolina);
  - cubo na zona de pick (e se está na zona verde, onde apanha melhor à primeira);
  - os dois contentores encontrados pela fita (REWORK e OK) e o centro de cada um dentro da
    zona laranja da v8;
  - portátil ligado ao carregador (em bateria a comunicação com os motores atrasa).
Mexam no cubo e nos contentores a olhar para o browser até estar tudo verde, Ctrl+C, e
corram o ciclo (executar_pick.py).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camara  # noqa: E402
import cell_geometry as geo  # noqa: E402
import contentores  # noqa: E402
import inspecao  # noqa: E402
import so101_real as r  # noqa: E402
import video_ao_vivo  # noqa: E402


def on_charger():
  """True/False if Windows says so (WSL interop), None if it cannot be read."""
  try:
    out = subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                          "(Get-CimInstance Win32_Battery).BatteryStatus"],
                         capture_output=True, text=True, timeout=10).stdout.strip()
    return None if not out else out.splitlines()[0].strip() != "1"   # 1 = discharging
  except Exception:  # noqa: BLE001
    return None


def cube_item(det):
  if det["cube"] is None:
    return False, "cubo: nao encontrado na cartolina do pick-up"
  x, y = det["cube"]["robot_m"][:2]
  in_pick = geo.PICK_X[0] <= x <= geo.PICK_X[1] and geo.PICK_Y[0] <= y <= geo.PICK_Y[1]
  best = (video_ao_vivo.BEST_X[0] <= x <= video_ao_vivo.BEST_X[1]
          and abs(y) <= video_ao_vivo.BEST_ABS_Y)
  where = f"(x={x*100:.1f} y={y*100:+.1f} cm)"
  if best:
    return True, f"cubo na zona verde {where}"
  if in_pick:
    return True, f"cubo na zona de pick, fora da verde {where}: pode falhar a 1.a"
  return False, f"cubo FORA da zona de pick {where}"


def card_item(det):
  if det.get("edge_ok") is False:
    return False, (f"cartolina/camara mexeu ({det['edge_mm']:+.0f} mm): refazer "
                   "--fixar-cartolina")
  if det.get("moved_px") is not None and det["moved_px"] > camara.CORNER_MOVED_PX:
    return False, f"cantos da cartolina a {det['moved_px']:.0f} px dos gravados (algo por cima?)"
  if det.get("edge_ok") is None and det.get("merged"):
    return True, "cartolina: borda nao visivel (confirmem com a regua)"
  return True, "cartolina do pick-up no sitio gravado"


def bin_items(res):
  if not res["ok"]:
    return [(False, f"contentores: {res['reason']}")]
  items = []
  for role in ("REWORK", "OK"):
    b = res[role]
    p = contentores.drop_point(b)
    x, y = b["ruler_cm"]
    if contentores.in_v8_zone(p):
      items.append((True, f"contentor {role}: centro na zona laranja (regua x={x:.1f} "
                          f"y={y:+.1f} cm)"))
    else:
      hint = []
      if not geo.BIN_DROP_X[0] <= p[0] <= geo.BIN_DROP_X[1]:
        hint.append("mais perto do robo" if p[0] > geo.BIN_DROP_X[1] else "mais longe do robo")
      if not geo.BIN_DROP_ABS_Y[0] <= abs(p[1]) <= geo.BIN_DROP_ABS_Y[1]:
        hint.append("para o centro" if abs(p[1]) > geo.BIN_DROP_ABS_Y[1] else "para fora")
      items.append((False, f"contentor {role} fora da zona laranja: mover {' e '.join(hint)}"))
  return items


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  p.add_argument("--camera", default="/dev/video0")
  p.add_argument("--porta-video", type=int, default=8090)
  p.add_argument("--sem-contentores", action="store_true", help="Só o pick-up (sem largada)")
  args = p.parse_args()

  cal = r.load_calibration()
  cam_model = inspecao.CameraModel(cal)
  loc = camara.CubeLocator(cal)
  size = None if args.sem_contentores else contentores.load_size()
  cam = camara.Camera(args.camera)
  view = video_ao_vivo.LiveView(cam, cam_model, port=args.porta_video)
  view.update(phase="PREPARACAO (so camara, o braco nao mexe)")
  print(f"Vídeo ao vivo: {view.url}  — ajustem até estar tudo verde, depois Ctrl+C.")
  frames, bins_res, last_bins, charger, last_charger = [], None, 0.0, None, -1e9
  printed = None
  try:
    while True:
      frame, _ = cam.read()
      det = loc.detect(frame)
      frames = (frames + [frame])[-3:]
      now = time.monotonic()
      if size is not None and now - last_bins > 2.0 and len(frames) == 3:
        bins_res, last_bins = contentores.find_bins(frames, cam_model, size, cal), now
      if now - last_charger > 15.0:
        charger, last_charger = on_charger(), now
      items = [card_item(det), cube_item(det)]
      if args.sem_contentores:
        pass
      elif size is None:
        items.append((False, "tamanho dos contentores nao gravado: contentores.py --tamanho"))
      elif bins_res is not None:
        items += bin_items(bins_res)
      if charger is not None:
        items.append((charger, "portatil no carregador" if charger
                      else "portatil EM BATERIA: liguem o carregador"))
      cube = det["cube"]["robot_m"] if det["cube"] is not None else None
      view.update(checklist=items, cube=cube, seen=cube, bins=bins_res)
      text = "\n".join(("  OK  " if ok else "  !!  ") + t for ok, t in items)
      key = tuple((ok, t.split("(")[0]) for ok, t in items)   # ignore mm-level jitter
      if key != printed:
        stamp = time.strftime("%H:%M:%S")
        all_ok = all(ok for ok, _ in items)
        print(f"\n[{stamp}] {'TUDO PRONTO' if all_ok else 'falta ajustar'}:\n{text}")
        printed = key
      time.sleep(0.5)
  except KeyboardInterrupt:
    print("\nFim da preparação.")
  finally:
    view.close()
    cam.close()


if __name__ == "__main__":
  main()
