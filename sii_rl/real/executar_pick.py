"""Correr a política de pick-up no SO-101 real.

Uso (WSL, ambiente ~/venvs/lerobot):
  python real/executar_pick.py --port /dev/ttyACM0 --so-hover          # 1º teste: só movimentos
  python real/executar_pick.py --port /dev/ttyACM0                     # pick-up completo
  python real/executar_pick.py --port /dev/ttyACM0 --cubo 14 5         # sem câmara: cubo
                                                                       # medido à régua (cm)
  python real/executar_pick.py --port /dev/ttyACM0 --largada programada   # + largar no contentor
  python real/executar_pick.py --port /dev/ttyACM0 --largada rl           # largada pela v8
Sem robô (testa o programa, o braço "chega" instantaneamente ao alvo):
  python real/executar_pick.py --simulado --cubo 14 0

Sequência:
  1. Lê a calibração e a política; liga ao braço (torque ainda desligado).
  2. Câmara: encontra o cubo com o braço em repouso (fora da cartolina). Confirmem.
  3. Torque ligado SEM saltos (alvo = posição atual) e ida lenta à pose inicial (hover),
     verificando pelo caminho que a garra não desce abaixo da mesa.
  4. Ciclo a 50 Hz: juntas -> observação -> política -> filtro de segurança -> alvos.
  5. Inspeção e decisão OK / REWORK (quality gate, color_detection).
  6. Com --largada: leva o cubo ao contentor dessa decisão e abre a garra por cima dele.
     programada = cinemática inversa (sem RL); rl = política v8. A câmara encontra os
     contentores pelas marcas de fita preta (REWORK: uma tira; OK: duas tiras), dentro das
     cartolinas laterais, antes de começar e outra vez antes de largar (real/contentores.py).
     Se não os encontrar, ou se mexeram, o braço não larga e fica a segurar o cubo.
  7. Fim (sucesso, tempo, cubo perdido ou Ctrl+C): o braço PÁRA onde está e segura.
     ENTER abre a garra (segurem o cubo), volta ao repouso e desliga o torque.

Segurança (ver controlo.SafetyFilter): velocidade máxima das juntas (--vmax, rad/s),
limites das juntas do modelo, e a garra nunca é mandada mais de 2 cm abaixo da mesa.
Tenham SEMPRE alguém com a mão na alimentação do braço.
"""
import argparse
import json
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import controlo  # noqa: E402
import politica  # noqa: E402
import so101_real as r  # noqa: E402

geo = r.geo
# Folded rest pose (rad) used only by --simulado as the starting pose: MuJoCo Playground's
# FOLLOWER_HOME. On the real arm the script returns to the pose it STARTED from (each
# group folds its arm a little differently; theirs had the wrist at ~78 deg, not 50).
REST_POSE = np.array([0.0, -1.741, 1.668, 0.872, -0.074, -0.135])
LOG_DIR = r.ROOT / "logs_real"


class Stop(Exception):
  pass


def fk(model, data, q):
  r.set_pose(model, data, q)
  site = data.site(r.EE_SITE)
  return site.xpos.copy(), site.xmat.copy()


def move_to(bus, cal, model, data, target, seconds, floor_min=0.005, dt=0.02, check=None,
            vmax_arm=None, vmax_gripper=1.0, clip_deg=2.0):
  """Smooth (cosine) joint-space move from the current pose to target. Refuses the move
  if any pose along the path puts the gripper below floor_min (m) above the table.
  With vmax_arm (rad/s) the move is stretched so no joint goes faster than that (the
  peak speed of a cosine profile is pi/2 x the average).
  A target outside the motors' reach is clamped to it if it is at most clip_deg outside,
  and refused otherwise."""
  start = r.ticks_to_rad(bus.raw(), cal)
  target = np.asarray(target, float).copy()
  reach = r.reachable_range(cal)
  outside = np.maximum(reach[:, 0] - target[:5], target[:5] - reach[:, 1])
  if np.any(outside > np.radians(clip_deg)):
    bad = [f"{r.ARM[i]} {np.degrees(target[i]):+.0f} deg" for i in np.where(outside > np.radians(clip_deg))[0]]
    raise Stop(f"Movimento recusado: fora do alcance dos motores ({', '.join(bad)}).")
  clipped = [f"{r.ARM[i]} {np.degrees(target[i]):+.0f} -> {np.degrees(np.clip(target[i], *reach[i])):+.0f} deg"
             for i in np.where(outside > np.radians(0.5))[0]]
  if clipped:
    print(f"  (fora do alcance dos motores, vai até ao limite: {', '.join(clipped)})")
  target[:5] = np.clip(target[:5], reach[:, 0], reach[:, 1])
  delta = np.abs(target - start)
  if vmax_arm:
    seconds = max(seconds, np.pi / 2 * delta[:5].max() / vmax_arm,
                  np.pi / 2 * delta[5] / vmax_gripper)
  print(f"  movimento de {np.degrees(delta[:5].max()):.0f} graus em {seconds:.1f} s")
  steps = max(2, int(seconds / dt))
  path = [start + (target - start) * (1 - np.cos(np.pi * k / steps)) / 2 for k in range(steps + 1)]
  lowest = min(r.lowest_gripper_z(model, data, q) for q in path[::5] + [path[-1]])
  if lowest < floor_min:
    raise Stop(f"Movimento recusado: a garra passaria a {lowest*1000:.0f} mm da mesa.")
  for q in path:
    t0 = time.monotonic()
    bus.write_goal_ticks(r.rad_to_ticks(q, cal))
    if check:
      check()
    time.sleep(max(0.0, dt - (time.monotonic() - t0)))
  return start


NO_CUBE = "no cube in the gripper"
EMPTY_FRACTION = 0.3   # white pixels below this x (cube size in px)^2 = empty gripper


def fresh_frames(cam, n=5, timeout=3.0):
  """n NEW frames (distinct timestamps), so nothing buffered while the arm moved."""
  frames, last = [], None
  t0 = time.monotonic()
  while len(frames) < n and time.monotonic() - t0 < timeout:
    frame, stamp = cam.read()
    if frame is not None and stamp != last:
      frames.append(frame)
      last = stamp
    time.sleep(0.02)
  return frames


def gate_summary(res):
  if res is None:
    return None
  return {k: res[k] for k in ("decision", "face_visible", "color", "status", "ratios",
                              "cube_pixels")}


def floor_check(cam, loc, gate, cam_model, stamp, live=None):
  """Quality gate on the cube lying on the card (arm away). Their result dict, or None."""
  import cv2
  import qualidade
  if live is not None:
    live.update(phase="floor check (cube on the card)", gate=None)
  results = []
  for frame in fresh_frames(cam, 5):
    det = loc.detect(frame)
    if det["cube"] is None:
      continue
    _, depth = cam_model.project(det["cube"]["robot_m"])
    res = gate.floor(frame, det["cube"]["centre_px"], cam_model.cube_px(depth))
    results.append((frame, res))
  if not results:
    print("QUALITY GATE (floor): cube not found in the image")
    return None
  best = qualidade.vote([res for _, res in results])
  frame = next(f for f, res in results if res is best)
  LOG_DIR.mkdir(exist_ok=True)
  img = LOG_DIR / f"gate_{stamp}_0_floor.png"
  cv2.imwrite(str(img), qualidade.annotate(frame, best, "floor"))
  print(f"QUALITY GATE (floor): {best['decision']} (status {best['status']}, colour "
        f"{best['color']}) | image {img}")
  if live is not None:
    live.update(gate={**best, "title": "floor"})
  return best


def run_inspection(bus, cal, model, data, cam, gate, cam_model, args, vmax_gripper, check,
                   stamp, live=None):
  """Show the faces of the held cube to the camera until the gate sees a valid colour.
  Returns (result of the deciding view or None, view name or None, records of all views)."""
  import cv2
  import inspecao
  import qualidade
  q = r.ticks_to_rad(bus.raw(), cal)
  # Wrist roll: what the motor can reach (no encoder wrap) AND the model range (cable).
  reach, model_roll = r.reachable_range(cal)[4], model.joint("wrist_roll").range
  roll_range = (max(reach[0], model_roll[0]), min(reach[1], model_roll[1]))
  views = inspecao.plan_views(model, data, q, cam_model, roll_range=roll_range,
                              limits=r.reachable_range(cal))
  # Side views first (they are close to where the pick ends), nearest wrist roll first;
  # the fingertip view last (biggest move).
  sides = sorted([v for v in views if v[0].startswith("lado")], key=lambda v: abs(v[1][4] - q[4]))
  views = sides + [v for v in views if not v[0].startswith("lado")]
  records = []
  for i, (name, qv) in enumerate(views, 1):
    print(f"Inspection view {i}/{len(views)}: {name}")
    if live is not None:   # no cube overlay while the arm moves (its position is stale)
      live.update(phase=f"inspection view {i}/{len(views)}: {name} (moving)", gate=None,
                  cube=None, seen=None)
    move_to(bus, cal, model, data, qv, seconds=2.0, floor_min=0.02, check=check,
            vmax_arm=args.vmax_inspecao, vmax_gripper=vmax_gripper)
    time.sleep(0.8)   # let the arm settle
    frames = fresh_frames(cam, 5)
    q_now = r.ticks_to_rad(bus.raw(), cal)
    cube, _ = inspecao.cube_and_axis(model, data, q_now)
    px, depth = cam_model.project(cube)
    res = qualidade.vote([gate.inspection(f, px, cam_model.cube_px(depth), final=False)
                          for f in frames])
    LOG_DIR.mkdir(exist_ok=True)
    img = LOG_DIR / f"gate_{stamp}_{i}_view.png"
    cv2.imwrite(str(img), qualidade.annotate(frames[0], res, f"view {i}"))
    records.append({"view": name, "image": img.name, **gate_summary(res)})
    if live is not None:
      live.update(phase=f"inspection view {i}/{len(views)}: {name}", cube=cube, attached=True,
                  gate={**res, "title": f"view {i}"})
    print(f"  -> {res['decision']} (status {res['status']}, colour {res['color']}) | {img.name}")
    if res["face_visible"]:
      return res, name, records
    # No white cube where the held cube must be: the gripper is empty (held cubes gave
    # 3300-3700 white pixels on 26/11, ~0.8 x the cube size squared).
    expected = cam_model.cube_px(depth) ** 2
    if res["cube_pixels"] < EMPTY_FRACTION * expected:
      print(f"  -> no cube in the gripper ({res['cube_pixels']} white px, expected ~{expected:.0f})")
      return None, NO_CUBE, records
  return None, None, records


def check_bins(cam, cam_model, size, stamp, live=None):
  """Camera: where the OK and REWORK bins are (from their tape marks). find_bins() result."""
  import contentores
  import cv2
  frames = fresh_frames(cam, 5)
  if not frames:
    return {"ok": False, "reason": "no camera frames", "OK": None, "REWORK": None,
            "spots": [], "per_frame": []}
  res = contentores.find_bins(frames, cam_model, size, cal_global["cal"])
  LOG_DIR.mkdir(exist_ok=True)
  img = LOG_DIR / f"bins_{stamp}.png"
  cv2.imwrite(str(img), contentores.annotate(frames[0], cam_model, res))
  print(f"Contentores: {'OK' if res['ok'] else 'NÃO OK: ' + res['reason']} | imagem {img}")
  for b in res["spots"]:
    print(f"  {b['role']:6s}: centro (régua) x={b['ruler_cm'][0]:.1f} y={b['ruler_cm'][1]:+.1f} cm "
          f"(marca vista em {b['frames']} imagens)")
  if live is not None:
    live.update(bins=res)
  return res


def summary_bins(res):
  return {"ok": res["ok"], "reason": res["reason"],
          **{role: (None if res[role] is None else
                    {"ruler_cm": [round(v, 1) for v in res[role]["ruler_cm"]],
                     "robot_m": [round(float(v), 4) for v in res[role]["centre"]],
                     "frames": res[role]["frames"]})
             for role in ("OK", "REWORK")}}


cal_global = {"cal": None}   # set in main(): check_bins needs the calibration (ruler cm)


def release_and_rise(bus, cal, model, data, q_up, args, vmax_gripper, check):
  """Open the gripper where it is, wait for the cube to fall, then go up to q_up."""
  q = r.ticks_to_rad(bus.raw(), cal)
  opened = q.copy()
  opened[5] = 0.8
  move_to(bus, cal, model, data, opened, seconds=1.0, floor_min=0.01, check=check,
          vmax_arm=args.vmax_inspecao, vmax_gripper=vmax_gripper)
  time.sleep(1.0)
  up = np.asarray(q_up, float).copy()
  up[5] = 0.8
  move_to(bus, cal, model, data, up, seconds=1.5, floor_min=0.01, check=check,
          vmax_arm=args.vmax_inspecao, vmax_gripper=vmax_gripper)


def drop_programmed(bus, cal, model, data, q_hold, b, bins, args, vmax_gripper, check,
                    live=None):
  """No RL: back to the pose where the pick ended, over the bin (fingers down), down to
  the drop point, open, back up."""
  import contentores
  import inspecao
  p_drop = contentores.drop_point(b)
  q = r.ticks_to_rad(bus.raw(), cal)
  # First back to where the pick ended (the cube at the inspection point: a known, safe
  # pose), then over the bin with the fingers down, then down to the drop height.
  hold = np.asarray(q_hold, float).copy()
  hold[5] = q[5]
  bad = contentores.path_clear(model, data, q, hold, bins)
  if bad:
    raise Stop(f"Largada recusada (voltar ao ponto de inspeção): {bad}")
  plan, q_prev = [("voltar ao ponto de inspeção", hold)], hold
  for name, point in (("por cima do contentor", p_drop + [0, 0, 0.04]),
                      ("descer até ao ponto de largada", p_drop)):
    q_next, err, ang = contentores.drop_plan(model, data, q_prev, point, r.reachable_range(cal))
    if err > 0.01 or ang > 25:
      raise Stop(f"Largada: sem pose para '{name}' (erro {err*1000:.0f} mm, {ang:.0f} graus).")
    q_next[4:] = q_prev[4:]      # wrist roll and gripper as they are
    bad = contentores.path_clear(model, data, q_prev, q_next, bins)
    if bad:
      raise Stop(f"Largada recusada ({name}): {bad}")
    plan.append((name, q_next))
    q_prev = q_next
  for name, q_next in plan:
    print(f"Largada: {name}")
    if live is not None:
      live.update(phase=f"drop ({b['role']}): {name}")
    move_to(bus, cal, model, data, q_next, seconds=2.0, floor_min=0.02, check=check,
            vmax_arm=args.vmax_inspecao, vmax_gripper=vmax_gripper)
  time.sleep(0.5)
  q = r.ticks_to_rad(bus.raw(), cal)
  cube_now, _ = inspecao.cube_and_axis(model, data, q)
  off = float(np.linalg.norm(cube_now[:2] - b["centre"]))
  if off > contentores.safe_radius(b):
    raise Stop(f"Largada: o cubo ficaria a {off*100:.1f} cm do centro do contentor "
               f"(máx. {contentores.safe_radius(b)*100:.1f} cm). Não abri a garra.")
  print(f"Largada: a abrir a garra ({off*100:.1f} cm do centro do contentor)")
  release_and_rise(bus, cal, model, data, plan[-2][1], args, vmax_gripper, check)
  return {"mode": "programada", "offset_cm": off * 100, "drop_point": p_drop.tolist()}


def drop_rl(bus, cal, model, data, ctrl, drop_pol, q_hold, b, bins, args, vmax_gripper,
            check, log, t_start, live=None):
  """v8 policy: back to the pose where the pick ended (cube at the inspection point, the
  state v8 starts its transport from in training), then the policy carries the cube to
  the drop point; the gripper is opened by this script once the cube estimate stays
  within BIN_RELEASE_TOL of it for 0.5 s."""
  import contentores
  import inspecao
  p_drop = contentores.drop_point(b)
  if not contentores.in_v8_zone(p_drop):
    print("AVISO: o ponto de largada está fora da zona de treino da v8.")
  print("Largada RL: a voltar ao ponto de inspeção")
  if live is not None:
    live.update(phase=f"drop RL ({b['role']}): back to the hold pose")
  hold = np.asarray(q_hold, float).copy()
  hold[5] = r.ticks_to_rad(bus.raw(), cal)[5]
  move_to(bus, cal, model, data, hold, seconds=2.0, floor_min=0.02, check=check,
          vmax_arm=args.vmax_inspecao, vmax_gripper=vmax_gripper)
  q = r.ticks_to_rad(bus.raw(), cal)
  ctrl.policy = drop_pol
  ctrl.target = p_drop
  ctrl.safety.reset(q)
  ctrl.safety.floor_min = 0.0
  q_obs = q.copy()
  if ctrl.cube.grip_obs is not None:
    q_obs[5] = ctrl.cube.grip_obs
  ctrl.prev_q = q_obs
  ctrl.last_cmd = q.copy()
  near, need = 0, int(round(0.5 / drop_pol.dt))
  best = np.inf
  print(f"Largada RL: política {drop_pol.path.name} -> contentor {b['role']}")
  for k in range(int(args.segundos_largada / drop_pol.dt)):
    t0 = time.monotonic()
    check()
    q = r.ticks_to_rad(bus.raw(), cal)
    ee, xmat = fk(model, data, q)
    target, info = ctrl.step(q, ee, xmat)
    cube_cmd, _ = inspecao.cube_and_axis(model, data, target)   # where the command puts it
    bad = contentores.bin_violation(cube_cmd, r.lowest_gripper_z(model, data, target), bins)
    if bad:
      raise Stop(f"Largada RL parada: {bad}")
    bus.write_goal_ticks(r.rad_to_ticks(target, cal))
    for key, val in (("t", t0 - t_start), ("q", q), ("target", target),
                     ("raw_target", info["raw_target"]), ("cube", info["cube"]),
                     ("attached", info["attached"]), ("grip_obs", info["grip_obs"]),
                     ("seen", np.full(3, np.nan))):
      log[key].append(np.copy(val))   # copy: some values are updated in place later
    if info["lost"] or not info["attached"]:
      raise Stop("Largada RL: o cubo deixou de estar na garra")
    dist = float(np.linalg.norm(info["cube"] - p_drop))
    best = min(best, dist)
    if live is not None and k % 5 == 0:
      live.update(phase=f"drop RL ({b['role']}): {dist*100:.1f} cm to the drop point",
                  cube=info["cube"], attached=True)
    near = near + 1 if dist < geo.BIN_RELEASE_TOL else 0
    if near >= need:
      break
    time.sleep(max(0.0, drop_pol.dt - (time.monotonic() - t0)))
  else:
    raise Stop(f"Largada RL: tempo esgotado ({args.segundos_largada:.0f} s), melhor "
               f"{best*100:.1f} cm do ponto de largada. Não abri a garra.")
  q = r.ticks_to_rad(bus.raw(), cal)
  bus.write_goal_ticks(r.rad_to_ticks(q, cal))     # hold here while opening
  ee, xmat = fk(model, data, q)
  cube_now = ctrl.cube.update(ee, xmat, q[5], q[5])
  off = float(np.linalg.norm(cube_now[:2] - b["centre"]))
  if off > contentores.safe_radius(b):
    raise Stop(f"Largada RL: o cubo está a {off*100:.1f} cm do centro do contentor "
               f"(máx. {contentores.safe_radius(b)*100:.1f} cm). Não abri a garra.")
  up = q.copy()
  up[:5] = contentores.drop_plan(model, data, q, cube_now + [0, 0, 0.04],
                                 r.reachable_range(cal))[0][:5]
  print(f"Largada RL: a abrir a garra ({off*100:.1f} cm do centro do contentor)")
  release_and_rise(bus, cal, model, data, up, args, vmax_gripper, check)
  return {"mode": "rl", "policy": drop_pol.path.name, "offset_cm": off * 100,
          "drop_point": p_drop.tolist()}


# Best v8 checkpoint in the sim-in-the-loop test (09/12/2026, 128 episodes, soft gripper,
# camera 30%): 116/119 dropped, 94% inside a 12.5 cm bin, 73% inside a 9.5 cm bin.
DEFAULT_DROP_POLICY = r.ROOT / "policies" / "sii_pick_cube_v8_model2400.deploy.npz"


def default_drop_policy():
  if DEFAULT_DROP_POLICY.exists():
    return str(DEFAULT_DROP_POLICY)
  found = sorted((r.ROOT / "policies").glob("sii_pick_cube_v8*.deploy.npz"))
  return str(found[-1]) if found else None


def cube_from_camera(cam, loc, strict=True):
  import camara
  import cv2
  res, (frame, det) = loc.locate(cam, seconds=1.0)
  LOG_DIR.mkdir(exist_ok=True)
  img = LOG_DIR / "ultimo_cubo.png"
  cv2.imwrite(str(img), camara.annotate(frame, det))
  if res is None:
    raise Stop(f"A câmara não encontrou o cubo (ver {img}).")
  if det.get("edge_ok") is False:
    # The board's far edge is not where the corners were saved: every cube position is
    # off by about that much, enough for the policy to miss the cube.
    msg = (f"A borda de cima da cartolina está a {det['edge_mm']:+.0f} mm de onde foi "
           "gravada (a câmara ou a cartolina mexeram). Tirem as cartolinas laterais, "
           "corram camara.py --fixar-cartolina e --medir-cartolina, e voltem a pô-las.")
    if strict:
      raise SystemExit(msg)
    print("AVISO: " + msg)
  if det.get("moved_px") is not None and det["moved_px"] > camara.CORNER_MOVED_PX:
    print(f"AVISO: os cantos da cartolina estão a {det['moved_px']:.0f} px dos gravados "
          "(mão ou objeto por cima, ou a câmara mexeu). Confirmem a posição do cubo.")
  print(f"Câmara: cubo {res['colour']} em x={res['robot_m'][0]*100:.1f} "
        f"y={res['robot_m'][1]*100:.1f} cm (robô); imagem em {img}")
  return res["robot_m"], res["colour"]


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  r.add_common_args(p)
  p.add_argument("--policy", default=str(politica.DEFAULT_POLICY))
  p.add_argument("--camera", default="/dev/video0")
  p.add_argument("--cubo", nargs=2, type=float, metavar=("X_CM", "Y_CM"),
                 help="Posição do cubo medida à régua (frente da base / linha central), "
                      "em vez da câmara")
  p.add_argument("--garra-rigida", action="store_true",
                 help="Pinças rígidas (o motor para no cubo). Por defeito: pinças de TPU, em "
                      "que o motor fecha sempre até ao fim (ver controlo.CubeEstimator)")
  p.add_argument("--sem-inspecao", action="store_true",
                 help="Não fazer a inspeção de cor (quality gate) depois do pick-up")
  p.add_argument("--inspecionar-sempre", action="store_true",
                 help="Inspecionar mesmo quando a cor já foi vista no chão (para testes)")
  p.add_argument("--vmax-inspecao", type=float, default=0.35,
                 help="Velocidade das juntas no movimento programado de inspeção (rad/s; "
                      "0,35 = 20 graus/s)")
  p.add_argument("--sem-video", action="store_true",
                 help="Não servir o vídeo ao vivo no browser (http://localhost:8090)")
  p.add_argument("--porta-video", type=int, default=8090, help="Porta do vídeo ao vivo")
  p.add_argument("--sem-camara", action="store_true",
                 help="Não usar a câmara (só com --cubo; o cubo não é seguido se for empurrado)")
  p.add_argument("--vmax", type=float, default=None,
                 help="Velocidade máx. das juntas (rad/s). Por defeito, a do treino da política")
  p.add_argument("--segundos", type=float, default=35.0,
                 help="Duração máxima do pick-up (a v7, a 10 graus/s, treinou com 30 s)")
  p.add_argument("--so-hover", action="store_true",
                 help="1º teste: torque, ir à pose inicial, esperar, voltar ao repouso")
  p.add_argument("--largada", choices=("nenhuma", "programada", "rl"), default="nenhuma",
                 help="Depois da decisão, largar o cubo no contentor OK/REWORK:\n"
                      "  nenhuma    = parar a segurar o cubo (como antes)\n"
                      "  programada = cinemática inversa, sem RL\n"
                      "  rl         = política v8 (--politica-largada)")
  p.add_argument("--politica-largada", default=None,
                 help="Política da largada RL (por omissão: a v8 mais recente em policies/)")
  p.add_argument("--segundos-largada", type=float, default=30.0,
                 help="Tempo máximo da largada RL (s)")
  p.add_argument("--sim-sem-perguntas", action="store_true", help=argparse.SUPPRESS)
  p.add_argument("--sim-decisao", choices=("OK", "REWORK"), help=argparse.SUPPRESS)
  p.add_argument("--sim-contentor-rework", type=int, choices=(1, 2), help=argparse.SUPPRESS)
  args = p.parse_args()
  ask = (lambda msg: None) if args.sim_sem_perguntas else (lambda msg: input(msg))

  cal = r.load_calibration(args.calib)
  pol = politica.Policy(args.policy)
  model, data = r.load_model(with_board=False)
  joint_range = np.array([model.joint(j).range for j in r.JOINTS])
  trained = pol.meta.get("rate_limit")
  if args.vmax is None:
    args.vmax = trained["arm"] if trained else 0.8
  vmax_gripper = trained["gripper"] if trained else 4.0
  print(f"Política: {pol.path.name} (treino: {pol.meta.get('train_env', '?')}), "
        f"dt={pol.dt*1000:.0f} ms, vmax={args.vmax} rad/s")
  if trained is None and not args.so_hover:
    print("AVISO: esta política foi treinada SEM limite de velocidade; no robô real vai "
          "andar mais devagar do que aprendeu (ver README). Usem a v6.")
  elif trained is not None and not args.so_hover and abs(args.vmax - trained["arm"]) > 1e-6:
    print(f"AVISO: --vmax {args.vmax} diferente do treino ({trained['arm']} rad/s).")
  if "board_offset_m" not in cal:
    print("AVISO: calibração sem board_offset_m (o ajuste com a régua não foi gravado).")

  # ---- cube position ---------------------------------------------------------------
  cam = loc = cam_model = live = None
  if not args.so_hover and not args.sem_camara and not args.simulado:
    import camara  # OpenCV only needed here
    import inspecao
    import qualidade
    cam = camara.Camera(args.camera)
    loc = camara.CubeLocator(cal)
    gate = qualidade.Gate(loc.cam_cal.get("corners_px"))  # color_detection's QualityGate
    cam_model = inspecao.CameraModel(cal)
    if not args.sem_video:
      import video_ao_vivo
      try:
        live = video_ao_vivo.LiveView(cam, cam_model, port=args.porta_video)
        print(f"VÍDEO AO VIVO: abram {live.url} no browser do Windows")
      except OSError as error:
        print(f"(vídeo ao vivo indisponível: {error})")
    if not loc.cam_cal.get("measured"):
      print("AVISO: posição da cartolina não medida (uso o nominal). Ver real/README.md.")
  if args.cubo is None and cam is None and not args.so_hover:
    raise SystemExit("Sem câmara é preciso dar a posição do cubo com --cubo X Y.")

  # ---- bins (only with --largada) ----------------------------------------------------
  bins = bins_res = drop_pol = None
  setup_id = datetime.now().strftime("%Y%m%d_%H%M%S")
  if args.largada != "nenhuma" and not args.so_hover:
    import contentores
    cal_global["cal"] = cal
    size = contentores.load_size()
    if size is None:
      raise SystemExit("--largada: primeiro gravem o tamanho dos contentores: "
                       "python real/contentores.py --tamanho LADO_CM ALTURA_CM")
    if args.largada == "rl":
      path = args.politica_largada or default_drop_policy()
      if path is None:
        raise SystemExit("--largada rl: não há política v8 em policies/ (--politica-largada).")
      drop_pol = politica.Policy(path)
      dr = drop_pol.meta.get("rate_limit")
      print(f"Política da largada: {drop_pol.path.name} (treino: {drop_pol.meta.get('train_env', '?')})")
      if dr and abs(dr["arm"] - args.vmax) > 1e-6:
        print(f"AVISO: a política da largada foi treinada a {dr['arm']} rad/s, o pick-up corre a {args.vmax}.")
    if cam is not None:
      bins_res = check_bins(cam, cam_model, size, setup_id, live)
      if not bins_res["ok"]:
        raise SystemExit("Contentores não encontrados pela câmara: " + bins_res["reason"]
                         + ". Vejam a imagem; ou corram sem --largada.")
    elif args.sim_contentor_rework:
      # Test only (no camera): bins at 12 cm / +-21.5 cm; REWORK on spot 1 (+y) or 2 (-y).
      spots = []
      for sign in (1, -1):
        x, y = r.ruler_to_robot(0.12, sign * 0.215, cal)
        spots.append({"name": "", "centre": np.array([x, y]), "side": size["side"],
                      "height": size["height"], "ruler_cm": (12.0, sign * 21.5), "frames": "-"})
      i = args.sim_contentor_rework - 1
      spots[i].update(name="REWORK", role="REWORK")
      spots[1 - i].update(name="OK", role="OK")
      bins_res = {"ok": True, "reason": "simulado", "spots": spots, "REWORK": spots[i],
                  "OK": spots[1 - i], "per_frame": []}
    else:
      raise SystemExit("--largada precisa da câmara (para saber qual é o contentor REWORK).")
    model_ok = True
    for role in ("OK", "REWORK"):
      b = bins_res[role]
      q_d, err, ang = contentores.drop_plan(model, data, pol.home, contentores.drop_point(b),
                                            r.reachable_range(cal))
      reach_ok = bool(np.all((q_d[:5] >= r.reachable_range(cal)[:, 0] - 1e-6)
                             & (q_d[:5] <= r.reachable_range(cal)[:, 1] + 1e-6)))
      if err > 0.01 or ang > 25 or not reach_ok:
        print(f"AVISO: o braço não alcança bem o contentor {role} (erro {err*1000:.0f} mm, "
              f"{ang:.0f} graus, motores {'ok' if reach_ok else 'fora'}).")
        model_ok = False
    if not model_ok and args.largada == "programada":
      raise SystemExit("Aproximem os contentores do robô (dentro das cartolinas laterais).")
    bins = bins_res["spots"]
  if args.so_hover:
    cube = None
  elif args.cubo:
    x, y = r.ruler_to_robot(args.cubo[0] / 100, args.cubo[1] / 100, cal)
    cube = np.array([x, y, geo.CUBE_HALF_NOMINAL])
    print(f"Cubo (régua): x={x*100:.1f} y={y*100:.1f} cm no referencial do robô")
    if cam is not None:
      seen, _ = cube_from_camera(cam, loc, strict=False)   # only compared with the ruler
      diff = np.linalg.norm(seen[:2] - cube[:2]) * 100
      print(f"  diferença câmara vs régua: {diff:.1f} cm"
            + ("  <- GRANDE: confirmem a medida ou a calibração da câmara" if diff > 1.5 else ""))
  else:
    cube, _ = cube_from_camera(cam, loc)
  run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
  quality = {"floor": None, "views": [], "decision": None, "decided_at": None,
             "bins": None if bins_res is None else summary_bins(bins_res), "drop": None}
  if cam is not None and cube is not None and not args.sem_inspecao:
    floor = floor_check(cam, loc, gate, cam_model, run_id, live)
    quality["floor"] = gate_summary(floor)
    if floor is not None and floor["face_visible"]:
      quality["decision"], quality["decided_at"] = floor["decision"], "floor"
  if cube is not None:
    inside = geo.PICK_X[0] <= cube[0] <= geo.PICK_X[1] and geo.PICK_Y[0] <= cube[1] <= geo.PICK_Y[1]
    if not inside:
      raise SystemExit("O cubo está FORA da zona de pick em que a política foi treinada "
                       f"(x {geo.PICK_X[0]*100:.1f}..{geo.PICK_X[1]*100:.1f} cm, "
                       f"|y| <= {geo.PICK_Y[1]*100:.0f} cm no referencial do robô).")

  log = {"t": [], "q": [], "target": [], "raw_target": [], "cube": [], "attached": [],
         "grip_obs": [], "seen": [], "io_ms": []}   # io_ms: motor read, write (pick only)
  stop_reason = None
  interrupted = {"flag": False}

  def on_sigint(*_):
    interrupted["flag"] = True
  signal.signal(signal.SIGINT, on_sigint)

  def check():
    if interrupted["flag"]:
      raise Stop("Ctrl+C")

  with r.open_bus(args, cal, pose_rad=REST_POSE if args.simulado else None) as bus:
    cal["_tick_limits"] = bus.position_limits()
    r.save_motor_limits(cal["_tick_limits"])   # so later checks without the bus know them
    reach = r.reachable_range(cal)
    joint_range[:5, 0] = np.maximum(joint_range[:5, 0], reach[:, 0])
    joint_range[:5, 1] = np.minimum(joint_range[:5, 1], reach[:, 1])
    print("Alcance usado por junta (graus):", {n: tuple(np.round(np.degrees(joint_range[i]), 0))
                                               for i, n in enumerate(r.ARM)})
    q_now = r.ticks_to_rad(bus.raw(), cal)
    start_pose = q_now.copy()   # where the arm goes back to at the end
    low = r.lowest_gripper_point(model, data, q_now)
    print("Pose atual (graus):", np.round(np.degrees(q_now[:5]), 1).tolist(),
          f"| garra a {low[2]*100:.1f} cm da mesa. No fim, o braço volta a esta pose.")
    if live is not None:
      live.update(phase="à espera do ENTER (torque desligado)", cube=cube, attached=False)
    ask("\nPRONTO? Alguém com a mão na alimentação do braço. ENTER liga o torque e vai à "
        "pose inicial (Ctrl+C para cancelar)... ")
    bus.torque_on_here()
    if live is not None:
      live.update(phase="a ir para a pose inicial", gate=None)
    try:
      move_to(bus, cal, model, data, pol.home, seconds=3.0, check=check,
              vmax_arm=args.vmax, vmax_gripper=vmax_gripper)
      if args.so_hover:
        q = r.ticks_to_rad(bus.raw(), cal)
        err = np.degrees(np.abs(q - pol.home))
        print("Na pose inicial. Erro por junta (graus):", np.round(err, 1).tolist())
        time.sleep(2.0)
        stop_reason = "só hover"
      else:
        # The floor limit is only a guard against gross errors: the policy presses the
        # jaws down to grasp, and was trained without this limit.
        safety = controlo.SafetyFilter(pol.dt, joint_range, vmax_arm=args.vmax,
                                       vmax_gripper=vmax_gripper,
                                       floor_fn=lambda q: r.lowest_gripper_z(model, data, q),
                                       floor_min=-0.030)
        # The nominal inspection point (training samples it +-1.5 cm around this).
        inspect = np.array(geo.INSPECT, float)
        ctrl = controlo.Controller(pol, safety, inspect,
                                   soft_gripper=not args.garra_rigida)
        q = r.ticks_to_rad(bus.raw(), cal)
        ctrl.reset(q, cube)
        tracker = None
        if cam is not None:
          import camara
          tracker = camara.CubeTracker(cam, loc)   # follows the cube if it gets pushed
        last_stamp = 0.0
        hold_steps, need = 0, int(round(2.0 / pol.dt))
        t_start = time.monotonic()
        late = 0
        print("A correr. Ctrl+C pára o braço onde está.")
        for k in range(int(args.segundos / pol.dt)):
          t0 = time.monotonic()
          check()
          q = r.ticks_to_rad(bus.raw(), cal)
          t_read = time.monotonic()
          ee, xmat = fk(model, data, q)
          seen = None
          if tracker is not None:
            pos, stamp = tracker.latest()
            if pos is not None and stamp != last_stamp and time.monotonic() - stamp < 0.2:
              seen, last_stamp = pos, stamp
          held_proj = None
          if cam_model is not None and ctrl.cube.attached:
            held_proj = cam_model.table_projection(ctrl.cube._held_position(ee, xmat))
          target, info = ctrl.step(q, ee, xmat, cube_seen=seen, held_proj=held_proj)
          t_write = time.monotonic()
          bus.write_goal_ticks(r.rad_to_ticks(target, cal))
          log["io_ms"].append(((t_read - t0) * 1000, (time.monotonic() - t_write) * 1000))
          for key, val in (("t", t0 - t_start), ("q", q), ("target", target),
                           ("raw_target", info["raw_target"]), ("cube", info["cube"]),
                           ("attached", info["attached"]), ("grip_obs", info["grip_obs"]),
                           ("seen", np.full(3, np.nan) if seen is None else seen)):
            log[key].append(np.copy(val))   # copy: some values are updated in place later
          if live is not None and k % 5 == 0:
            live.update(phase="RL pick-up (política v7)", cube=info["cube"],
                        attached=info["attached"], gate=None,
                        grasp_info=f"agarrado: {'SIM' if info['attached'] else 'não'} | "
                                   f"rejeitados pela câmara: {info['failed_grasps']}",
                        **({"seen": seen} if seen is not None else {}))
          if info["lost"]:
            stop_reason = "cubo perdido (a garra fechou sem nada)"
            break
          near_goal = np.linalg.norm(info["cube"] - inspect) < 0.02 and info["attached"]
          hold_steps = hold_steps + 1 if near_goal else 0
          if hold_steps >= need:
            q_hold = q.copy()
            stop_reason = "SUCESSO: cubo no ponto de inspeção durante 2 s"
            break
          spent = time.monotonic() - t0
          late = late + 1 if spent > pol.dt * 1.5 else 0
          if late > 10:
            stop_reason = f"ciclo demasiado lento ({spent*1000:.0f} ms por passo)"
            break
          time.sleep(max(0.0, pol.dt - spent))
        else:
          stop_reason = f"tempo esgotado ({args.segundos:.0f} s)"
        print("Filtro de segurança (passos limitados):", ctrl.safety.events)
        print(f"Agarrares rejeitados pela câmara: {ctrl.cube.failed_grasps} | cubo visto na "
              f"garra depois de subir: {ctrl.cube.held_seen} vezes")
        if tracker is not None:
          tracker.close()
          print(f"Câmara durante o episódio: cubo visto em {tracker.hits} de "
                f"{tracker.frames} imagens")
        if stop_reason.startswith("SUCESSO") and cam is not None and not args.sem_inspecao:
          if quality["decision"] is None or args.inspecionar_sempre:
            res, view, records = run_inspection(bus, cal, model, data, cam, gate, cam_model,
                                                args, vmax_gripper, check, run_id, live)
            quality["views"] = records
            if view == NO_CUBE:
              # Not a sorting decision: the pick-up itself failed.
              quality["decision"], quality["decided_at"] = "PICK FAILED", NO_CUBE
              stop_reason = "FALHOU: a câmara não vê o cubo na garra (pick-up falhado)"
            elif res is not None and quality["decision"] is None:
              quality["decision"], quality["decided_at"] = res["decision"], f"inspection: {view}"
          if quality["decision"] is None:
            # Their rule: never accept a cube whose colour was not confirmed.
            quality["decision"], quality["decided_at"] = "REWORK", "fallback (no colour seen)"
        if (stop_reason.startswith("SUCESSO") and cam is None and args.sim_decisao
                and quality["decision"] is None):
          quality["decision"], quality["decided_at"] = args.sim_decisao, "simulado"
        if (bins is not None and stop_reason.startswith("SUCESSO")
                and quality["decision"] in ("OK", "REWORK")):
          decision = quality["decision"]
          if cam is not None:      # the bins may have been bumped since the start
            if live is not None:
              live.update(phase="checking the bins again")
            again = check_bins(cam, cam_model, size, run_id, live)
            quality["bins_before_drop"] = summary_bins(again)
            if not again["ok"]:
              raise Stop("Contentores não encontrados antes de largar: " + again["reason"])
            if not contentores.same_place(again, bins_res):
              raise Stop("Os contentores mexeram desde o início do ciclo. Não larguei.")
            bins_res = again
            bins = again["spots"]
          target_bin = dict(bins_res[decision], role=decision)
          if args.largada == "programada":
            quality["drop"] = drop_programmed(bus, cal, model, data, q_hold, target_bin, bins,
                                              args, vmax_gripper, check, live)
          else:
            quality["drop"] = drop_rl(bus, cal, model, data, ctrl, drop_pol, q_hold,
                                      target_bin, bins, args, vmax_gripper, check, log,
                                      t_start, live)
          quality["drop"]["bin"] = decision
          stop_reason = f"SUCESSO: cubo largado no contentor {decision}"
    except Stop as why:
      stop_reason = str(why)
    except Exception as error:  # noqa: BLE001  (hold the arm, then report)
      stop_reason = f"ERRO: {type(error).__name__}: {error}"
    finally:
      # Hold exactly where it is: goal = present position.
      try:
        bus.write_goal_ticks(bus.raw())
      except Exception as error:  # noqa: BLE001
        print("Não consegui fixar a posição:", error)

    print(f"\nFim: {stop_reason}. O braço está parado e a segurar.")
    if live is not None:
      live.update(phase=f"fim: {stop_reason}", decision=quality["decision"],
                  decided_at=quality["decided_at"], grasp_info=None)
    if quality["decision"] is not None:
      print(f"==> QUALITY GATE DECISION: {quality['decision']}  (decided at: "
            f"{quality['decided_at']})")
    interrupted["flag"] = False
    try:
      if quality.get("drop"):
        ask("ENTER: voltar ao repouso e desligar o torque... ")
      else:
        ask("ENTER: abrir a garra (segurem o cubo!), voltar ao repouso e desligar o torque... ")
      q = r.ticks_to_rad(bus.raw(), cal)
      opened = q.copy()
      opened[5] = 0.8
      move_to(bus, cal, model, data, opened, seconds=1.0, floor_min=-0.05,
              vmax_arm=args.vmax, vmax_gripper=vmax_gripper)
      # The resting pose can be a few degrees past what the motors accept as a goal
      # (gravity folds the arm further with the torque off): go as close as they allow.
      move_to(bus, cal, model, data, start_pose, seconds=3.0, floor_min=-0.01,
              vmax_arm=args.vmax, vmax_gripper=vmax_gripper, clip_deg=20.0)
      time.sleep(0.5)
    except Stop as why:
      print(f"Volta ao repouso recusada: {why}. Ponham o braço em repouso à mão.")
    except Exception as error:  # noqa: BLE001  (e.g. the bus was lost: still save the logs)
      print(f"ERRO na volta ao repouso: {type(error).__name__}: {error}")
    try:
      ask("ENTER para DESLIGAR o torque (SEGUREM o braço: pode descer uns graus até pousar)... ")
      bus.torque_off()
      print("Torque desligado.")
    except Exception as error:  # noqa: BLE001
      print(f"ERRO ao desligar o torque: {error}. DESLIGUEM A ALIMENTAÇÃO DO BRAÇO.")
  if live is not None:
    live.close()
  if cam is not None:
    cam.close()

  if quality["floor"] is not None or quality["views"] or quality["bins"] is not None:
    LOG_DIR.mkdir(exist_ok=True)
    quality.update(stop_reason=stop_reason, cube_start=None if cube is None else cube.tolist())
    (LOG_DIR / f"gate_{run_id}.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    print(f"Quality gate log: {LOG_DIR / f'gate_{run_id}.json'}")
  if log["t"]:
    LOG_DIR.mkdir(exist_ok=True)
    out = LOG_DIR / f"pick_{datetime.now():%Y%m%d_%H%M%S}.npz"
    np.savez(out, **{k: np.array(v) for k, v in log.items()}, cube_start=cube,
             reason=stop_reason, args=json.dumps(vars(args)))
    print(f"Registo: {out}")


if __name__ == "__main__":
  main()
