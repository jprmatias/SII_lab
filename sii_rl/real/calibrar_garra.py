"""Passo 1b: onde é que a garra REAL para quando aperta o cubo.

Uso:  python real/calibrar_garra.py --port /dev/ttyACM0 --motor       (recomendado)
      python real/calibrar_garra.py --port /dev/ttyACM0 --torque-off  (à mão)

Porquê: no simulador, a garra que segura o cubo de 25 mm fica a +0,10 rad. As pinças
reais (TPU) são mais grossas e moles e param mais fechadas. A política lia isso como
"fechei no vazio" e voltava a abrir (1º teste B, 24/11/2026). Este passo mede o ângulo
real "a segurar o cubo" e grava-o em calibration/follower_zero.json (gripper_cube_ticks).
A partir daí, essa leitura vale +0,10 rad para a política, como no treino. "Fechada" e
"aberta" ficam iguais.

Com --motor: SÓ o motor da garra liga (o braço continua sem torque, em repouso). Segurem
o cubo entre as pinças abertas; ao ENTER a garra fecha sobre ele com a força com que a
política aperta (alvo = "fechada"), mede onde parou e volta a abrir. 3 vezes, rodando o
cubo. É o valor certo: o motor deforma o TPU mais do que a mão.

Sem --motor (com --torque-off): apertem à mão com força firme, 3 vezes.
"""
import argparse
import json
import time
from datetime import datetime

import numpy as np

import so101_real as r


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  r.add_common_args(p)
  p.add_argument("--motor", action="store_true",
                 help="Fechar com o motor da garra (só a garra liga o torque)")
  args = p.parse_args()
  cal = r.load_calibration(args.calib)
  closed, opened = cal["gripper_closed_ticks"], cal["gripper_open_ticks"]
  linear = {k: v for k, v in cal.items() if k != "gripper_cube_ticks"}
  open_t = r.rad_to_ticks(np.r_[np.zeros(5), 0.8], linear)[5]   # the hover opening

  readings, empties = [], []

  def load_and_current(bus):
    out = {}
    for reg in ("Present_Load", "Present_Current"):
      try:
        out[reg] = int(bus.bus.sync_read(reg, normalize=False, num_retry=3)["gripper"])
      except Exception:  # noqa: BLE001  (simulated bus, or register missing)
        out[reg] = None
    return out

  with r.open_bus(args, cal) as bus:
    if args.motor:
      print(__doc__.split("Com --motor:")[1].split("Sem --motor")[0])
      input("Braço em repouso e estável? ENTER liga SÓ o motor da garra... ")
      bus.gripper_torque(True)
    else:
      r.prepare_passive(bus, args)
    try:
      # With the motor: alternate EMPTY and CUBE closes, to see if they can be told apart.
      plan = ["vazia", "cubo", "vazia", "cubo", "cubo"] if args.motor else ["cubo"] * 3
      for i, kind in enumerate(plan):
        if args.motor:
          goal = bus.raw()
          goal[5] = open_t
          bus.write_goal_ticks(goal)
          what = ("NADA entre as pinças (garra vazia)" if kind == "vazia"
                  else "o cubo entre as pinças, bem centrado")
          input(f"\nMedida {i+1}/{len(plan)}: a garra abriu. Ponham {what} e ENTER "
                "(a garra fecha)... ")
          goal = bus.raw()
          start = goal[5]
          for k in range(1, 41):   # close over ~1.2 s down to the 'closed' goal
            goal[5] = start + (closed - start) * k / 40
            bus.write_goal_ticks(goal)
            time.sleep(0.03)
          time.sleep(1.0)
        else:
          input(f"\nMedida {i+1}/3: cubo entre as pinças, apertem com força firme e ENTER...")
        if args.simulado:
          bus.pose[5] = 0.0
        try:
          tick = r.read_stable(bus, max_spread_ticks=6)[5]
        except RuntimeError as error:
          print(f"  {error}")
          continue
        extra = load_and_current(bus) if args.motor else {}
        before = r.ticks_to_rad(np.r_[np.zeros(5), tick], linear)[5]
        print(f"  {kind}: {tick:.0f} ticks ({tick - closed:+.0f} vs 'fechada' da calibração; "
              f"leria {before:+.3f} rad) | carga {extra.get('Present_Load')} "
              f"corrente {extra.get('Present_Current')}")
        (empties if kind == "vazia" else readings).append(tick)
    finally:
      if args.motor:
        goal = bus.raw()
        goal[5] = open_t
        bus.write_goal_ticks(goal)
        time.sleep(0.8)
        bus.gripper_torque(False)
        print("Motor da garra desligado.")

  if len(readings) < 2:
    raise SystemExit("Precisam de pelo menos 2 medidas com o cubo.")
  cube = float(np.mean(readings))
  if empties:
    gap = cube - float(np.mean(empties))
    print(f"\nCubo vs vazia, com o motor: {gap:+.0f} ticks")
    if abs(gap) < 40:
      raise SystemExit("A garra com o cubo para praticamente onde para vazia: pela posição não "
                       "se distingue 'tenho o cubo' de 'fechei no vazio'. Nada gravado. "
                       "Mandem-me estes números.")
  spread = float(np.ptp(readings))
  lo, hi = sorted((closed, opened))
  if not lo < cube < hi:
    raise SystemExit(f"O valor ({cube:.0f}) não fica entre fechada ({closed:.0f}) e aberta "
                     f"({opened:.0f}). A garra estava mesmo a apertar o cubo?")
  frac = (cube - closed) / (opened - closed)
  print(f"\nMédia {cube:.0f} ticks ({frac*100:.0f}% da abertura), variação {spread:.0f} ticks")
  if spread > 60:
    print("AVISO: as medidas variam muito; repitam com o cubo bem centrado.")

  cal["gripper_cube_ticks"] = round(cube, 1)
  cal.setdefault("ajustes", []).append({"created": datetime.now().isoformat(timespec="seconds"),
                                        "gripper_cube_ticks": round(cube, 1),
                                        "method": "motor" if args.motor else "hand",
                                        "readings": [round(x, 1) for x in readings]})
  path = r.Path(args.calib)
  backup = path.with_name(path.stem + datetime.now().strftime("_%Y%m%d_%H%M%S") + ".json")
  path.rename(backup)
  path.write_text(json.dumps(cal, indent=2), encoding="utf-8")
  print(f"Gravado em {path} (anterior em {backup.name}). A leitura 'a segurar o cubo' vale "
        f"agora {r.GRIPPER_HOLD_SIM:+.3f} rad para a política.")


if __name__ == "__main__":
  main()
