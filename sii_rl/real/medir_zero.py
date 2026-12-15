"""Passo 1: medir o zero das juntas do Follower (só leitura).

Uso (PC do laboratório, ambiente com LeRobot):
  python real/medir_zero.py --port COM6 --torque-off
Teste sem robô:
  python real/medir_zero.py --simulado

Grava calibration/follower_zero.json. Não escreve nada nos motores além de desligar o
torque (só com --torque-off).
"""
import argparse
import json
from datetime import datetime

import numpy as np

import so101_real as r


def ask(msg):
  input(f"\n{msg}\n  -> ENTER quando estiver pronto...")


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  r.add_common_args(p)
  args = p.parse_args()

  with r.open_bus(args) as bus:
    r.prepare_passive(bus, args)

    print("\n=== 1/3 POSE DO MEIO (ver docs/middle_pose.png) ===")
    print("  - base (pan) centrada, a apontar para a frente")
    print("  - braço superior na VERTICAL")
    print("  - cotovelo a 90 graus: antebraço na HORIZONTAL (usem um esquadro)")
    print("  - pulso direito, alinhado com o antebraço")
    print("  - garra na VERTICAL: as pinças uma por CIMA da outra, a pinça MÓVEL em cima")
    print("    e a fixa em baixo (abram um pouco para confirmar). NÃO lado a lado.")
    print("    Comparem com docs/middle_pose_modelo.png (o modelo em zero).")
    ask("Segurem o braço PARADO nesta pose.")
    middle = r.read_stable(bus)
    print("  ticks lidos:", {n: round(v, 1) for n, v in zip(r.JOINTS, middle)})

    print("\n=== 2/3 GARRA FECHADA ===")
    ask("Fechem a garra TODA (pinças encostadas) e mantenham.")
    if args.simulado:
      bus.pose[5] = r.GRIPPER_RAD[0]
    closed = r.read_stable(bus)[5]

    print("\n=== 3/3 GARRA ABERTA ===")
    ask("Abram a garra TODA e mantenham.")
    if args.simulado:
      bus.pose[5] = r.GRIPPER_RAD[1]
    opened = r.read_stable(bus)[5]

  if abs(opened - closed) < 200:
    raise SystemExit(f"Garra: fechada={closed:.0f} e aberta={opened:.0f} estão demasiado "
                     "próximas. Repitam abrindo e fechando completamente.")

  cal = {
      "created": datetime.now().isoformat(timespec="seconds"),
      "port": bus.port,
      "convention": "rad = sign * (ticks - zero_ticks) * 2*pi/4096 ; zero = middle pose",
      "zero_ticks": {n: float(round(v, 1)) for n, v in zip(r.ARM, middle[:5])},
      "signs": {n: 1 for n in r.ARM},
      "gripper_closed_ticks": float(round(closed, 1)),
      "gripper_open_ticks": float(round(opened, 1)),
  }
  out = r.Path(args.calib)
  out.parent.mkdir(parents=True, exist_ok=True)
  if out.exists():
    backup = out.with_name(out.stem + datetime.now().strftime("_%Y%m%d_%H%M%S") + ".json")
    out.rename(backup)
    print(f"\n(Calibração anterior guardada em {backup.name})")
  out.write_text(json.dumps(cal, indent=2), encoding="utf-8")

  far = [n for n, v in cal["zero_ticks"].items() if abs(v - 2048) > 600]
  print(f"\nGuardado em {out}")
  print(json.dumps(cal, indent=2))
  if far:
    print(f"\nNota: {far} têm o zero longe de 2048 ticks. Pode ser normal (depende de como "
          "o servo foi montado); o espelho.py confirma se está certo.")
  print("\nPróximo passo: python real/espelho.py")


if __name__ == "__main__":
  main()
