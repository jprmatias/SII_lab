"""Passo 2: espelho ao vivo. O modelo da simulação copia a pose do robô real.

Uso (PC do laboratório):
  python real/espelho.py --port COM6 --torque-off
Teste sem robô:
  python real/espelho.py --simulado

Mexam UMA junta de cada vez, à mão:
  - a simulação mexe no MESMO sentido e na mesma quantidade -> ok
  - mexe ao CONTRÁRIO -> ponham "signs": {"<junta>": -1} em calibration/follower_zero.json
  - tem um desvio CONSTANTE -> o zero dessa junta está mal: repitam medir_zero.py
Fechem a janela ou carreguem Ctrl+C para sair. Só lê; não mexe nos motores.
"""
import argparse
import time

import numpy as np

import so101_real as r

SHORT = ("pan", "lift", "elbow", "wflex", "wroll", "garra")


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  r.add_common_args(p)
  p.add_argument("--sem-janela", action="store_true", help="Só imprimir, sem janela 3D")
  p.add_argument("--segundos", type=float, default=0, help="Parar ao fim de N s (0 = nunca)")
  args = p.parse_args()

  cal = r.load_calibration(args.calib)
  model, data = r.load_model(with_board=True)
  # Poses for --simulado: middle pose, then each joint moved +20 deg in turn.
  test_poses = [np.r_[np.zeros(5), 0.0]]
  for i in range(5):
    pose = np.r_[np.zeros(5), 0.0]
    pose[i] = np.deg2rad(20)
    test_poses.append(pose)

  viewer = None
  if not args.sem_janela:
    import mujoco.viewer
    viewer = mujoco.viewer.launch_passive(model, data)

  start, last_print = time.monotonic(), 0.0
  with r.open_bus(args, cal, pose_rad=np.array(test_poses)) as bus:
    r.prepare_passive(bus, args)
    try:
      while viewer is None or viewer.is_running():
        q = r.ticks_to_rad(bus.raw(), cal)
        tip = r.tip_position(model, data, q)
        if viewer is not None:
          viewer.sync()
        now = time.monotonic()
        if now - last_print > 0.25:
          last_print = now
          deg = " ".join(f"{n}={np.rad2deg(v):6.1f}" for n, v in zip(SHORT, q))
          print(f"{deg}   ponta(cm)= x{tip[0]*100:6.1f} y{tip[1]*100:6.1f} z{tip[2]*100:6.1f}",
                flush=True)
        if args.segundos and now - start > args.segundos:
          break
        time.sleep(0.02)
    except KeyboardInterrupt:
      pass
  if viewer is not None:
    viewer.close()


if __name__ == "__main__":
  main()
