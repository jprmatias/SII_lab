"""Passo 3: verificar a calibração tocando com a ponta da garra na cartolina.

Uso (PC do laboratório):
  python real/verificar_toques.py --port COM6 --torque-off
Teste sem robô:
  python real/verificar_toques.py --simulado

Para cada ponto: fechem a garra e encostem SÓ A PONTA das pinças à cartolina, com a
garra a apontar para baixo (o mais vertical possível) e sem fazer força. Marquem o ponto
de contacto e carreguem ENTER. Escrevam a posição desse ponto medida com régua como
"x y" em cm, onde
  x = distância da FRENTE DA BASE ao ponto, ao longo da linha central do robô
  y = distância à linha central (+ esquerda do robô, - direita)
Deixem vazio para não medir. Escrevam "fim" para terminar.

Três testes no fim:
  1. Altura do ponto mais baixo da garra: ~0 (a mesa) em TODOS os toques
     a) absoluta |z| <= 5 mm   b) variação entre toques <= 10 mm
  2. Distâncias entre pontos (comparar com régua se mediram)          -> +-5 mm
  3. Posição absoluta vs régua                                        -> < 1 cm
Só lê; não mexe nos motores.
"""
import argparse
import itertools
import json
from datetime import datetime

import numpy as np

import so101_real as r

# Touches used by --simulado: tip on the table at a few board points (robot frame, m).
SIM_POINTS = [(0.16, 0.10), (0.25, 0.10), (0.25, -0.10), (0.16, -0.10), (0.20, 0.0)]


def ik_to_table(model, data, xy, z=0.0):
  """Small damped least-squares IK, only to generate --simulado touches."""
  import mujoco
  q = np.array([0.0, -0.3, 0.6, 1.2, 0.0, -0.17])
  target = np.array([xy[0], xy[1], z])
  site = model.site(r.EE_SITE).id
  jac = np.zeros((3, model.nv))
  for _ in range(300):
    r.set_pose(model, data, q)
    mujoco.mj_comPos(model, data)
    err = target - data.site_xpos[site]
    if np.linalg.norm(err) < 1e-4:
      break
    mujoco.mj_jacSite(model, data, jac, None, site)
    cols = [model.joint(n).dofadr[0] for n in r.ARM]
    j = jac[:, cols]
    q[:5] += j.T @ np.linalg.solve(j @ j.T + 1e-4 * np.eye(3), err)
  return q


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  r.add_common_args(p)
  args = p.parse_args()

  cal = r.load_calibration(args.calib)
  model, data = r.load_model(with_board=False)
  rows = []
  sim_iter = iter(SIM_POINTS)

  with r.open_bus(args, cal) as bus:
    r.prepare_passive(bus, args)
    print(__doc__.split("Três testes")[0])
    while True:
      if args.simulado:
        xy = next(sim_iter, None)
        if xy is None:
          break
        # Put the LOWEST point of the gripper on the table, as a real touch would.
        q_sim = ik_to_table(model, data, xy)
        q_sim = ik_to_table(model, data, xy, z=-r.lowest_gripper_z(model, data, q_sim))
        bus.pose = q_sim
        c = r.lowest_gripper_point(model, data, q_sim)  # the ruler measures the contact
        measured = f"{(c[0] - r.geo.BASE_FRONT_X) * 100:.2f} {c[1] * 100:.2f}"
        print(f"\n[simulado] toque em x={xy[0]*100:.1f} y={xy[1]*100:.1f} cm")
      else:
        answer = input(f"\nToque {len(rows) + 1}: encostem a ponta e ENTER (ou 'fim'): ")
        if answer.strip().lower() == "fim":
          break
      try:
        raw = r.read_stable(bus)
      except RuntimeError as error:
        print(f"  {error}")
        continue
      q = r.ticks_to_rad(raw, cal)
      tip = r.tip_position(model, data, q)
      contact = r.lowest_gripper_point(model, data, q)
      low = float(contact[2])
      print(f"  ponto de contacto pela cinemática: x={(contact[0] - r.geo.BASE_FRONT_X)*100:.1f} "
            f"cm da frente da base, y={contact[1]*100:.1f} cm | z={low*1000:.1f} mm (deve ser ~0)")
      if not args.simulado:
        measured = input("  medida com régua 'x y' em cm (frente da base / linha central), "
                         "ou ENTER para saltar: ")
      row = {"tip_m": tip.round(5).tolist(), "contact_m": contact.round(5).tolist(),
             "lowest_gripper_z_m": round(low, 5),
             "joints_rad": q.round(5).tolist()}
      if measured.strip():
        mx, my = (float(v) / 100 for v in measured.replace(",", ".").split()[:2])
        row["ruler_robot_m"] = list(r.ruler_to_robot(mx, my, cal))
      rows.append(row)

  if len(rows) < 2:
    raise SystemExit("Precisam de pelo menos 2 toques.")
  # The ruler measures where the gripper touched, i.e. the lowest point of the gripper.
  tips = np.array([row["contact_m"] for row in rows])
  report = {"created": datetime.now().isoformat(timespec="seconds"), "touches": rows}

  print("\n================ RESULTADO ================")
  # Height test on the LOWEST point of the gripper, which is what touches the board.
  # Absolute: it must be ~0 (the board surface); spread: same height everywhere.
  z = np.array([row["lowest_gripper_z_m"] for row in rows]) * 1000
  ok_abs = np.all(np.abs(z) <= 5)
  ok_spread = z.max() - z.min() <= 10
  print(f"1. Altura do ponto mais baixo da garra (mm): {np.round(z, 1).tolist()}")
  print(f"   a) absoluta: pior |z| = {np.abs(z).max():.1f} mm (alvo <= 5)  "
        f"{'OK' if ok_abs else 'FALHA: o modelo põe a garra acima/abaixo da mesa'}")
  print(f"   b) variação = {z.max() - z.min():.1f} mm (alvo <= 10)  "
        f"{'OK' if ok_spread else 'FALHA: zero do ombro/cotovelo/pulso'}")
  report["z_abs_worst_mm"] = float(np.abs(z).max())
  report["z_spread_mm"] = float(z.max() - z.min())

  ruler = [(i, np.array(row["ruler_robot_m"])) for i, row in enumerate(rows) if "ruler_robot_m" in row]
  if len(ruler) >= 2:
    print("2. Distâncias entre pontos de contacto (cinemática vs régua):")
    worst = 0.0
    for (i, a), (j, b) in itertools.combinations(ruler, 2):
      d_fk = np.linalg.norm(tips[i, :2] - tips[j, :2]) * 1000
      d_rl = np.linalg.norm(a - b) * 1000
      worst = max(worst, abs(d_fk - d_rl))
      print(f"   {i+1}-{j+1}: {d_fk:6.1f} vs {d_rl:6.1f} mm  (erro {d_fk - d_rl:+.1f})")
    print(f"   pior erro = {worst:.1f} mm (alvo <= 5)  {'OK' if worst <= 5 else 'FALHA'}")
    report["distance_worst_mm"] = worst
  if ruler:
    errs = [np.linalg.norm(tips[i, :2] - a) * 1000 for i, a in ruler]
    print("3. Posição absoluta (cinemática vs régua), erro em mm:", np.round(errs, 1).tolist())
    print(f"   pior = {max(errs):.1f} mm (alvo < 10)  {'OK' if max(errs) < 10 else 'FALHA'}")
    report["absolute_worst_mm"] = float(max(errs))
  else:
    print("2./3. Sem medidas de régua: só o teste da altura foi feito.")

  out = r.Path(args.calib).parent / f"verificacao_{datetime.now():%Y%m%d_%H%M%S}.json"
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(json.dumps(report, indent=2), encoding="utf-8")
  print(f"\nRelatório: {out}")
  print(f"Para corrigir o zero com estes toques: python real/ajustar_zero.py {out}")


if __name__ == "__main__":
  main()
