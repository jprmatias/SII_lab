"""Analyse a pick log (logs_real/pick_*.npz) to see WHY a pick-up failed.

  python real/analisar_pick.py                      # the most recent log
  python real/analisar_pick.py logs_real/pick_X.npz

It compares, as heights of the gripper above the table and distances to the cube:
  comando = what was sent to the motors (after the safety filter)
  real    = where the arm actually was (read from the motors)

The policy's raw output (before the filter) is NOT a pose to compare: v7 pushes joints far
past their limits on purpose (in simulation too) and the 10 deg/s speed limit, which is
part of training, turns that into the real motion. So "comando" is what the policy really
asked for, as in training. Extra clamps that training did not have (the motors' own
position limits, the floor) are reported separately.

How to read it:
  - comando never over the cube and low -> the policy did not go there (cube position it
                                           was given, start pose, extra joint clamps).
  - comando gets there but real does not -> the motors did not follow (calibration, load,
                                           position limits, torque).
  - real gets there but no grasp         -> the cube was not where the camera said, or the
                                           gripper closed too early / late.
Only reads the file, never moves the robot.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import controlo  # noqa: E402
import so101_real as r  # noqa: E402

LOGS = Path(__file__).resolve().parent.parent / "logs_real"
NAMES = ("pan", "lift", "elbow", "w_flex", "w_roll", "garra")
NEAR_XY = 0.02      # "over the cube": tip within 2 cm of the cube centre in xy
LOW_Z = 0.03        # "low enough to grab": lowest gripper point below 3 cm


def geometry(model, data, qs):
  """Per pose: tip xyz (policy's gripperframe site) and lowest gripper z."""
  tip = np.array([r.tip_position(model, data, q) for q in qs])
  low = np.array([r.lowest_gripper_z(model, data, q) for q in qs])
  return tip, low


def first(mask):
  idx = np.flatnonzero(mask)
  return int(idx[0]) if idx.size else None


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  p.add_argument("log", nargs="?", help="pick_*.npz (por defeito o mais recente)")
  p.add_argument("--cada", type=float, default=1.0, help="Segundos entre linhas da tabela")
  args = p.parse_args()

  path = Path(args.log) if args.log else max(LOGS.glob("pick_*.npz"), default=None,
                                            key=lambda f: f.stat().st_mtime)
  if path is None or not path.exists():
    raise SystemExit(f"Sem registo: {args.log or LOGS / 'pick_*.npz'}")
  d = np.load(path, allow_pickle=True)
  t, q, target, raw = d["t"], d["q"], d["target"], d["raw_target"]
  cube = d["cube"]
  attached = d["attached"].astype(bool)
  print(f"Registo: {path.name} | {len(t)} passos, {t[-1]:.1f} s | fim: {d['reason']}")
  cube0 = d["cube_start"]
  if cube0.shape:
    print(f"Cubo no início (robô): x={cube0[0]*100:.1f} y={cube0[1]*100:.1f} "
          f"z={cube0[2]*100:.1f} cm")

  dt_ms = np.diff(t) * 1000
  late = int((dt_ms > 40).sum())
  print(f"Ciclo de controlo (devia ser 20 ms): mediana {np.median(dt_ms):.0f} ms, "
        f"{late} passos acima de 40 ms, máximo {dt_ms.max():.0f} ms"
        + ("  <- ENCRAVOU: o braço anda aos solavancos" if late > 10 else ""))
  if "io_ms" in d.files and len(d["io_ms"]):
    io = d["io_ms"]
    print(f"  leitura dos motores: mediana {np.median(io[:, 0]):.1f} ms, máx {io[:, 0].max():.0f} ms | "
          f"escrita: mediana {np.median(io[:, 1]):.1f} ms, máx {io[:, 1].max():.0f} ms")
    slow = int((io.sum(1) > 20).sum())
    if late > 10 and slow > late / 2:
      print("  -> os atrasos vêm da comunicação com os motores (cabo, alimentação, USB).")

  model, data = r.load_model(with_board=False)
  rng = np.degrees(np.array([model.joint(j).range for j in r.JOINTS]))
  tip_c, low_c = geometry(model, data, target)
  tip_r, low_r = geometry(model, data, q)
  dxy = lambda tip: np.linalg.norm(tip[:, :2] - cube[:, :2], axis=1)  # noqa: E731
  d_c, d_r = dxy(tip_c), dxy(tip_r)

  print("\n1) Junta a junta (graus): comando enviado vs posição real")
  print("   junta    comando min..max   real min..max   limite do modelo   "
        "erro comando-real (mediana / máx)")
  err = np.degrees(np.abs(target - q))
  extra = []
  for i, n in enumerate(NAMES):
    b, c, a = (np.degrees(x[:, i]) for x in (target, q, raw))
    print(f"   {n:7s} {b.min():6.0f}..{b.max():5.0f}     {c.min():6.0f}..{c.max():5.0f}    "
          f"{rng[i, 0]:6.0f}..{rng[i, 1]:5.0f}       "
          f"{np.median(err[:, i]):5.1f} / {err[:, i].max():5.1f}")
    if i < 5:
      # Held at a bound tighter than the model's, while the policy pushed past it: a clamp
      # that training never had (the motors' position limits / reach of the ticks).
      for bound, beyond, inside in ((b.min(), a < b.min() - 0.5, b.min() > rng[i, 0] + 2),
                                    (b.max(), a > b.max() + 0.5, b.max() < rng[i, 1] - 2)):
        held = np.abs(b - bound) < 0.3
        frac = float(np.mean(held & beyond))
        if inside and frac > 0.05:
          extra.append(f"{n} preso em {bound:.0f} graus em {frac*100:.0f}% dos passos "
                       f"(o modelo deixa ir até {rng[i, 0] if bound == b.min() else rng[i, 1]:.0f})")
  for e in extra:
    print("   LIMITE EXTRA (não existia no treino): " + e)
  big = [NAMES[i] for i in range(5) if np.median(err[:, i]) > 5]
  if big:
    print(f"   ATENÇÃO: os motores não seguem o comando em {big} (erro mediano > 5 graus).")

  # Only before the grasp: once attached, the cube estimate follows the gripper.
  got = first(attached)
  pre = slice(0, got if got else len(t))
  print("\n2) A garra chegou ao cubo? (antes de o agarrar)")
  for label, dd, low in (("comando", d_c[pre], low_c[pre]), ("real   ", d_r[pre], low_r[pre])):
    k = int(np.argmin(dd + np.maximum(low - LOW_Z, 0)))
    both = first((dd < NEAR_XY) & (low < LOW_Z))
    print(f"   {label}: mais perto a {dd.min()*100:4.1f} cm do cubo (xy); garra mais baixa "
          f"{low.min()*100:5.1f} cm; melhor momento t={t[k]:4.1f} s "
          f"({dd[k]*100:.1f} cm, {low[k]*100:.1f} cm de altura) | "
          + (f"por cima e baixa a partir de t={t[both]:.1f} s" if both is not None
             else "nunca por cima do cubo e baixa ao mesmo tempo"))

  grip = np.degrees(q[:, 5])
  closed = first(q[:, 5] < controlo.GRIPPER_CLOSED + 0.5 * (controlo.GRIPPER_OPEN
                                                             - controlo.GRIPPER_CLOSED))
  if closed is not None:
    off = tip_r[closed, :2] - cube[closed, :2]
    print(f"   A garra fechou pela 1.ª vez a t={t[closed]:.1f} s, com a ponta a "
          f"dx={off[0]*100:+.1f} dy={off[1]*100:+.1f} cm do cubo e a "
          f"{low_r[closed]*100:.1f} cm de altura.")
  else:
    print("   A garra nunca chegou a fechar.")
  print("   Cubo agarrado (estimador): " + (f"a partir de t={t[got]:.1f} s" if got is not None
                                            else "nunca"))

  print("\n3) Diagnóstico")
  reach_c = np.any((d_c[pre] < NEAR_XY) & (low_c[pre] < LOW_Z))
  reach_r = np.any((d_r[pre] < NEAR_XY) & (low_r[pre] < LOW_Z))
  if got is not None:
    print("   O estimador diz que o cubo foi agarrado. Se não foi, a garra fechou noutra coisa "
          "ou o estimador enganou-se: ver o vídeo.")
  if not reach_c:
    print("   O COMANDO nunca pôs a garra por cima do cubo e baixa: a política não foi lá. "
          + ("Há limites extra nas juntas (secção 1), que o treino não tinha: é o 1.º "
             "suspeito." if extra else
             "Sem limites extra nas juntas. Ver a posição do cubo dada (linha do tempo) e a "
             "pose inicial."))
  elif not reach_r:
    print("   O comando chegou lá, mas o BRAÇO NÃO SEGUIU. Ver o erro comando-real na secção 1 "
          "(calibração, limites dos motores, carga).")
  else:
    print("   O braço chegou por cima do cubo e baixo. Se não o agarrou, o cubo não estava onde "
          "a câmara disse (calibração da câmara/cartolina) ou a garra fechou cedo/tarde.")

  print(f"\n4) Linha do tempo (a cada {args.cada:.1f} s). xy = distância ponta-cubo; "
        "z = ponto mais baixo da garra")
  print("     t   cubo x,y (cm)   xy cmd/real (cm)   z cmd/real (cm)   garra  agarrado")
  dt = np.median(np.diff(t)) if len(t) > 1 else 0.02
  step = max(1, int(round(args.cada / dt)))
  for k in list(range(0, len(t), step)) + [len(t) - 1]:
    print(f"   {t[k]:4.1f}  {cube[k,0]*100:5.1f} {cube[k,1]*100:5.1f}     "
          f"{d_c[k]*100:5.1f} {d_r[k]*100:5.1f}        "
          f"{low_c[k]*100:5.1f} {low_r[k]*100:5.1f}      "
          f"{grip[k]:5.0f}   {'sim' if attached[k] else '-'}")


if __name__ == "__main__":
  main()
