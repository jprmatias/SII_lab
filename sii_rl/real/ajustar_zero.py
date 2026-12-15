"""Passo 3b: corrigir o zero das juntas a partir dos toques (verificacao_*.json).

Uso:
  python real/ajustar_zero.py calibration/verificacao_<data>.json            # só mostra
  python real/ajustar_zero.py calibration/verificacao_<data>.json --gravar   # grava

Procura pequenas correções (em graus) ao zero das juntas que façam:
  - o ponto mais baixo da garra ficar a z = 0 em todos os toques;
  - o ponto de contacto coincidir com a posição medida à régua (se a mediram).
Só com alturas (sem régua) corrige apenas o shoulder_lift. Com 3 ou mais toques medidos
à régua corrige pan, lift, elbow e wrist_flex e também onde fica a origem da régua
(frente da base / linha central) no modelo: "board_offset_m" na calibração.

Toques mal feitos estragam o ajuste: o script marca os suspeitos e podem tirá-los com
  --excluir 1 4      (números dos toques, como no verificar_toques)

Com --gravar, a calibração atual é guardada com a data no nome e a nova fica em
follower_zero.json. Depois façam NOVOS toques com verificar_toques.py para confirmar
(não reutilizem os mesmos: seria avaliar o ajuste com os dados do próprio ajuste).
Não mexe nos motores.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

import so101_real as r

PRIOR_M_PER_RAD = 0.05   # a 1 deg correction "costs" like 0.9 mm of residual
PRIOR_OFFSET = 0.1       # a 1 cm board offset "costs" like 1 mm of residual
# Offsets of lift/elbow/wrist_flex are partly interchangeable (they can trade off and still
# put the tip in the same place), so single values can look large. What matters is the
# tip error after the fit; in synthetic tests with 2 mm ruler noise it falls from ~11 mm
# to ~1.2 mm. Above these limits something is clearly wrong (bad zero or bad measurement).
MAX_CORRECTION_DEG = 10.0
MAX_OFFSET_M = 0.02


def split(params, n_joints):
  """params = joint corrections (rad) [+ board offset dx, dy (m)]."""
  delta = params[:n_joints]
  offset = params[n_joints:] if len(params) > n_joints else np.zeros(2)
  return delta, offset


def errors(model, data, touches, idx, params):
  """Per touch: contact height z (m) and xy error to the ruler (m, NaN if not measured)."""
  delta, offset = split(params, len(idx))
  z, xy = [], []
  for t in touches:
    q = np.array(t["joints_rad"], float)
    q[idx] += delta
    contact = r.lowest_gripper_point(model, data, q)
    z.append(contact[2])
    if "ruler_robot_m" in t:
      xy.append(contact[:2] - (np.array(t["ruler_robot_m"]) + offset))
    else:
      xy.append(np.full(2, np.nan))
  return np.array(z), np.array(xy)


def residuals(model, data, touches, idx, params):
  delta, offset = split(params, len(idx))
  z, xy = errors(model, data, touches, idx, params)
  out = [z, xy[~np.isnan(xy[:, 0])].ravel(), PRIOR_M_PER_RAD * delta]
  if len(params) > len(idx):
    out.append(PRIOR_OFFSET * offset)
  return np.concatenate(out)


def fit(model, data, touches, idx, with_offset=False):
  params = np.zeros(len(idx) + (2 if with_offset else 0))
  for _ in range(20):
    res = residuals(model, data, touches, idx, params)
    jac = np.empty((len(res), len(params)))
    for k in range(len(params)):
      step = np.zeros(len(params))
      step[k] = 1e-5
      jac[:, k] = (residuals(model, data, touches, idx, params + step) - res) / 1e-5
    update = np.linalg.lstsq(jac, -res, rcond=None)[0]
    params += update
    if np.abs(update).max() < 1e-7:
      break
  return params


def summary(model, data, touches, idx, params):
  z, xy = errors(model, data, touches, idx, params)
  z = z * 1000
  text = (f"z do ponto mais baixo: média {z.mean():+.1f} mm, pior |z| {np.abs(z).max():.1f} mm, "
          f"variação {z.max() - z.min():.1f} mm")
  e = np.linalg.norm(xy, axis=1) * 1000
  if not np.all(np.isnan(e)):
    text += f" | erro à régua: pior {np.nanmax(e):.1f} mm, mediana {np.nanmedian(e):.1f} mm"
  return text, e


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  p.add_argument("report")
  p.add_argument("--calib", default=str(r.CALIBRATION))
  p.add_argument("--gravar", action="store_true", help="Gravar a calibração corrigida")
  p.add_argument("--excluir", type=int, nargs="*", default=[],
                 help="Números dos toques a ignorar (1 = primeiro)")
  args = p.parse_args()

  all_touches = json.loads(Path(args.report).read_text(encoding="utf-8"))["touches"]
  keep = [i for i in range(1, len(all_touches) + 1) if i not in args.excluir]
  touches = [all_touches[i - 1] for i in keep]
  n_ruler = sum("ruler_robot_m" in t for t in touches)
  with_offset = n_ruler >= 3
  names = (["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"] if with_offset
           else ["shoulder_lift"])
  idx = [r.JOINTS.index(n) for n in names]
  model, data = r.load_model(with_board=False)

  print(f"{len(touches)} toques usados {keep}, {n_ruler} com régua -> corrigir: "
        f"{', '.join(names)}{' + origem da régua' if with_offset else ''}")
  params0 = np.zeros(len(idx) + (2 if with_offset else 0))
  text, e0 = summary(model, data, touches, idx, params0)
  print("ANTES :", text)
  params = fit(model, data, touches, idx, with_offset)
  text, e1 = summary(model, data, touches, idx, params)
  print("DEPOIS:", text)
  delta, offset = split(params, len(idx))
  for n, d in zip(names, delta):
    print(f"  {n:14s} {np.degrees(d):+6.2f} graus")
  if with_offset:
    print(f"  origem da régua: {offset[0]*1000:+.1f} mm em x (frente da base), "
          f"{offset[1]*1000:+.1f} mm em y (linha central)")
    print("  erro à régua por toque (mm): " + ", ".join(
        f"#{k} {a:.1f}->{b:.1f}" for k, a, b in zip(keep, e0, e1) if not np.isnan(a)))
    med = np.nanmedian(e1)
    bad = [k for k, b in zip(keep, e1) if b > max(8.0, 2.5 * med)]
    if bad:
      print(f"  SUSPEITOS: toques {bad} ficam muito piores do que os outros. Confirmem a "
            f"marca/medida ou tirem-nos com --excluir {' '.join(map(str, bad))}")
  else:
    print("Nota: sem régua, a altura sozinha não distingue ombro de cotovelo/pulso; a correção "
          "vai toda para o shoulder_lift. Com toques medidos à régua o ajuste é completo.")

  if np.abs(np.degrees(delta)).max() > MAX_CORRECTION_DEG or np.abs(offset).max() > MAX_OFFSET_M:
    raise SystemExit(f"Correção acima de {MAX_CORRECTION_DEG:.0f} graus ou "
                     f"{MAX_OFFSET_M*100:.0f} cm: provavelmente o zero está muito errado ou há "
                     "toques mal medidos. Repitam o medir_zero.py.")
  if not args.gravar:
    print("\n(Nada gravado. Corram com --gravar para aplicar.)")
    return

  cal_path = Path(args.calib)
  cal = r.load_calibration(cal_path)
  for n, d in zip(names, delta):
    sign = cal.get("signs", {}).get(n, 1)
    # rad = sign*(raw - zero)*k ; adding d to rad  <=>  zero -= d / (sign*k)
    cal["zero_ticks"][n] = round(cal["zero_ticks"][n] - d / (sign * r.RAD_PER_TICK), 1)
  # The report's ruler points already include the previous offset, so add the new one.
  old = np.array(cal.get("board_offset_m", [0.0, 0.0]), float)
  cal["board_offset_m"] = (old + offset).round(4).tolist()
  cal.setdefault("ajustes", []).append({
      "created": datetime.now().isoformat(timespec="seconds"),
      "from_report": Path(args.report).name, "touches_used": keep,
      "correction_deg": {n: round(float(np.degrees(d)), 3) for n, d in zip(names, delta)},
      "board_offset_change_m": offset.round(4).tolist()})
  backup = cal_path.with_name(cal_path.stem + datetime.now().strftime("_%Y%m%d_%H%M%S") + ".json")
  cal_path.rename(backup)
  cal_path.write_text(json.dumps(cal, indent=2), encoding="utf-8")
  print(f"\nGravado em {cal_path} (anterior em {backup.name}).")
  print("Agora façam NOVOS toques: python real/verificar_toques.py --port ...")


if __name__ == "__main__":
  main()
