"""Métricas dos ensaios REAIS, calculadas a partir de logs_real/ (só lê; não usa o robô).

  python metricas.py        -> resultados/metricas.txt e resultados/ensaios_reais.csv

O que NÃO vem dos registos: a cor verdadeira do cubo e se ele estava mesmo na garra. Foram
vistos à mão nas fotografias da inspeção (gate_*_view.png), depois dos ensaios: é a tabela
PHOTO. Onde a fotografia não chega para saber, fica "?" e o ensaio não entra na conta.
"""
import csv
import glob
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
LOGS, OUT = ROOT / "logs_real", ROOT / "resultados"
RECAL = "20261211_114200"      # joint zeros corrected; everything before it on 11/12 is worse

# gate run id -> (colour of the marked face, cube really in the gripper)
PHOTO = {
    "20261124_164544": ("verde", True), "20261126_140820": ("?", True),
    "20261126_141729": ("?", False), "20261126_142930": ("verde", True),
    "20261126_143358": ("verde", False), "20261126_144445": ("verde", True),
    "20261126_144932": ("azul", True), "20261126_145251": ("azul", True),
    "20261126_145635": ("azul", True), "20261126_150014": ("vermelho", True),
    "20261126_150744": ("vermelho", True), "20261126_152234": ("vermelho", True),
    "20261126_152522": ("vermelho", True), "20261126_153229": ("vermelho", True),
    "20261126_160334": ("vermelho", True), "20261210_154218": ("?", True),
    "20261211_104717": ("azul", True), "20261211_111454": ("vermelho", True),
    "20261211_114346": ("vermelho", True), "20261211_120303": ("verde", True),
    "20261211_120935": ("verde", True), "20261211_121630": ("vermelho", True),
    "20261211_132325": ("?", False), "20261211_133406": ("verde", True),
    "20261211_133603": ("verde", True), "20261211_134835": ("vermelho", True),
}


def wilson(k, n, z=1.96):
  if n == 0:
    return 0.0, 1.0
  p, d = k / n, 1 + z * z / n
  c = (p + z * z / (2 * n)) / d
  h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
  return max(0.0, c - h), min(1.0, c + h)


def pct(k, n):
  lo, hi = wilson(k, n)
  return f"{k}/{n} = {100 * k / n:.0f}% (IC 95%: {100 * lo:.0f}-{100 * hi:.0f}%)"


def load_runs():
  gates = {Path(f).stem[5:]: json.loads(Path(f).read_text(encoding="utf-8"))
           for f in glob.glob(str(LOGS / "gate_2026*.json"))}
  runs = []
  for f in sorted(glob.glob(str(LOGS / "pick_2026*.npz"))):
    d = np.load(f, allow_pickle=True)
    args = json.loads(str(d["args"])) if "args" in d.files else {}
    if not args or args.get("simulado"):
      continue
    rid = Path(f).stem[5:]
    gid = next((g for g in sorted(gates, reverse=True)
                if g[:8] == rid[:8] and g <= rid and gates[g].get("cube_start") is not None
                and np.allclose(gates[g]["cube_start"], d["cube_start"], atol=1e-6)), None)
    gate = gates.get(gid) or {}
    t, att = d["t"], d["attached"].astype(int)
    gaps = np.flatnonzero(np.diff(t) > 3)          # inspection: the RL loop is not logged
    end = gaps[0] if gaps.size else len(t) - 1
    drop = gate.get("drop") or {}
    colour, held = PHOTO.get(gid, ("?", None))
    reason = str(d["reason"])
    if held is None and reason.startswith("SUCESSO"):
      held = "programa"                            # no photo: only the program says so
    runs.append(dict(
        ensaio=rid, gate=gid or "", politica_pick=Path(args["policy"]).name.split(".")[0][14:],
        largada=args.get("largada") or "nenhuma", cubo_x_cm=round(float(d["cube_start"][0]) * 100, 1),
        cubo_y_cm=round(float(d["cube_start"][1]) * 100, 1),
        tentativas_rejeitadas=int((np.diff(att[:end + 1]) == -1).sum()),
        cubo_na_garra=held, tempo_pick_s=round(float(t[end]), 1),
        tempo_ate_largar_s=round(float(t[-1]), 1) if drop.get("mode") == "rl" else "",
        tempo_largada_rl_s=round(float(t[-1] - t[end + 1]), 1) if drop.get("mode") == "rl" else "",
        cor_verdadeira=colour, decisao=gate.get("decision") or "",
        decidida_em=(gate.get("decided_at") or "").split(" (")[0],
        largou_em=drop.get("bin") or "",
        desvio_estimado_cm=round(drop["offset_cm"], 2) if drop.get("offset_cm") is not None else "",
        passos_atrasados=int((np.diff(t) > 0.04).sum() - gaps.size),
        fim=reason))
  return runs


def main():
  runs = load_runs()
  OUT.mkdir(exist_ok=True)
  with open(OUT / "ensaios_reais.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=list(runs[0]), delimiter=";")
    w.writeheader()
    w.writerows(runs)

  after = [r for r in runs if r["ensaio"] > RECAL]
  nov = [r for r in runs if r["ensaio"].startswith("20261126") and r["cubo_na_garra"] in (True, False)]
  cycles = [r for r in after if r["largada"] != "nenhuma"]
  done = [r for r in cycles if r["largou_em"]]
  rl = [r for r in done if r["largada"] == "rl"]
  first = lambda rs: sum(bool(r["cubo_na_garra"]) and r["tentativas_rejeitadas"] == 0 for r in rs)  # noqa: E731
  held = lambda rs: sum(bool(r["cubo_na_garra"]) for r in rs)  # noqa: E731

  judged = [r for r in runs if r["cor_verdadeira"] != "?" and r["decisao"] in ("OK", "REWORK")]
  good = [r for r in judged if r["cor_verdadeira"] == "vermelho"]
  bad = [r for r in judged if r["cor_verdadeira"] != "vermelho"]
  ok_ok = sum(r["decisao"] == "OK" for r in good)
  bad_ok = sum(r["decisao"] == "OK" for r in bad)
  dec = [r for r in runs if r["decisao"] in ("OK", "REWORK")]
  times = np.array([r["tempo_ate_largar_s"] for r in rl], float)
  picks = np.array([r["tempo_pick_s"] for r in after if r["cubo_na_garra"]], float)
  right = sum(r["largou_em"] == ("OK" if r["cor_verdadeira"] == "vermelho" else "REWORK") for r in done)

  L = []
  add = L.append
  add("MÉTRICAS DOS ENSAIOS NO ROBÔ REAL")
  add("Gerado por sii_rl/metricas.py a partir de sii_rl/logs_real/. IC = intervalo de confiança (Wilson).")
  add("")
  add("1. CICLO COMPLETO (pick, inspeção, decisão, largada) - 11/12, depois da recalibração")
  add(f"   Ciclos completos: {pct(len(done), len(cycles))}")
  add(f"   Largadas feitas: {len(done)} ({len(rl)} com RL/v8, {len(done) - len(rl)} programada); "
      f"contentor certo para a cor do cubo: {right}/{len(done)}")
  add("   Ciclos não completos:")
  for r in cycles:
    if not r["largou_em"]:
      why = "garra vazia na inspeção, parado pelo operador" if r["cubo_na_garra"] is False else r["fim"]
      add(f"     {r['ensaio']}: {why}")
  add("")
  add("2. TEMPO (ciclos com largada RL)")
  add(f"   Do início do pick até abrir a garra: média {times.mean():.0f} s, mín {times.min():.0f}, "
      f"máx {times.max():.0f} (n={len(times)})")
  add(f"   Só o pick (até segurar 2 s no ponto de inspeção): mediana {np.median(picks):.1f} s, "
      f"mín {picks.min():.1f}, máx {picks.max():.1f} (n={len(picks)})")
  add(f"   Só o transporte da v8: média {np.mean([r['tempo_largada_rl_s'] for r in rl]):.1f} s")
  add("   Não inclui a ida à pose inicial (~10 s), a volta ao repouso (~13 s) nem os ENTER.")
  add("")
  add("3. PICK")
  add(f"   11/12 depois da recalibração: cubo na garra {pct(held(after), len(after))}")
  add(f"                                 à primeira    {pct(first(after), len(after))}")
  for pol in sorted({r["politica_pick"] for r in after}):
    rs = [r for r in after if r["politica_pick"] == pol]
    add(f"     {pol}: na garra {held(rs)}/{len(rs)}, à primeira {first(rs)}/{len(rs)}")
  add(f"   26/11 (só ensaios com fotografia): na garra {pct(held(nov), len(nov))}")
  add(f"                                      à primeira {pct(first(nov), len(nov))}")
  add(f"   Nota: em {sum(r['cubo_na_garra'] == 'programa' for r in after)} dos {len(after)} ensaios de 11/12 "
      "não há fotografia da garra; conta o que o programa disse.")
  add("")
  add("4. DECISÃO DE COR - matriz de confusão (cor verdadeira vista nas fotografias)")
  add("                          decidiu OK   decidiu REWORK")
  add(f"   cubo vermelho (bom)      {ok_ok:6d}       {len(good) - ok_ok:6d}")
  add(f"   cubo verde/azul (NOK)    {bad_ok:6d}       {len(bad) - bad_ok:6d}")
  add(f"   Exatidão:                   {pct(ok_ok + len(bad) - bad_ok, len(judged))}")
  add(f"   Falsos aceites (NOK -> OK): {pct(bad_ok, len(bad))}")
  add(f"   Falsos rejeites (bom -> REWORK): {pct(len(good) - ok_ok, len(good))}")
  add(f"   Decisões por omissão (cor não vista -> REWORK): "
      f"{sum(r['decidida_em'] == 'fallback' for r in dec)} de {len(dec)}")
  add("   Fora da matriz: decisões em que a fotografia não mostra a cor: "
      + ", ".join(r["gate"] for r in dec if r["cor_verdadeira"] == "?"))
  add("   O ensaio 20261211_104717 (azul) deu PICK FAILED com o cubo na garra: também está fora.")
  add("")
  add("5. COMUNICAÇÃO COM OS MOTORES (ciclo de 20 ms; passos acima de 40 ms)")
  add(f"   Depois de ligar o carregador (11/12, {len(after)} ensaios): no máximo "
      f"{max(r['passos_atrasados'] for r in after)} por ensaio")
  worst = sorted((r for r in runs if r["ensaio"].startswith("20261211") and r["ensaio"] < RECAL),
                 key=lambda r: -r["passos_atrasados"])[:2]
  add("   Em bateria: " + ", ".join(f"{r['passos_atrasados']} ({r['ensaio']})" for r in worst))
  add("")
  text = "\n".join(L)
  extra = OUT / "metricas_outras.txt"          # results that do not come from logs_real/
  if extra.exists():
    text += "\n" + extra.read_text(encoding="utf-8")
  (OUT / "metricas.txt").write_text(text, encoding="utf-8")
  print(text)


if __name__ == "__main__":
  main()
