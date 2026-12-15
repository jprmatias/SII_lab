"""Tables and figure from comparar_metodos.py (resultados/comparacao/*.json). SIMULATION."""
import glob
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "resultados"
METHODS = [("fixo", "Clássico fixo", "#8a8a8a", "//"), ("camara", "Clássico com câmara", "#d98200", ""),
           ("rl", "RL (v7.1)", "#1f6fb4", "")]
EN = {"Clássico fixo": "Fixed classical", "Clássico com câmara": "Camera-guided classical",
      "RL (v7.1)": "RL (v7.1)", "Nominal": "Nominal", "Desvio\n10 mm": "Offset\n10 mm",
      "Desvio\n20 mm": "Offset\n20 mm", "Rodado\n15°": "Yaw\n15°", "Rodado\n30°": "Yaw\n30°",
      "Zona toda": "Whole zone"}
CONDS = [("nominal", "Nominal"), ("desvio_10mm", "Desvio\n10 mm"), ("desvio_20mm", "Desvio\n20 mm"),
         ("rodado_15", "Rodado\n15°"), ("rodado_30", "Rodado\n30°"), ("zona_toda", "Zona toda")]


def wilson(k, n, z=1.96):
  p, d = k / n, 1 + z * z / n
  c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
  return max(0.0, c - h), min(1.0, c + h)


def load(err):
  rows = []
  for f in sorted(glob.glob(str(OUT / "comparacao" / f"s*_e{err}.json"))):
    rows += json.loads(Path(f).read_text())["results"]
  return rows


def sel(rows, m, c=None):
  return [r for r in rows if r["method"] == m and (c is None or r["cond"] == c)]


def main():
  L = ["COMPARAÇÃO MÉTODO CLÁSSICO vs RL NO PICK - SÓ SIMULAÇÃO (comparar_metodos.py)", ""]
  for err in (0, 2):
    rows = load(err)
    if not rows:
      continue
    n = len(sel(rows, "rl", "nominal"))
    L += [f"Erro de calibração das juntas: {'nenhum' if err == 0 else '+-2 graus'}; {n} ensaios por célula", ""]
    for title, good in (("Apanhou e segurou 2 s a < 5 cm do ponto de inspeção", lambda r: r["ok"]),
                        ("...à primeira tentativa", lambda r: r["ok"] and r["attempts"] == 1),
                        ("Critério estrito: < 2 cm do ponto", lambda r: r["strict"])):
      L.append("  " + title)
      L.append("    " + "".ljust(22) + "".join(c[0].rjust(13) for c in CONDS))
      for m, name, _, _ in METHODS:
        cells = [sum(good(r) for r in sel(rows, m, c)) / n for c, _ in CONDS]
        L.append("    " + name.ljust(22) + "".join(f"{100 * v:12.0f}%" for v in cells))
      L.append("")
    L.append("  Tempo até ter o cubo seguro 2 s (s, mediana dos que conseguiram)")
    for m, name, _, _ in METHODS:
      cells = [[r["t"] for r in sel(rows, m, c) if r["ok"]] for c, _ in CONDS]
      L.append("    " + name.ljust(22) + "".join((f"{np.median(v):12.1f} " if v else "          -  ") for v in cells))
    L.append("")
  text = "\n".join(L)
  (OUT / "comparacao_classico_rl.txt").write_text(text, encoding="utf-8")
  print(text)

  for lang in ("pt", "en"):
    figure(lang)


def figure(lang):
  tr = (lambda t: EN.get(t, t)) if lang == "en" else (lambda t: t)
  en = lang == "en"
  fig, axes = plt.subplots(2, 1, figsize=(9, 7.2), sharex=True, sharey=True)
  for ax, err in zip(axes, (0, 2)):
    rows = load(err)
    for i, (m, name, colour, hatch) in enumerate(METHODS):
      k = np.array([sum(r["ok"] for r in sel(rows, m, c)) for c, _ in CONDS])
      n = np.array([len(sel(rows, m, c)) for c, _ in CONDS])
      p = k / n
      ci = np.array([wilson(a, b) for a, b in zip(k, n)]).T
      x = np.arange(len(CONDS)) + (i - 1) * 0.27
      ax.bar(x, 100 * p, 0.25, color=colour, hatch=hatch, edgecolor="white", label=tr(name))
      ax.errorbar(x, 100 * p, 100 * np.clip(np.abs(ci - p), 0, 1), fmt="none", ecolor="#222", lw=1, capsize=2)
      for xx, pp, top in zip(x, p, ci[1]):
        ax.text(xx, 100 * top + 1.5, f"{100 * pp:.0f}", ha="center", fontsize=8)
    ax.set_ylim(0, 116)
    ax.set_yticks(range(0, 101, 25))
    ax.set_ylabel("Grasped and held (%)" if en else "Apanhou e segurou (%)")
    good, bad = (("Well-calibrated joints", "±2° joint-zero error (the fixed trajectory is taught on "
                  "the arm, so it is not affected)") if en else
                 ("Juntas bem calibradas", "Com erro de ±2° no zero das juntas (o clássico fixo é "
                  "ensinado no próprio braço, sem esse erro)"))
    ax.set_title(good if err == 0 else bad,
                 loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
  axes[1].set_xticks(range(len(CONDS)), [tr(c[1]) for c in CONDS])
  axes[0].legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.08))
  fig.text(0.5, 0.005, (f"MuJoCo simulation, {n[0]} trials per bar; error bars: 95% CI." if en else
                        f"Simulação MuJoCo, {n[0]} ensaios por barra; barras de erro: IC 95%."), ha="center", fontsize=8)
  fig.tight_layout(rect=(0, 0.02, 1, 1))
  fig.savefig(OUT / f"comparacao_classico_rl_{lang}.png", dpi=200)


if __name__ == "__main__":
  main()
