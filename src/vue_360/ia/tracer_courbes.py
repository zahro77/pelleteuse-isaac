#!/usr/bin/env python3
"""
Courbes d'apprentissage de l'affinage YOLO (results.csv d'Ultralytics) + comparaison avant / apres.

  python3 src/vue_360/ia/tracer_courbes.py
  -> dataset/camera/entrainement/courbes_pertes.png, courbes_metriques.png, avant_apres.png
"""
import argparse
import csv
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

BLEU, ORANGE, AQUA, JAUNE = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXTE, TEXTE2, GRILLE = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def style(ax, titre, ylabel):
    ax.set_title(titre, color=TEXTE, fontsize=11, loc="left")
    ax.set_ylabel(ylabel, color=TEXTE2, fontsize=9)
    ax.set_xlabel("epoque", color=TEXTE2, fontsize=9)
    ax.grid(True, color=GRILLE, linewidth=0.8)
    ax.set_axisbelow(True)
    for c in ("top", "right"):
        ax.spines[c].set_visible(False)
    for c in ("left", "bottom"):
        ax.spines[c].set_color(GRILLE)
    ax.tick_params(colors=TEXTE2, labelsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dossier", default=os.path.expanduser("~/pelle_ws/dataset/camera/entrainement"))
    a = ap.parse_args()
    lignes = list(csv.DictReader(open(os.path.join(a.dossier, "yolo11m_pelle", "results.csv"))))
    col = lambda nom: [float(l[nom]) for l in lignes]
    ep = [int(float(l["epoch"])) for l in lignes]
    fitness = [0.1 * m50 + 0.9 * m for m50, m in zip(col("metrics/mAP50(B)"), col("metrics/mAP50-95(B)"))]
    best = ep[max(range(len(ep)), key=lambda i: fitness[i])]

    # 1. pertes : entrainement vs validation, une petite figure par perte (meme axe y dans chaque)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (cle, titre) in zip(axes, [("box_loss", "Perte des boites (box)"), ("cls_loss", "Perte de classe (cls)"),
                                       ("dfl_loss", "Perte de distribution (dfl)")]):
        ax.plot(ep, col(f"train/{cle}"), color=BLEU, lw=2, label="entrainement")
        ax.plot(ep, col(f"val/{cle}"), color=ORANGE, lw=2, label="validation")
        ax.axvline(best, color=TEXTE2, lw=1, ls="--")
        style(ax, titre, "perte")
    axes[0].legend(frameon=False, fontsize=8)
    axes[2].text(best, axes[2].get_ylim()[1], f" meilleur modele (epoque {best})", color=TEXTE2, fontsize=8, va="top")
    fig.suptitle("Pertes par epoque : entrainement (2 225 images augmentees) et validation (60 images)",
                 color=TEXTE, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(a.dossier, "courbes_pertes.png"), dpi=130)

    # 2. metriques de validation (toutes en %, meme echelle)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for nom, c, lab in [("metrics/precision(B)", BLEU, "precision"), ("metrics/recall(B)", ORANGE, "rappel"),
                        ("metrics/mAP50(B)", AQUA, "mAP50"), ("metrics/mAP50-95(B)", JAUNE, "mAP50-95")]:
        y = [100 * v for v in col(nom)]
        ax.plot(ep, y, color=c, lw=2, marker="o", ms=4, label=lab)
        ax.annotate(f"{y[ep.index(best)]:.0f}%", (best, y[ep.index(best)]), textcoords="offset points",
                    xytext=(6, 0), color=TEXTE, fontsize=8, va="center")
    ax.axvline(best, color=TEXTE2, lw=1, ls="--")
    ax.set_ylim(0, 100)
    style(ax, f"Metriques de validation par epoque (meilleur modele : epoque {best}, arret apres 5 epoques sans progres)",
          "%")
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(a.dossier, "courbes_metriques.png"), dpi=130)

    # 3. avant / apres, par classe (rapport ecrit par entrainer_yolo.py)
    rapport = os.path.expanduser("~/pelle_ws/src/vue_360/ia/modeles/yolo11m_pelle_rapport.txt")
    if os.path.exists(rapport):
        blocs = open(rapport).read().split("APRES")
        lire = lambda t: {m[0]: [float(x) for x in m[1:]] for m in
                          re.findall(r"^\s+(personne|voiture|engin|moyenne)\S*(?: \(\w+\))?\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%",
                                     t, re.M)}
        av, apr = lire(blocs[0]), lire(blocs[1])
        noms = [n for n in ("personne", "voiture", "engin", "moyenne") if n in av and n in apr]
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        for ax, (j, titre) in zip(axes, [(2, "mAP50 par classe"), (1, "Rappel par classe (objets trouves)")]):
            x = range(len(noms))
            b1 = ax.bar([i - 0.19 for i in x], [av[n][j] for n in noms], 0.36, color="#b9b9b9", label="YOLO11m COCO")
            b2 = ax.bar([i + 0.19 for i in x], [apr[n][j] for n in noms], 0.36, color=BLEU, label="affine simulation")
            for b in list(b1) + list(b2):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.0f}",
                        ha="center", color=TEXTE, fontsize=8)
            ax.set_xticks(list(x))
            ax.set_xticklabels(noms)
            ax.set_ylim(0, 110)
            style(ax, titre, "%")
            ax.set_xlabel("")
        axes[0].legend(frameon=False, fontsize=8, loc="upper left")
        fig.suptitle("Avant / apres l'affinage, sur les 60 images de validation", color=TEXTE, fontsize=12,
                     x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(os.path.join(a.dossier, "avant_apres.png"), dpi=130)
    print(f"meilleure epoque {best} / {ep[-1]} -> {a.dossier}/courbes_pertes.png, courbes_metriques.png, avant_apres.png")


if __name__ == "__main__":
    main()
