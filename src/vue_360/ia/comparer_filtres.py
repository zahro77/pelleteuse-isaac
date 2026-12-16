#!/usr/bin/env python3
"""
Compare les filtres de debruitage (scripts/filtres_image.py) appliques AVANT YOLO, sur les images de
validation (dataset/camera/yolo/val : images d'origine, jamais vues a l'entrainement).

Pour chaque filtre : precision, rappel, mAP50 par classe (validation Ultralytics), confiance moyenne des
personnes TROUVEES (detection "person" qui recouvre une vraie personne a IoU >= 0.5), et temps du filtre.

  python3 src/vue_360/ia/comparer_filtres.py   -> dataset/camera/entrainement/comparaison_filtres.{txt,png}
"""
import argparse
import glob
import os
import shutil
import sys
import time

os.environ.setdefault("YOLO_AUTOINSTALL", "False")
import cv2              # noqa: E402
import numpy as np      # noqa: E402

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ICI, "..", "scripts"))
from filtres_image import FILTRES   # noqa: E402

CLASSES = {0: "personne", 2: "voiture", 7: "engin"}


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modele", default=os.path.join(ICI, "modeles", "yolo11m_pelle.pt"))
    ap.add_argument("--val", default=os.path.expanduser("~/pelle_ws/dataset/camera/yolo/val"))
    ap.add_argument("--sortie", default=os.path.expanduser("~/pelle_ws/dataset/camera/entrainement"))
    ap.add_argument("--seuil", type=float, default=0.25)
    a = ap.parse_args()
    from ultralytics import YOLO
    modele = YOLO(a.modele)
    images = sorted(glob.glob(os.path.join(a.val, "images", "*.jpg")))
    tmp = os.path.join(a.sortie, "tmp_filtres")
    noms_coco = open(os.path.expanduser("~/pelle_ws/dataset/camera/yolo/donnees.yaml")).read().split("names:")[1]

    resultats = []
    for nom in FILTRES:
        d = os.path.join(tmp, nom)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(os.path.join(d, "images"))
        shutil.copytree(os.path.join(a.val, "labels"), os.path.join(d, "labels"))
        t = 0.0
        filtrees = []
        for f in images:
            im = cv2.imread(f)
            t0 = time.perf_counter()
            imf = FILTRES[nom](im)
            t += time.perf_counter() - t0
            cv2.imwrite(os.path.join(d, "images", os.path.basename(f)), imf, [cv2.IMWRITE_JPEG_QUALITY, 98])
            filtrees.append(imf)
        yaml = os.path.join(d, "donnees.yaml")
        open(yaml, "w").write(f"path: {d}\ntrain: images\nval: images\nnames:{noms_coco}")
        m = modele.val(data=yaml, imgsz=960, batch=8, classes=list(CLASSES), plots=False, verbose=False,
                       project=tmp, name=f"val_{nom}", exist_ok=True)
        b = m.box
        par = {}
        for k in CLASSES:
            if k in list(b.ap_class_index):
                p, r, ap50, _ = b.class_result(list(b.ap_class_index).index(k))
                par[k] = (p, r, ap50)
        # confiance des personnes trouvees
        conf = []
        for f, imf in zip(images, filtrees):
            h, w = imf.shape[:2]
            vraies = [[(float(cx) - float(bw) / 2) * w, (float(cy) - float(bh) / 2) * h,
                       (float(cx) + float(bw) / 2) * w, (float(cy) + float(bh) / 2) * h]
                      for k, cx, cy, bw, bh in (l.split() for l in open(f.replace("images", "labels")[:-4] + ".txt"))
                      if k == "0"]
            if not vraies:
                continue
            r = modele.predict(imf, imgsz=960, conf=a.seuil, classes=[0], verbose=False)[0]
            det = list(zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()))
            for v in vraies:
                s = [c for bb, c in det if iou(bb, v) >= 0.5]
                if s:
                    conf.append(max(s))
        resultats.append((nom, par, b.map50, float(np.mean(conf)) if conf else 0.0, len(conf),
                          1000 * t / len(images)))
        print(f"{nom:17s} personne : rappel {100 * par.get(0, (0, 0, 0))[1]:5.1f}%  mAP50 {100 * par.get(0, (0, 0, 0))[2]:5.1f}%"
              f"  confiance {100 * resultats[-1][3]:5.1f}%   ({resultats[-1][5]:.1f} ms)", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)

    lignes = [f"Filtres avant YOLO (modele {os.path.basename(a.modele)}), {len(images)} images de validation",
              f"{'filtre':17s} {'pers. rappel':>12s} {'pers. mAP50':>11s} {'pers. conf.':>11s} {'voit. mAP50':>11s} "
              f"{'engin mAP50':>11s} {'mAP50 moy':>9s} {'temps':>8s}"]
    for nom, par, m50, c, n, ms in resultats:
        g = lambda k, j: 100 * par.get(k, (0, 0, 0))[j]
        lignes.append(f"{nom:17s} {g(0, 1):11.1f}% {g(0, 2):10.1f}% {100 * c:10.1f}% {g(2, 2):10.1f}% "
                      f"{g(7, 2):10.1f}% {100 * m50:8.1f}% {ms:6.1f}ms")
    texte = "\n".join(lignes)
    open(os.path.join(a.sortie, "comparaison_filtres.txt"), "w").write(texte + "\n")
    print("\n" + texte)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    noms = [r[0] for r in resultats]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, vals, titre in zip(axes, [[100 * r[1].get(0, (0, 0, 0))[1] for r in resultats],
                                      [100 * r[1].get(0, (0, 0, 0))[2] for r in resultats],
                                      [100 * r[3] for r in resultats]],
                               ["Personnes trouvees (rappel)", "Personnes : mAP50", "Confiance moyenne des personnes trouvees"]):
        barres = ax.bar(noms, vals, color=["#b9b9b9"] + ["#257de0"] * (len(noms) - 1), width=0.6)
        for bb in barres:
            ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 1, f"{bb.get_height():.0f}", ha="center",
                    fontsize=8, color="#1f1f1f")
        ax.set_title(titre, loc="left", fontsize=11, color="#1f1f1f")
        ax.set_ylim(0, 105)
        ax.set_ylabel("%", color="#6b6b6b")
        ax.tick_params(axis="x", rotation=30, labelsize=8, colors="#6b6b6b")
        ax.tick_params(axis="y", labelsize=8, colors="#6b6b6b")
        ax.grid(axis="y", color="#e6e6e6")
        ax.set_axisbelow(True)
        for c in ("top", "right"):
            ax.spines[c].set_visible(False)
    fig.suptitle("Filtre applique avant YOLO (gris : image brute), 60 images de validation", x=0.01, ha="left",
                 fontsize=12, color="#1f1f1f")
    fig.tight_layout()
    fig.savefig(os.path.join(a.sortie, "comparaison_filtres.png"), dpi=130)


if __name__ == "__main__":
    main()
