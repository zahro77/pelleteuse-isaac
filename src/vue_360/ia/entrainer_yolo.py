#!/usr/bin/env python3
"""
Affinage de YOLO11m (pre-entraine COCO) sur le dataset augmente de la camera avant gauche
(dataset/camera/yolo/donnees.yaml, fabrique par augmenter_dataset.py).

  - MEMES CLASSES que le modele pre-entraine : les 80 classes COCO et sa tete de detection complete ;
    seules person (0), car (2) et truck (7) sont etiquetees -> scores comparables avant / apres.
  - Architecture et activation GARDEES : les poids pre-entraines ont appris avec ces couches (SiLU) ;
    ajouter des couches ou passer en ReLU repartirait de poids aleatoires, ce qu'un dataset de 265 images
    ne permet pas d'apprendre (sur-apprentissage).
  - Optimiseur AdamW, taux d'apprentissage en cosinus avec echauffement.
  - Arret anticipe : patience de 5 epoques sans progres de la validation (fitness = 0.1 mAP50 + 0.9 mAP50-95).
  - Seul le MEILLEUR modele est garde : src/vue_360/ia/modeles/yolo11m_pelle.pt (+ rapport).

Le modele COCO d'origine est evalue sur la meme validation (a la fin) : on mesure le gain reel.

  python3 src/vue_360/ia/entrainer_yolo.py      (fermer Isaac Sim : il faut la memoire du GPU)
"""
import argparse
import os
import shutil

os.environ.setdefault("YOLO_AUTOINSTALL", "False")

ICI = os.path.dirname(os.path.abspath(__file__))
CLASSES = {0: "personne (person)", 2: "voiture (car)", 7: "engin (truck)"}


def bilan(metriques, titre):
    b = metriques.box
    lignes = [titre, f"  {'classe':20s} {'precision':>9s} {'rappel':>7s} {'mAP50':>6s} {'mAP50-95':>8s}"]
    for k, nom in CLASSES.items():
        if k in list(b.ap_class_index):
            p, r, ap50, ap = b.class_result(list(b.ap_class_index).index(k))
            lignes.append(f"  {nom:20s} {100 * p:8.1f}% {100 * r:6.1f}% {100 * ap50:5.1f}% {100 * ap:7.1f}%")
    lignes.append(f"  {'moyenne':20s} {100 * b.mp:8.1f}% {100 * b.mr:6.1f}% {100 * b.map50:5.1f}% {100 * b.map:7.1f}%")
    return "\n".join(lignes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donnees", default=os.path.expanduser("~/pelle_ws/dataset/camera/yolo/donnees.yaml"))
    ap.add_argument("--modele", default=os.path.join(ICI, "modeles", "yolo11m.pt"))
    ap.add_argument("--sortie", default=os.path.join(ICI, "modeles", "yolo11m_pelle.pt"))
    ap.add_argument("--epoques", type=int, default=100)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lot", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--taille", type=int, default=960)
    ap.add_argument("--workers", type=int, default=0, help="processus de chargement (0 : evite l'erreur CUDA)")
    a = ap.parse_args()

    from ultralytics import YOLO
    classes = list(CLASSES)
    dossier = os.path.expanduser("~/pelle_ws/dataset/camera/entrainement")

    # l'evaluation du modele d'origine est faite APRES l'entrainement : une evaluation dans le meme
    # processus juste avant l'entrainement a provoque une erreur CUDA ("unknown error") au 1er lot
    modele = YOLO(a.modele)
    modele.train(data=a.donnees, epochs=a.epoques, patience=a.patience, imgsz=a.taille, batch=a.lot,
                 optimizer="AdamW", lr0=a.lr, lrf=0.05, cos_lr=True, weight_decay=5e-4, warmup_epochs=2,
                 close_mosaic=0, cache="ram", workers=a.workers, seed=0, deterministic=False,
                 project=dossier, name="yolo11m_pelle", exist_ok=True, plots=True, save_period=-1)
    poids = os.path.join(dossier, "yolo11m_pelle", "weights")
    meilleur = os.path.join(poids, "best.pt")
    shutil.copy(meilleur, a.sortie)
    if os.path.exists(os.path.join(poids, "last.pt")):
        os.remove(os.path.join(poids, "last.pt"))              # seul le meilleur modele compte

    avant = YOLO(a.modele).val(data=a.donnees, imgsz=a.taille, batch=a.lot, classes=classes, plots=False,
                               verbose=False, project=dossier, name="val_coco", exist_ok=True)
    r_avant = bilan(avant, "AVANT : YOLO11m COCO d'origine, sans entrainement")
    apres = YOLO(a.sortie).val(data=a.donnees, imgsz=a.taille, batch=a.lot, classes=classes, plots=False,
                               verbose=False, project=dossier, name="val_pelle", exist_ok=True)
    r_apres = bilan(apres, "APRES : YOLO11m affine sur la simulation (meilleur modele)")
    rapport = r_avant + "\n\n" + r_apres + f"\n\nvalidation : 60 images d'origine (non augmentees)\n-> {a.sortie}\n"
    open(a.sortie.replace(".pt", "_rapport.txt"), "w").write(rapport)
    print("\n" + rapport)


if __name__ == "__main__":
    main()
