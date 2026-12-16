#!/usr/bin/env python3
"""
Augmentation du dataset camera (dataset/camera/session_*) avant l'entrainement de YOLO.

1. CLASSES : les etiquettes de l'enregistreur (0 personne, 1 voiture, 2 engin) sont converties vers les
   numeros COCO du modele pre-entraine : personne -> 0 (person), voiture -> 2 (car), engin -> 7 (truck).
   Aucune nouvelle classe : le modele affine garde les 80 classes COCO, ses scores restent comparables.
2. VALIDATION separee AVANT l'augmentation, par blocs de 20 images consecutives (1 bloc sur 5) :
   jamais une image de validation voisine d'une image d'entrainement. La validation n'est PAS augmentee.
3. AUGMENTATION des images d'entrainement : l'image d'origine + des variantes :
     eclairage    : luminosite, contraste, gamma, teinte chaude/froide (soleil, ombre, fin de journee)
     bruit        : gaussien + "sel et poivre" (comme le grain du rendu temps reel d'Isaac)
     passe-bas    : flou gaussien (lineaire)
     passe-haut   : accentuation des contours (image + k x passe-haut, lineaire)
     median       : filtre median 3x3 (NON lineaire) : enleve le grain sel/poivre d'Isaac
     bilateral    : filtre bilateral (NON lineaire) : lisse le grain en gardant les contours
     crop         : recadrage autour d'un objet, agrandi a 960x600 (objets lointains plus grands)
     melange      : median + eclairage + bruit leger (combinaison)
   Les boites sont recalculees pour les recadrages (objet garde si >= 60 % de sa surface reste dans l'image).
   L'entrainement Ultralytics ajoute en plus ses augmentations en ligne (mosaique, symetrie, echelle, HSV).

  python3 src/vue_360/ia/augmenter_dataset.py        -> dataset/camera/yolo/ (images/, labels/, donnees.yaml)
"""
import argparse
import glob
import os
import shutil

import cv2
import numpy as np

VERS_COCO = {0: 0, 1: 2, 2: 7}                   # personne -> person, voiture -> car, engin -> truck
NOMS_COCO = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
             'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse',
             'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie',
             'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
             'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon',
             'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut',
             'cake', 'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
             'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book',
             'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush']


def lire_labels(chemin):
    L = []
    if os.path.exists(chemin):
        for l in open(chemin):
            v = l.split()
            if len(v) == 5:
                L.append([VERS_COCO[int(v[0])]] + [float(x) for x in v[1:]])
    return np.array(L, float).reshape(-1, 5)


def ecrire(dossier, nom, img, labels):
    cv2.imwrite(os.path.join(dossier, "images", nom + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    with open(os.path.join(dossier, "labels", nom + ".txt"), "w") as f:
        for k, cx, cy, w, h in labels:
            f.write(f"{int(k)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


# ---------------------------------------------------------------------- filtres
def eclairage(img, rng):
    f = img.astype(np.float32) / 255
    f = f ** rng.uniform(0.6, 1.6)                                     # gamma
    f = (f - 0.5) * rng.uniform(0.7, 1.3) + 0.5 + rng.uniform(-0.15, 0.15)   # contraste, luminosite
    f *= np.array([rng.uniform(0.85, 1.15), 1.0, rng.uniform(0.85, 1.15)])   # teinte (B, G, R)
    return (np.clip(f, 0, 1) * 255).astype(np.uint8)


def bruit(img, rng, fort=True):
    f = img.astype(np.float32) + rng.normal(0, rng.uniform(4, 12) if fort else 3, img.shape)
    out = np.clip(f, 0, 255).astype(np.uint8)
    if fort:
        m = rng.random(img.shape[:2])
        p = rng.uniform(0.002, 0.01)
        out[m < p / 2] = 0
        out[m > 1 - p / 2] = 255
    return out


def passe_bas(img, rng):
    k = int(rng.choice([3, 5]))
    return cv2.GaussianBlur(img, (k, k), rng.uniform(0.6, 1.5))


def passe_haut(img, rng):
    flou = cv2.GaussianBlur(img, (0, 0), rng.uniform(1.0, 2.5))
    a = rng.uniform(0.5, 1.5)
    return cv2.addWeighted(img, 1 + a, flou, -a, 0)                   # image + a x (image - flou)


def median(img, rng):
    return cv2.medianBlur(img, 3)


def bilateral(img, rng):
    return cv2.bilateralFilter(img, 5, rng.uniform(30, 60), rng.uniform(3, 7))


def melange(img, rng):
    return bruit(eclairage(cv2.medianBlur(img, 3), rng), rng, fort=False)


def crop(img, labels, rng, zoom_min=1.4, zoom_max=2.5):
    """Recadrage (meme rapport l/h que l'image) centre pres d'un objet, agrandi a la taille d'origine."""
    h, w = img.shape[:2]
    if not len(labels):
        return None
    k = rng.integers(len(labels))
    z = rng.uniform(zoom_min, zoom_max)
    cw, ch = w / z, h / z
    cx = labels[k, 1] * w + rng.uniform(-0.3, 0.3) * cw
    cy = labels[k, 2] * h + rng.uniform(-0.3, 0.3) * ch
    x0, y0 = np.clip(cx - cw / 2, 0, w - cw), np.clip(cy - ch / 2, 0, h - ch)
    sortie = cv2.resize(img[int(y0):int(y0 + ch), int(x0):int(x0 + cw)], (w, h), interpolation=cv2.INTER_LINEAR)
    nouv = []
    for c, bx, by, bw, bh in labels:
        a0, b0 = bx * w - bw * w / 2, by * h - bh * h / 2
        a1, b1 = a0 + bw * w, b0 + bh * h
        i0, j0, i1, j1 = max(a0, x0), max(b0, y0), min(a1, x0 + cw), min(b1, y0 + ch)
        if i1 <= i0 or j1 <= j0 or (i1 - i0) * (j1 - j0) < 0.6 * (a1 - a0) * (b1 - b0):
            if i1 > i0 and j1 > j0:                                   # objet coupe : on ne garde pas l'image
                return None
            continue
        nouv.append([c, ((i0 + i1) / 2 - x0) / cw, ((j0 + j1) / 2 - y0) / ch, (i1 - i0) / cw, (j1 - j0) / ch])
    return sortie, np.array(nouv, float).reshape(-1, 5)


VARIANTES = [("eclairage", eclairage), ("bruit", bruit), ("passe_bas", passe_bas), ("passe_haut", passe_haut),
             ("median", median), ("bilateral", bilateral), ("melange", melange)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", default=os.path.expanduser("~/pelle_ws/dataset/camera/session_*"))
    ap.add_argument("--sortie", default=os.path.expanduser("~/pelle_ws/dataset/camera/yolo"))
    ap.add_argument("--crops", type=int, default=3, help="recadrages par image d'entrainement")
    ap.add_argument("--graine", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.graine)

    if os.path.exists(a.sortie):
        shutil.rmtree(a.sortie)
    for p in ("train", "val"):
        for s in ("images", "labels"):
            os.makedirs(os.path.join(a.sortie, p, s))

    n = {"train": 0, "val": 0}
    boites = {"train": np.zeros(8, int), "val": np.zeros(8, int)}
    for session in sorted(d for d in glob.glob(a.sessions) if os.path.isdir(d)):
        noms = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(session, "images", "*.jpg")))
        for i, nom in enumerate(noms):
            img = cv2.imread(os.path.join(session, "images", nom + ".jpg"))
            lab = lire_labels(os.path.join(session, "labels", nom + ".txt"))
            base = f"{os.path.basename(session)}_{nom}"
            if (i // 20) % 5 == 2:                                     # validation : image d'origine seule
                ecrire(os.path.join(a.sortie, "val"), base, img, lab)
                n["val"] += 1
                np.add.at(boites["val"], lab[:, 0].astype(int), 1)
                continue
            d = os.path.join(a.sortie, "train")
            sorties = [("orig", img, lab)] + [(v, f(img, rng), lab) for v, f in VARIANTES]
            for j in range(a.crops):
                for _ in range(10):                                    # quelques essais (objet coupe)
                    r = crop(img, lab, rng)
                    if r is not None:
                        im, lb = r
                        if rng.random() < 0.5:                         # crop + eclairage ou filtre au hasard
                            im = VARIANTES[rng.integers(len(VARIANTES))][1](im, rng)
                        sorties.append((f"crop{j}", im, lb))
                        break
            for v, im, lb in sorties:
                ecrire(d, f"{base}_{v}", im, lb)
                n["train"] += 1
                np.add.at(boites["train"], lb[:, 0].astype(int), 1)

    with open(os.path.join(a.sortie, "donnees.yaml"), "w") as f:
        f.write(f"# Dataset YOLO de la camera avant gauche (simulation), classes COCO (80) : seules\n"
                f"# person (0), car (2) et truck (7) sont etiquetees.\npath: {a.sortie}\ntrain: train/images\n"
                f"val: val/images\nnames:\n" + "".join(f"  {i}: {nm}\n" for i, nm in enumerate(NOMS_COCO)))
    for p in ("train", "val"):
        print(f"{p:5s} : {n[p]:5d} images | person {boites[p][0]}, car {boites[p][2]}, truck {boites[p][7]}")
    print(f"-> {a.sortie}/donnees.yaml")


if __name__ == "__main__":
    main()
