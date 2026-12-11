#!/usr/bin/env python3
"""
Dataset de la classification par forme, construit a partir des sessions enregistrees (dataset/session_*).

Pour chaque trame, on refait EXACTEMENT la chaine de detection_obstacles :
  points sans sol (etiquette sol retiree) et sans le bras (le noeud l'exclut avec le modele de la pelle),
  repere upper_carriage, voxel, DBSCAN a eps adaptatif, obstacles d'au moins min_points_obstacle voxels.
Chaque obstacle recoit la classe MAJORITAIRE de ses points (verite terrain de la simulation) :
  autre (batiments, arbres, pelle, bruit), voiture, engin, personne.
Les amas melanges (classe majoritaire < 60 % des points) sont ecartes : on ne sait pas quoi apprendre.

  python3 src/lidar/ia/dataset_formes.py            -> dataset/formes.npz
"""
import argparse
import glob
import os
import sys

import numpy as np
import yaml

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ICI, "..", "scripts"))
from detection_obstacles import dbscan          # noqa: E402
from formes import caracteristiques             # noqa: E402

# etiquettes_points : 0 autre, 1 sol, 2 voiture, 3 engin, 4 personne, 5 bras
CLASSES = ["autre", "voiture", "engin", "personne"]
VERS_CLASSE = np.array([0, -1, 1, 2, 3, -1])
LIDAR_DANS_TOURELLE = np.array([0.9781345, 1.5542930, 3.8741832])    # TF upper_carriage <- lidar_ouster


def voxel_etiquete(pts, lab, v):
    """Voxel (barycentre) + classe majoritaire des points de chaque voxel."""
    _, inv, n = np.unique(np.floor(pts / v).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    s = np.zeros((len(n), 3))
    np.add.at(s, inv, pts)
    compte = np.zeros((len(n), len(CLASSES)))
    np.add.at(compte, (inv, lab), 1)
    return s / n[:, None], compte


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.expanduser("~/pelle_ws/dataset"))
    ap.add_argument("--config", default=os.path.join(ICI, "..", "config", "lidar.yaml"))
    ap.add_argument("--inclinaison_max", type=float, default=3.0, help="deg : trames plus penchees ignorees")
    ap.add_argument("--purete", type=float, default=0.6)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))["detection_obstacles"]["ros__parameters"]

    X, Y, T, P = [], [], [], []
    for session in sorted(d for d in glob.glob(os.path.join(a.dataset, "session_*")) if os.path.isdir(d)):
        noms = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(session, "points", "*.npy")))
        n_ign = 0
        for i, nom in enumerate(noms):
            pose = np.loadtxt(os.path.join(session, "poses", nom + ".txt"), skiprows=1)    # t, puis monde <- lidar 4x4
            if np.degrees(np.arccos(np.clip(pose[2, 2], -1, 1))) > a.inclinaison_max:
                n_ign += 1
                continue
            pts = np.load(os.path.join(session, "points", nom + ".npy"))[:, :3].astype(np.float64)
            cl = VERS_CLASSE[np.load(os.path.join(session, "etiquettes_points", nom + ".npy"))]
            garde = cl >= 0
            pts, cl = pts[garde] + LIDAR_DANS_TOURELLE, cl[garde]

            v = cfg["voxel"]
            vox, compte = voxel_etiquete(pts, cl, v)
            if len(vox) > cfg["max_points"]:
                vox, compte = voxel_etiquete(pts, cl, 2 * v)
            portee = np.linalg.norm(vox - LIDAR_DANS_TOURELLE, axis=1)
            eps = np.clip(cfg["eps0"] + cfg["eps_k"] * portee, cfg["eps_min"], cfg["eps_max"])
            labels = dbscan(vox, eps, int(cfg["min_points_coeur"]))
            for k in range(labels.max() + 1 if len(labels) else 0):
                m = labels == k
                if m.sum() < cfg["min_points_obstacle"]:
                    continue
                tot = compte[m].sum(0)
                c = int(tot.argmax())
                if tot[c] < a.purete * tot.sum():
                    continue
                X.append(caracteristiques(vox[m], LIDAR_DANS_TOURELLE))
                Y.append(c)
                T.append(i)
                P.append(os.path.basename(session))
            if i % 50 == 0:
                print(f"{os.path.basename(session)} {i}/{len(noms)} : {len(X)} obstacles", flush=True)
        print(f"{os.path.basename(session)} : {n_ign} trames penchees ignorees")

    X, Y = np.array(X, np.float32), np.array(Y)
    sortie = os.path.join(a.dataset, "formes.npz")
    np.savez(sortie, X=X, Y=Y, trame=np.array(T), session=np.array(P), classes=np.array(CLASSES))
    print(f"{len(X)} obstacles -> {sortie}")
    for k, nom in enumerate(CLASSES):
        if (Y == k).any():
            q = np.percentile(X[Y == k][:, :3], [10, 50, 90], axis=0)
            print(f"  {nom:9s} {int((Y == k).sum()):6d}   hauteur {q[:, 0].round(1)}  largeur vue {q[:, 1].round(1)}  "
                  f"profondeur {q[:, 2].round(1)}  (10/50/90 %)")


if __name__ == "__main__":
    main()
