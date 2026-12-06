#!/usr/bin/env python3
"""
Etape 5 bis : calibration avec le modele omnidirectionnel de Mei (cv2.omnidir).

Difference avec calibrer.py (cv2.fisheye) : AUCUN coin n'est jete au bord de l'image.
Le modele de Mei projette le point sur une sphere unite puis depuis un centre decale de
xi sur l'axe optique : il represente aussi les rayons a plus de 90 deg de l'axe.

Parametres obtenus : K (fx, fy, cx, cy, skew), xi, D = [k1, k2, p1, p2]
(k = distorsion radiale, p = tangentielle).

Usage : python3 calibrer_omnidir.py [camera ...]
"""
import glob
import os
import sys

import cv2
import numpy as np

from calibrer import CAMERAS, COINS_MIN, DOSSIER, PARAMS, SORTIE, TAILLE_IMAGE, cible, dico

COINS_3D = cible.chessboardCorners


def detecter_tout(chemin):
    """Tous les coins detectes, sans limite de rayon."""
    gris = cv2.imread(chemin, cv2.IMREAD_GRAYSCALE)
    coins, ids, _ = cv2.aruco.detectMarkers(gris, dico, parameters=PARAMS)
    if ids is None:
        return None
    n, coins_ch, ids_ch = cv2.aruco.interpolateCornersCharuco(coins, ids, gris, cible)
    if not n or n < COINS_MIN:
        return None
    obj = COINS_3D[ids_ch.ravel()].reshape(1, -1, 3).astype(np.float64)   # omnidir : (1, N, 3)
    img = coins_ch.reshape(1, -1, 2).astype(np.float64)                   # omnidir : (1, N, 2)
    return obj, img


def calibrer(obj, img):
    K = np.zeros((3, 3)); xi = np.zeros((1, 1)); D = np.zeros((1, 4))
    flags = cv2.omnidir.CALIB_FIX_SKEW
    critere = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 300, 1e-9)
    rms, K, xi, D, rvecs, tvecs, idx = cv2.omnidir.calibrate(
        obj, img, TAILLE_IMAGE, K, xi, D, flags, critere)
    return rms, K, xi, D, rvecs, tvecs, idx.ravel()


def traiter(camera):
    # images generales + images ciblees sur les bords/coins (si la collecte "bords" existe)
    fichiers = sorted(glob.glob(f"{DOSSIER}/{camera}/*.png")) + sorted(glob.glob(f"images_bords/{camera}/*.png"))
    obj, img, noms = [], [], []
    for f in fichiers:
        r = detecter_tout(f)
        if r:
            obj.append(r[0]); img.append(r[1]); noms.append(os.path.basename(f))
    print(f"\n=== {camera} : {len(obj)} images ({sum(o.shape[1] for o in obj)} coins, sans limite de rayon)")

    rms, K, xi, D, rvecs, tvecs, idx = calibrer(obj, img)
    # omnidir peut ecarter des images a l'initialisation : idx = celles utilisees
    print(f"  calibration 1 : RMS {rms:.3f} px, {len(idx)} images utilisees")

    # erreurs par image, retrait des aberrantes (> 3x la mediane), recalibration
    err = []
    for j, i in enumerate(idx):
        proj, _ = cv2.omnidir.projectPoints(obj[i], rvecs[j], tvecs[j], K, float(xi[0, 0]), D)
        err.append(np.sqrt(np.mean(np.sum((proj - img[i]) ** 2, axis=2))))
    err = np.array(err)
    bons = [int(idx[j]) for j in range(len(idx)) if err[j] <= 3 * np.median(err)]
    if len(bons) < len(idx):
        print(f"  {len(idx) - len(bons)} image(s) aberrante(s) retiree(s)")
        obj = [obj[i] for i in bons]; img = [img[i] for i in bons]
        rms, K, xi, D, rvecs, tvecs, idx = calibrer(obj, img)
        print(f"  calibration 2 : RMS {rms:.3f} px, {len(idx)} images utilisees")

    print(f"  K  = fx {K[0,0]:.3f}  fy {K[1,1]:.3f}  cx {K[0,2]:.3f}  cy {K[1,2]:.3f}")
    print(f"  xi = {xi[0,0]:.4f}")
    print(f"  D  = [k1 {D[0,0]:+.5f}, k2 {D[0,1]:+.5f}, p1 {D[0,2]:+.5f}, p2 {D[0,3]:+.5f}]")

    # angle max couvert : on projette des rayons d'angle connu (0..120 deg) avec le modele
    # trouve, et on cherche celui qui tombe a la distance du coin le plus eloigne du centre
    pts = np.concatenate([img[i].reshape(-1, 2) for i in idx])
    r_max = np.linalg.norm(pts - K[:2, 2], axis=1).max()
    th = np.radians(np.arange(0, 120, 0.1))
    rayons = np.stack([np.sin(th), np.zeros_like(th), np.cos(th)], axis=1).reshape(1, -1, 3)
    proj, _ = cv2.omnidir.projectPoints(rayons, np.zeros(3), np.zeros(3), K, float(xi[0, 0]), D)
    angle = np.degrees(th[np.argmin(np.abs(np.abs(proj[0, :, 0] - K[0, 2]) - r_max))])
    print(f"  coin le plus loin : {r_max:.0f} px du centre = {angle:.1f} deg de l'axe "
          f"(cv2.fisheye s'arretait a ~82 deg)")
    print(f"  focale 'au centre' fx/(1+xi) = {K[0, 0] / (1 + xi[0, 0]):.1f} px (comparable au fx de cv2.fisheye)")

    os.makedirs(SORTIE, exist_ok=True)
    fs = cv2.FileStorage(f"{SORTIE}/{camera}_omnidir.yaml", cv2.FILE_STORAGE_WRITE)
    fs.write("modele", "omnidir_mei_opencv")
    fs.write("largeur", TAILLE_IMAGE[0]); fs.write("hauteur", TAILLE_IMAGE[1])
    fs.write("K", K); fs.write("xi", xi); fs.write("D", D); fs.write("rms_px", rms); fs.write("nb_images", len(idx))
    fs.release()


if __name__ == "__main__":
    for cam in (sys.argv[1:] or CAMERAS):
        traiter(cam)
    print(f"\nResultats ecrits dans {SORTIE}/<camera>_omnidir.yaml")
