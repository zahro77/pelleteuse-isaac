#!/usr/bin/env python3
"""
Etape 5 : calibration intrinseque fisheye (OpenCV, modele Kannala-Brandt) des 4 cameras.

Pour chaque camera :
  1. detecte les coins ChArUco dans toutes ses images ;
  2. associe chaque coin a sa position 3D sur la cible (en metres, z = 0) ;
  3. cv2.fisheye.calibrate -> K (focale, centre optique) et D (k1..k4) ;
  4. retire les images mal conditionnees ou aberrantes, recalibre ;
  5. ecrit resultats/<camera>.yaml.

Usage : python3 calibrer.py [camera ...]     (par defaut les 4)
"""
import glob
import os
import re
import sys

import cv2
import numpy as np

CAMERAS = ["avant_gauche", "avant_droite", "arriere_gauche", "arriere_droite"]
DOSSIER = "images_auto"
SORTIE = "resultats"
COINS_MIN = 8          # une image doit montrer au moins 8 coins pour etre utilisee
TAILLE_IMAGE = (960, 600)
# Le modele cv2.fisheye ne sait pas representer un rayon a plus de 90 deg de l'axe
# (il passe par tan(theta)). On ne garde que les coins a moins de RAYON_MAX pixels du
# centre de l'image : avec f ~ 230 px, 330 px ~ 82 deg.
RAYON_MAX = 330

dico = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
cible = cv2.aruco.CharucoBoard_create(7, 5, 0.70, 0.525, dico)
COINS_3D = cible.chessboardCorners          # (24, 3) : position de chaque coin sur la cible, en m

PARAMS = cv2.aruco.DetectorParameters_create()
PARAMS.adaptiveThreshWinSizeMin = 5
PARAMS.adaptiveThreshWinSizeMax = 45
PARAMS.adaptiveThreshWinSizeStep = 4
PARAMS.minMarkerPerimeterRate = 0.01
PARAMS.polygonalApproxAccuracyRate = 0.08
PARAMS.perspectiveRemovePixelPerCell = 8
PARAMS.maxErroneousBitsInBorderRate = 0.6


def detecter(chemin):
    """Renvoie (points_3d (N,1,3), points_2d (N,1,2)) ou None."""
    gris = cv2.imread(chemin, cv2.IMREAD_GRAYSCALE)
    coins, ids, _ = cv2.aruco.detectMarkers(gris, dico, parameters=PARAMS)
    if ids is None:
        return None
    n, coins_ch, ids_ch = cv2.aruco.interpolateCornersCharuco(coins, ids, gris, cible)
    if not n or n < COINS_MIN:
        return None
    obj = COINS_3D[ids_ch.ravel()].reshape(-1, 1, 3).astype(np.float64)
    img = coins_ch.reshape(-1, 1, 2).astype(np.float64)
    centre = np.array(TAILLE_IMAGE) / 2
    dedans = np.linalg.norm(img[:, 0, :] - centre, axis=1) < RAYON_MAX
    if dedans.sum() < COINS_MIN:
        return None
    return obj[dedans], img[dedans]


def image_valide(obj, img):
    """Verifie qu'OpenCV sait estimer la pose de la cible dans cette image seule."""
    K = np.array([[230.0, 0, TAILLE_IMAGE[0] / 2], [0, 230.0, TAILLE_IMAGE[1] / 2], [0, 0, 1]])
    try:
        cv2.fisheye.calibrate([obj], [img], TAILLE_IMAGE, K, np.zeros((4, 1)),
                              flags=cv2.fisheye.CALIB_FIX_INTRINSIC | cv2.fisheye.CALIB_USE_INTRINSIC_GUESS,
                              criteria=(cv2.TERM_CRITERIA_COUNT, 5, 1e-6))
        return True
    except cv2.error:
        return False


def calibrer_fisheye(obj, img):
    """cv2.fisheye.calibrate en retirant les images mal conditionnees (CALIB_CHECK_COND)."""
    K = np.array([[230.0, 0, TAILLE_IMAGE[0] / 2], [0, 230.0, TAILLE_IMAGE[1] / 2], [0, 0, 1]])
    D = np.zeros((4, 1))
    flags = (cv2.fisheye.CALIB_USE_INTRINSIC_GUESS | cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC |
             cv2.fisheye.CALIB_CHECK_COND | cv2.fisheye.CALIB_FIX_SKEW)
    critere = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-9)
    garde = list(range(len(obj)))
    while True:
        try:
            rms, K2, D2, rvecs, tvecs = cv2.fisheye.calibrate(
                [obj[i] for i in garde], [img[i] for i in garde], TAILLE_IMAGE,
                K.copy(), D.copy(), flags=flags, criteria=critere)
            return rms, K2, D2, rvecs, tvecs, garde
        except cv2.error as e:
            m = re.search(r"input array (\d+)", str(e))
            if not m:
                raise
            garde.pop(int(m.group(1)))       # image mal conditionnee -> on la retire


def erreurs_par_image(obj, img, K, D, rvecs, tvecs):
    err = []
    for o, i, r, t in zip(obj, img, rvecs, tvecs):
        proj, _ = cv2.fisheye.projectPoints(o, r, t, K, D)
        err.append(np.sqrt(np.mean(np.sum((proj - i) ** 2, axis=2))))
    return np.array(err)


def traiter(camera):
    fichiers = sorted(glob.glob(f"{DOSSIER}/{camera}/*.png"))
    obj, img, noms = [], [], []
    for f in fichiers:
        r = detecter(f)
        if r and image_valide(*r):
            obj.append(r[0]); img.append(r[1]); noms.append(os.path.basename(f))
    print(f"\n=== {camera} : {len(obj)} images utilisables sur {len(fichiers)} "
          f"({sum(len(o) for o in obj)} coins)")

    # 1re calibration
    rms, K, D, rvecs, tvecs, garde = calibrer_fisheye(obj, img)
    obj = [obj[i] for i in garde]; img = [img[i] for i in garde]; noms = [noms[i] for i in garde]
    err = erreurs_par_image(obj, img, K, D, rvecs, tvecs)
    print(f"  calibration 1 : RMS {rms:.3f} px sur {len(obj)} images")

    # retire les images aberrantes (erreur > 3x la mediane), puis recalibre
    seuil = 3 * np.median(err)
    mauvaises = [noms[i] for i in range(len(err)) if err[i] > seuil]
    if mauvaises:
        bons = [i for i in range(len(err)) if err[i] <= seuil]
        obj = [obj[i] for i in bons]; img = [img[i] for i in bons]; noms = [noms[i] for i in bons]
        rms, K, D, rvecs, tvecs, garde = calibrer_fisheye(obj, img)
        obj = [obj[i] for i in garde]; img = [img[i] for i in garde]; noms = [noms[i] for i in garde]
        err = erreurs_par_image(obj, img, K, D, rvecs, tvecs)
        print(f"  {len(mauvaises)} image(s) aberrante(s) retiree(s) : {', '.join(mauvaises)}")
        print(f"  calibration 2 : RMS {rms:.3f} px sur {len(obj)} images")

    print(f"  K = [[{K[0,0]:8.3f}, 0, {K[0,2]:8.3f}],\n       [0, {K[1,1]:8.3f}, {K[1,2]:8.3f}],\n       [0, 0, 1]]")
    print(f"  D = [{', '.join(f'{d:+.5f}' for d in D.ravel())}]")
    print(f"  erreur par image : mediane {np.median(err):.3f} px, max {err.max():.3f} px ({noms[int(err.argmax())]})")

    os.makedirs(SORTIE, exist_ok=True)
    fs = cv2.FileStorage(f"{SORTIE}/{camera}.yaml", cv2.FILE_STORAGE_WRITE)
    fs.write("modele", "fisheye_kannala_brandt_opencv")
    fs.write("largeur", TAILLE_IMAGE[0]); fs.write("hauteur", TAILLE_IMAGE[1])
    fs.write("K", K); fs.write("D", D); fs.write("rms_px", rms); fs.write("nb_images", len(obj))
    fs.release()
    return K, D, rms


if __name__ == "__main__":
    for cam in (sys.argv[1:] or CAMERAS):
        traiter(cam)
    print(f"\nResultats ecrits dans {SORTIE}/")
