#!/usr/bin/env python3
"""
Etape 6 : verifier la calibration intrinseque en redressant une image de chaque camera.

Pour chaque camera, sur l'image ou la cible est la plus loin du centre (forte distorsion) :
  - vue "perspective" redressee avec cv2.fisheye (K, D) puis avec cv2.omnidir (K, xi, D) :
    dans une vraie vue perspective, une ligne droite du monde est une ligne droite ;
  - vue panoramique longitude-latitude avec cv2.omnidir (tout le champ de l'objectif) ;
  - mesure chiffree : chaque coin detecte est converti en RAYON (direction 3D) par le modele ;
    les rayons d'une rangee de coins (ligne droite du monde) doivent etre dans un meme plan
    passant par la camera. On mesure leur ecart a ce plan, en degres (valable meme > 90 deg).

Resultat : resultats/verif_<camera>.png + tableau dans le terminal.
"""
import csv
import os

import cv2
import numpy as np

from calibrer import CAMERAS, PARAMS, SORTIE, TAILLE_IMAGE, cible, dico

W, H = TAILLE_IMAGE
# camera perspective "virtuelle" commune aux deux modeles : f = W/4 -> ~127 deg de large
KNEW = np.array([[W / 4, 0, W / 2], [0, W / 4, H / 2], [0, 0, 1]])


def lire(chemin, *noms):
    fs = cv2.FileStorage(chemin, cv2.FILE_STORAGE_READ)
    return [fs.getNode(n).mat() for n in noms]


def choisir_image(camera):
    """Image de la camera avec la cible la plus excentree (|az| ou |el| grand) et bien detectee."""
    meilleur = None
    with open("images_auto/journal.csv") as f:
        for k, cam, _, az, el, *_, mk, nc, etat in csv.reader(f):
            if cam == camera and etat == "ok" and int(nc) >= 14:
                ecart = np.hypot(float(az), float(el))
                if 55 <= ecart <= 80 and (meilleur is None or ecart > meilleur[0]):
                    meilleur = (ecart, f"images_auto/{cam}/img_{int(k):03d}.png")
    return meilleur[1]


def coins(gris):
    c, ids, _ = cv2.aruco.detectMarkers(gris, dico, parameters=PARAMS)
    n, cc, ic = cv2.aruco.interpolateCornersCharuco(c, ids, gris, cible)
    return cc.reshape(-1, 2), ic.ravel()


def rayons_pinhole(pts, K):
    """Sans modele fisheye : camera 'normale' (pinhole), r = f.tan(theta)."""
    x = (pts[:, 0] - K[0, 2]) / K[0, 0]; y = (pts[:, 1] - K[1, 2]) / K[1, 1]
    return np.stack([x, y, np.ones_like(x)], 1)


def rayons_equidistant(pts, f=230.0, c=(W / 2, H / 2)):
    """Fisheye 'ideal' non calibre : r = f.theta, centre au milieu de l'image, sans D."""
    d = pts - np.array(c); r = np.linalg.norm(d, axis=1); th = r / f
    s = np.where(r > 0, np.sin(th) / np.maximum(r, 1e-9), 0)
    return np.stack([d[:, 0] * s, d[:, 1] * s, np.cos(th)], 1)


def rayons_fisheye(pts, K, D):
    u = cv2.fisheye.undistortPoints(pts.reshape(-1, 1, 2).astype(np.float64), K, D).reshape(-1, 2)
    return np.hstack([u, np.ones((len(u), 1))])


def rayons_omnidir(pts, K, xi, D):
    """Modele de Mei inverse : pixel -> plan normalise -> sans distorsion -> sphere unite."""
    m = (pts - K[:2, 2]) / np.array([K[0, 0], K[1, 1]])
    m = cv2.undistortPoints(m.reshape(-1, 1, 2).astype(np.float64), np.eye(3),
                            np.array([D[0, 0], D[0, 1], D[0, 2], D[0, 3]])).reshape(-1, 2)
    r2 = (m ** 2).sum(1)
    k = (xi + np.sqrt(1 + (1 - xi * xi) * r2)) / (r2 + 1)
    return np.stack([k * m[:, 0], k * m[:, 1], k - xi], 1)


def rectitude(rayons, ids):
    """Une droite du monde = des rayons dans UN plan passant par la camera.
    Renvoie l'ecart angulaire RMS (deg) des rayons de chaque rangee/colonne a leur plan."""
    v = rayons / np.linalg.norm(rayons, axis=1, keepdims=True)
    ecarts = []
    for groupe in (ids // 6, ids % 6):              # 6 coins par rangee : rangees puis colonnes
        for g in np.unique(groupe):
            r = v[groupe == g]
            if len(r) >= 3:
                n = np.linalg.svd(r)[2][2]          # normale du plan le plus proche
                ecarts.extend(np.degrees(np.arcsin(np.abs(r @ n))) ** 2)
    return float(np.sqrt(np.mean(ecarts))) if ecarts else float("nan")


def bandeau(img, texte):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(out, texte, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return out


print("Ecart RMS des rangees de coins a une droite, en DEGRES (1 px au centre ~ 0,25 deg)")
print(f"{'camera':15s} {'image':12s} {'pinhole':>8s} {'fisheye':>8s} {'calib.':>8s} {'calib.':>8s}")
print(f"{'':15s} {'':12s} {'normal':>8s} {'ideal':>8s} {'fisheye':>8s} {'omnidir':>8s}")
for camera in CAMERAS:
    Kf, Df = lire(f"{SORTIE}/{camera}.yaml", "K", "D")
    Ko, xi, Do = lire(f"{SORTIE}/{camera}_omnidir.yaml", "K", "xi", "D")
    xi = float(xi[0, 0])
    chemin = choisir_image(camera)
    img = cv2.imread(chemin)
    pts, ids = coins(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))

    # --- images redressees
    m1, m2 = cv2.fisheye.initUndistortRectifyMap(Kf, Df, np.eye(3), KNEW, (W, H), cv2.CV_16SC2)
    persp_f = cv2.remap(img, m1, m2, cv2.INTER_LINEAR)
    persp_o = cv2.omnidir.undistortImage(img, Ko, Do, np.array([[xi]]), cv2.omnidir.RECTIFY_PERSPECTIVE,
                                         Knew=KNEW, new_size=(W, H))
    K_ll = np.array([[W / np.pi, 0, 0], [0, H / np.pi, 0], [0, 0, 1]])
    longlat = cv2.omnidir.undistortImage(img, Ko, Do, np.array([[xi]]), cv2.omnidir.RECTIFY_LONGLATI,
                                         Knew=K_ll, new_size=(W, H))

    # --- mesure de rectitude (sur la sphere des directions)
    r_pin = rectitude(rayons_pinhole(pts, Kf), ids)
    r_eq = rectitude(rayons_equidistant(pts), ids)
    r_f = rectitude(rayons_fisheye(pts, Kf, Df), ids)
    r_o = rectitude(rayons_omnidir(pts, Ko, xi, Do), ids)
    print(f"{camera:15s} {os.path.basename(chemin):12s} {r_pin:8.3f} {r_eq:8.3f} {r_f:8.3f} {r_o:8.3f}")

    # --- planche : brute | fisheye | omnidir | panorama
    brute = img.copy()
    cv2.aruco.drawDetectedCornersCharuco(brute, pts.reshape(-1, 1, 2).astype(np.float32),
                                         ids.reshape(-1, 1), (0, 0, 255))
    haut = np.hstack([bandeau(brute, f"{camera} brute"),
                      bandeau(persp_f, f"fisheye K+D -> perspective ({r_f:.2f} deg)")])
    bas = np.hstack([bandeau(persp_o, f"omnidir K+xi+D -> perspective ({r_o:.2f} deg)"),
                     bandeau(longlat, "omnidir -> panorama longitude/latitude")])
    cv2.imwrite(f"{SORTIE}/verif_{camera}.png", np.vstack([haut, bas]))

print(f"\nPlanches : {SORTIE}/verif_<camera>.png")
