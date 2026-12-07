#!/usr/bin/env python3
"""
Geometrie de la vue 360 : oeil virtuel, surface "bol", tables de projection vers les cameras.

Reperes : tout est exprime dans upper_carriage (x devant la cabine, y a gauche, z en haut, m).

Principe (stitching guide par la calibration, pas par des appariements de points) :
  pixel du panorama -> rayon depuis l'oeil virtuel -> point 3D sur le bol
  -> repere optique de chaque camera (calibration extrinseque)
  -> pixel brut de la camera (modele omnidir de Mei, calibration intrinseque).
Les cameras sont fixes sur la tourelle : ces tables sont calculees UNE fois.
"""
import math
import os

import cv2
import numpy as np
import yaml

CAMERAS = ["avant_gauche", "avant_droite", "arriere_gauche", "arriere_droite"]


# ------------------------------------------------------------------ calibrations
def quaternion_vers_matrice(q):
    x, y, z, w = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Camera:
    """Une camera calibree : intrinseque omnidir (K, xi, D) + extrinseque (R, t dans upper_carriage)."""

    def __init__(self, nom, dossier_calibration, largeur=960, hauteur=600):
        self.nom = nom
        self.largeur, self.hauteur = largeur, hauteur
        fs = cv2.FileStorage(os.path.join(dossier_calibration, "intrinseque", f"{nom}_omnidir.yaml"),
                             cv2.FILE_STORAGE_READ)
        self.K = fs.getNode("K").mat()
        self.xi = float(fs.getNode("xi").mat()[0, 0])
        self.D = fs.getNode("D").mat().ravel()
        fs.release()
        with open(os.path.join(dossier_calibration, "extrinseque", f"{nom}.yaml")) as f:
            ext = yaml.safe_load(f)
        self.R = quaternion_vers_matrice(ext["rotation_xyzw"])     # repere optique -> upper_carriage
        self.t = np.array(ext["translation"], dtype=np.float64)    # position dans upper_carriage

    def projeter(self, P, angle_max):
        """Points 3D (N, 3) dans upper_carriage -> pixels (u, v), cos(angle a l'axe), validite."""
        Pc = (P - self.t) @ self.R                                  # = R^T (P - t)
        r = Pc / np.linalg.norm(Pc, axis=1, keepdims=True)
        x, y, z = r[:, 0], r[:, 1], r[:, 2]
        k1, k2, p1, p2 = self.D
        d = z + self.xi
        with np.errstate(divide="ignore", invalid="ignore"):
            mx, my = x / d, y / d
        r2 = mx * mx + my * my
        rad = 1 + k1 * r2 + k2 * r2 * r2
        xd = mx * rad + 2 * p1 * mx * my + p2 * (r2 + 2 * mx * mx)
        yd = my * rad + p1 * (r2 + 2 * my * my) + 2 * p2 * mx * my
        u = self.K[0, 0] * xd + self.K[0, 1] * yd + self.K[0, 2]
        v = self.K[1, 1] * yd + self.K[1, 2]
        valide = ((z > math.cos(angle_max)) & (d > 1e-6) & np.isfinite(u) & np.isfinite(v)
                  & (u >= 0) & (u <= self.largeur - 1) & (v >= 0) & (v <= self.hauteur - 1))
        u, v = np.where(valide, u, -1), np.where(valide, v, -1)      # pas de debordement float32
        return u.astype(np.float32), v.astype(np.float32), z.astype(np.float32), valide


# ------------------------------------------------------------------ oeil virtuel et bol
class Bol:
    """Surface de projection : sol plat jusqu'a rayon_sol autour de l'oeil, puis paroi
    z = sol + courbure * (r - rayon_sol)^2 qui remonte (le lointain finit loin et haut)."""

    def __init__(self, oeil, hauteur_sol, rayon_sol, courbure):
        self.oeil = np.asarray(oeil, dtype=np.float64)   # (x, y, z) dans upper_carriage
        self.sol = float(hauteur_sol)
        self.R0 = float(rayon_sol)
        self.k = float(courbure)

    def intersecter(self, directions):
        """Directions unitaires (N, 3) depuis l'oeil -> points 3D (N, 3) sur le bol."""
        dx, dy, dz = directions[:, 0], directions[:, 1], directions[:, 2]
        horiz = np.maximum(np.hypot(dx, dy), 1e-9)
        pente = dz / horiz                                  # tan(elevation)
        h = self.oeil[2] - self.sol                         # hauteur de l'oeil au-dessus du sol
        # 1) fond plat : distance horizontale du point de sol
        with np.errstate(divide="ignore", invalid="ignore"):
            s_sol = np.where(pente < 0, h / -pente, np.inf)
        # 2) paroi : k u^2 - pente u - (h + R0 pente) = 0, u = s - R0 >= 0
        c = h + self.R0 * pente
        u = (pente + np.sqrt(np.maximum(pente ** 2 + 4 * self.k * c, 0))) / (2 * self.k)
        s = np.where(s_sol <= self.R0, s_sol, self.R0 + np.maximum(u, 0))
        self.derniere_distance = s / horiz                  # distance le long du rayon
        return self.oeil + directions * self.derniere_distance[:, None]


def directions_panorama(resolution_deg, elev_min_deg, elev_max_deg):
    """Panorama cylindrique 360 : colonne = azimut (+180 a gauche ... 0 au centre ... -180 a droite,
    comme un conducteur qui regarde devant), ligne = tan(elevation) (verticales droites)."""
    pas = math.radians(resolution_deg)
    largeur = int(round(360 / resolution_deg))
    t_haut, t_bas = math.tan(math.radians(elev_max_deg)), math.tan(math.radians(elev_min_deg))
    hauteur = int(round((t_haut - t_bas) / pas))
    az = math.pi - (np.arange(largeur) + 0.5) * 2 * math.pi / largeur      # +pi .. -pi
    t = t_haut - (np.arange(hauteur) + 0.5) * (t_haut - t_bas) / hauteur
    AZ, T = np.meshgrid(az, t)
    d = np.stack([np.cos(AZ), np.sin(AZ), T], -1).reshape(-1, 3)
    return d / np.linalg.norm(d, axis=1, keepdims=True), (hauteur, largeur)


def conversions_panorama(resolution_deg, elev_min_deg, elev_max_deg):
    """Fonctions azimut -> colonne et tan(elevation) -> ligne du panorama (inverse de directions_panorama)."""
    largeur = int(round(360 / resolution_deg))
    t_haut, t_bas = math.tan(math.radians(elev_max_deg)), math.tan(math.radians(elev_min_deg))
    hauteur = int(round((t_haut - t_bas) / math.radians(resolution_deg)))
    col = lambda az: (math.pi - az) * largeur / (2 * math.pi) - 0.5
    lig = lambda t: (t_haut - t) * hauteur / (t_haut - t_bas) - 0.5
    return col, lig


def points_dessus(oeil, hauteur_sol, cote_m, resolution_m):
    """Vue de dessus (debug) : grille de points du sol centree sur l'oeil, devant = en haut."""
    n = int(round(cote_m / resolution_m))
    c = (np.arange(n) + 0.5) * resolution_m - cote_m / 2
    X, Y = np.meshgrid(-c, -c, indexing="ij")          # ligne -> x (devant en haut), colonne -> y (gauche a gauche)
    P = np.stack([oeil[0] + X, oeil[1] + Y, np.full_like(X, hauteur_sol)], -1).reshape(-1, 3)
    return P, (n, n)


# ------------------------------------------------------------------ tables
class Tables:
    """Pour une liste de points 3D : pixel de chaque camera + qualite + choix de la meilleure camera.

    Mode "sans fusion" (etape 1) : chaque pixel vient de la camera ou le point est le plus pres
    de l'axe optique. Les 4 images sont empilees verticalement en une "planche" (4*600 lignes) :
    une seule table remap -> un seul cv2.remap par image, quel que soit le nombre de cameras.
    """

    def __init__(self, cameras, P, forme, angle_max_deg):
        self.forme = forme
        self.noms = [c.nom for c in cameras]
        n = len(P)
        self.u = np.full((len(cameras), n), -1, np.float32)
        self.v = np.full((len(cameras), n), -1, np.float32)
        self.qualite = np.zeros((len(cameras), n), np.float32)     # cos(angle a l'axe), 0 si invalide
        for i, cam in enumerate(cameras):
            u, v, cz, ok = cam.projeter(P, math.radians(angle_max_deg))
            self.u[i, ok], self.v[i, ok], self.qualite[i, ok] = u[ok], v[ok], cz[ok]
        self.choix = np.where(self.qualite.max(0) > 0, self.qualite.argmax(0), -1)   # -1 = aucune
        self.h_img, self.l_img = cameras[0].hauteur, cameras[0].largeur
        idx = np.arange(n)
        ok = self.choix >= 0
        mx = np.full(n, -1, np.float32)
        my = np.full(n, -1, np.float32)
        mx[ok] = self.u[self.choix[ok], idx[ok]]
        my[ok] = self.v[self.choix[ok], idx[ok]] + self.choix[ok] * self.h_img   # decalage dans la planche
        self.mx, self.my = mx.reshape(forme), my.reshape(forme)                 # base courante (bol + profondeur)
        self.mx_bol, self.my_bol = self.mx.copy(), self.my.copy()                # bol seul (fixe)
        self.choix_base = self.choix.copy()
        self.carte = cv2.convertMaps(self.mx, self.my, cv2.CV_16SC2)
        self.gris = None

    def rendre(self, images):
        """images : liste dans l'ordre des cameras (meme taille) -> image assemblee.
        Une 5e image grise est ajoutee a la planche : pieces de la pelle vues par aucune camera."""
        if self.gris is None or self.gris.shape != images[0].shape:
            self.gris = np.full(images[0].shape, 70, np.uint8)
        planche = np.vstack(list(images) + [self.gris])
        return cv2.remap(planche, self.carte[0], self.carte[1], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT)

    def image_coutures(self, rendu):
        """Debug : chaque camera teintee de sa couleur + coutures en blanc."""
        couleurs = np.array([[255, 80, 80], [80, 255, 80], [80, 120, 255], [255, 220, 60],
                             [255, 0, 255]], np.float32)       # magenta = piece de la pelle vue par aucune camera
        choix = self.choix.reshape(self.forme)
        teinte = np.zeros(rendu.shape, np.float32)
        for i in range(len(self.noms) + 1):
            teinte[choix == i] = couleurs[i % len(couleurs)]
        sortie = (0.6 * rendu.astype(np.float32) + 0.4 * teinte).astype(np.uint8)
        bord = (choix != np.roll(choix, 1, axis=1)) | (choix != np.roll(choix, 1, axis=0))
        sortie[bord] = 255
        return sortie


# ------------------------------------------------------------------ modele 3D de la pelle
def lancer_boites(O, D, C, R, H):
    """Rayons O + t D (D : (N,3)) contre des boites orientees (centres C (M,3), axes R (M,3,3)
    en colonnes, demi-tailles H (M,3)). -> t le plus proche (inf si rien), normale (N,3), indice de boite."""
    n = len(D)
    t_min = np.full(n, np.inf, np.float32)
    normale = np.zeros((n, 3), np.float32)
    quelle = np.full(n, -1, np.int32)
    O = np.broadcast_to(np.asarray(O, np.float32), (n, 3)) if np.ndim(O) == 1 else O
    for m in range(len(C)):
        o = (O - C[m]) @ R[m]                     # dans le repere de la boite
        d = D @ R[m]
        d = np.where(np.abs(d) < 1e-9, 1e-9, d)          # pas de 0/0 -> pas besoin de nanmax (lent)
        t1 = (-H[m] - o) / d
        t2 = (H[m] - o) / d
        tmin_ax = np.minimum(t1, t2)
        tn = tmin_ax.max(axis=1)
        tf = np.maximum(t1, t2).min(axis=1)
        touche = (tf >= tn) & (tn > 1e-4) & (tn < t_min)
        if not touche.any():
            continue
        face = tmin_ax[touche].argmax(axis=1)                          # axe de la face d'entree
        nl = np.zeros((touche.sum(), 3), np.float32)
        nl[np.arange(len(face)), face] = -np.sign(d[touche, face])
        t_min[touche] = tn[touche]
        normale[touche] = nl @ R[m].T
        quelle[touche] = m
    return t_min, normale, quelle


class ModelePelle:
    """Boites des pieces de la pelle (config/pelle.yaml), placees avec les poses de chaque piece."""

    def __init__(self, chemin, pieces):
        with open(chemin) as f:
            donnees = yaml.safe_load(f)["pieces"]
        self.pieces = {p: donnees[p] for p in pieces if p in donnees}

    def boites(self, poses):
        """poses : {piece: T 4x4 (upper_carriage <- piece)} -> C, R, H dans upper_carriage."""
        C, R, H = [], [], []
        for piece, liste in self.pieces.items():
            T = poses.get(piece)
            if T is None:
                continue
            for b in liste:
                C.append(T[:3, :3] @ np.array(b["centre"], float) + T[:3, 3])   # float : "1e-06" lu comme texte par PyYAML
                R.append(T[:3, :3] @ np.array(b["axes"], float).T)
                H.append(np.array(b["demi"], float))
        f = lambda x, sh: np.array(x, np.float32).reshape(sh)
        return f(C, (-1, 3)), f(R, (-1, 3, 3)), f(H, (-1, 3))


class PanoramaPelle:
    """Panorama 360 + pieces de la pelle : la ou un rayon de l'oeil touche une piece (fleche,
    balancier, pince...), le pixel est pris sur la PIECE, dans une camera qui voit ce point
    (face tournee vers elle, pas cachee par une autre piece). Sinon : bol (tables de base).
    Seule la zone couverte par les pieces est recalculee quand la pelle bouge."""

    def __init__(self, tables, cameras, oeil, directions, t_bol, angles, angle_max_deg):
        self.T = tables
        self.cameras = cameras
        self.oeil = np.asarray(oeil, np.float32)
        self.D = directions.astype(np.float32).reshape(tables.forme + (3,))
        self.t_bol = t_bol.astype(np.float32).reshape(tables.forme)
        self.az_vers_col, self.tan_vers_ligne = angles
        self.angle_max = math.radians(angle_max_deg)
        self.zone = None            # (l0, l1, c0, c1) zone modifiee la fois precedente

    def rectangle(self, C, R, H, marge=3):
        """Zone du panorama (lignes, colonnes) couverte par les boites vues de l'oeil."""
        sg = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], np.float32)
        coins = (C[:, None, :] + np.einsum("mij,mkj->mki", R, sg * H[:, None, :])).reshape(-1, 3) - self.oeil
        az = np.arctan2(coins[:, 1], coins[:, 0])
        tn = coins[:, 2] / np.maximum(np.hypot(coins[:, 0], coins[:, 1]), 1e-6)
        cols = self.az_vers_col(az)
        if cols.max() - cols.min() > self.T.forme[1] / 2:      # passe par l'arriere : tout le tour
            c0, c1 = 0, self.T.forme[1]
        else:
            c0, c1 = int(max(cols.min() - marge, 0)), int(min(cols.max() + marge + 1, self.T.forme[1]))
        lig = self.tan_vers_ligne(tn)
        l0, l1 = int(max(lig.min() - marge, 0)), int(min(lig.max() + marge + 1, self.T.forme[0]))
        return (l0, l1, c0, c1) if l1 > l0 and c1 > c0 else None

    def mettre_a_jour(self, C, R, H):
        T = self.T
        mx, my = T.mx.copy(), T.my.copy()
        choix = T.choix_base.reshape(T.forme).copy()
        zone = self.rectangle(C, R, H) if len(C) else None
        if zone:
            l0, l1, c0, c1 = zone
            # z-buffer sur la zone : chaque boite n'est testee que dans SON rectangle (rapide)
            tz = self.t_bol[l0:l1, c0:c1].copy()
            nz = np.zeros(tz.shape + (3,), np.float32)
            for m in range(len(C)):
                r = self.rectangle(C[m:m + 1], R[m:m + 1], H[m:m + 1])
                if r is None:
                    continue
                a0, a1, b0, b1 = max(r[0], l0), min(r[1], l1), max(r[2], c0), min(r[3], c1)
                if a1 <= a0 or b1 <= b0:
                    continue
                Dm = self.D[a0:a1, b0:b1].reshape(-1, 3)
                t, n, _ = lancer_boites(self.oeil, Dm, C[m:m + 1], R[m:m + 1], H[m:m + 1])
                t, n = t.reshape(a1 - a0, b1 - b0), n.reshape(a1 - a0, b1 - b0, 3)
                sous = tz[a0 - l0:a1 - l0, b0 - c0:b1 - c0]
                mieux = t < sous
                sous[mieux] = t[mieux]
                nz[a0 - l0:a1 - l0, b0 - c0:b1 - c0][mieux] = n[mieux]
            sel = (tz < self.t_bol[l0:l1, c0:c1]).ravel()
            D = self.D[l0:l1, c0:c1].reshape(-1, 3)
            t, nrm = tz.ravel(), nz.reshape(-1, 3)
            if sel.any():
                P = self.oeil + D[sel] * t[sel, None]
                nrm = nrm[sel]
                meilleur = np.full(len(P), -1); qual = np.zeros(len(P), np.float32)
                bu = np.zeros(len(P), np.float32); bv = np.zeros(len(P), np.float32)
                for i, cam in enumerate(self.cameras):
                    u, v, cz, ok = cam.projeter(P.astype(np.float64), self.angle_max)
                    vers_cam = cam.t.astype(np.float32) - P
                    ok &= np.einsum("ij,ij->i", nrm, vers_cam) > 0          # face tournee vers la camera
                    if ok.any():                                            # pas cachee par une autre piece
                        ts, _, _ = lancer_boites(cam.t.astype(np.float32), -vers_cam[ok], C, R, H)
                        libre = ~(ts < 0.97)                                 # rayon P -> camera
                        idx = np.where(ok)[0]
                        ok[idx[~libre]] = False
                    mieux = ok & (cz > qual)
                    meilleur[mieux], qual[mieux] = i, cz[mieux]
                    bu[mieux], bv[mieux] = u[mieux], v[mieux] + i * T.h_img
                gris = meilleur < 0                                         # piece vue par personne
                bu[gris] = (T.l_img - 1) / 2
                bv[gris] = len(self.cameras) * T.h_img + T.h_img / 2
                meilleur[gris] = len(self.cameras)
                rows, cols = np.divmod(np.where(sel)[0], c1 - c0)
                mx[l0 + rows, c0 + cols], my[l0 + rows, c0 + cols] = bu, bv
                choix[l0 + rows, c0 + cols] = meilleur
        T.carte = cv2.convertMaps(mx, my, cv2.CV_16SC2)
        T.choix = choix.ravel()
        self.zone = zone
