#!/usr/bin/env python3
"""
Stitching adaptatif a la profondeur (balayage de distances = "plane sweep" stereo).

Probleme : avec UNE surface de projection, un objet qui n'est pas a la distance de la surface
est vu par deux cameras voisines dans des directions differentes ; sur une couture il disparait
ou se dedouble (ex. personne a 20 m avec une paroi a 1000 m : ecart ~10 deg).

Solution : autour de chaque couture, les deux cameras voient la meme chose depuis deux points
distants de 5 a 7 m = une paire stereo. Pour chaque pixel de la bande de couture on essaie
N distances (de 2,5 m a l'infini, pas regulier en 1/distance, sans jamais depasser le sol) ;
on garde celle ou les deux cameras se RESSEMBLENT le plus (correlation locale ZNCC).
La table de remap de la bande est ensuite recalculee avec cette distance -> l'objet est au
bon endroit dans les deux cameras, la couture ne le coupe plus.

Les correspondances pour chaque distance candidate sont precalculees au demarrage (la
geometrie ne change pas) : en temps reel il ne reste que des cv2.remap et des filtres.
"""
import math

import cv2
import numpy as np


class Couture:
    """Bande autour de la couture entre les cameras a et b (rectangle du panorama)."""

    def __init__(self, a, b, l0, l1, c0, c1, masque):
        self.a, self.b = a, b
        self.l0, self.l1, self.c0, self.c1 = l0, l1, c0, c1
        self.masque = masque            # pixels de la bande ou a ET b voient (2D, bool)
        self.cartes = None              # [cand] -> (carte a, carte b) en CV_16SC2
        self.inv_d = None               # 1/distance estimee (lissage temporel)


class Profondeur:

    def __init__(self, tables, cameras, oeil, directions, t_sol, angle_max_deg,
                 largeur_bande_px=60, n_candidats=24, distance_min=6.0, fenetre=11):
        self.T = tables
        self.cameras = cameras
        self.oeil = np.asarray(oeil, np.float64)
        H, W = tables.forme
        self.D = directions.reshape(H, W, 3)
        self.horiz = np.maximum(np.hypot(self.D[..., 0], self.D[..., 1]), 1e-9)
        self.s_sol = (t_sol.reshape(H, W) * self.horiz)          # distance horizontale du bol (sol / paroi)
        self.angle_max = math.radians(angle_max_deg)
        self.fenetre = fenetre
        # candidats : pas regulier en 1/distance horizontale (u = 0 -> infini = bol actuel).
        # distance_min mesuree depuis l'oeil virtuel : les cameras sont a 3,5-4,5 m de l'oeil,
        # une paroi plus proche que ~6 m passerait derriere elles.
        self.u = np.linspace(0.0, 1.0 / distance_min, n_candidats)
        self.coutures = self.trouver_coutures(largeur_bande_px)
        for c in self.coutures:
            self.precalculer(c)

    # ---------------------------------------------------------------- preparation
    def trouver_coutures(self, largeur):
        H, W = self.T.forme
        choix = self.T.choix_base.reshape(H, W)
        q = self.T.qualite.reshape(len(self.cameras), H, W)
        res = []
        n = len(self.cameras)
        for a in range(n):
            for b in range(a + 1, n):
                # frontiere entre a et b dans le choix de base (le panorama boucle a +/-180 deg)
                fa, fb = choix == a, choix == b
                fr = (fa & (np.roll(fb, 1, 1) | np.roll(fb, -1, 1))) | (fb & (np.roll(fa, 1, 1) | np.roll(fa, -1, 1)))
                if fr.sum() < 10:
                    continue
                cf = np.where(fr.any(0))[0]
                # couture pres du bord gauche/droit : on travaille sur le panorama decale d'un demi-tour
                decal = W // 2 if (cf.min() < 2 * largeur or cf.max() > W - 2 * largeur) else 0
                r = (lambda x: np.roll(x, decal, 1)) if decal else (lambda x: x)
                dist = cv2.distanceTransform((~r(fr)).astype(np.uint8), cv2.DIST_L2, 3)
                bande = (dist <= largeur) & (r(q[a]) > 0) & (r(q[b]) > 0)
                cols = np.where(bande.any(0))[0]
                if len(cols) == 0:
                    continue
                rows = np.where(bande.any(1))[0]
                l0, l1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
                c = Couture(a, b, l0, l1, c0, c1, bande[l0:l1, c0:c1])
                c.decal = decal
                res.append(c)
        return res

    def zone(self, c, tableau):
        """Extrait la zone de la couture (gere le decalage pour la couture a +/-180 deg)."""
        t = np.roll(tableau, c.decal, 1) if c.decal else tableau
        return t[c.l0:c.l1, c.c0:c.c1]

    def points(self, c, u):
        """Points 3D de la bande pour l'inverse-distance u (jamais au-dela du bol / du sol)."""
        D, horiz, s_bol = self.zone(c, self.D), self.zone(c, self.horiz), self.zone(c, self.s_sol)
        s = np.minimum(1.0 / u, s_bol) if u > 0 else s_bol
        return self.oeil + D * (s / horiz)[..., None]

    def projeter(self, cam, P):
        h, w = P.shape[:2]
        u, v, _, ok = cam.projeter(P.reshape(-1, 3), self.angle_max)
        return u.reshape(h, w), v.reshape(h, w), ok.reshape(h, w)

    def precalculer(self, c):
        c.cartes = []
        for u in self.u:
            P = self.points(c, u)
            ua, va, _ = self.projeter(self.cameras[c.a], P)
            ub, vb, _ = self.projeter(self.cameras[c.b], P)
            c.cartes.append((cv2.convertMaps(ua, va, cv2.CV_16SC2), cv2.convertMaps(ub, vb, cv2.CV_16SC2)))

    # ---------------------------------------------------------------- temps reel
    def zncc(self, A, B):
        k = (self.fenetre, self.fenetre)
        ma, mb = cv2.boxFilter(A, -1, k), cv2.boxFilter(B, -1, k)
        va = cv2.boxFilter(A * A, -1, k) - ma * ma
        vb = cv2.boxFilter(B * B, -1, k) - mb * mb
        cab = cv2.boxFilter(A * B, -1, k) - ma * mb
        ncc = cab / np.sqrt(np.maximum(va * vb, 1e-6))
        return ncc, np.minimum(va, vb)

    @staticmethod
    def sgm(C, P1, P2):
        """Semi-Global Matching : C (n_cand, h, w) cout -> cout agrege sur 4 directions.
        P1 : penalite pour un saut d'un candidat entre voisins, P2 : pour un saut plus grand."""
        total = np.zeros_like(C)
        for axe, sens in ((2, 1), (2, -1), (1, 1), (1, -1)):
            n = C.shape[axe]
            ordre = range(n) if sens > 0 else range(n - 1, -1, -1)
            L = np.empty_like(C)
            prec = None
            for i in ordre:
                c = C[:, :, i] if axe == 2 else C[:, i, :]
                if prec is None:
                    l = c.copy()
                else:
                    mn = prec.min(0, keepdims=True)
                    haut = np.vstack([prec[1:], np.full((1,) + prec.shape[1:], np.inf, prec.dtype)])
                    bas = np.vstack([np.full((1,) + prec.shape[1:], np.inf, prec.dtype), prec[:-1]])
                    l = c + np.minimum(np.minimum(prec, np.minimum(haut, bas) + P1), mn + P2) - mn
                if axe == 2:
                    L[:, :, i] = l
                else:
                    L[:, i, :] = l
                prec = l
            total += L
        return total

    @staticmethod
    def dp_colonnes(C, P1, P2):
        """Lissage 1D (programmation dynamique, aller + retour) d'un cout C (n_cand, w)."""
        total = np.zeros_like(C)
        for ordre in (range(C.shape[1]), range(C.shape[1] - 1, -1, -1)):
            L = np.empty_like(C)
            prec = None
            for i in ordre:
                c = C[:, i]
                if prec is None:
                    l = c.copy()
                else:
                    mn = prec.min()
                    haut = np.append(prec[1:], np.inf)
                    bas = np.insert(prec[:-1], 0, np.inf)
                    l = c + np.minimum(np.minimum(prec, np.minimum(haut, bas) + P1), mn + P2) - mn
                L[:, i] = l
                prev = l
                prec = l
            total += L
        return total

    def estimer(self, gris, lissage=0.6, texture_min=30.0, pixels_min=25, P1=0.02, P2=0.15, prior=0.03):
        """UNE distance par colonne d'azimut de chaque bande de couture (les obstacles - personnes,
        poteaux, cibles - sont verticaux). Seuls les pixels textures votent (le ciel et le sol uni
        ne donnent aucune information) ; une colonne sans vote garde la paroi lointaine.
        gris : images en niveaux de gris float32 (ordre des cameras)."""
        for c in self.coutures:
            scores, poids = [], None
            for k, (ca, cb) in enumerate(c.cartes):
                A = cv2.remap(gris[c.a], ca[0], ca[1], cv2.INTER_LINEAR)
                B = cv2.remap(gris[c.b], cb[0], cb[1], cv2.INTER_LINEAR)
                ncc, tex = self.zncc(A, B)
                if poids is None:                                   # texture mesuree sur la vue "lointaine"
                    poids = ((tex > texture_min) & c.masque).astype(np.float32)
                scores.append(ncc)
            S = np.stack(scores)                                    # (n_cand, h, w)
            n = poids.sum(0)                                        # pixels votants par colonne
            col = (S * poids).sum(1) / np.maximum(n, 1)             # (n_cand, w) score moyen
            C = 1.0 - col
            C += prior * (np.arange(len(self.u)) / (len(self.u) - 1))[:, None]   # sans info : loin
            C[:, n < pixels_min] = (np.arange(len(self.u)) / len(self.u))[:, None]
            k = self.dp_colonnes(C.astype(np.float32), P1, P2).argmin(0)
            inv = self.u[k].astype(np.float32)
            inv = cv2.medianBlur(inv[None, :], 5)[0] if len(inv) >= 5 else inv
            plein = np.repeat(inv[None, :], c.masque.shape[0], 0)
            plein[~c.masque] = 0
            c.inv_d = plein if c.inv_d is None else (lissage * c.inv_d + (1 - lissage) * plein).astype(np.float32)
            c.distances_colonnes = np.where(inv > 0, 1 / np.maximum(inv, 1e-6), np.inf)

    def appliquer(self, mx, my, choix):
        """Recalcule la table (mx, my) de chaque bande avec la distance estimee."""
        H, W = self.T.forme
        for c in self.coutures:
            if c.inv_d is None:
                continue
            P_bol = self.points(c, 0.0)
            D, horiz, s_bol = self.zone(c, self.D), self.zone(c, self.horiz), self.zone(c, self.s_sol)
            # obstacles (personnes, poteaux) : pres de l'horizon. Au-dessus de +10 deg on revient
            # progressivement a la paroi lointaine (+20 deg) : pas de trainees dans le ciel.
            elev = np.degrees(np.arctan2(D[..., 2], horiz))
            poids = np.clip((20.0 - elev) / 10.0, 0.0, 1.0)
            inv = c.inv_d * poids
            s = np.where(inv > 1e-4, np.minimum(1.0 / np.maximum(inv, 1e-4), s_bol), s_bol)
            P = np.where(c.masque[..., None], self.oeil + D * (s / horiz)[..., None], P_bol)
            ch = self.zone(c, choix)
            for idx in (c.a, c.b):
                sel = (ch == idx) & c.masque
                if not sel.any():
                    continue
                u, v, ok = self.projeter(self.cameras[idx], P)
                sel &= ok
                rr, cc = np.where(sel)
                cc_g = (cc + c.c0 - c.decal) % W
                mx[rr + c.l0, cc_g] = u[sel]
                my[rr + c.l0, cc_g] = v[sel] + idx * self.T.h_img
