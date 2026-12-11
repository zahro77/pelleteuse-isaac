"""
Trafic de vehicules autour de la pelle (Isaac Sim 4.5) : trajets ALEATOIRES et SANS COLLISION.

Attache a /World/Trafic par le calque vehicules.usda (omni.kit.scripting).
Rien ne bouge tant qu'on n'appuie pas sur Play ; au Stop, les vehicules reviennent a leur place.

Pour chaque vehicule (liste dans l'attribut trafic:vehicules de /World/Trafic) :
  1. destination ALEATOIRE sur le terrain, hors du disque de la pelle et des obstacles fixes ;
  2. chemin A* sur une grille (obstacles gonfles de la demi-longueur du vehicule), puis lisse ;
     les trajets des ouvriers (worker:route) coutent plus cher : on les traverse peu ;
  3. conduite "velo" : rayon de braquage minimum (pas de rotation sur place), acceleration et
     freinage limites, ralentissement en virage et a l'arrivee (suivi "pure pursuit") ;
  4. anticollision :
     - REGLE ABSOLUE : un vehicule n'avance jamais si sa nouvelle position est a moins de
       distance_min d'un autre vehicule (ou de distance_ouvrier d'un ouvrier, ou dans la zone
       de la pelle / d'un obstacle). Les vehicules bougent l'un apres l'autre : la regle tient toujours.
     - freinage anticipe si la zone devant lui (distance de freinage) est occupee ;
     - priorite aux croisements : si deux trajectoires vont se croiser dans les prochaines
       secondes, le vehicule non prioritaire attend ;
     - bloque plus de temps_blocage s : nouvelle destination (resout les face-a-face).
Les vehicules sont des "capsules" (segment avant-arriere + rayon = demi-largeur), mesurees sur la
scene au Play ; l'avant est trouve grace aux roues (prims *Front* / *Back*).
"""
import heapq
import math
import random

import carb
import numpy as np
from omni.kit.scripting import BehaviorScript
from pxr import Gf, Usd, UsdGeom

try:
    import omni.anim.graph.core as ag
except Exception:            # omni.anim.people absent : pas d'evitement des ouvriers
    ag = None

DEFAUTS = {
    "trafic:vehicules": ["/World/Ambulance", "/World/SUV", "/World/NormalCar2"],
    "trafic:obstacles": ["/World/Cube", "/World/Cylinder", "/World/Sphere", "/World/Sphere_01"],
    "trafic:zone": [-80.0, 80.0, -85.0, 85.0],      # xmin xmax ymin ymax (m), recoupee par le sol
    "trafic:sol": "/World/flat_plane",
    "trafic:pelle_centre": [0.0, 0.0],
    "trafic:pelle_rayon": 20.0,                     # portee de la fleche ~15 m + marge (comme les ouvriers)
    "trafic:vitesse_max": 4.0,                      # m/s (~15 km/h, vitesse de chantier)
    "trafic:acceleration": 1.2,                     # m/s2
    "trafic:freinage": 3.0,                         # m/s2
    "trafic:acc_laterale": 1.5,                     # m/s2 max en virage
    "trafic:distance_min": 1.0,                     # m entre deux carrosseries (regle absolue)
    "trafic:distance_securite": 2.5,                # m : freinage anticipe / priorite
    "trafic:distance_ouvrier": 2.0,                 # m entre carrosserie et ouvrier (regle absolue)
    "trafic:temps_blocage": 6.0,                    # s avant de changer de destination
    "trafic:cellule": 2.0,                          # m : grille du planificateur
    "trafic:graine": 0,                             # 0 = trajets differents a chaque Play
    # verite terrain pour le dataset lidar (vide = desactive) : une ligne JSON par image,
    # fichier relatif au dossier de la scene, vide a chaque Play
    "trafic:verite_terrain": "",
    "trafic:classes": ["engin", "voiture", "voiture"],   # classe de chaque vehicule (meme ordre)
    "trafic:taille_personne": [0.7, 0.7, 1.85],          # boite d'un ouvrier (m) : longueur, largeur, hauteur
}


# ---------------------------------------------------------------- geometrie 2D
def dist_point_segment(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * ab)))


def dist_segments(a, b, c, d):
    """Distance entre les segments [a,b] et [c,d] du plan."""
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    if o1 * o2 < 0 and o3 * o4 < 0:
        return 0.0
    return min(dist_point_segment(a, c, d), dist_point_segment(b, c, d),
               dist_point_segment(c, a, b), dist_point_segment(d, a, b))


class Vehicule:
    def __init__(self, chemin, prim):
        self.chemin, self.prim = chemin, prim
        self.nom = prim.GetName()
        self.chemin_route = []          # points de passage (np 2D)
        self.indice = 0                 # segment en cours
        self.v = 0.0
        self.bloque = 0.0
        self.but = None
        self.attend = None              # indice du vehicule attendu (anti-interblocage)
        self.recul = 0.0                # metres restant a faire en marche arriere
        self.kappa_recul = 0.0

    def segment(self, c=None, th=None):
        """Axe avant-arriere de la capsule (deux points) pour la pose (c, th)."""
        c = self.c if c is None else c
        th = self.th if th is None else th
        u = np.array([math.cos(th), math.sin(th)]) * self.demi_axe
        return c - u, c + u


class TraficVehicules(BehaviorScript):

    # ------------------------------------------------------------------ cycle de vie
    def on_init(self):
        self.vehicules = []
        self.actif = False

    def on_play(self):
        try:
            self.preparer()
            self.actif = True
            carb.log_warn(f"[trafic] Play : {len(self.vehicules)} vehicule(s) en circulation aleatoire")
        except Exception as e:
            self.actif = False
            carb.log_error(f"[trafic] initialisation impossible : {e}")

    def on_stop(self):
        self.actif = False
        if getattr(self, "f_verite", None):
            self.f_verite.close()
            self.f_verite = None
        for v in self.vehicules:          # retour a la place d'origine
            v.op_t.Set(v.t_origine)
            v.op_r.Set(v.r_origine)
        self.vehicules = []

    def on_destroy(self):
        self.on_stop()

    # ------------------------------------------------------------------ parametres
    def param(self, nom):
        a = self.prim.GetAttribute(nom)
        val = a.Get() if a and a.IsValid() and a.HasAuthoredValue() else None
        if val is None:
            return DEFAUTS[nom]
        if isinstance(DEFAUTS[nom], list):
            return [x if isinstance(x, str) else float(x) for x in val]
        return type(DEFAUTS[nom])(val)

    # ------------------------------------------------------------------ preparation
    def preparer(self):
        stage = self.stage
        graine = int(self.param("trafic:graine"))
        self.rng = random.Random(graine if graine else None)
        bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])

        # terrain : zone demandee, recoupee par le sol s'il est mesurable
        x0, x1, y0, y1 = self.param("trafic:zone")
        sol = stage.GetPrimAtPath(self.param("trafic:sol"))
        if sol and sol.IsValid():
            r = bc.ComputeWorldBound(sol).ComputeAlignedRange()
            if not r.IsEmpty() and r.GetSize()[0] < 1e6:
                x0, x1 = max(x0, r.GetMin()[0]), min(x1, r.GetMax()[0])
                y0, y1 = max(y0, r.GetMin()[1]), min(y1, r.GetMax()[1])
        self.zone = (x0, x1, y0, y1)

        self.pelle_c = np.array(self.param("trafic:pelle_centre"), float)
        self.pelle_r = self.param("trafic:pelle_rayon")
        self.obstacles = []                                 # cercles (centre, rayon)
        for chemin in self.param("trafic:obstacles"):
            p = stage.GetPrimAtPath(chemin)
            if p and p.IsValid():
                r = bc.ComputeWorldBound(p).ComputeAlignedRange()
                if not r.IsEmpty():
                    mn, mx = np.array(r.GetMin())[:2], np.array(r.GetMax())[:2]
                    self.obstacles.append(((mn + mx) / 2, float(np.linalg.norm(mx - mn) / 2)))

        self.vehicules = []
        for chemin in self.param("trafic:vehicules"):
            p = stage.GetPrimAtPath(chemin)
            if not (p and p.IsValid()):
                carb.log_warn(f"[trafic] {chemin} introuvable")
                continue
            self.vehicules.append(self.mesurer(p, chemin, bc))

        self.ouvriers = self.trouver_ouvriers(stage)
        self.personnages = None                             # objets omni.anim.graph (runtime)
        self.couts = self.couts_ouvriers(stage)
        for v in self.vehicules:
            v.grille = self.grille_libre(v)
        for i, v in enumerate(self.vehicules):
            self.nouvelle_destination(i)
        self.ouvrir_verite()

    def mesurer(self, p, chemin, bc):
        """Taille, avant/arriere et pivot du vehicule, mesures sur la scene."""
        v = Vehicule(chemin, p)
        x = UsdGeom.Xformable(p)
        ops = {op.GetOpName(): op for op in x.GetOrderedXformOps()}
        v.op_t = ops.get("xformOp:translate") or x.AddTranslateOp()
        v.op_r = ops.get("xformOp:rotateXYZ") or x.AddRotateXYZOp()
        v.t_origine, v.r_origine = v.op_t.Get(), v.op_r.Get()
        if v.r_origine is None:
            v.r_origine = Gf.Vec3f(0, 0, 0)

        boite = bc.ComputeWorldBound(p).ComputeAlignedRange()
        mn, mx = np.array(boite.GetMin()), np.array(boite.GetMax())

        def centre(mot):
            """Centre moyen des enfants directs dont le nom contient `mot` (roues avant / arriere)."""
            cs = []
            for c in p.GetChildren():
                if mot in c.GetName().lower():
                    r = bc.ComputeWorldBound(c).ComputeAlignedRange()
                    if not r.IsEmpty():
                        cs.append((np.array(r.GetMin()) + np.array(r.GetMax()))[:2] / 2)
            return np.mean(cs, axis=0) if cs else None

        # axe = plus grande dimension de la boite ; sens = des roues arriere vers les roues avant
        f = np.array([1.0, 0.0]) if (mx - mn)[0] >= (mx - mn)[1] else np.array([0.0, 1.0])
        av, ar = centre("front"), centre("back")
        if av is not None and ar is not None and np.dot(av - ar, f) < 0:
            f = -f
        th = math.atan2(f[1], f[0])
        # longueur / largeur dans les axes du vehicule (boite alignee : vehicule pose a 0/90/180/270 deg)
        taille = (mx - mn)[:2]
        L, W = (taille[0], taille[1]) if abs(f[0]) >= abs(f[1]) else (taille[1], taille[0])
        v.longueur, v.largeur = float(L), float(W)
        v.hauteur = float(mx[2] - mn[2])
        v.rayon = v.largeur / 2
        v.demi_axe = max(v.longueur / 2 - v.rayon, 0.0)
        v.c = (mn + mx)[:2] / 2
        v.th = th
        psi0 = math.radians(float(v.r_origine[2]))
        v.alpha = th - psi0                                  # cap du vehicule = lacet du prim + alpha
        t0 = np.array(v.t_origine)
        d = v.c - t0[:2]
        cs, sn = math.cos(-psi0), math.sin(-psi0)
        v.pivot = np.array([cs * d[0] - sn * d[1], sn * d[0] + cs * d[1]])   # centre dans le repere du prim
        v.z = float(t0[2] - mn[2])                           # roues posees au sol (z = 0)
        v.r_braquage = max(5.0, 0.9 * v.longueur)
        carb.log_info(f"[trafic] {v.nom} : {v.longueur:.1f} x {v.largeur:.1f} m, cap {math.degrees(th):.0f} deg")
        return v

    # ------------------------------------------------------------------ ouvriers
    def trouver_ouvriers(self, stage):
        racine = stage.GetPrimAtPath("/World/Characters")
        if not (racine and racine.IsValid()):
            return []
        return [str(p.GetPath()) for p in Usd.PrimRange(racine)
                if "AnimationGraphAPI" in [str(s) for s in p.GetAppliedSchemas()]]

    def positions_ouvriers(self):
        if ag is None or not self.ouvriers:
            return []
        if self.personnages is None or any(c is None for c in self.personnages):
            try:
                self.personnages = [ag.get_character(c) for c in self.ouvriers]
            except Exception:
                self.personnages = None
                return []
        res, poses = [], []
        for c in self.personnages:
            if c is None:
                continue
            pos, rot = carb.Float3(0, 0, 0), carb.Float4(0, 0, 0, 0)
            c.get_world_transform(pos, rot)
            res.append(np.array([pos[0], pos[1]]))
            # cap (quaternion x, y, z, w) pour la verite terrain
            x, y, z, w = rot[0], rot[1], rot[2], rot[3]
            poses.append((pos[0], pos[1], pos[2], math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))
        self.poses_ouvriers = poses
        return res

    def couts_ouvriers(self, stage):
        """Segments des trajets des ouvriers (worker:route) : surcout dans le planificateur."""
        segs = []
        racine = stage.GetPrimAtPath("/World/Characters")
        if not (racine and racine.IsValid()):
            return segs
        for p in racine.GetChildren():
            a = p.GetAttribute("worker:route")
            if not (a and a.IsValid()):
                continue
            pts = []
            for ligne in a.Get() or []:
                m = ligne.split()
                if m and m[0] == "GoTo":
                    pts.append(np.array([float(m[1]), float(m[2])]))
            segs += [(pts[k], pts[(k + 1) % len(pts)]) for k in range(len(pts))] if len(pts) > 1 else []
        return segs

    # ------------------------------------------------------------------ grille / A*
    def grille_libre(self, v):
        """Cellules ou le CENTRE du vehicule peut aller, quel que soit son cap."""
        x0, x1, y0, y1 = self.zone
        h = self.param("trafic:cellule")
        nx, ny = int((x1 - x0) / h) + 1, int((y1 - y0) / h) + 1
        X, Y = np.meshgrid(x0 + h * np.arange(nx), y0 + h * np.arange(ny), indexing="ij")
        g = self.grille_geom = (x0, y0, h, nx, ny)
        r = v.longueur / 2 + 1.0
        libre = (X >= x0 + r) & (X <= x1 - r) & (Y >= y0 + r) & (Y <= y1 - r)
        libre &= np.hypot(X - self.pelle_c[0], Y - self.pelle_c[1]) > self.pelle_r + r
        for c, ro in self.obstacles:
            libre &= np.hypot(X - c[0], Y - c[1]) > ro + r
        cout = np.ones((nx, ny))
        P = np.stack([X, Y], -1).reshape(-1, 2)
        for a, b in self.couts:
            ab = b - a
            t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
            d = np.linalg.norm(P - (a + t[:, None] * ab), axis=1).reshape(nx, ny)
            cout += 8.0 * (d < 3.0 + v.largeur / 2)
        v.cout = cout
        return libre

    def cellule(self, p):
        x0, y0, h, nx, ny = self.grille_geom
        return (int(np.clip(round((p[0] - x0) / h), 0, nx - 1)), int(np.clip(round((p[1] - y0) / h), 0, ny - 1)))

    def point(self, ij):
        x0, y0, h, _, _ = self.grille_geom
        return np.array([x0 + h * ij[0], y0 + h * ij[1]])

    def libre_dyn(self, i):
        """Grille du vehicule i avec les AUTRES vehicules comme obstacles (a leur position actuelle)."""
        v = self.vehicules[i]
        libre = v.grille.copy()
        x0, y0, h, nx, ny = self.grille_geom
        X, Y = np.meshgrid(x0 + h * np.arange(nx), y0 + h * np.arange(ny), indexing="ij")
        for j, w in enumerate(self.vehicules):
            if j != i:
                libre &= np.hypot(X - w.c[0], Y - w.c[1]) > w.longueur / 2 + v.longueur / 2 + 1.5
        return libre

    def astar(self, libre, cout, depart, arrivee, sortie=0.0):
        """A* 8-voisins ; `sortie` (cellules) : rayon autour du depart ou les cellules occupees sont permises."""
        nx, ny = libre.shape
        s, g = self.cellule(depart), self.cellule(arrivee)
        if not libre[g]:
            return None
        ouvert = [(0.0, s)]
        g_cout = {s: 0.0}
        parent = {}
        voisins = [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
        while ouvert:
            _, c = heapq.heappop(ouvert)
            if c == g:
                chemin = [c]
                while c in parent:
                    c = parent[c]
                    chemin.append(c)
                return [self.point(k) for k in reversed(chemin)]
            for dx, dy, l in voisins:
                n = (c[0] + dx, c[1] + dy)
                if not (0 <= n[0] < nx and 0 <= n[1] < ny):
                    continue
                penal = 1.0
                if not libre[n]:
                    # vehicule un peu entre dans une zone gonflee : il a le droit d'en SORTIR (cher)
                    if math.hypot(n[0] - s[0], n[1] - s[1]) > sortie:
                        continue
                    penal = 10.0
                gc = g_cout[c] + l * cout[n] * penal
                if gc < g_cout.get(n, 1e18):
                    g_cout[n] = gc
                    parent[n] = c
                    heapq.heappush(ouvert, (gc + math.hypot(n[0] - g[0], n[1] - g[1]), n))
        return None

    def visible(self, libre, a, b):
        n = int(np.linalg.norm(b - a) / (0.5 * self.grille_geom[2])) + 1
        return all(libre[self.cellule(a + (b - a) * k / n)] for k in range(n + 1))

    def lisser(self, libre, pts):
        """Raccourcis en ligne droite tant que la ligne reste libre."""
        res, k = [pts[0]], 0
        while k < len(pts) - 1:
            j = len(pts) - 1
            while j > k + 1 and not self.visible(libre, pts[k], pts[j]):
                j -= 1
            res.append(pts[j])
            k = j
        return res

    def nouvelle_destination(self, i):
        v = self.vehicules[i]
        libre = self.libre_dyn(i)
        x0, x1, y0, y1 = self.zone
        avant = np.array([math.cos(v.th), math.sin(v.th)])
        for essai in range(80):
            b = np.array([self.rng.uniform(x0, x1), self.rng.uniform(y0, y1)])
            if not libre[self.cellule(b)] or np.linalg.norm(b - v.c) < 20.0:
                continue
            # de preference devant (le vehicule ne tourne pas sur place)
            if essai < 50 and np.dot(b - v.c, avant) < 0:
                continue
            if any(w.but is not None and np.linalg.norm(b - w.but) < (v.longueur + w.longueur) / 2 + 6
                   for j, w in enumerate(self.vehicules) if j != i):
                continue
            pts = self.astar(libre, v.cout, v.c, b, sortie=(v.longueur / 2 + 4.0) / self.grille_geom[2])
            if pts is None or len(pts) < 2:
                continue
            pts = self.lisser(libre, pts)
            pts[0] = v.c.copy()
            v.chemin_route, v.indice, v.but, v.bloque = pts, 0, b, 0.0
            return True
        v.chemin_route, v.but = [], None                     # rien trouve : on reessaie plus tard
        return False

    # ------------------------------------------------------------------ suivi de chemin
    def avancer_chemin(self, v, dist):
        """Point situe a `dist` m plus loin sur le chemin (depuis la projection du vehicule)."""
        pts, k = v.chemin_route, v.indice
        p = v.c.copy()
        if k < len(pts) - 1:
            a, b = pts[k], pts[k + 1]
            ab = b - a
            t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
            p = a + t * ab
        while k < len(pts) - 1:
            seg = np.linalg.norm(pts[k + 1] - p)
            if seg >= dist:
                return p + (pts[k + 1] - p) * (dist / max(seg, 1e-9))
            dist -= seg
            p = pts[k + 1].copy()
            k += 1
        return pts[-1].copy()

    def predire(self, v, horizon, pas):
        """Poses futures (centre, cap) a vitesse constante le long du chemin (pour la priorite)."""
        res = []
        if not v.chemin_route:
            return [(v.c, v.th)] * int(horizon / pas)
        vit = max(v.v, 0.5)
        prec = v.c
        for k in range(1, int(horizon / pas) + 1):
            p = self.avancer_chemin(v, vit * k * pas)
            th = math.atan2(p[1] - prec[1], p[0] - prec[0]) if np.linalg.norm(p - prec) > 1e-3 else v.th
            res.append((p, th))
            prec = p
        return res

    # ------------------------------------------------------------------ distances
    def dist_vehicules(self, v, c, th, w):
        a, b = v.segment(c, th)
        e, f = w.segment()
        return dist_segments(a, b, e, f) - v.rayon - w.rayon

    def pose_autorisee(self, i, c, th, ouvriers):
        """REGLE ABSOLUE : la nouvelle pose ne touche ni vehicule, ni ouvrier, ni pelle, ni obstacle."""
        v = self.vehicules[i]
        dmin = self.param("trafic:distance_min")
        for j, w in enumerate(self.vehicules):
            if j != i and self.dist_vehicules(v, c, th, w) < dmin:
                return False
        a, b = v.segment(c, th)
        for o in ouvriers:
            if dist_point_segment(o, a, b) - v.rayon < self.param("trafic:distance_ouvrier"):
                return False
        if dist_point_segment(self.pelle_c, a, b) - v.rayon < self.pelle_r:
            return False
        for oc, ro in self.obstacles:
            if dist_point_segment(oc, a, b) - v.rayon < ro + 0.5:
                return False
        return True

    # ------------------------------------------------------------------ boucle
    def on_update(self, current_time, delta_time):
        if not self.actif or not self.vehicules:
            return
        dt = float(min(max(delta_time, 0.0), 0.1))
        if dt <= 0:
            return
        ouvriers = self.positions_ouvriers()
        vmax, acc, frein = self.param("trafic:vitesse_max"), self.param("trafic:acceleration"), self.param("trafic:freinage")
        alat, dsec = self.param("trafic:acc_laterale"), self.param("trafic:distance_securite")
        predictions = [self.predire(w, 4.0, 0.25) for w in self.vehicules]

        for i, v in enumerate(self.vehicules):
            if v.recul > 0:
                self.marche_arriere(i, dt, ouvriers)
                continue
            if not v.chemin_route:                    # aucun chemin trouve : on reessaie chaque seconde
                v.bloque += dt
                if v.bloque > self.param("trafic:temps_blocage"):
                    self.debut_recul(i, ouvriers)          # coince : marche arriere puis nouveau chemin
                elif v.bloque % 1.0 < dt:
                    self.nouvelle_destination(i)      # (en cas d'echec, bloque continue de monter)
                continue
            # avancement sur le chemin
            while v.indice < len(v.chemin_route) - 1 and \
                    np.linalg.norm(v.chemin_route[v.indice + 1] - v.c) < 2.0:
                v.indice += 1
            reste = np.linalg.norm(v.chemin_route[-1] - v.c)
            if v.indice >= len(v.chemin_route) - 1 or reste < 2.0:
                if v.v < 0.3:
                    self.nouvelle_destination(i)
                v_cible = 0.0
            else:
                v_cible = vmax

            # direction : pure pursuit, courbure limitee par le rayon de braquage
            ld = max(4.0, 1.5 * v.v)
            cible = self.avancer_chemin(v, ld)
            err = math.atan2(cible[1] - v.c[1], cible[0] - v.c[0]) - v.th
            err = (err + math.pi) % (2 * math.pi) - math.pi
            kappa = float(np.clip(2 * math.sin(err) / ld, -1 / v.r_braquage, 1 / v.r_braquage))
            if abs(kappa) > 1e-4:
                v_cible = min(v_cible, math.sqrt(alat / abs(kappa)))
            if abs(err) > math.radians(60):
                v_cible = min(v_cible, 1.5)                  # gros virage : au pas
            v_cible = min(v_cible, math.sqrt(2 * frein * 0.7 * max(reste - 1.0, 0.0)))

            # qui attend qui ? (frame precedente) : si j m'attend et que je suis prioritaire, je l'ignore
            # dans les regles d'anticipation (sinon interblocage A attend B / B attend A).
            # La REGLE ABSOLUE (distance_min) s'applique toujours, elle.
            def ignore(j):
                w = self.vehicules[j]
                return w.attend == i and self.prioritaire(i, j)
            attend = None

            # freinage anticipe : la zone devant (distance de freinage) doit etre libre
            d_frein = v.v ** 2 / (2 * frein) + dsec
            pas = 1.0
            for k in range(1, int(d_frein / pas) + 2):
                p = self.avancer_chemin(v, k * pas)
                q = self.avancer_chemin(v, k * pas + 0.5)
                th = math.atan2(q[1] - p[1], q[0] - p[0]) if np.linalg.norm(q - p) > 1e-3 else v.th
                a, b = v.segment(p, th)
                gene = [j for j, w in enumerate(self.vehicules)
                        if j != i and not ignore(j) and self.dist_vehicules(v, p, th, w) < dsec]
                if gene:
                    attend = gene[0]
                if gene or any(dist_point_segment(o, a, b) - v.rayon < dsec + 1.0 for o in ouvriers):
                    v_cible = 0.0
                    break

            # priorite : trajectoires qui vont se croiser -> le non prioritaire attend
            # (sauf si le prioritaire est lui-meme arrete a m'attendre)
            if v_cible > 0:
                for j, w in enumerate(self.vehicules):
                    if j == i or not self.prioritaire(j, i) or w.attend == i:
                        continue
                    if any(self.dist_poses(v, pv, w, pw) < dsec
                           for pv, pw in zip(predictions[i], predictions[j])):
                        v_cible, attend = 0.0, j
                        break
            v.attend = attend

            # vitesse (acceleration / freinage limites)
            if v_cible > v.v:
                v.v = min(v_cible, v.v + acc * dt)
            else:
                v.v = max(v_cible, v.v - frein * dt)

            # integration (modele velo) + REGLE ABSOLUE
            th_n = v.th + v.v * kappa * dt
            c_n = v.c + v.v * dt * np.array([math.cos(th_n), math.sin(th_n)])
            if v.v > 0 and self.pose_autorisee(i, c_n, th_n, ouvriers):
                v.c, v.th = c_n, th_n
                v.bloque = 0.0 if v.v > 0.2 else v.bloque + dt
            else:
                v.v = 0.0
                v.bloque += dt
            if v.bloque > self.param("trafic:temps_blocage"):
                self.debut_recul(i, ouvriers)
            self.appliquer(v)
        self.ecrire_verite()

    # ------------------------------------------------------------------ verite terrain (dataset)
    def ouvrir_verite(self):
        self.f_verite, self.horloge = None, None
        nom = self.param("trafic:verite_terrain")
        if not nom:
            return
        import json, os
        self._json = json
        dossier = os.path.dirname(self.stage.GetRootLayer().realPath)
        chemin = nom if os.path.isabs(nom) else os.path.normpath(os.path.join(dossier, nom))
        os.makedirs(os.path.dirname(chemin), exist_ok=True)
        self.f_verite = open(chemin, "w")
        try:   # meme horloge que les messages ROS 2 (temps de simulation)
            from isaacsim.core.nodes.bindings import _isaacsim_core_nodes
            self.horloge = _isaacsim_core_nodes.acquire_interface()
        except Exception as e:
            carb.log_error(f"[trafic] horloge de simulation indisponible : {e}")
        self.poses_ouvriers = []
        self.n_lignes = 0
        carb.log_warn(f"[trafic] verite terrain -> {chemin}")

    def ecrire_verite(self):
        if not getattr(self, "f_verite", None) or self.horloge is None:
            return
        classes = self.param("trafic:classes")
        objets = []
        for k, v in enumerate(self.vehicules):
            objets.append({"nom": v.nom, "classe": classes[k] if k < len(classes) else "voiture",
                           "centre": [float(v.c[0]), float(v.c[1]), v.hauteur / 2],
                           "taille": [v.longueur, v.largeur, v.hauteur], "cap": float(v.th)})
        L, W, H = self.param("trafic:taille_personne")
        for k, (x, y, z, cap) in enumerate(self.poses_ouvriers):
            objets.append({"nom": f"ouvrier_{k + 1}", "classe": "personne",
                           "centre": [float(x), float(y), float(z) + H / 2],
                           "taille": [L, W, H], "cap": float(cap)})
        # "t" = temps monotone : c'est celui des messages ROS 2 (ReadSimulationTime, pas remis a 0 au Stop)
        self.f_verite.write(self._json.dumps({"t": self.horloge.get_sim_time_monotonic(),
                                              "t_play": self.horloge.get_sim_time(), "objets": objets}) + "\n")
        self.n_lignes += 1
        if self.n_lignes % 30 == 0:
            self.f_verite.flush()

    # ------------------------------------------------------------------ deblocage
    def debut_recul(self, i, ouvriers):
        """Bloque trop longtemps (face-a-face) : marche arriere en braquant du cote qui s'eloigne
        des autres, puis nouvelle destination. Si reculer est impossible : nouvelle destination directe."""
        v = self.vehicules[i]
        v.bloque = 0.0
        meilleur, k_best = -1e9, None
        for k in (1 / v.r_braquage, 0.0, -1 / v.r_braquage):
            c, th, ok = v.c.copy(), v.th, True
            for _ in range(10):                      # essai : 5 m en arriere par pas de 0.5 m
                th -= 0.5 * k
                c = c - 0.5 * np.array([math.cos(th), math.sin(th)])
                if not self.pose_autorisee(i, c, th, ouvriers):
                    ok = False
                    break
            if not ok:
                continue
            d = min([self.dist_vehicules(v, c, th, w) for j, w in enumerate(self.vehicules) if j != i] or [1e9])
            if d > meilleur:
                meilleur, k_best = d, k
        if k_best is None:
            self.nouvelle_destination(i)
            return
        v.recul, v.kappa_recul, v.v = 6.0 + self.rng.uniform(0, 4), k_best, 0.0
        v.chemin_route = []

    def marche_arriere(self, i, dt, ouvriers):
        v = self.vehicules[i]
        vr = 1.0                                     # m/s en marche arriere
        th_n = v.th - vr * dt * v.kappa_recul
        c_n = v.c - vr * dt * np.array([math.cos(th_n), math.sin(th_n)])
        if self.pose_autorisee(i, c_n, th_n, ouvriers):
            v.c, v.th = c_n, th_n
            v.recul -= vr * dt
            self.appliquer(v)
        else:
            v.recul = 0.0
        if v.recul <= 0:
            v.recul = 0.0
            self.nouvelle_destination(i)

    def prioritaire(self, j, i):
        """j passe avant i ? Celui qui attend depuis le plus longtemps passe ; sinon le plus petit numero."""
        bj, bi = self.vehicules[j].bloque, self.vehicules[i].bloque
        if abs(bj - bi) > 2.0:
            return bj > bi
        return j < i

    def dist_poses(self, v, pv, w, pw):
        a, b = v.segment(pv[0], pv[1])
        e, f = w.segment(pw[0], pw[1])
        return dist_segments(a, b, e, f) - v.rayon - w.rayon

    def appliquer(self, v):
        psi = v.th - v.alpha
        cs, sn = math.cos(psi), math.sin(psi)
        o = np.array([cs * v.pivot[0] - sn * v.pivot[1], sn * v.pivot[0] + cs * v.pivot[1]])
        t = v.c - o
        v.op_t.Set(Gf.Vec3d(float(t[0]), float(t[1]), v.z))
        r = v.r_origine
        v.op_r.Set(type(r)(float(r[0]), float(r[1]), math.degrees(psi)))
