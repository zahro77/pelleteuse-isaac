"""
Classification des obstacles par leur FORME (taille de l'enveloppe convexe) : petit reseau de neurones.

Le lidar ne voit qu'une FACE de l'objet (ou deux s'il voit un coin) : la longueur et la largeur
"vraies" dependent de la pose de l'objet et sont inconnues. On decrit donc l'amas DU POINT DE VUE
DU LIDAR (axe u = rayon lidar -> centre de l'amas, axe v = perpendiculaire, horizontal) :
  hauteur, largeur vue (etendue sur v : la face vue), profondeur (etendue sur u : ~0 si une seule
  face, grande si on voit un coin), surface de l'enveloppe convexe au sol, bas et haut de l'amas
  (z, repere upper_carriage), distance horizontale au lidar, log du nombre de voxels,
  elancement de la face (hauteur / largeur vue), remplissage de la face (voxels / surface de la face :
  pleine pour un vehicule ou une personne, trouee pour un arbre).
La distance et le nombre de voxels disent au reseau "cet objet est loin / vu en partie".

Le reseau (MLP 10 -> 64 -> 64 -> classes) est entraine par src/lidar/ia/entrainer_formes.py
et sauve en .npz : l'inference est faite ici en numpy (pas besoin de torch dans le noeud).
"""
import numpy as np
from scipy.spatial import ConvexHull, QhullError

NOMS_CARAC = ["hauteur", "largeur_vue", "profondeur", "surface", "z_bas", "z_haut",
              "distance", "log_voxels", "elancement_face", "remplissage_face"]


VOXEL = 0.2                                              # m, voxel de detection_obstacles


def surface_enveloppe(xy):
    if len(xy) < 3:
        return 0.0
    try:
        return float(ConvexHull(xy).volume)              # en 2D, "volume" = aire
    except QhullError:                                   # points alignes
        return 0.0


def caracteristiques(c, capteur):
    """c : points (voxels) d'un obstacle, repere upper_carriage. capteur : position du lidar (x, y, z)."""
    lo, hi = c.min(0), c.max(0)
    rel = c[:, :2] - capteur[:2]
    centre = rel.mean(0)
    dist = float(np.hypot(*centre))
    u = centre / max(dist, 1e-6)                         # direction du rayon lidar -> objet
    v = np.array([-u[1], u[0]])
    pu, pv = rel @ u, rel @ v
    hauteur = float(hi[2] - lo[2])
    largeur_vue = float(pv.max() - pv.min())
    profondeur = float(pu.max() - pu.min())
    face = (hauteur + VOXEL) * (largeur_vue + VOXEL)
    return np.array([
        hauteur, largeur_vue, profondeur, surface_enveloppe(c[:, :2]), lo[2], hi[2],
        dist, float(np.log1p(len(c))),
        hauteur / (largeur_vue + VOXEL),
        min(len(c) * VOXEL ** 2 / face, 3.0),
    ], np.float32)


class ClassifieurFormes:
    """MLP charge depuis le .npz de entrainer_formes.py."""

    def __init__(self, chemin):
        d = np.load(chemin, allow_pickle=False)
        self.classes = [str(c) for c in d["classes"]]
        self.moy, self.ect = d["moyenne"], d["ecart"]
        self.couches = [(d[f"W{i}"], d[f"b{i}"]) for i in range(int(d["n_couches"]))]

    def predire(self, X):
        """X : (n, 10) -> (indices des classes, probabilites (n, classes))."""
        if len(X) == 0:
            return np.zeros(0, int), np.zeros((0, len(self.classes)))
        h = (np.asarray(X, np.float32) - self.moy) / self.ect
        for i, (W, b) in enumerate(self.couches):
            h = h @ W.T + b
            if i < len(self.couches) - 1:
                h = np.maximum(h, 0)
        h = np.exp(h - h.max(1, keepdims=True))
        p = h / h.sum(1, keepdims=True)
        return p.argmax(1), p
