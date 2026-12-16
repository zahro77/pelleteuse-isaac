"""
Modele d'une camera fisheye calibree (paquet calibration) : projection et retro-projection.

  intrinseque : modele de Mei (cv2.omnidir), config/intrinseque/<camera>_omnidir.yaml
  extrinseque : pose du repere optique dans upper_carriage, config/extrinseque/<camera>.yaml

  projeter(p_uc)      points du repere upper_carriage -> pixels (u, v) + masque "dans le champ"
  rayon(u, v)         pixel -> direction du rayon (repere upper_carriage) : la camera ne mesure pas la
                      distance, un pixel donne seulement une DEMI-DROITE
"""
import math
import os

import cv2
import numpy as np
import yaml


def quat_vers_matrice(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class CameraFisheye:

    def __init__(self, camera, dossier="", angle_max_deg=100.0, largeur=960, hauteur=600):
        if not dossier:
            from ament_index_python.packages import get_package_share_directory
            dossier = os.path.join(get_package_share_directory("calibration"), "config")
        fs = cv2.FileStorage(os.path.join(dossier, "intrinseque", f"{camera}_omnidir.yaml"), cv2.FILE_STORAGE_READ)
        self.K, self.xi = fs.getNode("K").mat(), float(fs.getNode("xi").mat()[0, 0])
        self.D = fs.getNode("D").mat().ravel()
        fs.release()
        ext = yaml.safe_load(open(os.path.join(dossier, "extrinseque", f"{camera}.yaml")))
        self.R_uc_cam = quat_vers_matrice(*ext["rotation_xyzw"])        # upper_carriage <- camera
        self.t_uc_cam = np.array(ext["translation"], float)              # centre optique dans upper_carriage
        self.angle_max = math.radians(angle_max_deg)
        self.largeur, self.hauteur = largeur, hauteur

    # ------------------------------------------------------------------ projection
    def projeter(self, p_uc):
        p = (np.asarray(p_uc, float) - self.t_uc_cam) @ self.R_uc_cam      # repere camera
        n = np.linalg.norm(p, axis=1)
        r = p / np.maximum(n, 1e-9)[:, None]
        x, y, z = r[:, 0], r[:, 1], r[:, 2]
        d = z + self.xi
        k1, k2, p1, p2 = self.D
        with np.errstate(divide="ignore", invalid="ignore"):
            mx, my = x / d, y / d
            r2 = mx * mx + my * my
            rad = 1 + k1 * r2 + k2 * r2 * r2
            xd = mx * rad + 2 * p1 * mx * my + p2 * (r2 + 2 * mx * mx)
            yd = my * rad + p1 * (r2 + 2 * my * my) + 2 * p2 * mx * my
            u = self.K[0, 0] * xd + self.K[0, 1] * yd + self.K[0, 2]
            v = self.K[1, 1] * yd + self.K[1, 2]
        ok = (np.arccos(np.clip(z, -1, 1)) <= self.angle_max) & (d > 1e-6) & np.isfinite(u) & np.isfinite(v) \
            & (u >= 0) & (u < self.largeur) & (v >= 0) & (v < self.hauteur)
        return u, v, ok

    # ------------------------------------------------------------------ retro-projection
    def rayon(self, u, v):
        """Pixel -> direction unitaire du rayon, repere upper_carriage (inverse exact du modele de Mei)."""
        yd = (v - self.K[1, 2]) / self.K[1, 1]
        xd = (u - self.K[0, 2] - self.K[0, 1] * yd) / self.K[0, 0]
        k1, k2, p1, p2 = self.D
        mx, my = xd, yd
        for _ in range(20):                                   # distorsion inverse (point fixe)
            r2 = mx * mx + my * my
            rad = 1 + k1 * r2 + k2 * r2 * r2
            dx = 2 * p1 * mx * my + p2 * (r2 + 2 * mx * mx)
            dy = p1 * (r2 + 2 * my * my) + 2 * p2 * mx * my
            mx, my = (xd - dx) / rad, (yd - dy) / rad
        r2 = mx * mx + my * my
        f = (self.xi + math.sqrt(max(1 + (1 - self.xi ** 2) * r2, 0.0))) / (r2 + 1)
        d_cam = np.array([f * mx, f * my, f - self.xi])
        d = self.R_uc_cam @ (d_cam / np.linalg.norm(d_cam))
        return d
