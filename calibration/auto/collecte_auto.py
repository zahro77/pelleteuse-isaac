#!/usr/bin/env python3
"""
Collecte automatique des images de calibration (cote ROS2).

A lancer AVANT d'appuyer sur Play dans Isaac. Travaille avec charuco_mover.py :
  - lit le planning ecrit par Isaac dans etat.json ;
  - phase "test" : mesure le grain et la detection ChArUco pour chaque reglage de
    rendu essaye, choisit le meilleur et l'ecrit dans rendu_choisi.json ;
  - phase "collecte" : pour chaque pose, garde la premiere image (apres stabilisation)
    ou la cible est detectee, dans ../images_auto/<camera>/img_<k>.png.
Synchro sans horloge : Isaac ecrit courant.json a chaque deplacement de la cible ; on ne
garde que les images de la camera visee recues apres ce signal + DELAI (temps des images).

Usage :  source /opt/ros/humble/setup.bash && python3 collecte_auto.py
"""
import csv
import json
import os

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

ICI = os.path.dirname(os.path.abspath(__file__))
ETAT = os.path.join(ICI, "etat.json")
CHOIX = os.path.join(ICI, "rendu_choisi.json")
COURANT = os.path.join(ICI, "courant.json")
import sys
# dossier de sortie : 1er argument (ex. images_bords), images_auto par defaut
SORTIE = os.path.join(ICI, "..", sys.argv[1] if len(sys.argv) > 1 else "images_auto")
CAMERAS = ["avant_gauche", "avant_droite", "arriere_gauche", "arriere_droite"]

DELAI = 0.15              # s (temps des images) a ignorer apres chaque deplacement
COINS_MIN = 6             # coins ChArUco minimum pour garder une image

# cible de la collecte auto (cible_7x5_4x4.png sur une plaque de 4,9 x 3,5 m dans Isaac)
DICO = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
CIBLE = cv2.aruco.CharucoBoard_create(7, 5, 0.70, 0.525, DICO)
PARAMS = cv2.aruco.DetectorParameters_create()     # plus tolerant au grain du rendu
PARAMS.adaptiveThreshWinSizeMin = 5
PARAMS.adaptiveThreshWinSizeMax = 45
PARAMS.adaptiveThreshWinSizeStep = 4
PARAMS.minMarkerPerimeterRate = 0.01
PARAMS.polygonalApproxAccuracyRate = 0.08
PARAMS.perspectiveRemovePixelPerCell = 8
PARAMS.maxErroneousBitsInBorderRate = 0.6


def detecter(gris):
    coins, ids, _ = cv2.aruco.detectMarkers(gris, DICO, parameters=PARAMS)
    if ids is None or len(ids) == 0:
        return 0, 0
    n, _, _ = cv2.aruco.interpolateCornersCharuco(coins, ids, gris, CIBLE)
    return len(ids), int(n or 0)


def grain(gris):
    """Ecart-type du bruit fin sur une zone de sol (en bas a gauche de l'image)."""
    h, w = gris.shape
    z = gris[int(h * 0.70):int(h * 0.85), int(w * 0.03):int(w * 0.30)].astype(np.float32)
    return float(np.std(z - cv2.blur(z, (5, 5))))


class Collecte(Node):
    def __init__(self):
        super().__init__("collecte_calibration")
        self.bridge = CvBridge()
        self.etat, self.etat_mtime = None, 0
        self.mesures_test = {}            # phase -> liste (marqueurs, coins, grain)
        self.choix_ecrit = False
        self.faites = set()               # poses deja enregistrees
        self.vues = {}                    # pose -> meilleur echec (pour diagnostic)
        self.compte = {}
        for c in CAMERAS:
            os.makedirs(os.path.join(SORTIE, c), exist_ok=True)
            self.compte[c] = len(os.listdir(os.path.join(SORTIE, c)))   # reprise en cours de collecte
            self.faites |= {int(f[4:7]) for f in os.listdir(os.path.join(SORTIE, c)) if f.startswith("img_")}
        self.journal = open(os.path.join(SORTIE, "journal.csv"), "a", newline="")
        self.csv = csv.writer(self.journal)
        for c in CAMERAS:
            self.create_subscription(Image, f"/excavator/cameras/{c}/image_raw",
                                     lambda msg, c=c: self.recevoir(c, msg), qos_profile_sensor_data)
        self.courant, self.courant_mtime, self.ref = None, 0, None
        self.create_timer(0.5, self.relire_etat)
        self.create_timer(0.02, self.relire_courant)
        self.get_logger().info("En attente du Play dans Isaac (etat.json)...")

    def relire_etat(self):
        if not os.path.exists(ETAT):
            return
        m = os.path.getmtime(ETAT)
        if m == self.etat_mtime:
            return
        try:
            with open(ETAT) as f:
                etat = json.load(f)
        except (json.JSONDecodeError, OSError):
            return
        ancienne = self.etat["phase"] if self.etat else None
        self.etat, self.etat_mtime = etat, m
        if etat["phase"] != ancienne:
            self.get_logger().info(f"Isaac : phase '{etat['phase']}'")
            if etat["phase"] == "test":
                self.mesures_test, self.choix_ecrit = {}, False
                self.get_logger().info(f"rendu actuel : {etat.get('rendu_actuel')}")
            if etat["phase"] == "fini":
                self.bilan()

    def relire_courant(self):
        if not os.path.exists(COURANT):
            return
        m = os.path.getmtime(COURANT)
        if m == self.courant_mtime:
            return
        try:
            with open(COURANT) as f:
                c = json.load(f)
        except (json.JSONDecodeError, OSError):
            return
        self.finaliser()
        self.courant_mtime, self.courant, self.ref = m, c, None
        if c["phase"] == "attente" and not self.choix_ecrit:
            self.choisir_rendu()
        if c["phase"] == "fini" and self.etat:
            self.relire_etat()

    def recevoir(self, camera, msg):
        c = self.courant
        if c and not self.etat:
            self.relire_etat()
        if not c or not self.etat or camera != c["camera"] or c["phase"] not in ("test", "collecte"):
            return
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.ref is None:                  # premiere image apres le deplacement
            self.ref = t
            return
        if t < self.ref + DELAI:
            return
        if c["phase"] == "collecte" and self.etat["phase"] != "collecte":
            self.relire_etat()
        if c["phase"] == "test":
            self.mesurer_test(c["k"], msg)
        else:
            self.collecter(camera, c["k"], t, msg)

    # ---------- test du rendu ----------
    def mesurer_test(self, phase, msg):
        img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mk, nc = detecter(gris)
        self.mesures_test.setdefault(phase, []).append((mk, nc, grain(gris)))
        if len(self.mesures_test[phase]) == 1:
            cv2.imwrite(os.path.join(SORTIE, f"test_rendu_{phase}.png"), img)

    def choisir_rendu(self):
        scores = {}
        if not self.mesures_test:
            self.get_logger().warn("test du rendu : aucune image mesuree, reglages actuels gardes")
        for ph, l in sorted(self.mesures_test.items()):
            mk = np.mean([x[0] for x in l]); nc = np.mean([x[1] for x in l]); g = np.mean([x[2] for x in l])
            scores[ph] = (nc, -g)
            self.get_logger().info(f"  rendu {ph} : {mk:4.1f} marqueurs, {nc:4.1f} coins, grain {g:5.1f}")
        meilleur = max(scores, key=lambda p: scores[p]) if scores else 0
        with open(CHOIX, "w") as f:
            json.dump({"phase": meilleur, "scores": {str(k): v for k, v in scores.items()}}, f)
        self.choix_ecrit = True
        self.get_logger().info(f"=> rendu retenu : {meilleur}")

    # ---------- collecte ----------
    def collecter(self, camera, k, t, msg):
        """Garde la MEILLEURE image de la pose (le plus de coins) ; enregistree au changement de pose."""
        poses = self.etat["poses"]
        if k < 0 or k >= len(poses) or k in self.faites:
            return
        img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        mk, nc = detecter(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        if k not in self.vues or (nc, mk) > self.vues[k][1::-1]:
            self.vues[k] = (mk, nc, img, t, camera)

    def finaliser(self):
        """Enregistre la meilleure image de la pose qui vient de se terminer."""
        c = self.courant
        if not c or c["phase"] != "collecte" or c["k"] not in self.vues or c["k"] in self.faites:
            return
        k = c["k"]
        mk, nc, img, t, camera = self.vues[k]
        poses = self.etat["poses"]
        p = poses[k]
        if nc >= COINS_MIN:
            chemin = os.path.join(SORTIE, camera, f"img_{k:03d}.png")
            cv2.imwrite(chemin, img)
            self.faites.add(k)
            self.compte[camera] += 1
            self.csv.writerow([k, camera, f"{t:.3f}", p["az"], p["el"], p["dist"], p["tilt_x"], p["tilt_y"], mk, nc, "ok"])
            self.journal.flush()
            self.get_logger().info(f"[{k:3d}/{len(poses)}] {camera:15s} az {p['az']:6.1f} el {p['el']:6.1f} "
                                   f"-> {nc:2d} coins  (total {camera} : {self.compte[camera]})")

    def bilan(self):
        poses = self.etat["poses"]
        rates = os.path.join(SORTIE, "rates")
        os.makedirs(rates, exist_ok=True)
        for k, (mk, nc, img, _, _) in self.vues.items():
            if k not in self.faites:
                p = poses[k]
                cv2.imwrite(os.path.join(rates, f"{p['camera']}_img_{k:03d}.png"), img)
                self.csv.writerow([k, p["camera"], "", p["az"], p["el"], p["dist"], p["tilt_x"], p["tilt_y"], mk, nc, "rate"])
        self.journal.flush()
        self.get_logger().info("=== BILAN ===")
        for c in CAMERAS:
            total = sum(1 for p in poses if p["camera"] == c)
            self.get_logger().info(f"  {c:15s} : {self.compte[c]:3d} / {total} images gardees")


def main():
    rclpy.init()
    n = Collecte()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.journal.close()
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
