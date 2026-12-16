#!/usr/bin/env python3
"""
Noeud enregistrement_dataset_camera : fabrique un dataset YOLO ETIQUETE AUTOMATIQUEMENT a partir
de la camera avant gauche (fisheye brute) et de la verite terrain de la simulation.

Verite terrain : le script Isaac vehicules/trafic.py ecrit a chaque image la boite 3D exacte de chaque
vehicule et de chaque ouvrier (repere monde, temps de simulation) dans dataset/verite_terrain.jsonl.
Pour chaque image enregistree :
  1. verite terrain au MEME temps de simulation que l'image (interpolee entre deux images Isaac) ;
  2. chaque boite 3D est echantillonnee sur ses faces tournees vers la camera, puis passee dans le repere
     de la camera (TF monde -> upper_carriage a l'instant de l'image, puis extrinseque de la camera)
     et projetee avec la calibration intrinseque (modele de Mei) : le fisheye courbe les aretes, on ne
     peut pas se contenter des 8 coins ;
  3. OBJETS CACHES : tampons de profondeur (cellules de 4 px) de tous les objets de la scene :
     vehicules, ouvriers, pieces de la pelle (bras, chenilles : config/pelle.yaml + TF) et obstacles
     fixes (config/obstacles_scene.yaml). Un echantillon est visible si aucune AUTRE boite n'est devant ;
     la boite 2D ecrite est celle de la PARTIE VISIBLE de l'objet ;
  4. l'objet est etiquete s'il est assez visible (fraction visible >= visible_min, ou grand a l'ecran)
     et assez grand (hauteur >= hauteur_min_px) ; sinon il est note "ignore" dans meta/.
Le bras de la pelle n'est PAS une classe : il sert seulement a cacher ce qui est derriere lui.

Sorties (format YOLO / Ultralytics) dans <dossier_sortie> :
  images/000123.jpg      image fisheye brute 960x600
  labels/000123.txt      une ligne par objet : classe cx cy l h   (normalises 0..1)
                         classes : 0 personne, 1 voiture, 2 engin
  meta/000123.json       temps, tous les objets (nom, distance, fraction visible, boite, garde ou non)
  classes.json
Verification en direct : /excavator/cameras/<camera>/dataset/verif (boites vertes = etiquetees,
grises = ignorees).

  ros2 run vue_360 enregistrement_dataset_camera.py --ros-args -p dossier_sortie:=~/pelle_ws/dataset/camera/session_01
  rqt_image_view /excavator/cameras/avant_gauche/dataset/verif
"""
import json
import math
import os
import time
from collections import deque

import cv2
import numpy as np
import rclpy
import rclpy.duration
import rclpy.time
import yaml
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from tf2_ros import Buffer, TransformException, TransformListener

CLASSES = ["personne", "voiture", "engin"]
COULEURS = {"personne": (50, 50, 255), "voiture": (255, 150, 50), "engin": (0, 150, 255)}   # BGR


def quat_vers_matrice(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def matrice_tf(t):
    q, p = t.rotation, t.translation
    M = np.eye(4)
    M[:3, :3] = quat_vers_matrice(q.x, q.y, q.z, q.w)
    M[:3, 3] = [p.x, p.y, p.z]
    return M


def projeter_mei(p, K, xi, D, angle_max):
    """Points (N, 3) du repere optique -> u, v, masque valide. Modele de Mei (cv2.omnidir)."""
    n = np.linalg.norm(p, axis=1)
    r = p / np.maximum(n, 1e-9)[:, None]
    x, y, z = r[:, 0], r[:, 1], r[:, 2]
    d = z + xi
    k1, k2, p1, p2 = D
    with np.errstate(divide="ignore", invalid="ignore"):
        mx, my = x / d, y / d
        r2 = mx * mx + my * my
        rad = 1 + k1 * r2 + k2 * r2 * r2
        xd = mx * rad + 2 * p1 * mx * my + p2 * (r2 + 2 * mx * mx)
        yd = my * rad + p1 * (r2 + 2 * my * my) + 2 * p2 * mx * my
        u = K[0, 0] * xd + K[0, 1] * yd + K[0, 2]
        v = K[1, 1] * yd + K[1, 2]
    ok = (np.arccos(np.clip(z, -1, 1)) <= angle_max) & (d > 1e-6) & np.isfinite(u) & np.isfinite(v)
    return u, v, ok


def faces_vues(c, A, demi, oeil, pas, max_par_arete=120):
    """Echantillons des faces d'une boite orientee tournees vers l'oeil (repere quelconque).
    c : centre, A : axes en colonnes, demi : demi-tailles, pas : espacement (m)."""
    pts = []
    for i in range(3):
        j, k = [a for a in range(3) if a != i]
        nj = int(np.clip(math.ceil(2 * demi[j] / pas), 2, max_par_arete))
        nk = int(np.clip(math.ceil(2 * demi[k] / pas), 2, max_par_arete))
        a = np.linspace(-demi[j], demi[j], nj)
        b = np.linspace(-demi[k], demi[k], nk)
        gj, gk = np.meshgrid(a, b, indexing="ij")
        for s in (-1, 1):
            centre_face = c + s * demi[i] * A[:, i]
            if np.dot(s * A[:, i], oeil - centre_face) <= 0:       # face de dos : jamais visible
                continue
            pts.append(centre_face + gj.reshape(-1, 1) * A[:, j] + gk.reshape(-1, 1) * A[:, k])
    return np.concatenate(pts) if pts else np.zeros((0, 3))


class EnregistrementDatasetCamera(Node):

    def __init__(self):
        super().__init__("enregistrement_dataset_camera")
        d = self.declare_parameter
        d("camera", "avant_gauche")
        d("prefixe_topic", "/excavator/cameras")
        d("fichier_verite", "~/pelle_ws/dataset/verite_terrain.jsonl")
        d("dossier_sortie", "")                    # vide = ~/pelle_ws/dataset/camera/session_<date>
        d("enregistrer", True)                     # False = seulement l'image de verification
        d("periode", 0.5)                          # s (temps simu) entre deux images enregistrees
        d("repere_monde", "world")
        d("repere_tourelle", "upper_carriage")
        d("dossier_calibration", "")               # vide = config/ du paquet calibration
        d("angle_max_deg", 100.0)
        d("cellule_px", 4)                         # tampon de profondeur
        d("visible_min", 0.25)                     # fraction visible mini pour etiqueter...
        d("hauteur_grande_px", 40)                 # ... sauf si la partie visible est grande a l'ecran
        d("hauteur_min_px", 8)
        d("largeur_min_px", 3)
        d("personne_xy", 0.55)                     # m : largeur d'un ouvrier dans l'image (boite GT : 0.7)
        d("portee_max", 90.0)
        d("qualite_jpg", 95)
        d("pieces_pelle", ["lift_boom", "tilt_boom", "tool_body", "gripper_mount", "gripper_frame",
                           "gripper_claw_1", "gripper_claw_2", "left_track", "right_track"])
        g = self.p

        self.camera = g("camera")
        from ament_index_python.packages import get_package_share_directory
        dossier = g("dossier_calibration") or os.path.join(get_package_share_directory("calibration"), "config")
        fs = cv2.FileStorage(os.path.join(dossier, "intrinseque", f"{self.camera}_omnidir.yaml"),
                             cv2.FILE_STORAGE_READ)
        self.K, self.xi = fs.getNode("K").mat(), float(fs.getNode("xi").mat()[0, 0])
        self.D = fs.getNode("D").mat().ravel()
        fs.release()
        ext = yaml.safe_load(open(os.path.join(dossier, "extrinseque", f"{self.camera}.yaml")))
        T = np.eye(4)
        T[:3, :3] = quat_vers_matrice(*ext["rotation_xyzw"])
        T[:3, 3] = ext["translation"]
        self.T_uc_cam = T                                        # upper_carriage <- camera
        self.angle_max = math.radians(g("angle_max_deg"))

        part = get_package_share_directory("vue_360")
        pieces = yaml.safe_load(open(os.path.join(part, "config", "pelle.yaml")))["pieces"]
        self.pieces = {n: [(np.array(b["centre"], float), np.array(b["axes"], float), np.array(b["demi"], float))
                           for b in pieces.get(n, [])] for n in g("pieces_pelle")}
        obs = yaml.safe_load(open(os.path.join(part, "config", "obstacles_scene.yaml")))["obstacles"]
        self.fixes = [(np.array(o["min"], float), np.array(o["max"], float)) for o in obs.values()]

        self.bridge = CvBridge()
        self.tf_buffer = Buffer(cache_time=rclpy.duration.Duration(seconds=30))
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.verite = deque(maxlen=3000)
        self.f_verite, self.pos_verite = None, 0
        self.chemin_verite = os.path.expanduser(g("fichier_verite"))

        sortie = g("dossier_sortie") or time.strftime("~/pelle_ws/dataset/camera/session_%Y%m%d_%H%M%S")
        self.sortie = os.path.expanduser(sortie)
        if g("enregistrer"):
            for s in ("images", "labels", "meta"):
                os.makedirs(os.path.join(self.sortie, s), exist_ok=True)
            with open(os.path.join(self.sortie, "classes.json"), "w") as f:
                json.dump({"classes": CLASSES, "camera": self.camera,
                           "format_labels": "YOLO : classe cx cy l h (normalises par la taille de l'image)",
                           "image": "fisheye brute, calibration : src/calibration/config/intrinseque/"
                                    f"{self.camera}_omnidir.yaml"}, f, indent=1)
            self.index = len(os.listdir(os.path.join(self.sortie, "images")))
        self.t_dernier = -1e9
        self.index = getattr(self, "index", 0)
        self.stats = {k: 0 for k in CLASSES}
        self.n_ignores = 0

        base = f"{g('prefixe_topic').rstrip('/')}/{self.camera}"
        self.pub_verif = self.create_publisher(Image, f"{base}/dataset/verif", 2)
        self.attente = deque(maxlen=30)
        self.create_subscription(Image, f"{base}/image_raw", lambda m: self.attente.append((m, time.monotonic())),
                                 qos_profile_sensor_data)
        self.create_timer(0.05, self.traiter_attente)
        self.get_logger().info(f"dataset camera : {base}/image_raw + {self.chemin_verite} -> "
                               f"{self.sortie if g('enregistrer') else '(pas d enregistrement)'}, "
                               f"une image toutes les {g('periode')} s ; verification : {base}/dataset/verif")

    def p(self, nom):
        return self.get_parameter(nom).value

    # ------------------------------------------------------------------ verite terrain Isaac
    def lire_verite(self):
        if self.f_verite is None:
            if not os.path.exists(self.chemin_verite):
                return
            self.f_verite, self.pos_verite = open(self.chemin_verite), 0
        if os.path.getsize(self.chemin_verite) < self.pos_verite:    # nouveau Play : fichier vide
            self.f_verite.seek(0)
            self.pos_verite = 0
            self.verite.clear()
        self.f_verite.seek(self.pos_verite)
        while True:
            ligne = self.f_verite.readline()
            if not ligne.endswith("\n"):
                break
            self.pos_verite = self.f_verite.tell()
            try:
                e = json.loads(ligne)
                self.verite.append((e["t"], {o["nom"]: o for o in e["objets"]}))
            except (ValueError, KeyError):
                pass

    def verite_a(self, t):
        """Objets (repere monde) au temps t, interpoles entre les deux images Isaac voisines."""
        if not self.verite:
            return None
        ts = np.array([v[0] for v in self.verite])
        k = int(np.searchsorted(ts, t))
        if k == 0 or k == len(ts):
            j = 0 if k == 0 else len(ts) - 1
            return list(self.verite[j][1].values()) if abs(ts[j] - t) < 0.05 else None
        (t0, a), (t1, b) = self.verite[k - 1], self.verite[k]
        if t1 - t0 > 0.2:
            return None
        f = (t - t0) / max(t1 - t0, 1e-9)
        res = []
        for nom, o in a.items():
            o2 = b.get(nom, o)
            dc = (o2["cap"] - o["cap"] + math.pi) % (2 * math.pi) - math.pi
            res.append({**o, "centre": list((1 - f) * np.array(o["centre"]) + f * np.array(o2["centre"])),
                        "cap": o["cap"] + f * dc})
        return res

    def traiter_attente(self):
        """Isaac ecrit la verite terrain par paquets : une image attend (5 s max) que sa verite soit ecrite."""
        self.lire_verite()
        while self.attente:
            msg, recu = self.attente[0]
            t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
            if self.verite and self.verite[-1][0] < t and time.monotonic() - recu < 5.0:
                return
            self.attente.popleft()
            enregistrer = self.p("enregistrer") and t - self.t_dernier >= self.p("periode")
            # image non enregistree : calculee seulement si quelqu'un regarde l'image de verification
            if enregistrer or self.pub_verif.get_subscription_count() > 0:
                self.recevoir(msg, t, enregistrer)

    # ------------------------------------------------------------------ geometrie
    def boites_scene(self, objets, T_monde_uc, stamp):
        """Toutes les boites de la scene, repere monde : (c, A, demi, objet ou None)."""
        boites = []
        for o in objets:
            c, (L, W, H), cap = np.array(o["centre"], float), o["taille"], o["cap"]
            if o["classe"] == "personne":
                L = W = self.p("personne_xy")
            A = np.array([[math.cos(cap), -math.sin(cap), 0], [math.sin(cap), math.cos(cap), 0], [0, 0, 1]])
            boites.append((c, A, np.array([L, W, H]) / 2, o))
        for nom, liste in self.pieces.items():                   # pelle : occulteurs seulement
            try:
                tf = self.tf_buffer.lookup_transform(self.p("repere_monde"), nom, stamp,
                                                     rclpy.duration.Duration(seconds=0.05))
            except TransformException:
                continue
            Tp = matrice_tf(tf.transform)                        # monde <- piece
            for c, axes, demi in liste:
                boites.append((Tp[:3, :3] @ c + Tp[:3, 3], Tp[:3, :3] @ axes.T, demi, None))
        for mn, mx in self.fixes:
            boites.append(((mn + mx) / 2, np.eye(3), (mx - mn) / 2, None))
        return boites

    def recevoir(self, msg, t, enregistrer):
        objets = self.verite_a(t)
        if objets is None:
            self.get_logger().warn(("pas de verite terrain a t=%.2f s" % t) if self.verite else
                                   f"verite terrain vide : {self.chemin_verite} (Isaac en Play ?)",
                                   throttle_duration_sec=5)
            return
        try:
            tf = self.tf_buffer.lookup_transform(self.p("repere_monde"), self.p("repere_tourelle"), msg.header.stamp,
                                                 rclpy.duration.Duration(seconds=0.1))
        except TransformException as e:
            self.get_logger().warn(f"TF : {e}", throttle_duration_sec=5)
            return
        T_monde_cam = matrice_tf(tf.transform) @ self.T_uc_cam
        R_cm, t_cm = T_monde_cam[:3, :3].T, -T_monde_cam[:3, :3].T @ T_monde_cam[:3, 3]   # camera <- monde
        oeil = T_monde_cam[:3, 3]
        img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        h_img, w_img = img.shape[:2]
        cel = int(self.p("cellule_px"))
        gw, gh = (w_img + cel - 1) // cel, (h_img + cel - 1) // cel
        grilles = []                                             # un tampon de profondeur par boite

        # echantillons de toutes les boites (espacement ~2 px a leur distance)
        echant = []
        for c, A, demi, o in self.boites_scene(objets, None, msg.header.stamp):
            dist = float(np.linalg.norm(c - oeil))
            if o is not None and dist > self.p("portee_max"):
                continue
            pas = max(0.03, 0.009 * max(dist - np.linalg.norm(demi), 0.5))
            pts = faces_vues(c, A, demi, oeil, pas)
            if not len(pts):
                continue
            pc = pts @ R_cm.T + t_cm
            u, v, ok = projeter_mei(pc, self.K, self.xi, self.D, self.angle_max)
            dans = ok & (u >= 0) & (u < w_img) & (v >= 0) & (v < h_img)
            prof = np.linalg.norm(pc, axis=1)
            idx = np.where(dans, (v.clip(0, h_img - 1) // cel).astype(int) * gw + (u.clip(0, w_img - 1) // cel).astype(int), -1)
            z = np.full(gw * gh, np.inf)
            np.minimum.at(z, idx[dans], prof[dans])
            grilles.append(z)
            echant.append((len(grilles) - 1, o, u, v, dans, prof, idx, dist))
        grilles = np.array(grilles) if grilles else np.zeros((0, gw * gh))

        # objets : partie visible = echantillons qu'AUCUNE AUTRE boite ne cache (une boite ne se cache pas
        # elle-meme : on ne garde que ses faces tournees vers la camera)
        etiquettes, meta, verif = [], [], img.copy()
        for i, o, u, v, dans, prof, idx, dist in echant:
            if o is None:
                continue
            autres = np.min(np.delete(grilles, i, axis=0), axis=0) if len(grilles) > 1 else np.full(gw * gh, np.inf)
            vis = dans.copy()
            vis[dans] = prof[dans] <= autres[idx[dans]] + 0.25 + 0.01 * prof[dans]
            frac = float(vis.sum()) / max(len(vis), 1)
            info = {"nom": o["nom"], "classe": o["classe"], "distance": round(dist, 2), "visible": round(frac, 3)}
            if not vis.any():
                info["garde"] = False
                meta.append(info)
                continue
            x0, x1 = float(u[vis].min()), float(u[vis].max())
            y0, y1 = float(v[vis].min()), float(v[vis].max())
            x0, y0 = max(x0 - 1, 0.0), max(y0 - 1, 0.0)
            x1, y1 = min(x1 + 1, w_img - 1.0), min(y1 + 1, h_img - 1.0)
            hh, ll = y1 - y0, x1 - x0
            garde = hh >= self.p("hauteur_min_px") and ll >= self.p("largeur_min_px") and \
                (frac >= self.p("visible_min") or hh >= self.p("hauteur_grande_px"))
            info.update({"boite": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)], "garde": bool(garde)})
            meta.append(info)
            coul = COULEURS[o["classe"]] if garde else (150, 150, 150)
            cv2.rectangle(verif, (int(x0), int(y0)), (int(x1), int(y1)), coul, 2 if garde else 1)
            cv2.putText(verif, f"{o['classe']} {100 * frac:.0f}% {dist:.0f}m", (int(x0), max(int(y0) - 4, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, coul, 1, cv2.LINE_AA)
            if garde:
                etiquettes.append((CLASSES.index(o["classe"]), (x0 + x1) / 2 / w_img, (y0 + y1) / 2 / h_img,
                                   ll / w_img, hh / h_img))

        if self.pub_verif.get_subscription_count() > 0:
            cv2.putText(verif, f"{len(etiquettes)} etiquete(s), image {self.index if enregistrer else '-'}",
                        (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            sortie = self.bridge.cv2_to_imgmsg(verif, "bgr8")
            sortie.header = msg.header
            self.pub_verif.publish(sortie)
        if not enregistrer:
            return

        self.t_dernier = t
        nom = f"{self.index:06d}"
        cv2.imwrite(os.path.join(self.sortie, "images", nom + ".jpg"), img,
                    [cv2.IMWRITE_JPEG_QUALITY, int(self.p("qualite_jpg"))])
        with open(os.path.join(self.sortie, "labels", nom + ".txt"), "w") as f:
            for k, cx, cy, ll, hh in etiquettes:
                f.write(f"{k} {cx:.6f} {cy:.6f} {ll:.6f} {hh:.6f}\n")
        with open(os.path.join(self.sortie, "meta", nom + ".json"), "w") as f:
            json.dump({"t": t, "objets": meta}, f)
        self.index += 1
        for k, *_ in etiquettes:
            self.stats[CLASSES[k]] += 1
        self.n_ignores += sum(1 for m in meta if not m["garde"] and m["visible"] > 0)
        gardes = [m for m in meta if m["garde"]]
        self.get_logger().info(f"#{nom} t={t:.1f}s | " + (", ".join(
            f"{m['nom']} {m['distance']:.0f}m {100 * m['visible']:.0f}%" for m in gardes) or "aucun objet"))
        if self.index % 20 == 0:
            self.get_logger().info(f"=== {self.index} images, objets etiquetes : " +
                                   ", ".join(f"{k} {v}" for k, v in self.stats.items()) +
                                   f" ; ignores (trop caches / petits) : {self.n_ignores}")


def main(args=None):
    rclpy.init(args=args)
    n = EnregistrementDatasetCamera()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
