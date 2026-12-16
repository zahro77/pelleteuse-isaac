#!/usr/bin/env python3
"""
Noeud fusion_objets : fusion TARDIVE camera + lidar, objet par objet, puis suivi UKF + IMM.

  Entrees : /excavator/lidar/obstacles           (Detection3DArray, upper_carriage : obstacles DBSCAN +
                                                  classe par la forme, noeud detection_obstacles)
            /excavator/lidar/obstacles_points    (points de chaque obstacle, intensity = numero)
            /excavator/cameras/<camera>/yolo/detections  (Detection2DArray : boites YOLO + classe + score)
            /excavator/cameras/<camera>/image_raw        (fond de l'image de controle ; fond_image: yolo
                                                          -> yolo/image, avec les boites YOLO)
            /tf                                   (monde <- upper_carriage : la pelle roule et tourne)
  Sorties : /excavator/fusion/objets   (Detection3DArray, repere monde : id "F12", classe, confiance,
                                        centre, taille)
            /excavator/fusion/markers  (MarkerArray : boite, fleche de vitesse, texte)
            /excavator/fusion/image    (image camera + points lidar des obstacles + etiquette de chaque objet :
                                        F<id>, classe, confiance, distance lidar, source lidar+camera/lidar/camera)

Chaine, a chaque tour lidar :
  1. SYNCHRONISATION : le tour lidar attend la detection YOLO du meme instant (temps de simulation,
     ecart <= sync_slop). Si la camera se tait (> camera_timeout), le lidar continue SEUL (mode degrade).
  2. ASSOCIATION camera <-> lidar DANS L'IMAGE (la camera ne mesure pas la distance) : les points de
     chaque obstacle lidar sont projetes avec la calibration (extrinseque + modele de Mei) -> boite 2D.
     Cout = 1 - IoU(boite lidar projetee, boite YOLO). GATING avant l'algorithme hongrois :
       IoU >= iou_min, rapport des hauteurs dans [1/ratio_max, ratio_max]
     puis algorithme hongrois (scipy linear_sum_assignment) sur les paires dans la porte.
  3. MESURES FUSIONNEES (repere monde) :
       camera + lidar : position et taille du LIDAR (precis en distance), classe = produit des
                        probabilites des deux capteurs (independants) ;
       lidar seul     : position + classe par la forme (hors du champ de la camera, ou non vu) ;
       camera seule   : pied de la boite YOLO projete sur le sol (z = 0 monde), decale vers le centre
                        de l'objet ; incertitude forte EN PROFONDEUR (10 % de la distance) ;
                        confiance reduite (mono_facteur). Jamais ignore.
  4. SUIVI : chaque objet est une piste UKF + IMM (CV / CT, imm_ukf.py), repere monde.
     Association mesures <-> pistes : distance de Mahalanobis (innovation IMM + taille de l'objet),
     porte chi2(2 ddl, 99 %) = 9.21, puis algorithme hongrois. Piste confirmee apres `confirmation`
     mesures, supprimee apres `oubli` s sans mesure. Classe de la piste : probabilites lissees dans le temps.

  ros2 launch fusion fusion.launch.py
"""
import math
import os
import sys
import time
from collections import deque

import cv2
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
import rclpy.duration
import rclpy.time
import sensor_msgs_py.point_cloud2 as pc2
import yaml
from cv_bridge import CvBridge
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from scipy.optimize import linear_sum_assignment
from sensor_msgs.msg import Image, PointCloud2
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection2DArray, Detection3D, Detection3DArray, ObjectHypothesisWithPose
from visualization_msgs.msg import Marker, MarkerArray

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera_modele import CameraFisheye, quat_vers_matrice   # noqa: E402
from imm_ukf import IMM                                       # noqa: E402

QOS_ENTREE = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)
QOS_SORTIE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=5)
CLASSES = ["personne", "voiture", "engin", "autre"]
COULEURS = {"personne": (1.0, 0.2, 0.2), "voiture": (0.2, 0.6, 1.0), "engin": (1.0, 0.6, 0.0), "obstacle": (0.8, 0.8, 0.8)}
TAILLE_DEFAUT = {"personne": (0.6, 0.6, 1.8), "voiture": (4.5, 2.0, 1.7), "engin": (10.0, 5.0, 5.0), "obstacle": (1.0, 1.0, 1.0)}
DEMI_PROFONDEUR = {"personne": 0.2, "voiture": 1.5, "engin": 2.5, "autre": 0.5}   # pied de boite -> centre


def stamp_s(h):
    return h.stamp.sec + 1e-9 * h.stamp.nanosec


def vecteur_classe(classe, score):
    """Probabilites sur CLASSES a partir d'une classe et de son score (le reste reparti)."""
    if classe in CLASSES[:3]:
        s = float(np.clip(score, 0.05, 0.98))
        v = np.full(4, (1 - s) / 3)
        v[CLASSES.index(classe)] = s
        return v
    return np.array([0.15, 0.15, 0.15, 0.55])                  # "obstacle" : classe inconnue


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def matrice_tf(t):
    q, p = t.rotation, t.translation
    M = np.eye(4)
    M[:3, :3] = quat_vers_matrice(q.x, q.y, q.z, q.w)
    M[:3, 3] = [p.x, p.y, p.z]
    return M


class Mesure:
    __slots__ = ("z", "R", "classes", "taille", "source", "z_haut", "z_bas", "boite_img", "boite_lidar", "lid", "dist")

    def __init__(self, z, R, classes, taille, source, z_bas=0.0, z_haut=1.0, boite_img=None, boite_lidar=None, lid=None):
        self.z, self.R, self.classes, self.taille, self.source = z, R, classes, taille, source
        self.z_bas, self.z_haut, self.boite_img, self.boite_lidar, self.lid = z_bas, z_haut, boite_img, boite_lidar, lid
        self.dist = None                       # m : distance lidar (point le plus proche de l'amas), None = pas de lidar


class Piste:
    def __init__(self, ident, m, cfg, t):
        self.id = ident
        self.imm = IMM(m.z, m.R, cfg)
        self.classes = m.classes.copy()
        self.taille, self.z_bas, self.z_haut = m.taille, m.z_bas, m.z_haut
        self.source, self.t_maj, self.t_pred = m.source, t, t
        self.n_maj, self.confirmee = 1, False
        self.boite_img = m.boite_img or m.boite_lidar
        self.dist = m.dist


class FusionObjets(Node):

    def __init__(self):
        super().__init__("fusion_objets")
        d = self.declare_parameter
        d("camera", "avant_gauche")
        d("fond_image", "brut")                 # image de controle sur : brut (image_raw) ou yolo (yolo/image)
        d("distance_couleur_max", 60.0)         # m : points lidar bleus a cette distance, rouges tout pres
        d("taille_point", 2)
        d("repere_lidar", "lidar_ouster")       # distance affichee = depuis ce capteur
        d("origine_lidar_defaut", [0.978, 1.554, 3.874])   # lidar dans upper_carriage si la TF manque
        d("dossier_calibration", "")
        d("topic_lidar", "/excavator/lidar/obstacles")
        d("topic_lidar_points", "/excavator/lidar/obstacles_points")
        d("prefixe_camera", "/excavator/cameras")
        d("prefixe_sortie", "/excavator/fusion")
        d("repere_monde", "world")
        d("sync_slop", 0.06)                    # s (temps simu) : ecart max camera <-> lidar
        d("attente_camera", 1.5)                # s (horloge murale) : un tour lidar attend YOLO au plus
        d("camera_timeout", 4.0)                # s (horloge murale) sans YOLO -> lidar seul (degrade)
        # association camera <-> lidar (dans l'image)
        d("iou_min", 0.1)
        d("ratio_hauteur_max", 3.0)
        d("points_min", 3)                      # points lidar projetes dans l'image pour comparer
        # mesures
        d("sigma_lidar", 0.3)                   # m
        d("sigma_camera_lateral", 0.5)          # m (+ 1 % de la distance)
        d("sigma_camera_profondeur", 0.10)      # fraction de la distance
        d("sigma_camera_angle_deg", 0.5)        # deg : erreur d'angle du pied de boite (tangage, boite)
        d("recouvrement_azimut", 0.5)           # 2e passe : part de la largeur YOLO couverte par l'obstacle lidar
        d("ratio_distance_max", 2.0)            # 2e passe : distance sol camera / distance lidar dans [1/r, r]
        d("camera_distance_max", 80.0)          # m : au-dela, une detection camera seule est ignoree
        d("mono_facteur", 0.7)                  # confiance d'un objet vu par un seul capteur
        # suivi UKF + IMM
        d("sigma_a", 2.0)                       # m/s2 : bruit d'acceleration (modeles sans acceleration)
        d("sigma_w_cv", 0.01)                   # rad/s2 : CV
        d("sigma_w_ct", 0.3)                    # rad/s2 : CT
        d("transition", [0.97, 0.03, 0.03, 0.97])
        d("mu0", [0.8, 0.2])
        d("v0", 8.0)                            # m/s : incertitude initiale sur la vitesse
        d("w0", 0.5)                            # rad/s : incertitude initiale sur omega
        d("porte_chi2", 9.21)                   # chi2 2 ddl, 99 %
        d("confirmation", 3)
        d("oubli", 1.0)                         # s (temps simu) sans mesure -> piste supprimee
        d("lissage_classe", 0.3)
        g = self.p

        self.cam = CameraFisheye(g("camera"), g("dossier_calibration"))
        tr = list(g("transition"))
        self.cfg_imm = {"sigma_a": g("sigma_a"), "sigma_w_cv": g("sigma_w_cv"), "sigma_w_ct": g("sigma_w_ct"),
                        "transition": [tr[:2], tr[2:]], "mu0": list(g("mu0")), "v0": g("v0"), "w0": g("w0")}
        self.bridge = CvBridge()
        self.tf_buffer = Buffer(cache_time=rclpy.duration.Duration(seconds=30))
        self.tf_listener = TransformListener(self.tf_buffer, self)

        base_cam = f"{g('prefixe_camera').rstrip('/')}/{g('camera')}"
        pre = g("prefixe_sortie").rstrip("/")
        self.pub_obj = self.create_publisher(Detection3DArray, f"{pre}/objets", QOS_SORTIE)
        self.pub_mkr = self.create_publisher(MarkerArray, f"{pre}/markers", QOS_SORTIE)
        self.pub_img = self.create_publisher(Image, f"{pre}/image", 2)

        self.lidar = deque(maxlen=40)            # (t, msg obstacles, recu)
        self.points = {}                         # t -> msg points
        self.cam_det = deque(maxlen=40)          # (t, msg)
        self.cam_img = deque(maxlen=60)          # (t, msg) : couvre l attente de YOLO (image brute a ~20 Hz)
        self.t_cam_recue = None                  # horloge murale
        self.pistes, self.prochain_id, self.t_dernier = [], 1, None
        self.mode = None
        self.n, self.stats = 0, {"fusion": 0, "lidar": 0, "camera": 0}

        self.create_subscription(Detection3DArray, g("topic_lidar"),
                                 lambda m: self.lidar.append((stamp_s(m.header), m, time.monotonic())), QOS_ENTREE)
        self.create_subscription(PointCloud2, g("topic_lidar_points"), self.recevoir_points, QOS_ENTREE)
        self.create_subscription(Detection2DArray, f"{base_cam}/yolo/detections", self.recevoir_yolo, QOS_ENTREE)
        fond = "yolo/image" if g("fond_image") == "yolo" else "image_raw"
        self.create_subscription(Image, f"{base_cam}/{fond}",
                                 lambda m: self.cam_img.append((stamp_s(m.header), m)), qos_profile_sensor_data)
        self.create_timer(0.02, self.traiter)
        self.get_logger().info(f"fusion : {g('topic_lidar')} + {base_cam}/yolo/detections -> {pre}/objets, "
                               f"markers, image | association IoU >= {g('iou_min')} + hongrois, "
                               f"suivi UKF + IMM (CV, CT), porte chi2 {g('porte_chi2')}")

    def p(self, nom):
        return self.get_parameter(nom).value

    # ------------------------------------------------------------------ entrees
    def recevoir_points(self, msg):
        self.points[stamp_s(msg.header)] = msg
        while len(self.points) > 40:
            self.points.pop(min(self.points))

    def recevoir_yolo(self, msg):
        self.cam_det.append((stamp_s(msg.header), msg))
        self.t_cam_recue = time.monotonic()

    def camera_vivante(self):
        return self.t_cam_recue is not None and time.monotonic() - self.t_cam_recue < self.p("camera_timeout")

    def traiter(self):
        """Un tour lidar est traite quand la detection YOLO du meme instant est arrivee (ou trop tard)."""
        while self.lidar:
            t, msg, recu = self.lidar[0]
            vivante = self.camera_vivante()
            if vivante and (not self.cam_det or self.cam_det[-1][0] < t - self.p("sync_slop")) \
                    and time.monotonic() - recu < self.p("attente_camera"):
                return
            self.lidar.popleft()
            det = None
            if vivante and self.cam_det:
                tc, m = min(self.cam_det, key=lambda c: abs(c[0] - t))
                if abs(tc - t) <= self.p("sync_slop"):
                    det = m
            self.fusionner(t, msg, det, vivante)

    # ------------------------------------------------------------------ fusion d'un tour
    def fusionner(self, t, msg, det_cam, camera_vivante):
        try:
            tf = self.tf_buffer.lookup_transform(self.p("repere_monde"), msg.header.frame_id, msg.header.stamp,
                                                 rclpy.duration.Duration(seconds=0.1))
        except TransformException as e:
            self.get_logger().warn(f"TF monde <- {msg.header.frame_id} : {e}", throttle_duration_sec=5)
            return
        T = matrice_tf(tf.transform)                                    # monde <- upper_carriage
        R_m, t_m = T[:3, :3], T[:3, 3]
        lacet_uc = math.atan2(R_m[1, 0], R_m[0, 0])

        # obstacles lidar et leurs points (repere upper_carriage)
        nuage = self.points.get(t)
        pts_par_id = {}
        if nuage is not None:
            P = pc2.read_points_numpy(nuage, field_names=("x", "y", "z", "intensity"), skip_nans=True)
            for k in np.unique(P[:, 3]).astype(int):
                pts_par_id[k] = P[P[:, 3] == k, :3]
        lid = []
        for d in msg.detections:
            c = d.bbox.center.position
            cls, sc = (d.results[0].hypothesis.class_id, d.results[0].hypothesis.score) if d.results else ("obstacle", 1.0)
            s = d.bbox.size
            k = int(d.id) if d.id.isdigit() else -1
            pts = pts_par_id.get(k)
            if pts is None:                                             # pas de points : 8 coins de la boite
                pts = np.array([[c.x + sx * s.x / 2, c.y + sy * s.y / 2, c.z + sz * s.z / 2]
                                for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
            boite = None
            u, v, ok = self.cam.projeter(pts)
            if ok.sum() >= self.p("points_min"):
                boite = (u[ok].min(), v[ok].min(), u[ok].max(), v[ok].max())
            # distance mesuree par le lidar : point de l'amas le plus proche du capteur
            dist_l = float(np.min(np.linalg.norm(pts - self.origine_lidar(msg.header.frame_id), axis=1)))
            uvd = None
            if k in pts_par_id and ok.any():                            # points a dessiner (couleur = distance)
                uvd = np.column_stack([u[ok], v[ok], np.linalg.norm(pts[ok] - self.cam.t_uc_cam, axis=1)])
            lid.append({"c": np.array([c.x, c.y, c.z]), "taille": (s.x, s.y, s.z), "classe": cls, "score": sc,
                        "boite": boite, "id": d.id, "uvd": uvd, "dist": dist_l})

        # detections camera
        cam = []
        if det_cam is not None:
            for d in det_cam.detections:
                if not d.results:
                    continue
                cx, cy, w, h = d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.size_x, d.bbox.size_y
                cam.append({"boite": (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2),
                            "classe": d.results[0].hypothesis.class_id, "score": d.results[0].hypothesis.score})

        # ---- association camera <-> lidar : gating puis hongrois
        paires = []
        if lid and cam:
            cout = np.full((len(lid), len(cam)), 1e6)
            for i, a in enumerate(lid):
                if a["boite"] is None:
                    continue
                ha = a["boite"][3] - a["boite"][1] + 1
                for j, b in enumerate(cam):
                    hb = b["boite"][3] - b["boite"][1] + 1
                    r = iou(a["boite"], b["boite"])
                    if r >= self.p("iou_min") and 1 / self.p("ratio_hauteur_max") <= ha / hb <= self.p("ratio_hauteur_max"):
                        cout[i, j] = 1.0 - r
            lig, col = linear_sum_assignment(cout)
            paires = [(i, j) for i, j in zip(lig, col) if cout[i, j] < 1e6]
            paires += self.association_azimut(lid, cam, paires, R_m, t_m)
        assoc_l = {i: j for i, j in paires}
        assoc_c = {j for _, j in paires}

        # ---- mesures fusionnees, repere monde
        mesures = []
        sl = self.p("sigma_lidar")
        for i, a in enumerate(lid):
            zw = R_m @ a["c"] + t_m
            ext = max(a["taille"][0], a["taille"][1]) / 4                    # le centre d'un amas bouge
            R = np.eye(2) * (sl ** 2 + ext ** 2)
            vl = vecteur_classe(a["classe"], a["score"])
            if i in assoc_l:
                b = cam[assoc_l[i]]
                v = vl * vecteur_classe(b["classe"], b["score"])
                v /= v.sum()
                src, bimg = "lidar+camera", b["boite"]
            else:
                v, src, bimg = vl, "lidar", None
            mes = Mesure(zw[:2], R, v, a["taille"], src, zw[2] - a["taille"][2] / 2, zw[2] + a["taille"][2] / 2,
                                  bimg, a["boite"], a["id"])
            mes.dist = a["dist"]
            mesures.append(mes)
        sol = 0.0
        for j, b in enumerate(cam):
            if j in assoc_c:
                continue
            x0, y0, x1, y1 = b["boite"]
            dr = R_m @ self.cam.rayon((x0 + x1) / 2, y1)                     # pied de la boite
            o = R_m @ self.cam.t_uc_cam + t_m
            if dr[2] > -1e-3:
                continue                                                     # rayon au-dessus de l'horizon
            s = (sol - o[2]) / dr[2]
            pied = o + s * dr
            dist = float(np.hypot(*(pied[:2] - o[:2])))
            if dist > self.p("camera_distance_max"):
                continue
            hor = dr[:2] / max(np.linalg.norm(dr[:2]), 1e-9)
            classe = b["classe"] if b["classe"] in CLASSES else "autre"
            centre = pied[:2] + hor * DEMI_PROFONDEUR.get(classe, 0.5)
            # profondeur : le point faible. Une erreur d'angle dtheta sur le pied de boite donne
            # dd = d^2 dtheta / h (h = hauteur de la camera) : croit avec le carre de la distance
            h_cam = max(o[2] - sol, 0.5)
            sp = max(self.p("sigma_camera_profondeur") * dist,
                     dist ** 2 * np.radians(self.p("sigma_camera_angle_deg")) / h_cam) + 0.5
            sla = self.p("sigma_camera_lateral") + 0.01 * dist
            Rot = np.array([[hor[0], -hor[1]], [hor[1], hor[0]]])
            R = Rot @ np.diag([sp ** 2, sla ** 2]) @ Rot.T
            # doublon : un obstacle lidar tombe deja dans la zone d'incertitude de cette detection camera
            # (meme objet, boites trop differentes pour l'association dans l'image) -> pas de mesure camera
            if any(float((m.z - centre) @ np.linalg.solve(R + m.R, m.z - centre)) < self.p("porte_chi2")
                   for m in mesures if m.source != "camera"):
                continue
            v = vecteur_classe(b["classe"], b["score"] * self.p("mono_facteur"))
            tl = TAILLE_DEFAUT.get(b["classe"], TAILLE_DEFAUT["obstacle"])
            mesures.append(Mesure(centre, R, v, tl, "camera", sol, sol + tl[2], b["boite"], None, None))

        self.suivre(t, mesures)
        self.publier(msg.header, t, lacet_uc, lid, cam, paires, det_cam is not None)

        self.n += 1
        for m in mesures:
            self.stats["fusion" if m.source == "lidar+camera" else m.source] += 1
        mode = "NOMINAL (lidar + camera)" if camera_vivante else "DEGRADE (lidar seul, camera muette)"
        if mode != self.mode:
            if camera_vivante:
                self.get_logger().info(f"mode capteurs : {mode}")
            else:
                self.get_logger().warn(f"mode capteurs : {mode}")
            self.mode = mode
        if self.n % 40 == 0:
            conf = [q for q in self.pistes if q.confirmee]
            self.get_logger().info(
                f"{mode} | mesures (40 tours) : camera+lidar {self.stats['fusion']}, lidar seul {self.stats['lidar']}, "
                f"camera seule {self.stats['camera']} | pistes confirmees {len(conf)} : " +
                ", ".join(f"F{q.id} {self.nom_classe(q)[0]}" for q in conf[:10]))
            self.stats = {k: 0 for k in self.stats}

    def origine_lidar(self, repere):
        """Position du capteur lidar dans le repere des obstacles (TF statique, lue une fois)."""
        if getattr(self, "_o_lidar", None) is None:
            try:
                tr = self.tf_buffer.lookup_transform(repere, self.p("repere_lidar"), rclpy.time.Time()).transform.translation
                self._o_lidar = np.array([tr.x, tr.y, tr.z])
            except TransformException:
                return np.array(self.p("origine_lidar_defaut"), float)
        return self._o_lidar

    def association_azimut(self, lid, cam, paires, R_m, t_m):
        """2e passe pour ce que l'IoU n'a pas apparie (objet coupe par le bras, boite lidar partielle) :
        meme azimut (recouvrement horizontal des boites dans l'image) + distance coherente
        (pied de la boite YOLO sur le sol, comparee a la distance lidar), puis hongrois."""
        libres_l = [i for i in range(len(lid)) if lid[i]["boite"] is not None and i not in {a for a, _ in paires}]
        libres_c = [j for j in range(len(cam)) if j not in {b for _, b in paires}]
        if not libres_l or not libres_c:
            return []
        o = R_m @ self.cam.t_uc_cam + t_m
        cout = np.full((len(libres_l), len(libres_c)), 1e6)
        for jj, j in enumerate(libres_c):
            x0, y0, x1, y1 = cam[j]["boite"]
            dr = R_m @ self.cam.rayon((x0 + x1) / 2, y1)
            d_cam = (0.0 - o[2]) / dr[2] * np.hypot(dr[0], dr[1]) if dr[2] < -1e-3 else np.inf
            for ii, i in enumerate(libres_l):
                a = lid[i]["boite"]
                rec = max(0.0, min(a[2], x1) - max(a[0], x0)) / max(x1 - x0, 1.0)
                if rec < self.p("recouvrement_azimut"):
                    continue
                c = R_m @ lid[i]["c"] + t_m
                d_lid = float(np.hypot(*(c[:2] - o[:2])))
                r = d_cam / max(d_lid, 0.1)
                if not (1 / self.p("ratio_distance_max") <= r <= self.p("ratio_distance_max")):
                    continue
                cout[ii, jj] = (1 - rec) + abs(np.log(r))
        lig, col = linear_sum_assignment(cout)
        return [(libres_l[a], libres_c[b]) for a, b in zip(lig, col) if cout[a, b] < 1e6]

    # ------------------------------------------------------------------ suivi
    def suivre(self, t, mesures):
        for q in self.pistes:                                               # prediction a l'instant t
            dt = t - q.t_pred
            if dt > 1e-4:
                q.imm.predire(min(dt, 1.0))
                q.t_pred = t
        cout = np.full((len(self.pistes), len(mesures)), 1e6)
        for i, q in enumerate(self.pistes):
            for j, m in enumerate(mesures):
                zm, S = q.imm.innovation(m.R)
                nu = m.z - zm
                d2 = float(nu @ np.linalg.solve(S, nu))
                if d2 < self.p("porte_chi2"):
                    cout[i, j] = d2
        lig, col = linear_sum_assignment(cout) if cout.size else ([], [])
        prises = set()
        for i, j in zip(lig, col):
            if cout[i, j] >= 1e6:
                continue
            q, m = self.pistes[i], mesures[j]
            q.imm.corriger(m.z, m.R)
            a = self.p("lissage_classe")
            q.classes = (1 - a) * q.classes + a * m.classes
            if m.source != "camera":                                         # taille : celle du lidar
                q.taille, q.z_bas, q.z_haut = m.taille, m.z_bas, m.z_haut
            q.source, q.boite_img, q.t_maj, q.dist = m.source, m.boite_img or m.boite_lidar, t, m.dist
            q.n_maj += 1
            q.confirmee |= q.n_maj >= self.p("confirmation")
            prises.add(j)
        for j, m in enumerate(mesures):                                      # nouvelles pistes
            if j not in prises:
                self.pistes.append(Piste(self.prochain_id, m, self.cfg_imm, t))
                self.prochain_id += 1
        self.pistes = [q for q in self.pistes if t - q.t_maj <= self.p("oubli") and t >= q.t_maj - 5.0]

    @staticmethod
    def nom_classe(q):
        k = int(np.argmax(q.classes))
        return ("obstacle" if CLASSES[k] == "autre" else CLASSES[k]), float(q.classes[k])

    # ------------------------------------------------------------------ sorties
    def publier(self, entete_lidar, t, lacet_uc, lid, cam, paires, avec_camera):
        monde = self.p("repere_monde")
        arr = Detection3DArray()
        arr.header.stamp, arr.header.frame_id = entete_lidar.stamp, monde
        mk = MarkerArray()
        e = Marker()
        e.header = arr.header
        e.action = Marker.DELETEALL
        mk.markers.append(e)
        for q in self.pistes:
            if not q.confirmee:
                continue
            x, P, mu = q.imm.etat()
            nom, pc = self.nom_classe(q)
            conf = pc * (1.0 if q.source == "lidar+camera" else self.p("mono_facteur"))
            L, W, H = q.taille
            cap = x[3] if x[2] > 0.5 else lacet_uc
            det = Detection3D()
            det.header = arr.header
            det.id = f"F{q.id}"
            det.bbox.center.position.x, det.bbox.center.position.y = float(x[0]), float(x[1])
            det.bbox.center.position.z = float((q.z_bas + q.z_haut) / 2)
            det.bbox.center.orientation.z, det.bbox.center.orientation.w = math.sin(cap / 2), math.cos(cap / 2)
            det.bbox.size.x, det.bbox.size.y, det.bbox.size.z = float(L), float(W), float(max(H, 0.1))
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id, hyp.hypothesis.score = nom, float(conf)
            hyp.pose.pose = det.bbox.center
            det.results.append(hyp)
            arr.detections.append(det)
            mk.markers.extend(self.marqueurs(q, x, mu, nom, conf, cap, arr.header))
        self.pub_obj.publish(arr)
        self.pub_mkr.publish(mk)
        if self.pub_img.get_subscription_count() > 0 and avec_camera and self.cam_img:
            self.image_controle(t, lid, cam, paires)

    def marqueurs(self, q, x, mu, nom, conf, cap, entete):
        coul = COULEURS.get(nom, COULEURS["obstacle"])
        L, W, H = q.taille
        zc = (q.z_bas + q.z_haut) / 2
        b = Marker()
        b.header, b.ns, b.id = entete, "fusion_boites", q.id
        b.type, b.action = Marker.CUBE, Marker.ADD
        b.pose.position.x, b.pose.position.y, b.pose.position.z = float(x[0]), float(x[1]), float(zc)
        b.pose.orientation.z, b.pose.orientation.w = math.sin(cap / 2), math.cos(cap / 2)
        b.scale.x, b.scale.y, b.scale.z = float(max(L, 0.2)), float(max(W, 0.2)), float(max(H, 0.2))
        b.color.r, b.color.g, b.color.b = coul
        b.color.a = 0.45 if q.source == "lidar+camera" else 0.2               # plein = vu par les 2 capteurs
        f = Marker()
        f.header, f.ns, f.id = entete, "fusion_vitesse", q.id
        f.type, f.action = Marker.ARROW, Marker.ADD
        f.scale.x, f.scale.y, f.scale.z = 0.25, 0.5, 0.5
        f.color.r, f.color.g, f.color.b = coul
        f.color.a = 1.0
        f.pose.orientation.w = 1.0
        z1 = float(q.z_haut + 0.3)
        f.points = [Point(x=float(x[0]), y=float(x[1]), z=z1),
                    Point(x=float(x[0] + x[2] * math.cos(x[3])), y=float(x[1] + x[2] * math.sin(x[3])), z=z1)]
        txt = Marker()
        txt.header, txt.ns, txt.id = entete, "fusion_texte", q.id
        txt.type, txt.action = Marker.TEXT_VIEW_FACING, Marker.ADD
        txt.pose.position.x, txt.pose.position.y, txt.pose.position.z = float(x[0]), float(x[1]), float(q.z_haut + 1.5)
        txt.pose.orientation.w = 1.0
        txt.scale.z = 0.9
        txt.color.r, txt.color.g, txt.color.b = coul
        txt.color.a = 1.0
        d_txt = f"{q.dist:.1f} m" if q.dist is not None else "pas de lidar"
        txt.text = (f"F{q.id} {nom.capitalize()} {100 * conf:.0f}%  {d_txt}\n{x[2]:.1f} m/s  [{q.source}]  "
                    f"{'virage' if mu[1] > 0.5 else 'ligne droite'} {100 * max(mu):.0f}%")
        return [b, f, txt]

    def image_controle(self, t, lid, cam, paires):
        """Image camera + points lidar des obstacles (couleur = distance) + etiquette de chaque piste :
        F<id> classe confiance, et la source (lidar+camera / lidar / camera)."""
        tc, m = min(self.cam_img, key=lambda c: abs(c[0] - t))
        if abs(tc - t) > max(self.p("sync_slop"), 0.1):
            return
        img = self.bridge.imgmsg_to_cv2(m, "bgr8").copy()
        H, W = img.shape[:2]
        # points lidar des obstacles : les loins d'abord, les proches par-dessus
        uvd = [a["uvd"] for a in lid if a["uvd"] is not None]
        if uvd:
            P = np.vstack(uvd)
            P = P[np.argsort(-P[:, 2])]
            niveau = np.clip(255 * P[:, 2] / self.p("distance_couleur_max"), 0, 255).astype(np.uint8)
            couleurs = cv2.applyColorMap(255 - niveau[:, None], cv2.COLORMAP_JET)[:, 0]
            r = int(self.p("taille_point"))
            for (u, v, _), c in zip(P, couleurs):
                cv2.circle(img, (int(u), int(v)), r, tuple(int(x) for x in c), -1)
        # pistes confirmees mises a jour a cet instant
        coul_src = {"lidar+camera": (0, 200, 0), "lidar": (0, 140, 255), "camera": (255, 0, 200)}
        poses = []                                                           # etiquettes deja placees
        for q in sorted(self.pistes, key=lambda q: q.boite_img[0] if q.boite_img is not None else 0):
            if not (q.confirmee and q.t_maj == t and q.boite_img is not None):
                continue
            nom, pc = self.nom_classe(q)
            conf = pc * (1.0 if q.source == "lidar+camera" else self.p("mono_facteur"))
            x0, y0, x1, y1 = map(int, q.boite_img)
            cs = coul_src.get(q.source, (200, 200, 200))
            cv2.rectangle(img, (x0, y0), (x1, y1), cs, 2, cv2.LINE_AA)
            d_txt = f"{q.dist:.1f} m" if q.dist is not None else "pas de lidar"
            lignes = [f"F{q.id} {nom.capitalize()} {100 * conf:.0f}%  {d_txt}", q.source]
            police, ech = cv2.FONT_HERSHEY_SIMPLEX, 0.5
            tailles = [cv2.getTextSize(l, police, ech, 1)[0] for l in lignes]
            lw, lh = max(tw for tw, _ in tailles) + 8, sum(th for _, th in tailles) + 14
            ex = min(max(x0, 0), W - lw)
            ey = y0 - lh - 2 if y0 - lh - 2 >= 0 else min(y1 + 2, H - lh)
            # pas de chevauchement : on monte l'etiquette au-dessus de celles deja posees
            chevauche = lambda y: any(ex < a + c and a < ex + lw and y < b + d and b < y + lh for a, b, c, d in poses)
            ey0 = ey
            while chevauche(ey) and ey - lh - 2 >= 0:
                ey -= lh + 2
            if chevauche(ey):
                ey = ey0
                while chevauche(ey) and ey + lh < H:
                    ey += lh + 2
            poses.append((ex, ey, lw, lh))
            if ey != ey0:                                                    # trait vers l'objet
                cv2.line(img, (ex + 4, ey + lh), ((x0 + x1) // 2, y0), cs, 1, cv2.LINE_AA)
            cv2.rectangle(img, (ex, ey), (ex + lw, ey + lh), cs, -1)
            yy = ey + 4
            for l, (_, th) in zip(lignes, tailles):
                yy += th
                cv2.putText(img, l, (ex + 4, yy), police, ech, (255, 255, 255), 1, cv2.LINE_AA)
                yy += 5
        # legende
        x = 10
        for src, c in coul_src.items():
            cv2.rectangle(img, (x, H - 24), (x + 14, H - 10), c, -1)
            cv2.putText(img, src, (x + 18, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            x += 30 + cv2.getTextSize(src, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
        cv2.putText(img, f"| {len(cam)} YOLO, {len(lid)} lidar, {len(paires)} associes | points : rouge pres, bleu loin",
                    (x, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        out = self.bridge.cv2_to_imgmsg(img, "bgr8")
        out.header = m.header
        self.pub_img.publish(out)


def main(args=None):
    rclpy.init(args=args)
    n = FusionObjets()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
