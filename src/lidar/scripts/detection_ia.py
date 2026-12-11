#!/usr/bin/env python3
"""
Noeud detection_ia : detection ET classification d'objets par IA (PointPillars, poids KITTI d'Open3D-ML).

  Entree  : /excavator/lidar/points_sans_sol   (PointCloud2 x,y,z, repere upper_carriage, noeud suppression_sol)
            /excavator/lidar/sol               (points du sol : hauteur du sol sous la pelle)
            /tf                                (pieces de la pelle, pour retirer la fleche du nuage)
  Sorties : /excavator/lidar/ia/detections     (vision_msgs/Detection3DArray : boite 3D orientee,
                                                classe "pieton" / "cycliste" / "voiture" et score)
            /excavator/lidar/ia/markers        (MarkerArray pour RViz : boites + etiquettes)

Le modele a ete entraine sur KITTI : lidar 64 canaux a 1.73 m du sol, objets DEVANT lui (x > 0).
Pour l'utiliser ici :
  1. on retire la pelle du nuage (memes boites que detection_obstacles, src/vue_360/config/pelle.yaml) ;
  2. on recentre le nuage sur le lidar et on le descend pour que le sol soit a -1.73 m, comme dans KITTI ;
  3. on fait 4 passes (nuage tourne de 0, 90, 180, 270 deg) dans UN SEUL lot GPU -> 360 deg couverts ;
  4. on remet les boites dans le repere upper_carriage et on supprime les doublons entre passes (NMS).
Le nuage d'Isaac n'a pas d'intensite : on met une valeur constante (parametre "intensite").

  ros2 launch lidar lidar.launch.py ia:=true
Parametres : config/lidar.yaml (section detection_ia)
"""
import math
import os
import time
import urllib.request

import numpy as np
import rclpy
import rclpy.duration
import rclpy.time
import torch
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
import sensor_msgs_py.point_cloud2 as pc2
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose
from visualization_msgs.msg import Marker, MarkerArray

from detection_obstacles import DetectionObstacles, matrice_tf
from pointpillars import PointPillars, nms_bev

QOS_ENTREE = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
QOS_SORTIE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=5)
URL_MODELE = "https://storage.googleapis.com/open3d-releases/model-zoo/pointpillars_kitti_202012221652utc.pth"
NOMS_KITTI = {"Pedestrian": "pieton", "Cyclist": "cycliste", "Car": "voiture"}
COULEURS = {"pieton": (1.0, 0.2, 0.2), "personne": (1.0, 0.2, 0.2), "cycliste": (1.0, 0.8, 0.0),
            "voiture": (0.2, 0.6, 1.0), "engin": (1.0, 0.6, 0.0), "bras": (0.8, 0.3, 1.0)}
HAUTEUR_KITTI = 1.73                                          # m : lidar KITTI au-dessus du sol


class DetectionIA(Node):
    # exclusion de la pelle : memes fonctions que le noeud detection_obstacles
    charger_modele = DetectionObstacles.charger_modele
    recevoir_tf = DetectionObstacles.recevoir_tf
    masque_pelle = DetectionObstacles.masque_pelle

    def __init__(self):
        super().__init__("detection_ia")
        d = self.declare_parameter
        d("topic_entree", "/excavator/lidar/points_sans_sol")
        d("topic_sol", "/excavator/lidar/sol")
        d("prefixe_sortie", "/excavator/lidar/ia")
        d("repere_capteur", "lidar_ouster")
        d("chemin_poids", "~/pelle_ws/dataset/modeles/pointpillars_pelle.pth")   # "kitti" = poids KITTI
        d("peripherique", "auto")                  # auto / cuda / cpu
        d("seuil_score", 0.3)                      # score mini d'une detection (0..1)
        d("seuil_score_classes", [0.0])            # par classe (dans l'ordre du modele), sinon seuil_score
        d("intensite", 0.3)                        # intensite constante (Isaac n'en publie pas)
        d("z_sol", -1.86)                          # m, hauteur du sol dans upper_carriage (si pas de /sol)
        d("z_sol_auto", True)                      # mesurer le sol sur le topic /sol
        d("passes", 4)                             # 1 = devant seulement, 2 = avant/arriere, 4 = 360 deg
        d("portee_max", 60.0)                      # m a l'axe de la tourelle : au-dela -> detection_obstacles
        # exclusion de la pelle (comme detection_obstacles)
        d("exclusion_pelle", True)
        d("modele_pelle", "")
        d("pieces_pelle", ["lift_boom", "tilt_boom", "tool_body", "gripper_mount", "gripper_frame",
                           "gripper_claw_1", "gripper_claw_2", "left_track", "right_track"])
        d("repere_tourelle", "upper_carriage")
        d("marge_pelle", 0.30)

        g = self.p
        pre = g("prefixe_sortie")
        self.pub_det = self.create_publisher(Detection3DArray, f"{pre}/detections", QOS_SORTIE)
        self.pub_mkr = self.create_publisher(MarkerArray, f"{pre}/markers", QOS_SORTIE)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.charger_reseau()
        self.modele = None
        self.poses_monde = {}
        if g("exclusion_pelle") and not self.mode_pelle:   # notre modele DOIT voir le bras
            self.charger_modele()
            self.create_subscription(TFMessage, "/tf", self.recevoir_tf, 50)

        self.z_sol = float(g("z_sol"))
        if g("z_sol_auto"):
            self.create_subscription(PointCloud2, g("topic_sol"), self.recevoir_sol, QOS_ENTREE)

        self.create_subscription(PointCloud2, g("topic_entree"), self.recevoir, QOS_ENTREE)
        self.n_traites, self.t_cumul = 0, 0.0

    def p(self, nom):
        return self.get_parameter(nom).value

    # ------------------------------------------------------------------ reseau
    def charger_reseau(self):
        chemin = os.path.expanduser(self.p("chemin_poids"))
        kitti = chemin in ("", "kitti")
        if kitti:
            chemin = os.path.expanduser("~/.cache/lidar_ia/pointpillars_kitti_202012221652utc.pth")
        if kitti and not os.path.exists(chemin):
            os.makedirs(os.path.dirname(chemin), exist_ok=True)
            self.get_logger().info(f"telechargement des poids PointPillars KITTI (58 Mo) -> {chemin}")
            urllib.request.urlretrieve(URL_MODELE, chemin + ".tmp")
            os.replace(chemin + ".tmp", chemin)
        per = self.p("peripherique")
        if per == "auto":
            per = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(per)
        self.reseau = PointPillars.depuis_fichier(chemin).to(self.device).eval()
        # modele entraine sur la simulation : repere du lidar, 360 deg, classes de la pelle
        self.mode_pelle = self.reseau.cfg.get("repere") == "lidar"
        self.noms = [NOMS_KITTI.get(c, c) for c in self.reseau.classes]
        # premiere passe a vide : initialise CUDA (sinon la 1re trame prend plusieurs secondes)
        with torch.no_grad():
            self.reseau([torch.zeros((1, 4), device=self.device)])
        nom_gpu = torch.cuda.get_device_name(0) if per == "cuda" else "CPU"
        quoi = "modele de la pelle" if self.mode_pelle else f"KITTI, {self.p('passes')} passe(s)"
        self.get_logger().info(f"PointPillars ({quoi} : {', '.join(self.noms)}) charge sur {nom_gpu}, "
                               f"seuil {self.p('seuil_score')} : {self.p('topic_entree')} -> "
                               f"{self.p('prefixe_sortie')}/detections  [{chemin}]")

    # ------------------------------------------------------------------ sol
    def recevoir_sol(self, msg):
        z = pc2.read_points_numpy(msg, field_names=("z",), skip_nans=True)
        if len(z) > 100:
            self.z_sol = 0.8 * self.z_sol + 0.2 * float(np.median(z))

    def position_capteur(self, repere):
        try:
            t = self.tf_buffer.lookup_transform(repere, self.p("repere_capteur"), rclpy.time.Time(),
                                                rclpy.duration.Duration(seconds=0.05))
            return np.array([t.transform.translation.x, t.transform.translation.y])
        except TransformException:
            return np.zeros(2)

    # ------------------------------------------------------------------ callback
    def seuils(self, cl):
        s = list(self.p("seuil_score_classes"))
        base = np.full(len(cl), self.p("seuil_score"))
        if len(s) == len(self.noms):
            base = np.maximum(base, np.array(s)[cl])
        return base

    def recevoir_pelle(self, msg, t0):
        """Notre modele : nuage ramene dans le repere du lidar, une seule passe a 360 deg."""
        pts = pc2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True).astype(np.float32)
        try:
            tf = self.tf_buffer.lookup_transform(msg.header.frame_id, self.p("repere_capteur"), rclpy.time.Time(),
                                                 rclpy.duration.Duration(seconds=0.05))
        except TransformException as e:
            self.get_logger().warn(f"TF {msg.header.frame_id} <- lidar : {e}", throttle_duration_sec=5)
            return
        T = matrice_tf(tf.transform)                                # repere du message <- lidar
        R, tr = T[:3, :3].astype(np.float32), T[:3, 3].astype(np.float32)
        loc = np.zeros((len(pts), 4), np.float32)
        loc[:, :3] = (pts - tr) @ R
        with torch.no_grad():
            cls, reg, dirs = self.reseau([torch.from_numpy(loc).to(self.device)])
            b, s, cl = self.reseau.boites(cls[0], reg[0], dirs[0], seuil_score=self.p("seuil_score"))
        if len(b):                                                  # retour dans le repere du message
            centres = np.c_[b[:, 0], b[:, 1], b[:, 2] + b[:, 5] / 2] @ R.T + tr
            b[:, 0], b[:, 1], b[:, 2] = centres[:, 0], centres[:, 1], centres[:, 2] - b[:, 5] / 2
            b[:, 6] -= math.atan2(R[1, 0], R[0, 0])                 # cap = pi/2 - r
        # portee mesuree a l'axe de rotation de la tourelle (origine de upper_carriage)
        ok = (s >= self.seuils(cl)) & (np.hypot(b[:, 0], b[:, 1]) <= self.p("portee_max"))
        b, s, cl = b[ok], s[ok], cl[ok]
        self.publier(msg.header, b, s, cl, tr[:2])
        self.bilan(t0, len(pts), b, cl)

    def bilan(self, t0, n_pts, b, cl):
        self.n_traites += 1
        self.t_cumul += time.perf_counter() - t0
        if self.n_traites % 40 == 0:
            resume = ", ".join(f"{self.noms[i]} {int((cl == i).sum())}" for i in range(len(self.noms)) if (cl == i).any())
            self.get_logger().info(f"{n_pts} pts -> {len(b)} objet(s) [{resume or 'rien'}], "
                                   f"{1000 * self.t_cumul / self.n_traites:.0f} ms/trame en moyenne")
            self.n_traites, self.t_cumul = 0, 0.0

    def recevoir(self, msg):
        t0 = time.perf_counter()
        if self.mode_pelle:
            return self.recevoir_pelle(msg, t0)
        pts = pc2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True).astype(np.float32)
        if self.modele is not None and len(pts):
            pts = pts[~self.masque_pelle(pts.astype(np.float64))]

        # repere "KITTI" : origine sous le lidar, sol a -1.73 m
        c = self.position_capteur(msg.header.frame_id)
        dz = self.z_sol + HAUTEUR_KITTI
        loc = np.empty((len(pts), 4), np.float32)
        loc[:, 0:2] = pts[:, 0:2] - c
        loc[:, 2] = pts[:, 2] - dz
        loc[:, 3] = self.p("intensite")

        # passes tournees (un seul lot GPU)
        n = max(1, int(self.p("passes")))
        angles = [2 * math.pi * k / n for k in range(n)]
        t = torch.from_numpy(loc).to(self.device)
        lots = []
        for a in angles:                                   # point tourne de -a : le secteur a passe devant
            ca, sa = math.cos(a), math.sin(a)
            q = t.clone()
            q[:, 0] = ca * t[:, 0] + sa * t[:, 1]
            q[:, 1] = -sa * t[:, 0] + ca * t[:, 1]
            lots.append(q)
        with torch.no_grad():
            cls, reg, dirs = self.reseau(lots)
        smin = self.p("seuil_score")
        B, S, C = [], [], []
        for k, a in enumerate(angles):
            b, s, cl = self.reseau.boites(cls[k], reg[k], dirs[k], seuil_score=smin)
            if not len(b):
                continue
            ca, sa = math.cos(a), math.sin(a)
            x, y = b[:, 0].copy(), b[:, 1].copy()
            b[:, 0], b[:, 1] = ca * x - sa * y, sa * x + ca * y   # retour au repere de la tourelle
            b[:, 6] = b[:, 6] - a                                 # cap de la longueur = pi/2 - r
            B.append(b), S.append(s), C.append(cl)
        if B:
            b, s, cl = np.concatenate(B), np.concatenate(S), np.concatenate(C)
            ok = (s >= self.seuils(cl)) & \
                 (np.hypot(b[:, 0] + c[0], b[:, 1] + c[1]) <= self.p("portee_max"))   # a l'axe de la tourelle
            b, s, cl = b[ok], s[ok], cl[ok]
            k = nms_bev(b, s, 0.1) if len(b) else np.zeros(0, int)   # doublons entre passes / classes
            b, s, cl = b[k], s[k], cl[k]
        else:
            b, s, cl = np.zeros((0, 7)), np.zeros(0), np.zeros(0, int)

        # retour dans le repere du message
        b[:, 0] += c[0]
        b[:, 1] += c[1]
        b[:, 2] += dz
        self.publier(msg.header, b, s, cl, c)
        self.bilan(t0, len(pts), b, cl)

    # ------------------------------------------------------------------ sorties
    def publier(self, entete, b, s, cl, c):
        arr = Detection3DArray()
        arr.header = entete
        mk = MarkerArray()
        efface = Marker()
        efface.header = entete
        efface.action = Marker.DELETEALL
        mk.markers.append(efface)
        for i, (bo, sc, k) in enumerate(zip(b, s, cl)):
            x, y, z0, w, l, h, r = [float(v) for v in bo]
            cap = math.pi / 2 - r                                 # direction de la longueur
            cap = math.atan2(math.sin(cap), math.cos(cap))
            qz, qw = math.sin(cap / 2), math.cos(cap / 2)
            det = Detection3D()
            det.header = entete
            det.bbox.center.position.x, det.bbox.center.position.y, det.bbox.center.position.z = x, y, z0 + h / 2
            det.bbox.center.orientation.z, det.bbox.center.orientation.w = qz, qw
            det.bbox.size.x, det.bbox.size.y, det.bbox.size.z = l, w, h
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = self.noms[k]
            hyp.hypothesis.score = float(sc)
            hyp.pose.pose = det.bbox.center
            det.results.append(hyp)
            det.id = str(i)
            arr.detections.append(det)

            coul = COULEURS.get(self.noms[k], (1.0, 1.0, 1.0))
            m = Marker()
            m.header, m.ns, m.id = entete, "boites", i
            m.type, m.action = Marker.CUBE, Marker.ADD
            m.pose = det.bbox.center
            m.scale.x, m.scale.y, m.scale.z = max(l, 0.05), max(w, 0.05), max(h, 0.05)
            m.color.r, m.color.g, m.color.b, m.color.a = *coul, 0.35
            mk.markers.append(m)
            # aretes (plus lisibles que le cube transparent)
            a = Marker()
            a.header, a.ns, a.id = entete, "aretes", i
            a.type, a.action = Marker.LINE_LIST, Marker.ADD
            a.scale.x = 0.08
            a.color.r, a.color.g, a.color.b, a.color.a = *coul, 1.0
            u = np.array([math.cos(cap), math.sin(cap)]) * l / 2
            v = np.array([-math.sin(cap), math.cos(cap)]) * w / 2
            coins = [np.array([x, y]) + su * u + sv * v for su, sv in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
            for zz in (z0, z0 + h):
                for j in range(4):
                    for p_ in (coins[j], coins[(j + 1) % 4]):
                        a.points.append(Point(x=float(p_[0]), y=float(p_[1]), z=float(zz)))
            for p_ in coins:
                a.points += [Point(x=float(p_[0]), y=float(p_[1]), z=float(z0)),
                             Point(x=float(p_[0]), y=float(p_[1]), z=float(z0 + h))]
            mk.markers.append(a)
            t = Marker()
            t.header, t.ns, t.id = entete, "etiquettes", i
            t.type, t.action = Marker.TEXT_VIEW_FACING, Marker.ADD
            t.pose.position.x, t.pose.position.y, t.pose.position.z = x, y, z0 + h + 1.0
            t.pose.orientation.w = 1.0
            t.scale.z = 1.2
            t.color.r, t.color.g, t.color.b, t.color.a = *coul, 1.0
            dist = math.hypot(x - c[0], y - c[1])
            t.text = f"{self.noms[k].capitalize()} {100 * sc:.0f}%  {dist:.0f} m"
            mk.markers.append(t)
        self.pub_det.publish(arr)
        self.pub_mkr.publish(mk)


def main(args=None):
    rclpy.init(args=args)
    n = DetectionIA()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
