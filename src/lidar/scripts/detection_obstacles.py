#!/usr/bin/env python3
"""
Noeud detection_obstacles : regroupe le nuage SANS SOL en obstacles.

  Entree  : /excavator/lidar/points_sans_sol    (PointCloud2 x,y,z, repere upper_carriage, noeud suppression_sol)
            /tf                                 (poses des pieces de la pelle : fleche, balancier, pince...)
  Sorties : /excavator/lidar/obstacles          (vision_msgs/Detection3DArray : centre + taille de chaque obstacle)
            /excavator/lidar/obstacles_markers  (MarkerArray : enveloppe convexe 2.5D + etiquette, pour RViz)
            /excavator/lidar/obstacles_points   (PointCloud2 : points des obstacles, intensity = numero d'obstacle)

Chaine :
  1. exclusion de la pelle : les points dans les boites du modele 3D (src/vue_360/config/pelle.yaml),
     placees avec les TF de chaque piece -> la fleche et la pince ne sont plus des "obstacles" ;
  2. voxel : un point par cube (barycentre), densite homogene et calcul plus rapide ;
  3. DBSCAN a eps ADAPTATIF a la portee (mesuree depuis le capteur) : les points s'espacent au loin ;
  4. par obstacle : enveloppe convexe au sol (x, y) + hauteur min/max = prisme 2.5D,
     distance horizontale a l'axe de rotation de la tourelle ;
  5. classification par FORME (formes.py) : un petit reseau de neurones lit les dimensions de
     l'enveloppe (hauteur, longueur, largeur, surface...) et donne voiture / engin / personne / autre.
     Entraine sur la simulation : src/lidar/ia/dataset_formes.py puis entrainer_formes.py.
     Sous seuil_classe, l'obstacle reste "obstacle" (classe inconnue). Classe dans results[0] du Detection3D.

  ros2 launch lidar lidar.launch.py
Parametres : config/lidar.yaml
"""
import math
import os
import time

import numpy as np
import rclpy
import rclpy.duration
import rclpy.time
import yaml
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError, cKDTree
from sensor_msgs.msg import PointCloud2, PointField
import sensor_msgs_py.point_cloud2 as pc2
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose
from visualization_msgs.msg import Marker, MarkerArray

QOS_ENTREE = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=5)
QOS_SORTIE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=5)
CHAMPS = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
          for i, n in enumerate(("x", "y", "z", "intensity"))]
COULEURS_CLASSES = {"voiture": (0.2, 0.6, 1.0), "engin": (1.0, 0.6, 0.0), "personne": (1.0, 0.2, 0.2)}
COULEURS = [(0.2, 1.0, 0.2), (1.0, 1.0, 0.2), (1.0, 0.5, 0.0), (1.0, 0.3, 0.8), (0.3, 0.8, 1.0)]


def matrice_tf(t):
    """geometry_msgs/Transform -> matrice 4x4."""
    q, p = t.rotation, t.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    M = np.eye(4)
    M[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    M[:3, 3] = [p.x, p.y, p.z]
    return M


def dbscan(xyz, eps, min_pts):
    """DBSCAN a eps par point : i et j voisins si |pi - pj| <= (eps_i + eps_j) / 2.
    Points coeur = au moins min_pts voisins (lui compris) ; obstacles = composantes connexes
    des points coeur ; un point de bord prend l'obstacle d'un coeur voisin ; le reste = bruit (-1)."""
    n = len(xyz)
    if n == 0:
        return np.zeros(0, int)
    paires = cKDTree(xyz).query_pairs(float(eps.max()), output_type="ndarray")
    if len(paires):
        i, j = paires[:, 0], paires[:, 1]
        ok = np.linalg.norm(xyz[i] - xyz[j], axis=1) <= 0.5 * (eps[i] + eps[j])
        i, j = i[ok], j[ok]
    else:
        i = j = np.zeros(0, int)
    voisins = np.bincount(i, minlength=n) + np.bincount(j, minlength=n) + 1
    coeur = voisins >= min_pts
    cc = coeur[i] & coeur[j]
    g = coo_matrix((np.ones(cc.sum()), (i[cc], j[cc])), shape=(n, n))
    _, comp = connected_components(g, directed=False)
    labels = np.where(coeur, comp, -1)
    # points de bord : rattaches au premier coeur voisin
    for a, b in ((i, j), (j, i)):
        bord = ~coeur[a] & coeur[b] & (labels[a] < 0)
        labels[a[bord]] = comp[b[bord]]
    # renumerote les obstacles 0..k-1 (bruit = -1)
    sortie = np.full(n, -1)
    ok = labels >= 0
    sortie[ok] = np.unique(labels[ok], return_inverse=True)[1]
    return sortie


class DetectionObstacles(Node):

    def __init__(self):
        super().__init__("detection_obstacles")
        d = self.declare_parameter
        d("topic_entree", "/excavator/lidar/points_sans_sol")
        d("prefixe_sortie", "/excavator/lidar")
        d("repere_capteur", "lidar_ouster")
        # exclusion de la pelle (modele 3D de la vue 360)
        d("exclusion_pelle", True)
        d("modele_pelle", "")                      # vide = config/pelle.yaml du paquet vue_360
        d("pieces_pelle", ["lift_boom", "tilt_boom", "tool_body", "gripper_mount", "gripper_frame",
                           "gripper_claw_1", "gripper_claw_2", "left_track", "right_track"])
        d("repere_tourelle", "upper_carriage")
        d("marge_pelle", 0.30)                     # m autour des boites de la pelle
        # voxel
        d("voxel", 0.20)                           # m, 0 = desactive
        # DBSCAN, eps = clip(eps0 + eps_k * portee, eps_min, eps_max)
        d("eps0", 0.5)
        d("eps_k", 0.015)
        d("eps_min", 0.4)
        d("eps_max", 2.0)
        d("min_points_coeur", 3)
        d("min_points_obstacle", 4)
        d("max_points", 20000)                     # garde-fou : au-dela, voxel double pour cette trame
        # classification par forme (vide = desactivee)
        d("classifieur", "~/pelle_ws/dataset/modeles/classif_formes.npz")
        d("seuil_classe", 0.6)                     # probabilite mini, sinon "obstacle"

        g = lambda n: self.get_parameter(n).value
        pre = g("prefixe_sortie")
        self.pub_det = self.create_publisher(Detection3DArray, f"{pre}/obstacles", QOS_SORTIE)
        self.pub_mkr = self.create_publisher(MarkerArray, f"{pre}/obstacles_markers", QOS_SORTIE)
        self.pub_pts = self.create_publisher(PointCloud2, f"{pre}/obstacles_points", QOS_SORTIE)
        self.create_subscription(PointCloud2, g("topic_entree"), self.recevoir, QOS_ENTREE)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.modele = None
        self.poses_monde = {}
        if g("exclusion_pelle"):
            self.charger_modele()
            self.create_subscription(TFMessage, "/tf", self.recevoir_tf, 50)
        self.classifieur = None
        chemin = os.path.expanduser(g("classifieur"))
        if chemin:
            from formes import ClassifieurFormes
            if os.path.exists(chemin):
                self.classifieur = ClassifieurFormes(chemin)
                self.get_logger().info(f"classification par forme : {', '.join(self.classifieur.classes)} ({chemin})")
            else:
                self.get_logger().warn(f"classifieur introuvable ({chemin}) : obstacles non classes")
        self.get_logger().info(f"detection d'obstacles : {g('topic_entree')} -> {pre}/obstacles "
                               f"(voxel {g('voxel')} m, eps {g('eps0')} + {g('eps_k')} x portee, "
                               f"exclusion pelle {'oui' if self.modele else 'non'})")

    def p(self, nom):
        return self.get_parameter(nom).value

    # ------------------------------------------------------------------ modele de la pelle
    def charger_modele(self):
        chemin = self.p("modele_pelle")
        if not chemin:
            try:
                from ament_index_python.packages import get_package_share_directory
                chemin = os.path.join(get_package_share_directory("vue_360"), "config", "pelle.yaml")
            except Exception:
                chemin = ""
        if not chemin or not os.path.exists(chemin):
            self.get_logger().warn("modele de la pelle introuvable : la fleche restera dans les obstacles")
            return
        with open(chemin) as f:
            donnees = yaml.safe_load(f)["pieces"]
        self.modele = {}
        for piece in self.p("pieces_pelle"):
            for b in donnees.get(piece, []):
                self.modele.setdefault(piece, []).append((
                    np.array(b["centre"], float), np.array(b["axes"], float), np.array(b["demi"], float)))
        n = sum(len(v) for v in self.modele.values())
        self.get_logger().info(f"modele de la pelle : {n} boites ({chemin})")

    def recevoir_tf(self, msg):
        tour = self.p("repere_tourelle")
        noms = [tour] + list(self.modele.keys())
        for tf in msg.transforms:
            nom = tf.child_frame_id
            cle = next((p for p in noms if nom == p or nom.endswith("_" + p)), None)
            if cle:
                self.poses_monde[cle] = matrice_tf(tf.transform)

    def masque_pelle(self, pts):
        """True = point sur la pelle (dans une boite du modele, + marge)."""
        dedans = np.zeros(len(pts), bool)
        tour = self.p("repere_tourelle")
        if self.modele is None or tour not in self.poses_monde:
            return dedans
        inv = np.linalg.inv(self.poses_monde[tour])
        marge = self.p("marge_pelle")
        for piece, boites in self.modele.items():
            if piece not in self.poses_monde:
                continue
            T = inv @ self.poses_monde[piece]                   # upper_carriage <- piece
            q = (pts - T[:3, 3]) @ T[:3, :3]                    # points dans le repere de la piece
            for c, axes, demi in boites:
                u = (q - c) @ axes.T                            # coordonnees dans les axes de la boite
                dedans |= np.all(np.abs(u) <= demi + marge, axis=1)
        return dedans

    # ------------------------------------------------------------------ callback
    def recevoir(self, msg):
        t0 = time.perf_counter()
        pts = pc2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True).astype(np.float64)
        n_entree = len(pts)

        n_pelle = 0
        if self.modele is not None and len(pts):
            pelle = self.masque_pelle(pts)
            n_pelle = int(pelle.sum())
            pts = pts[~pelle]

        v = self.p("voxel")
        pts = self.voxel(pts, v)
        if len(pts) > self.p("max_points") and v > 0:
            pts = self.voxel(pts, 2 * v)

        capteur = self.position_capteur(msg.header.frame_id)
        portee = np.linalg.norm(pts - capteur, axis=1)
        eps = np.clip(self.p("eps0") + self.p("eps_k") * portee, self.p("eps_min"), self.p("eps_max"))
        labels = dbscan(pts, eps, int(self.p("min_points_coeur")))

        dets = Detection3DArray(header=msg.header)
        mkr = MarkerArray(markers=[Marker(header=msg.header, action=Marker.DELETEALL)])
        garde = np.zeros(len(pts), bool)
        ident = np.full(len(pts), -1.0)
        amas = [labels == k for k in range(labels.max() + 1 if len(labels) else 0)]
        amas = [m for m in amas if m.sum() >= self.p("min_points_obstacle")]
        noms, probas = ["obstacle"] * len(amas), np.ones(len(amas))
        if self.classifieur is not None and amas:
            from formes import caracteristiques
            cl, pr = self.classifieur.predire(np.array([caracteristiques(pts[m], capteur) for m in amas]))
            for i, (k, q) in enumerate(zip(cl, pr)):
                if q[k] >= self.p("seuil_classe") and self.classifieur.classes[k] != "autre":
                    noms[i], probas[i] = self.classifieur.classes[k], float(q[k])
        n_obs = 0
        for m, nom, proba in zip(amas, noms, probas):
            c = pts[m]
            n_obs += 1
            garde |= m
            ident[m] = n_obs
            lo, hi = c.min(0), c.max(0)
            dist = float(np.hypot(c[:, 0], c[:, 1]).min())      # a l'axe de rotation de la tourelle
            det = Detection3D(header=msg.header)
            det.id = str(n_obs)
            centre = (lo + hi) / 2
            det.bbox.center.position.x, det.bbox.center.position.y, det.bbox.center.position.z = map(float, centre)
            det.bbox.center.orientation.w = 1.0
            det.bbox.size.x, det.bbox.size.y, det.bbox.size.z = map(float, np.maximum(hi - lo, 0.05))
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id, hyp.hypothesis.score = nom, proba
            hyp.pose.pose = det.bbox.center
            det.results.append(hyp)
            dets.detections.append(det)
            coul = COULEURS_CLASSES.get(nom, COULEURS[n_obs % len(COULEURS)])
            mkr.markers.append(self.prisme(c, lo[2], hi[2], msg.header, n_obs, coul))
            mkr.markers.append(self.texte(centre, hi[2], (f"{nom.capitalize()} {100 * proba:.0f}%  " if nom != "obstacle" else f"#{n_obs}  ") + f"{dist:.1f} m", msg.header, n_obs, coul))

        self.pub_det.publish(dets)
        self.pub_mkr.publish(mkr)
        self.publier_points(pts[garde], ident[garde], msg.header)
        ms = (time.perf_counter() - t0) * 1000
        self.get_logger().info(f"{n_entree} pts, {n_pelle} sur la pelle -> {len(pts)} voxels -> "
                               f"{n_obs} obstacle(s) [{', '.join(f'{n} {noms.count(n)}' for n in sorted(set(noms)))}] | {ms:.0f} ms", throttle_duration_sec=2.0)

    def position_capteur(self, repere):
        try:
            tf = self.tf_buffer.lookup_transform(repere, self.p("repere_capteur"), rclpy.time.Time())
            t = tf.transform.translation
            return np.array([t.x, t.y, t.z])
        except TransformException:
            return np.zeros(3)

    @staticmethod
    def voxel(pts, v):
        """Un point par cube de cote v : le barycentre des points du cube."""
        if v <= 0 or len(pts) == 0:
            return pts
        _, inv, n = np.unique(np.floor(pts / v).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        s = np.zeros((len(n), 3))
        np.add.at(s, inv, pts)
        return s / n[:, None]

    # ------------------------------------------------------------------ marqueurs
    @staticmethod
    def prisme(c, z0, z1, entete, ident, coul):
        """Enveloppe convexe au sol (x, y) extrudee de z0 a z1 : fil de fer (LINE_LIST)."""
        xy = c[:, :2]
        try:
            poly = xy[ConvexHull(xy).vertices] if len(xy) >= 3 else xy
        except QhullError:                                     # points alignes : segment
            a, b = xy.min(0), xy.max(0)
            poly = np.array([a, b])
        m = Marker(header=entete, ns="obstacles", id=ident, type=Marker.LINE_LIST, action=Marker.ADD)
        m.pose.orientation.w = 1.0
        m.scale.x = 0.05
        m.color.r, m.color.g, m.color.b = coul
        m.color.a = 1.0
        n = len(poly)
        for k in range(n):
            a, b = poly[k], poly[(k + 1) % n]
            for z in (z0, z1):
                m.points += [Point(x=float(a[0]), y=float(a[1]), z=float(z)), Point(x=float(b[0]), y=float(b[1]), z=float(z))]
            m.points += [Point(x=float(a[0]), y=float(a[1]), z=float(z0)), Point(x=float(a[0]), y=float(a[1]), z=float(z1))]
        return m

    @staticmethod
    def texte(centre, z_haut, txt, entete, ident, coul):
        t = Marker(header=entete, ns="obstacles_texte", id=ident, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
        t.pose.position.x, t.pose.position.y = float(centre[0]), float(centre[1])
        t.pose.position.z = float(z_haut) + 0.6
        t.pose.orientation.w = 1.0
        t.scale.z = 0.6
        t.color.r, t.color.g, t.color.b = coul
        t.color.a = 1.0
        t.text = txt
        return t

    def publier_points(self, pts, ident, entete):
        m = PointCloud2(header=entete, height=1, width=len(pts), fields=CHAMPS, is_bigendian=False,
                        point_step=16, row_step=16 * len(pts), is_dense=True)
        m.data = np.ascontiguousarray(np.column_stack([pts, ident]), dtype=np.float32).tobytes()
        self.pub_pts.publish(m)


def main(args=None):
    rclpy.init(args=args)
    noeud = DetectionObstacles()
    try:
        rclpy.spin(noeud)
    except KeyboardInterrupt:
        pass
    finally:
        noeud.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
