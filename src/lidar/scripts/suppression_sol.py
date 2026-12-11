#!/usr/bin/env python3
"""
Noeud suppression_sol : enleve le sol du nuage du lidar Ouster de la pelle.

  Entree  : /excavator/lidar/points          (PointCloud2 x,y,z, repere lidar_ouster, 20 Hz)
  Sorties : /excavator/lidar/points_sans_sol (obstacles, repere upper_carriage, meme horodatage)
            /excavator/lidar/sol             (sol seul, publie seulement s'il est ecoute)

Chaine : TF -> upper_carriage, filtre de portee + ROI z, exclusion de la tourelle,
         voxel (option), suppression du sol (plan RANSAC ou grille),
         filtre des points "fantomes" (reflets du lidar sur le toit de la tourelle : lignes isolees
         d'un seul anneau, sans voisin sur les anneaux d'a cote ; un vrai objet touche plusieurs anneaux).

  ros2 launch lidar lidar.launch.py
Parametres : config/lidar.yaml
"""
import time

import numpy as np
import rclpy
from scipy.spatial import cKDTree
import rclpy.duration
import rclpy.time
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2, PointField
import sensor_msgs_py.point_cloud2 as pc2
from tf2_ros import Buffer, TransformException, TransformListener

QOS_ENTREE = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=5)
QOS_SORTIE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=5)

CHAMPS = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate("xyz")]


def matrice_tf(tf):
    """geometry_msgs/TransformStamped -> matrice 4x4."""
    q, t = tf.transform.rotation, tf.transform.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    M = np.eye(4)
    M[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    M[:3, 3] = [t.x, t.y, t.z]
    return M


class SuppressionSol(Node):

    def __init__(self):
        super().__init__("suppression_sol")
        d = self.declare_parameter
        d("topic_entree", "/excavator/lidar/points")
        d("topic_sortie", "/excavator/lidar/points_sans_sol")
        d("topic_sol", "/excavator/lidar/sol")
        d("repere_cible", "upper_carriage")
        d("portee_min", 0.5)
        d("portee_max", 75.0)
        d("roi_z_min", -4.0)
        d("roi_z_max", 20.0)
        d("voxel", 0.0)
        d("exclusion_tourelle", True)
        d("boite_tourelle_min", [-5.3, -2.5, -0.75])
        d("boite_tourelle_max", [3.0, 2.5, 3.45])
        d("methode_sol", "plan")
        d("percentile_sol", 5.0)
        d("bande_candidats", 1.0)
        d("tolerance_plan", 0.10)
        d("iterations_ransac", 80)
        d("echantillon_ransac", 4000)
        d("inclinaison_max_deg", 15.0)
        d("marge_sol", 0.15)
        d("taille_cellule", 1.0)
        d("montee_max_cellule", 0.5)
        d("filtre_fantomes", True)
        d("anneaux_lidar", 128)                     # OS0-128
        d("champ_vertical_deg", 90.0)               # +-45 deg
        d("fantomes_k_rayon", 2.5)                  # rayon de recherche = k x ecart entre deux anneaux a cette portee
        d("fantomes_rayon_min", 0.4)                # m
        d("fantomes_voisins", 16)                   # voisins examines par point

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        g = lambda n: self.get_parameter(n).value
        self.pub = self.create_publisher(PointCloud2, g("topic_sortie"), QOS_SORTIE)
        self.pub_sol = self.create_publisher(PointCloud2, g("topic_sol"), QOS_SORTIE)
        self.create_subscription(PointCloud2, g("topic_entree"), self.recevoir, QOS_ENTREE)
        self.rng = np.random.default_rng(0)             # deterministe : resultats reproductibles
        self.n_recus = 0
        self.dernier_plan = None
        self.get_logger().info(f"suppression du sol : {g('topic_entree')} -> {g('topic_sortie')} "
                               f"(repere {g('repere_cible')}, methode {g('methode_sol')})")

    def p(self, nom):
        return self.get_parameter(nom).value

    # ------------------------------------------------------------------ callback
    def recevoir(self, msg):
        t0 = time.perf_counter()
        self.n_recus += 1
        cible = self.p("repere_cible")
        try:
            tf = self.tf_buffer.lookup_transform(cible, msg.header.frame_id, rclpy.time.Time(),
                                                 timeout=rclpy.duration.Duration(seconds=0.05))
        except TransformException as e:
            self.get_logger().warn(f"TF {msg.header.frame_id} -> {cible} indisponible : {e}",
                                   throttle_duration_sec=2.0)
            return
        M = matrice_tf(tf)
        capteur = M[:3, 3]

        brut = pc2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)
        if len(brut) == 0:
            return
        pts = brut.astype(np.float64) @ M[:3, :3].T + capteur      # -> repere de la tourelle
        n_brut = len(pts)

        pts = self.filtre_initial(pts, capteur)
        pts = self.voxel(pts)
        sol = self.masque_sol(pts) if len(pts) >= 50 else np.zeros(len(pts), bool)
        obstacles = pts[~sol]
        n_fantomes = 0
        if self.p("filtre_fantomes") and len(obstacles) > 1:
            garde = self.masque_fantomes(obstacles, capteur, M[:3, :3])
            n_fantomes = int((~garde).sum())
            obstacles = obstacles[garde]

        entete = msg.header
        entete.frame_id = cible
        self.publier(self.pub, obstacles, entete)
        if self.pub_sol.get_subscription_count() > 0:
            self.publier(self.pub_sol, pts[sol], entete)

        ms = (time.perf_counter() - t0) * 1000
        plan = ""
        if self.dernier_plan is not None:
            a, b, c = self.dernier_plan
            plan = f" | sol z={c:+.2f} m, pente {np.degrees(np.arctan(np.hypot(a, b))):.2f} deg"
        self.get_logger().info(f"{n_brut} pts -> {len(pts)} apres filtres -> {len(obstacles)} obstacles, "
                               f"{int(sol.sum())} sol, {n_fantomes} fantomes{plan} | {ms:.0f} ms",
                               throttle_duration_sec=2.0)

    # ------------------------------------------------------------------ filtres
    def filtre_initial(self, pts, capteur):
        d2 = ((pts - capteur) ** 2).sum(1)
        garde = ((d2 >= self.p("portee_min") ** 2) & (d2 <= self.p("portee_max") ** 2) &
                 (pts[:, 2] >= self.p("roi_z_min")) & (pts[:, 2] <= self.p("roi_z_max")))
        if self.p("exclusion_tourelle"):
            lo = np.asarray(self.p("boite_tourelle_min"), float)
            hi = np.asarray(self.p("boite_tourelle_max"), float)
            garde &= ~np.all((pts >= lo) & (pts <= hi), axis=1)
        return pts[garde]

    def voxel(self, pts):
        v = self.p("voxel")
        if v <= 0 or len(pts) == 0:
            return pts
        c = np.floor(pts / v).astype(np.int64)
        _, idx = np.unique(c, axis=0, return_index=True)
        return pts[np.sort(idx)]

    # ------------------------------------------------------------------ sol
    def masque_sol(self, pts):
        """True = point du sol. Plan RANSAC sur la tranche basse ; repli sur un seuil plat."""
        z = pts[:, 2]
        niveau = float(np.percentile(z, self.p("percentile_sol")))
        marge = self.p("marge_sol")
        plan = self.plan_ransac(pts, niveau)
        if plan is None:                                     # repli : niveau horizontal
            self.dernier_plan = (0.0, 0.0, niveau)
            return z <= niveau + marge
        self.dernier_plan = plan
        a, b, c = plan
        h = z - (a * pts[:, 0] + b * pts[:, 1] + c)          # hauteur au-dessus du plan du sol
        if self.p("methode_sol") != "grille":
            return h <= marge
        # Grille : sol local par cellule = plus bas point de la cellule, BORNE par plan + montee_max
        # (sinon une surface plane en hauteur - toit, plateau de camion - serait son propre sol).
        cell = self.p("taille_cellule")
        ij = np.floor(pts[:, :2] / cell).astype(np.int64)
        _, inv = np.unique(ij, axis=0, return_inverse=True)
        bas = np.full(inv.max() + 1, np.inf)
        np.minimum.at(bas, inv, h)
        bas = np.minimum(bas, self.p("montee_max_cellule"))
        return h <= bas[inv] + marge

    def plan_ransac(self, pts, niveau):
        """Plan z = a.x + b.y + c ajuste par RANSAC sur les points bas, puis moindres carres."""
        cand = pts[pts[:, 2] < niveau + self.p("bande_candidats")]
        if len(cand) < 50:
            return None
        A = np.column_stack([cand[:, 0], cand[:, 1], np.ones(len(cand))])
        zc = cand[:, 2]
        n_ech = min(len(cand), int(self.p("echantillon_ransac")))
        ech = self.rng.choice(len(cand), n_ech, replace=False)
        tol = self.p("tolerance_plan")
        meilleur, n_max = None, 0
        for _ in range(int(self.p("iterations_ransac"))):
            i = self.rng.choice(len(cand), 3, replace=False)
            if abs(np.linalg.det(A[i])) < 1e-6:              # points alignes
                continue
            coef = np.linalg.solve(A[i], zc[i])
            n = int((np.abs(A[ech] @ coef - zc[ech]) < tol).sum())
            if n > n_max:
                n_max, meilleur = n, coef
        if meilleur is None or n_max < 30:
            return None
        inl = np.abs(A @ meilleur - zc) < tol                # affinage sur TOUS les candidats
        coef, *_ = np.linalg.lstsq(A[inl], zc[inl], rcond=None)
        if np.hypot(coef[0], coef[1]) > np.tan(np.radians(self.p("inclinaison_max_deg"))):
            return None                                      # trop incline : ce n'est pas un sol
        return tuple(float(v) for v in coef)

    # ------------------------------------------------------------------ fantomes
    def masque_fantomes(self, pts, capteur, R):
        """True = point garde : parmi ses voisins proches, au moins un vient d'un AUTRE anneau du lidar.
        Les reflets forment des lignes d'un seul anneau ; un vrai objet (voiture, personne, poteau, bras)
        est touche par plusieurs anneaux voisins. Rayon adapte a la portee (les anneaux s'ecartent au loin)."""
        d = (pts - capteur) @ R                                  # repere du lidar
        r = np.linalg.norm(d, axis=1)
        pas = self.p("champ_vertical_deg") / (self.p("anneaux_lidar") - 1)
        demi = self.p("champ_vertical_deg") / 2
        anneau = np.round((np.degrees(np.arcsin(np.clip(d[:, 2] / np.maximum(r, 1e-6), -1, 1))) + demi) / pas)
        rayon = np.maximum(self.p("fantomes_rayon_min"), self.p("fantomes_k_rayon") * r * np.radians(pas))
        k = min(int(self.p("fantomes_voisins")) + 1, len(pts))
        dist, idx = cKDTree(pts).query(pts, k=k)
        dist, idx = dist[:, 1:], idx[:, 1:]
        return ((anneau[idx] != anneau[:, None]) & (dist <= rayon[:, None])).any(1)

    # ------------------------------------------------------------------ sortie
    @staticmethod
    def publier(pub, pts, entete):
        m = PointCloud2()
        m.header = entete
        m.height, m.width = 1, len(pts)
        m.fields = CHAMPS
        m.is_bigendian = False
        m.point_step = 12
        m.row_step = 12 * len(pts)
        m.is_dense = True
        m.data = np.ascontiguousarray(pts, dtype=np.float32).tobytes()
        pub.publish(m)


def main(args=None):
    rclpy.init(args=args)
    noeud = SuppressionSol()
    try:
        rclpy.spin(noeud)
    except KeyboardInterrupt:
        pass
    finally:
        noeud.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
