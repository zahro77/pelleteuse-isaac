#!/usr/bin/env python3
"""
Noeud enregistrement_dataset : fabrique un dataset lidar ETIQUETE a partir de la simulation.

En simulation on connait la verite terrain : le script Isaac vehicules/trafic.py ecrit a chaque image
la boite exacte de chaque vehicule et de chaque ouvrier (repere monde, temps de simulation) dans
dataset/verite_terrain.jsonl. Ce noeud :
  1. recoit le nuage BRUT du lidar (/excavator/lidar/points, repere lidar_ouster) ;
  2. prend la verite terrain au MEME temps de simulation (interpolee entre deux images Isaac) ;
  3. passe les boites dans le repere du lidar avec la TF monde -> lidar a l'instant du nuage ;
  4. ajoute le BRAS de la pelle : boites du modele 3D (src/vue_360/config/pelle.yaml) placees par les TF ;
  5. enregistre (format "custom" d'OpenPCDet, + etiquette de chaque point pour la segmentation) :
       <sortie>/points/000123.npy          float32 (N, 4) : x, y, z, intensite (0, Isaac n'en donne pas)
       <sortie>/labels/000123.txt          une boite par ligne : x y z dx dy dz cap classe   (repere lidar)
       <sortie>/etiquettes_points/000123.npy  uint8 (N,) : 0 autre, 1 sol, 2 voiture, 3 engin, 4 personne, 5 bras
       <sortie>/poses/000123.txt           temps + matrice 4x4 monde <- lidar
  6. publie les boites dans RViz (/excavator/lidar/dataset/verite_markers) pour verifier l'alignement.
Seuls les objets vus par au moins min_points points sont ecrits dans labels/.

  ros2 run lidar enregistrement_dataset.py --ros-args -p dossier_sortie:=~/pelle_ws/dataset/session_01
"""
import json
import math
import os
import time
from collections import deque

import numpy as np
import rclpy
import rclpy.duration
import rclpy.time
import yaml
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
import sensor_msgs_py.point_cloud2 as pc2
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from detection_obstacles import matrice_tf

QOS_ENTREE = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=5)
CLASSES = {"voiture": 2, "engin": 3, "personne": 4, "bras": 5}          # 0 autre, 1 sol
COULEURS = {"voiture": (0.2, 0.6, 1.0), "engin": (1.0, 0.6, 0.0), "personne": (1.0, 0.2, 0.2),
            "bras": (0.8, 0.3, 1.0)}


def lacet(R):
    return math.atan2(R[1, 0], R[0, 0])


def dans_boite(pts, c, taille, cap, marge_xy=0.0, z_bas=0.0, z_haut=0.0):
    """Masque des points (repere lidar) dans la boite orientee (centre c, taille L W H, cap)."""
    d = pts[:, :3] - c
    cs, sn = math.cos(cap), math.sin(cap)
    u = d[:, 0] * cs + d[:, 1] * sn
    v = -d[:, 0] * sn + d[:, 1] * cs
    return (np.abs(u) <= taille[0] / 2 + marge_xy) & (np.abs(v) <= taille[1] / 2 + marge_xy) & \
        (d[:, 2] >= -taille[2] / 2 + z_bas) & (d[:, 2] <= taille[2] / 2 + z_haut)


class EnregistrementDataset(Node):

    def __init__(self):
        super().__init__("enregistrement_dataset")
        d = self.declare_parameter
        d("topic_points", "/excavator/lidar/points")
        d("fichier_verite", "~/pelle_ws/dataset/verite_terrain.jsonl")
        d("dossier_sortie", "")                    # vide = ~/pelle_ws/dataset/session_<date>
        d("enregistrer", True)                     # False = seulement afficher / verifier
        d("periode", 0.5)                          # s (temps simu) entre deux trames enregistrees
        d("repere_monde", "world")
        d("decalage_temps", 0.0)                   # s ajoutes au temps du nuage pour lire la verite
        d("min_points", 5)                         # points mini pour garder une boite
        d("portee_max", 75.0)
        d("marge_points", 0.15)                    # m autour des boites pour etiqueter les points
        d("z_sol", 0.15)                           # m : point plus bas (repere monde) = sol
        d("modele_pelle", "")                      # vide = config/pelle.yaml du paquet vue_360
        d("pieces_bras", ["lift_boom", "tilt_boom", "tool_body", "gripper_mount", "gripper_frame",
                          "gripper_claw_1", "gripper_claw_2"])
        d("repere_tourelle", "upper_carriage")

        g = self.p
        self.tf_buffer = Buffer(cache_time=rclpy.duration.Duration(seconds=30))
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.pub_mkr = self.create_publisher(MarkerArray, "/excavator/lidar/dataset/verite_markers", 5)
        self.verite = deque(maxlen=3000)           # (t, {nom: objet})
        self.f_verite, self.pos_verite = None, 0
        self.chemin_verite = os.path.expanduser(g("fichier_verite"))
        self.charger_bras()
        self.poses_monde = {}
        self.create_subscription(TFMessage, "/tf", self.recevoir_tf, 50)

        sortie = g("dossier_sortie") or time.strftime("~/pelle_ws/dataset/session_%Y%m%d_%H%M%S")
        self.sortie = os.path.expanduser(sortie)
        if g("enregistrer"):
            for s in ("points", "labels", "etiquettes_points", "poses"):
                os.makedirs(os.path.join(self.sortie, s), exist_ok=True)
            with open(os.path.join(self.sortie, "classes.json"), "w") as f:
                json.dump({"boites": list(CLASSES), "points": ["autre", "sol"] + list(CLASSES),
                           "format_labels": "x y z dx dy dz cap classe (repere lidar_ouster, cap autour de z)",
                           "format_points": "float32 x y z intensite"}, f, indent=1)
            self.index = len(os.listdir(os.path.join(self.sortie, "points")))
        self.t_dernier = -1e9
        self.stats = {k: 0 for k in CLASSES}
        self.attente = deque(maxlen=60)            # nuages en attente de leur verite terrain
        self.create_subscription(PointCloud2, g("topic_points"), self.empiler, QOS_ENTREE)
        self.create_timer(0.1, self.traiter_attente)
        self.get_logger().info(f"dataset : {g('topic_points')} + {self.chemin_verite} -> "
                               f"{self.sortie if g('enregistrer') else '(pas d enregistrement)'}, "
                               f"une trame toutes les {g('periode')} s")

    def p(self, nom):
        return self.get_parameter(nom).value

    # ------------------------------------------------------------------ bras de la pelle
    def charger_bras(self):
        chemin = self.p("modele_pelle")
        if not chemin:
            from ament_index_python.packages import get_package_share_directory
            chemin = os.path.join(get_package_share_directory("vue_360"), "config", "pelle.yaml")
        with open(chemin) as f:
            pieces = yaml.safe_load(f)["pieces"]
        self.bras, self.boites_bras = {}, {}
        for nom in self.p("pieces_bras"):
            for b in pieces.get(nom, []):
                c, axes, demi = (np.array(b[k], float) for k in ("centre", "axes", "demi"))
                coins = np.array([c + axes.T @ (demi * np.array(s)) for s in
                                  [(i, j, k) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]])
                self.bras.setdefault(nom, []).append(coins)
                self.boites_bras.setdefault(nom, []).append((c, axes, demi))

    def masque_bras(self, pts_tour):
        """Points (repere tourelle) dans les boites des pieces du bras (+ marge)."""
        dedans = np.zeros(len(pts_tour), bool)
        tour = self.p("repere_tourelle")
        if tour not in self.poses_monde:
            return dedans
        inv = np.linalg.inv(self.poses_monde[tour])
        marge = self.p("marge_points")
        for nom, boites in self.boites_bras.items():
            if nom not in self.poses_monde:
                continue
            T = inv @ self.poses_monde[nom]
            q = (pts_tour - T[:3, 3]) @ T[:3, :3]
            for c, axes, demi in boites:
                dedans |= np.all(np.abs((q - c) @ axes.T) <= demi + marge, axis=1)
        return dedans

    def recevoir_tf(self, msg):
        noms = [self.p("repere_tourelle")] + list(self.bras)
        for tf in msg.transforms:
            cle = next((n for n in noms if tf.child_frame_id == n or tf.child_frame_id.endswith("_" + n)), None)
            if cle:
                self.poses_monde[cle] = matrice_tf(tf.transform)

    def boite_bras(self, T_lidar_tour):
        """Boite du bras (repere lidar) : englobe les coins des boites du modele, axes de la tourelle."""
        tour = self.p("repere_tourelle")
        if tour not in self.poses_monde:
            return None
        inv = np.linalg.inv(self.poses_monde[tour])
        coins = []
        for nom, boites in self.bras.items():
            if nom in self.poses_monde:
                T = inv @ self.poses_monde[nom]                     # tourelle <- piece
                for c in boites:
                    coins.append(c @ T[:3, :3].T + T[:3, 3])
        if not coins:
            return None
        coins = np.concatenate(coins) @ T_lidar_tour[:3, :3].T + T_lidar_tour[:3, 3]
        cap = lacet(T_lidar_tour[:3, :3])
        cs, sn = math.cos(cap), math.sin(cap)
        u = coins[:, 0] * cs + coins[:, 1] * sn
        v = -coins[:, 0] * sn + coins[:, 1] * cs
        lo, hi = np.array([u.min(), v.min(), coins[:, 2].min()]), np.array([u.max(), v.max(), coins[:, 2].max()])
        m = (lo + hi) / 2
        centre = np.array([m[0] * cs - m[1] * sn, m[0] * sn + m[1] * cs, m[2]])
        return {"nom": "bras", "classe": "bras", "centre": centre, "taille": hi - lo, "cap": cap}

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

    # ------------------------------------------------------------------ callback
    def empiler(self, msg):
        self.attente.append((msg, time.monotonic()))

    def traiter_attente(self):
        """Isaac ecrit la verite terrain par paquets : un nuage attend (5 s max) que sa verite soit ecrite."""
        self.lire_verite()
        while self.attente:
            msg, recu = self.attente[0]
            t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
            if self.verite and self.verite[-1][0] < t + self.p("decalage_temps") and time.monotonic() - recu < 5.0:
                return
            self.attente.popleft()
            self.recevoir(msg)

    def recevoir(self, msg):
        t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        objets_monde = self.verite_a(t + self.p("decalage_temps"))
        if objets_monde is None:
            if self.verite:
                self.get_logger().warn(f"pas de verite terrain a t={t:.2f} s (fichier : {self.verite[0][0]:.2f}"
                                       f"..{self.verite[-1][0]:.2f} s)", throttle_duration_sec=5)
            else:
                self.get_logger().warn(f"verite terrain vide : {self.chemin_verite} (Isaac en Play ?)",
                                       throttle_duration_sec=5)
            return
        try:
            tf = self.tf_buffer.lookup_transform(msg.header.frame_id, self.p("repere_monde"), msg.header.stamp,
                                                 rclpy.duration.Duration(seconds=0.1))
            tf_tour = self.tf_buffer.lookup_transform(msg.header.frame_id, self.p("repere_tourelle"),
                                                      rclpy.time.Time())
        except TransformException as e:
            self.get_logger().warn(f"TF : {e}", throttle_duration_sec=5)
            return
        T = matrice_tf(tf.transform)                         # lidar <- monde
        R, tr, cap0 = T[:3, :3], T[:3, 3], lacet(T[:3, :3])

        pts = pc2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True).astype(np.float32)
        boites = []
        for o in objets_monde:
            c = R @ np.array(o["centre"]) + tr
            if math.hypot(c[0], c[1]) <= self.p("portee_max"):
                boites.append({**o, "centre": c, "taille": np.array(o["taille"]), "cap": o["cap"] + cap0})
        T_lt = matrice_tf(tf_tour.transform)                 # lidar <- tourelle
        b = self.boite_bras(T_lt)
        if b is not None:
            boites.append(b)

        # etiquettes des points
        etiq = np.zeros(len(pts), np.uint8)
        z_monde = (pts - tr) @ R[:, 2] if len(pts) else np.zeros(0)       # (R^T (p - t)).z
        etiq[z_monde < self.p("z_sol")] = 1
        marge = self.p("marge_points")
        hors_sol = etiq != 1
        for o in boites:
            if o["classe"] == "bras":
                m = self.masque_bras((pts - T_lt[:3, 3]) @ T_lt[:3, :3])
            else:
                m = dans_boite(pts, o["centre"], o["taille"], o["cap"], marge, z_bas=0.12, z_haut=marge)
                # alignement : points dans la boite / points (hors sol) dans la boite elargie de 1 m
                large = dans_boite(pts, o["centre"], o["taille"], o["cap"], 1.0, z_bas=0.12, z_haut=1.0) & hors_sol
                o["alignement"] = m.sum() / max(large.sum(), 1)
            etiq[m] = CLASSES[o["classe"]]
            o["n"] = int(m.sum())
        gardees = [o for o in boites if o["n"] >= self.p("min_points")]
        self.publier(msg.header, boites)

        if not self.p("enregistrer") or t - self.t_dernier < self.p("periode"):
            return
        self.t_dernier = t
        nom = f"{self.index:06d}"
        nuage = np.zeros((len(pts), 4), np.float32)
        nuage[:, :3] = pts
        np.save(os.path.join(self.sortie, "points", nom + ".npy"), nuage)
        np.save(os.path.join(self.sortie, "etiquettes_points", nom + ".npy"), etiq)
        with open(os.path.join(self.sortie, "labels", nom + ".txt"), "w") as f:
            for o in gardees:
                c, s = o["centre"], o["taille"]
                cap = math.atan2(math.sin(o["cap"]), math.cos(o["cap"]))
                f.write(f"{c[0]:.3f} {c[1]:.3f} {c[2]:.3f} {s[0]:.3f} {s[1]:.3f} {s[2]:.3f} {cap:.4f} {o['classe']}\n")
        with open(os.path.join(self.sortie, "poses", nom + ".txt"), "w") as f:
            f.write(f"{t:.4f}\n" + "\n".join(" ".join(f"{v:.6f}" for v in l) for l in np.linalg.inv(T)) + "\n")
        self.index += 1
        for o in gardees:
            self.stats[o["classe"]] += 1
        resume = ", ".join(f"{o['nom']} {o['n']}" + (f" ({100 * o['alignement']:.0f}%)" if "alignement" in o else "")
                           for o in gardees)
        self.get_logger().info(f"#{nom} t={t:.1f}s {len(pts)} pts | {resume}")
        if self.index % 20 == 0:
            self.get_logger().info(f"=== {self.index} trames, boites : " +
                                   ", ".join(f"{k} {v}" for k, v in self.stats.items()))

    def publier(self, entete, boites):
        mk = MarkerArray()
        e = Marker()
        e.header, e.action = entete, Marker.DELETEALL
        mk.markers.append(e)
        for i, o in enumerate(boites):
            c, (L, W, H), cap = o["centre"], o["taille"], o["cap"]
            coul = COULEURS[o["classe"]]
            a = Marker()
            a.header, a.ns, a.id = entete, "verite", i
            a.type, a.action = Marker.LINE_LIST, Marker.ADD
            a.scale.x = 0.06
            a.color.r, a.color.g, a.color.b, a.color.a = *coul, 1.0
            u = np.array([math.cos(cap), math.sin(cap)]) * L / 2
            v = np.array([-math.sin(cap), math.cos(cap)]) * W / 2
            coins = [c[:2] + su * u + sv * v for su, sv in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
            z0, z1 = c[2] - H / 2, c[2] + H / 2
            for j in range(4):
                for zz in (z0, z1):
                    for q in (coins[j], coins[(j + 1) % 4]):
                        a.points.append(Point(x=float(q[0]), y=float(q[1]), z=float(zz)))
                a.points += [Point(x=float(coins[j][0]), y=float(coins[j][1]), z=float(z0)),
                             Point(x=float(coins[j][0]), y=float(coins[j][1]), z=float(z1))]
            mk.markers.append(a)
            t = Marker()
            t.header, t.ns, t.id = entete, "noms", i
            t.type, t.action = Marker.TEXT_VIEW_FACING, Marker.ADD
            t.pose.position.x, t.pose.position.y, t.pose.position.z = float(c[0]), float(c[1]), float(z1 + 0.8)
            t.pose.orientation.w = 1.0
            t.scale.z = 1.0
            t.color.r, t.color.g, t.color.b, t.color.a = *coul, 1.0
            t.text = f"{o['classe']} ({o.get('n', 0)} pts)"
            mk.markers.append(t)
        self.pub_mkr.publish(mk)


def main(args=None):
    rclpy.init(args=args)
    n = EnregistrementDataset()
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
