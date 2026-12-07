#!/usr/bin/env python3
"""
Noeud stitching_360 : assemble les 4 cameras fisheye en UNE vue 360 autour de la pelle.

Entrees : /excavator/cameras/<camera>/image_raw (4 cameras, synchronisees par horodatage)
Sorties : /excavator/vue_360/panorama  panorama cylindrique 360 (0 deg = devant la cabine, au centre)
          /excavator/vue_360/coutures  debug : couleur par camera + coutures (si quelqu'un ecoute)
          /excavator/vue_360/dessus    debug : vue du sol de dessus (si quelqu'un ecoute)

Geometrie : voir geometrie.py (oeil virtuel + bol + calibrations du paquet "calibration").
Sans fusion pour l'instant : chaque pixel vient de la camera la mieux placee.

La pelle elle-meme (fleche, balancier, outil, pince) est projetee sur son MODELE 3D
(config/pelle.yaml, boites mesurees dans la scene USD) place avec les TF de chaque piece
(publiees par le graphe Isaac, parent World). Sans cela, la fleche - proche et vue par les
deux cameras avant depuis des directions tres differentes - disparaissait aux coutures.
La zone de la fleche est recalculee seulement quand une piece a bouge.
"""
import os
import threading
import time

import cv2
import message_filters
import numpy as np
import rclpy
from tf2_msgs.msg import TFMessage
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from profondeur import Profondeur
from geometrie import (CAMERAS, Bol, Camera, ModelePelle, PanoramaPelle, Tables, conversions_panorama,
                       directions_panorama, points_dessus)

PIECES = ["lift_boom", "tilt_boom", "tool_body", "gripper_mount", "gripper_frame",
          "gripper_claw_1", "gripper_claw_2"]


def matrice_tf(tf):
    q, t = tf.transform.rotation, tf.transform.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = [t.x, t.y, t.z]
    return T


class Stitching360(Node):

    def __init__(self):
        super().__init__("vue_360")
        p = self.declare_parameter
        p("cameras", CAMERAS)
        p("prefixe_topic", "/excavator/cameras")
        p("dossier_calibration", "")
        p("oeil_x", -1.45); p("oeil_y", 0.0); p("hauteur_oeil", 1.5); p("hauteur_sol", -1.86)
        p("rayon_sol", 1000.0); p("courbure", 0.02)
        p("resolution_deg", 0.1); p("elev_min_deg", -20.0); p("elev_max_deg", 30.0)
        p("angle_max_deg", 100.0)
        p("dessus_cote_m", 30.0); p("dessus_resolution_m", 0.03)
        p("slop_s", 0.1)
        p("pieces_pelle", PIECES)          # pieces projetees sur leur modele 3D ([] = desactive)
        p("modele_pelle", "")              # vide = config/pelle.yaml du paquet
        p("repere_tourelle", "upper_carriage")
        p("seuil_mouvement_m", 0.01)       # recalcul de la zone pelle au-dela de ce deplacement
        p("prefixe_sortie", "/excavator/vue_360")
        p("profondeur_adaptative", True)   # distance des objets aux coutures (stereo entre cameras voisines)
        p("periode_profondeur_s", 0.5)
        g = lambda n: self.get_parameter(n).value

        dossier = g("dossier_calibration") or os.path.join(get_package_share_directory("calibration"), "config")
        self.cameras = [Camera(nom, dossier) for nom in g("cameras")]
        oeil = (g("oeil_x"), g("oeil_y"), g("hauteur_sol") + g("hauteur_oeil"))
        bol = Bol(oeil, g("hauteur_sol"), g("rayon_sol"), g("courbure"))

        t0 = time.perf_counter()
        args = (g("resolution_deg"), g("elev_min_deg"), g("elev_max_deg"))
        d, forme = directions_panorama(*args)
        self.panorama = Tables(self.cameras, bol.intersecter(d), forme, g("angle_max_deg"))
        t_bol = bol.derniere_distance.copy()
        self.pelle = PanoramaPelle(self.panorama, self.cameras, oeil, d, t_bol,
                                   conversions_panorama(*args), g("angle_max_deg"))
        self.profondeur = Profondeur(self.panorama, self.cameras, oeil, d, t_bol, g("angle_max_deg")) \
            if g("profondeur_adaptative") else None
        self.verrou = threading.Lock()          # protege la construction des tables
        self.boites = None                      # dernieres boites de la pelle
        self.derniers_gris = None
        P, forme_d = points_dessus(oeil, g("hauteur_sol"), g("dessus_cote_m"), g("dessus_resolution_m"))
        self.dessus = Tables(self.cameras, P, forme_d, g("angle_max_deg"))
        self.get_logger().info(
            f"tables pretes en {time.perf_counter() - t0:.1f} s : panorama {forme[1]}x{forme[0]}, "
            f"dessus {forme_d[1]}x{forme_d[0]}, oeil ({oeil[0]:.2f}, {oeil[1]:.2f}, {oeil[2]:.2f}) m")

        # modele 3D de la pelle + TF des pieces
        self.pieces = list(g("pieces_pelle"))
        chemin = g("modele_pelle") or os.path.join(get_package_share_directory("vue_360"), "config", "pelle.yaml")
        self.modele = ModelePelle(chemin, self.pieces) if self.pieces else None
        self.repere = g("repere_tourelle")
        self.seuil = float(g("seuil_mouvement_m"))
        self.poses_utilisees = None
        # Isaac publie les pieces dans /tf avec le parent "world" et des noms "World_excavator_<piece>",
        # et la tourelle avec un nom VIDE : on lit /tf directement et on reconnait les noms par suffixe.
        self.poses_monde = {}
        self.create_subscription(TFMessage, "/tf", self.recevoir_tf, 50)

        self.bridge = CvBridge()
        sortie = g("prefixe_sortie").rstrip("/")
        self.pub_pano = self.create_publisher(Image, f"{sortie}/panorama", 2)
        self.pub_coutures = self.create_publisher(Image, f"{sortie}/coutures", 2)
        self.pub_dessus = self.create_publisher(Image, f"{sortie}/dessus", 2)

        prefixe = g("prefixe_topic").rstrip("/")
        abos = [message_filters.Subscriber(self, Image, f"{prefixe}/{c.nom}/image_raw",
                                           qos_profile=qos_profile_sensor_data) for c in self.cameras]
        self.synchro = message_filters.ApproximateTimeSynchronizer(abos, queue_size=6, slop=g("slop_s"))
        self.synchro.registerCallback(self.recevoir)
        self.n, self.duree = 0, 0.0
        if self.profondeur is not None:
            threading.Thread(target=self.boucle_profondeur, args=(float(g("periode_profondeur_s")),),
                             daemon=True).start()
            self.get_logger().info(f"profondeur adaptative : {len(self.profondeur.coutures)} coutures, "
                                   f"{len(self.profondeur.u)} distances de {1 / self.profondeur.u[-1]:.0f} m a l'infini")

    def reconstruire(self):
        """Tables finales = bol (+ profondeur aux coutures) puis pieces de la pelle par-dessus."""
        if self.boites is not None:
            self.pelle.mettre_a_jour(*self.boites)
        else:
            T = self.panorama
            T.carte = cv2.convertMaps(T.mx, T.my, cv2.CV_16SC2)

    def boucle_profondeur(self, periode):
        """Fil separe : estime la distance des objets aux coutures et met a jour les tables."""
        while rclpy.ok():
            t0 = time.perf_counter()
            gris = self.derniers_gris
            if gris is not None:
                try:
                    self.profondeur.estimer(gris)
                    T = self.panorama
                    mx, my = T.mx_bol.copy(), T.my_bol.copy()
                    self.profondeur.appliquer(mx, my, T.choix_base.reshape(T.forme))
                    with self.verrou:
                        T.mx, T.my = mx, my
                        self.reconstruire()
                    dist = [c.distances_colonnes for c in self.profondeur.coutures]
                    proches = [f"{d[np.isfinite(d)].min():.0f} m" if np.isfinite(d).any() else "-" for d in dist]
                    self.get_logger().info(f"profondeur aux coutures en {1000 * (time.perf_counter() - t0):.0f} ms ; "
                                           f"objet le plus proche par couture : {proches}", throttle_duration_sec=10)
                except Exception as exc:   # ne jamais tuer le fil
                    self.get_logger().error(f"profondeur : {exc}", throttle_duration_sec=10)
            time.sleep(max(0.05, periode - (time.perf_counter() - t0)))

    def recevoir(self, *msgs):
        t0 = time.perf_counter()
        images = [self.bridge.imgmsg_to_cv2(m, desired_encoding="rgb8") for m in msgs]
        if len({im.shape for im in images}) != 1:
            self.get_logger().warn("images de tailles differentes", throttle_duration_sec=10)
            return
        entete = msgs[0].header
        if self.profondeur is not None:
            self.derniers_gris = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32) for im in images]
        self.suivre_pelle(entete.stamp)
        entete.frame_id = self.repere
        pano = self.panorama.rendre(images)
        self.publier(self.pub_pano, pano, entete)
        if self.pub_coutures.get_subscription_count():
            self.publier(self.pub_coutures, self.panorama.image_coutures(pano), entete)
        if self.pub_dessus.get_subscription_count():
            self.publier(self.pub_dessus, self.dessus.image_coutures(self.dessus.rendre(images)), entete)
        self.n += 1
        self.duree += time.perf_counter() - t0
        if self.n % 50 == 0:
            ecart = max(abs((m.header.stamp.sec - msgs[0].header.stamp.sec) +
                            (m.header.stamp.nanosec - msgs[0].header.stamp.nanosec) * 1e-9) for m in msgs)
            self.get_logger().info(f"{self.n} vues 360 ; {1000 * self.duree / self.n:.1f} ms par vue ; "
                                   f"ecart entre les 4 images {1000 * ecart:.0f} ms")

    def recevoir_tf(self, msg):
        for tf in msg.transforms:
            nom = tf.child_frame_id
            if nom in ("", self.repere) or nom.endswith("_" + self.repere):
                cle = self.repere
            else:
                cle = next((p for p in self.pieces if nom == p or nom.endswith("_" + p)), None)
            if cle:
                self.poses_monde[cle] = matrice_tf(tf)

    def suivre_pelle(self, stamp):
        """Pose des pieces dans le repere de la tourelle ; recalcule la zone pelle si elle a bouge."""
        if self.modele is None:
            return
        manquent = [p for p in [self.repere] + self.pieces if p not in self.poses_monde]
        if manquent:
            self.get_logger().warn(f"TF manquantes dans /tf : {manquent} -> pelle non modelisee "
                                   "(graphe Isaac a jour ?)", throttle_duration_sec=15)
            return
        inv = np.linalg.inv(self.poses_monde[self.repere])
        poses = {p: inv @ self.poses_monde[p] for p in self.pieces}
        if self.poses_utilisees is not None and all(
                np.abs(poses[p] - self.poses_utilisees[p]).max() < self.seuil for p in self.pieces):
            return
        t0 = time.perf_counter()
        with self.verrou:
            self.boites = self.modele.boites(poses)
            self.reconstruire()
        self.poses_utilisees = poses
        self.get_logger().info(f"zone pelle recalculee en {1000 * (time.perf_counter() - t0):.0f} ms",
                               throttle_duration_sec=5)

    def publier(self, pub, image, entete):
        msg = self.bridge.cv2_to_imgmsg(np.ascontiguousarray(image), encoding="rgb8")
        msg.header = entete
        pub.publish(msg)


def main():
    rclpy.init()
    noeud = Stitching360()
    try:
        rclpy.spin(noeud)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        noeud.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
