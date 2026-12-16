#!/usr/bin/env python3
"""
Noeud projection_lidar_camera : superpose le nuage lidar sur l'image fisheye BRUTE d'une camera,
pour verifier la calibration lidar <-> camera (etape 0 de la fusion).

  Entrees : /excavator/cameras/<camera>/image_raw     (fisheye 960x600)
            /excavator/lidar/points                    (ou points_sans_sol : parametre topic_lidar)
            /tf                                        (lidar -> upper_carriage)
  Sortie  : /excavator/cameras/<camera>/lidar_superpose (Image : points colores par distance,
                                                         rouge = pres, bleu = loin)

Chaine de reperes (aucune calibration nouvelle : tout est deja dans upper_carriage) :
  lidar_ouster --TF--> upper_carriage --extrinseque camera (config/extrinseque/<camera>.yaml du paquet
  calibration)--> repere optique camera (x droite, y bas, z devant) --modele de Mei
  (config/intrinseque/<camera>_omnidir.yaml)--> pixel.
Le nuage choisi est celui dont l'horodatage est le plus proche de l'image (memes pas de simulation).

Si la calibration est bonne : les points tombent pile sur les objets (bords des vehicules, ouvriers,
colonnes), les anneaux du sol suivent le sol, la fleche de la pelle est couverte de points.

  ros2 run vue_360 projection_lidar_camera.py --ros-args -p camera:=avant_gauche
  rqt_image_view /excavator/cameras/avant_gauche/lidar_superpose
"""
import math
import os
from collections import deque

import cv2
import numpy as np
import rclpy
import rclpy.time
import sensor_msgs_py.point_cloud2 as pc2
import yaml
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, PointCloud2
from tf2_ros import Buffer, TransformException, TransformListener


def quat_vers_matrice(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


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


class ProjectionLidarCamera(Node):

    def __init__(self):
        super().__init__("projection_lidar_camera")
        d = self.declare_parameter
        d("camera", "avant_gauche")
        d("prefixe_topic", "/excavator/cameras")
        d("topic_lidar", "/excavator/lidar/points")
        d("repere_tourelle", "upper_carriage")
        d("dossier_calibration", "")               # vide = config/ du paquet calibration
        d("angle_max_deg", 100.0)                  # au-dela du champ calibre : points ignores
        d("distance_max", 60.0)                    # m : couleur bleue a cette distance
        d("taille_point", 2)
        d("sortie", "lidar_superpose")             # topic de sortie : <prefixe>/<camera>/<sortie>
        g = lambda n: self.get_parameter(n).value

        self.camera = g("camera")
        dossier = g("dossier_calibration")
        if not dossier:
            from ament_index_python.packages import get_package_share_directory
            dossier = os.path.join(get_package_share_directory("calibration"), "config")
        fs = cv2.FileStorage(os.path.join(dossier, "intrinseque", f"{self.camera}_omnidir.yaml"),
                             cv2.FILE_STORAGE_READ)
        self.K, self.xi, self.D = fs.getNode("K").mat(), float(fs.getNode("xi").mat()[0, 0]), \
            fs.getNode("D").mat().ravel()
        fs.release()
        ext = yaml.safe_load(open(os.path.join(dossier, "extrinseque", f"{self.camera}.yaml")))
        R_uc_cam = quat_vers_matrice(*ext["rotation_xyzw"])              # upper_carriage <- camera
        t_uc_cam = np.array(ext["translation"], float)
        self.R_cam_uc, self.t_cam_uc = R_uc_cam.T, -R_uc_cam.T @ t_uc_cam  # camera <- upper_carriage
        self.angle_max = math.radians(g("angle_max_deg"))

        self.bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.nuages = deque(maxlen=10)                                    # (temps, msg)
        base = f"{g('prefixe_topic').rstrip('/')}/{self.camera}"
        self.pub = self.create_publisher(Image, f"{base}/{g('sortie')}", 2)
        self.create_subscription(PointCloud2, g("topic_lidar"), self.recevoir_nuage, qos_profile_sensor_data)
        self.create_subscription(Image, f"{base}/image_raw", self.recevoir_image, qos_profile_sensor_data)
        self.n = 0
        self.get_logger().info(f"[{self.camera}] {g('topic_lidar')} + {base}/image_raw -> {base}/{g('sortie')} "
                               f"(extrinseque : rms {ext.get('rms_px', '?')} px)")

    def recevoir_nuage(self, msg):
        t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        self.nuages.append((t, msg))

    def recevoir_image(self, msg):
        if not self.nuages:
            return
        t_img = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        t_nuage, nuage = min(self.nuages, key=lambda c: abs(c[0] - t_img))
        try:
            tf = self.tf_buffer.lookup_transform(self.p("repere_tourelle"), nuage.header.frame_id, rclpy.time.Time())
        except TransformException as e:
            self.get_logger().warn(f"TF {nuage.header.frame_id} -> tourelle : {e}", throttle_duration_sec=5)
            return
        q, tr = tf.transform.rotation, tf.transform.translation
        R_uc_l = quat_vers_matrice(q.x, q.y, q.z, q.w)
        pts = pc2.read_points_numpy(nuage, field_names=("x", "y", "z"), skip_nans=True).astype(np.float64)
        p_uc = pts @ R_uc_l.T + np.array([tr.x, tr.y, tr.z])
        p_cam = p_uc @ self.R_cam_uc.T + self.t_cam_uc
        u, v, ok = projeter_mei(p_cam, self.K, self.xi, self.D, self.angle_max)

        img = self.bridge.imgmsg_to_cv2(msg, "bgr8").copy()
        h, w = img.shape[:2]
        ok &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
        dist = np.linalg.norm(p_cam[ok], axis=1)
        u, v = u[ok].astype(int), v[ok].astype(int)
        # couleur par distance (rouge = pres) ; les points loin d'abord, les proches dessines par-dessus
        niveau = np.clip(255 * dist / self.p("distance_max"), 0, 255).astype(np.uint8)
        couleurs = cv2.applyColorMap(255 - niveau[:, None], cv2.COLORMAP_JET)[:, 0]
        ordre = np.argsort(-dist)
        r = int(self.p("taille_point"))
        for i in ordre:
            cv2.circle(img, (int(u[i]), int(v[i])), r, tuple(int(c) for c in couleurs[i]), -1)
        cv2.putText(img, f"{self.camera} : {len(ordre)} points lidar, decalage {1000 * abs(t_nuage - t_img):.0f} ms",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        sortie = self.bridge.cv2_to_imgmsg(img, "bgr8")
        sortie.header = msg.header
        self.pub.publish(sortie)
        self.n += 1
        if self.n % 50 == 1:
            self.get_logger().info(f"{len(ordre)} points projetes, decalage image/nuage {1000 * abs(t_nuage - t_img):.0f} ms")

    def p(self, nom):
        return self.get_parameter(nom).value


def main(args=None):
    rclpy.init(args=args)
    n = ProjectionLidarCamera()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
