#!/usr/bin/env python3
"""
Noeud calibration_extrinseque.

1) Publie les TF CALIBREES (statiques) des 4 cameras :
       upper_carriage -> cam_<camera>_optical_calib
   lues dans config/extrinseque/<camera>.yaml (resultat de calibration/calibrer_extrinseque.py).
   Dans RViz2, on les compare aux reperes nominaux cam_<camera>_optical publies par Isaac :
   l'ecart (~1 deg) est l'erreur de montage trouvee par la calibration.

2) Pose de la cible ChArUco vue par chaque camera (controle en direct) :

Entree  : /excavator/cameras/<camera>/image_rect + camera_info_rect
          (sorties de calibration_intrinseque en projection "perspective")
Sortie  : /calibration/<camera>/pose_cible (geometry_msgs/PoseStamped)
          = position et orientation de la cible dans le repere optique de la camera.

Principe de l'extrinseque (etape suivante) : quand la MEME cible est vue au meme instant
par deux cameras A et B, on connait T_A_cible et T_B_cible, donc
    T_A_B = T_A_cible * inverse(T_B_cible)
= position de la camera B dans le repere de la camera A. En accumulant ces mesures dans
les zones communes (avant_gauche/avant_droite, avant_gauche/arriere_gauche, ...), on
obtient la position relative des 4 cameras.

Parametres : cameras (liste), cible (7x5, case 0,70 m, code 0,525 m, DICT_4X4_50 par defaut).
"""
import os

import cv2
import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import StaticTransformBroadcaster


def quaternion(R):
    """Matrice de rotation 3x3 -> quaternion (x, y, z, w)."""
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return x, y, z, w


class CalibrationExtrinseque(Node):

    def __init__(self):
        super().__init__("calibration_extrinseque")
        self.declare_parameter("cameras", ["avant_gauche", "avant_droite", "arriere_gauche", "arriere_droite"])
        self.declare_parameter("prefixe_topic", "/excavator/cameras")
        self.declare_parameter("suffixe", "_perspective")   # image_rect_perspective (pas celle de RViz)
        self.declare_parameter("cases_x", 7)
        self.declare_parameter("cases_y", 5)
        self.declare_parameter("taille_case", 0.70)
        self.declare_parameter("taille_code", 0.525)
        self.declare_parameter("coins_min", 6)
        self.declare_parameter("dossier_extrinseque", "")   # vide = config/extrinseque du paquet

        self.dico = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.cible = cv2.aruco.CharucoBoard_create(
            self.get_parameter("cases_x").value, self.get_parameter("cases_y").value,
            self.get_parameter("taille_case").value, self.get_parameter("taille_code").value, self.dico)
        self.params = cv2.aruco.DetectorParameters_create()   # tolerant au grain du rendu Isaac
        self.params.adaptiveThreshWinSizeMin = 5
        self.params.adaptiveThreshWinSizeMax = 45
        self.params.adaptiveThreshWinSizeStep = 4
        self.params.minMarkerPerimeterRate = 0.01
        self.params.polygonalApproxAccuracyRate = 0.08
        self.params.perspectiveRemovePixelPerCell = 8
        self.params.maxErroneousBitsInBorderRate = 0.6
        self.coins_min = self.get_parameter("coins_min").value

        self.bridge = CvBridge()
        self.infos = {}
        self.pubs = {}
        prefixe = self.get_parameter("prefixe_topic").value.rstrip("/")
        suffixe = self.get_parameter("suffixe").value
        for cam in self.get_parameter("cameras").value:
            base = f"{prefixe}/{cam}"
            self.pubs[cam] = self.create_publisher(PoseStamped, f"/calibration/{cam}/pose_cible", 10)
            self.create_subscription(CameraInfo, f"{base}/camera_info_rect{suffixe}",
                                     lambda m, c=cam: self.infos.__setitem__(c, m), 10)
            self.create_subscription(Image, f"{base}/image_rect{suffixe}", lambda m, c=cam: self.recevoir(c, m), 10)
        self.get_logger().info(f"Pose de la cible ChArUco pour : {list(self.pubs)}")
        self.publier_tf_calibrees(self.get_parameter("cameras").value)

    def publier_tf_calibrees(self, cameras):
        dossier = self.get_parameter("dossier_extrinseque").value or os.path.join(
            get_package_share_directory("calibration"), "config", "extrinseque")
        self.diffuseur = StaticTransformBroadcaster(self)
        tfs = []
        for cam in cameras:
            chemin = os.path.join(dossier, f"{cam}.yaml")
            if not os.path.exists(chemin):
                self.get_logger().warn(f"[{cam}] pas de calibration extrinseque ({chemin})")
                continue
            with open(chemin) as f:
                c = yaml.safe_load(f)
            tf = TransformStamped()
            tf.header.stamp = self.get_clock().now().to_msg()
            tf.header.frame_id = c["parent_frame"]
            tf.child_frame_id = c["child_frame"]
            (tf.transform.translation.x, tf.transform.translation.y,
             tf.transform.translation.z) = (float(v) for v in c["translation"])
            (tf.transform.rotation.x, tf.transform.rotation.y,
             tf.transform.rotation.z, tf.transform.rotation.w) = (float(v) for v in c["rotation_xyzw"])
            tfs.append(tf)
            self.get_logger().info(f"[{cam}] TF calibree {c['parent_frame']} -> {c['child_frame']} "
                                   f"t={c['translation']} rpy={c.get('rpy_xyz_deg')} (RMS {c.get('rms_px')} px)")
        if tfs:
            self.diffuseur.sendTransform(tfs)

    def recevoir(self, cam, msg):
        info = self.infos.get(cam)
        if info is None:
            return
        if info.distortion_model != "plumb_bob":
            self.get_logger().warn(f"[{cam}] image_rect doit etre en projection 'perspective'",
                                   throttle_duration_sec=10)
            return
        K = np.array(info.k).reshape(3, 3)
        gris = cv2.cvtColor(self.bridge.imgmsg_to_cv2(msg, "bgr8"), cv2.COLOR_BGR2GRAY)
        coins, ids, _ = cv2.aruco.detectMarkers(gris, self.dico, parameters=self.params)
        if ids is None:
            return
        n, cc, ic = cv2.aruco.interpolateCornersCharuco(coins, ids, gris, self.cible)
        if not n or n < self.coins_min:
            return
        ok, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(cc, ic, self.cible, K, np.zeros(5), None, None)
        if not ok:
            return
        R, _ = cv2.Rodrigues(rvec)
        pose = PoseStamped()
        pose.header = msg.header                       # repere optique de la camera
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = (float(v) for v in tvec.ravel())
        (pose.pose.orientation.x, pose.pose.orientation.y,
         pose.pose.orientation.z, pose.pose.orientation.w) = (float(v) for v in quaternion(R))
        self.pubs[cam].publish(pose)
        self.get_logger().info(f"[{cam}] cible a {np.linalg.norm(tvec):.2f} m ({n} coins)",
                               throttle_duration_sec=2)


def main():
    rclpy.init()
    noeud = CalibrationExtrinseque()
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
