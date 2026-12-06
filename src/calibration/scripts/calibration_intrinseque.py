#!/usr/bin/env python3
"""
Noeud calibration_intrinseque : redresse l'image fisheye d'UNE camera Owl.

Entree  : /excavator/cameras/<camera>/image_raw        (image fisheye brute, 960x600)
Sortie  : /excavator/cameras/<camera>/image_rect       (image redressee)
          /excavator/cameras/<camera>/camera_info_rect (parametres de l'image redressee)

Modele : omnidirectionnel de Mei (cv2.omnidir), parametres K, xi, D lus dans
config/intrinseque/<camera>_omnidir.yaml (resultat de calibration/calibrer_omnidir.py).

Projections possibles (parametre "projection") :
  - perspective : comme une camera "normale" (lignes droites = droites), champ limite
                  par "champ_deg" (120 deg par defaut) ;
  - panorama    : equirectangulaire, poles a la VERTICALE de la camera : colonne = longitude
                  (-lon_deg..+lon_deg), ligne = latitude (+lat_deg..-lat_deg). Horizon et
                  verticales droits, tout le champ de l'objectif ;
  - cylindrique : comme panorama mais ligne = tan(latitude) : verticales ET horizon droits,
                  objets moins ecrases en haut/bas, champ vertical plus limite.
  (Pas de cv2.omnidir.RECTIFY_LONGLATI : ses poles sont sur l'axe horizontal X de la camera,
   ce qui courbe l'horizon et etire les bords gauche/droit en trainees.)

Les rayons a plus de "angle_max_deg" de l'axe (non couverts par les images de calibration)
et ceux qui tombent hors du capteur restent noirs.

La table "pixel redresse -> pixel brut" est calculee une seule fois (au premier message),
puis chaque image est redressee par un simple cv2.remap.

Stabilisation sur la gravite (parametre "stabilisation", "horizon lock") :
  la vue est construite dans un repere "a niveau" (y = verticale vers le bas, z = cap de la
  camera dans le plan horizontal), puis tournee dans le repere de la camera avec
      R_monde_cam = R_monde_upper (IMU /excavator/imu, a l'instant de l'image)
                  * R_upper_cam   (calibration extrinseque, config/extrinseque/<camera>.yaml)
  -> l'horizon reste droit et a la meme hauteur quand la pelle penche.
  Synchronisation : l'orientation IMU est interpolee (slerp) au stamp de l'image (meme
  horloge de simulation). Sans IMU recue : seule l'inclinaison de montage est compensee.
  Cout : table recalculee en 1/4 de resolution + agrandie (~1-2 ms, erreur < 0,05 px),
  seulement si l'orientation a change de plus de "seuil_deg".

Une instance du noeud = une camera. Exemple :
  ros2 run calibration calibration_intrinseque.py --ros-args -p camera:=avant_gauche
"""
import bisect
import math
import os

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, Imu
import yaml

PROJECTIONS = ("perspective", "panorama", "cylindrique")


def matrice_quaternion(q):
    """Quaternion (x, y, z, w) -> matrice de rotation 3x3."""
    x, y, z, w = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def slerp(q0, q1, a):
    d = float(q0 @ q1)
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1 - a) * th) * q0 + math.sin(a * th) * q1) / math.sin(th)


def angle_entre(Ra, Rb):
    return math.acos(max(-1.0, min(1.0, (np.trace(Ra.T @ Rb) - 1) / 2)))


class CalibrationIntrinseque(Node):

    def __init__(self):
        super().__init__("calibration_intrinseque")
        self.declare_parameter("camera", "avant_gauche")
        self.declare_parameter("projection", "perspective")
        self.declare_parameter("champ_deg", 120.0)          # champ horizontal en perspective
        self.declare_parameter("lon_deg", 110.0)            # panorama : demi-champ horizontal
        self.declare_parameter("lat_deg", 70.0)             # panorama : demi-champ vertical
        self.declare_parameter("angle_max_deg", 110.0)      # au-dela : noir (non calibre)
        self.declare_parameter("dossier_calibration", "")   # vide = config/intrinseque du paquet
        self.declare_parameter("prefixe_topic", "/excavator/cameras")
        self.declare_parameter("suffixe", "")               # ex. "_perspective" : topics separes
        self.declare_parameter("stabilisation", False)      # horizon a niveau (IMU + extrinseque)
        self.declare_parameter("topic_imu", "/excavator/imu")
        self.declare_parameter("dossier_extrinseque", "")   # vide = config/extrinseque du paquet
        self.declare_parameter("seuil_deg", 0.05)           # recalcul de la table au-dela
        self.declare_parameter("reduction", 4)              # table calculee en 1/reduction

        self.camera = self.get_parameter("camera").value
        self.projection = self.get_parameter("projection").value
        if self.projection not in PROJECTIONS:
            raise ValueError(f"projection '{self.projection}' inconnue : {PROJECTIONS}")
        self.champ = float(self.get_parameter("champ_deg").value)
        self.lon = math.radians(float(self.get_parameter("lon_deg").value))
        self.lat = math.radians(float(self.get_parameter("lat_deg").value))
        self.angle_max = math.radians(float(self.get_parameter("angle_max_deg").value))
        dossier = self.get_parameter("dossier_calibration").value or os.path.join(
            get_package_share_directory("calibration"), "config", "intrinseque")
        prefixe = self.get_parameter("prefixe_topic").value.rstrip("/")
        suffixe = self.get_parameter("suffixe").value

        self.K, self.xi, self.D = self.lire_calibration(os.path.join(dossier, f"{self.camera}_omnidir.yaml"))
        self.bridge = CvBridge()
        self.cartes = None          # (map1, map2) calculees au premier message
        self.info = None
        self.rayons = None          # rayons de sortie (repere de la vue) : pleine et basse resolution

        self.stabilisation = bool(self.get_parameter("stabilisation").value)
        self.seuil = math.radians(float(self.get_parameter("seuil_deg").value))
        self.reduction = max(1, int(self.get_parameter("reduction").value))
        self.R_vue = None           # rotation repere de la vue -> repere camera de la table actuelle
        self.imu = []               # [(t, quaternion xyzw)] tries par temps
        if self.stabilisation:
            dossier_ext = self.get_parameter("dossier_extrinseque").value or os.path.join(
                get_package_share_directory("calibration"), "config", "extrinseque")
            self.R_upper_cam = self.lire_extrinseque(os.path.join(dossier_ext, f"{self.camera}.yaml"))
            topic_imu = self.get_parameter("topic_imu").value
            self.create_subscription(Imu, topic_imu, self.recevoir_imu, qos_profile_sensor_data)
            self.get_logger().info(f"[{self.camera}] stabilisation sur la gravite : IMU {topic_imu}")

        base = f"{prefixe}/{self.camera}"
        # un seul editeur par topic : deux noeuds sur le meme image_rect (ex. panorama + perspective)
        # feraient alterner les deux images dans RViz -> utiliser "suffixe" pour les separer
        self.pub_image = self.create_publisher(Image, f"{base}/image_rect{suffixe}", 10)
        self.pub_info = self.create_publisher(CameraInfo, f"{base}/camera_info_rect{suffixe}", 10)
        self.create_subscription(Image, f"{base}/image_raw", self.recevoir, qos_profile_sensor_data)
        self.get_logger().info(
            f"[{self.camera}] {base}/image_raw -> {base}/image_rect{suffixe}  (projection {self.projection}, "
            f"K fx={self.K[0, 0]:.1f} cx={self.K[0, 2]:.1f} cy={self.K[1, 2]:.1f}, xi={self.xi[0, 0]:.3f})")

    def lire_calibration(self, chemin):
        if not os.path.exists(chemin):
            raise FileNotFoundError(f"fichier de calibration introuvable : {chemin}")
        fs = cv2.FileStorage(chemin, cv2.FILE_STORAGE_READ)
        K, xi, D = fs.getNode("K").mat(), fs.getNode("xi").mat(), fs.getNode("D").mat()
        fs.release()
        return K, xi, D

    def lire_extrinseque(self, chemin):
        if not os.path.exists(chemin):
            raise FileNotFoundError(f"calibration extrinseque introuvable : {chemin} "
                                    "(calibration/calibrer_extrinseque.py)")
        with open(chemin) as f:
            c = yaml.safe_load(f)
        return matrice_quaternion(c["rotation_xyzw"])

    # ---------- IMU ----------
    def recevoir_imu(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        q = np.array([msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w])
        if not np.all(np.isfinite(q)) or np.linalg.norm(q) < 0.5:
            return
        if self.imu and t <= self.imu[-1][0]:
            if t < self.imu[-1][0] - 1.0:          # temps revenu en arriere (Stop/Play) : on repart
                self.imu = []
            else:
                return
        self.imu.append((t, q / np.linalg.norm(q)))
        # controle : a l'arret, l'accelerometre mesure +g vers le haut ; il doit etre d'accord
        # avec l'orientation (sinon convention de quaternion ou montage IMU incorrects)
        a = np.array([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z])
        if abs(np.linalg.norm(a) - 9.81) < 0.3 and len(self.imu) % 50 == 1:
            haut = matrice_quaternion(q).T @ np.array([0.0, 0.0, 1.0])
            ecart = math.degrees(math.acos(np.clip(haut @ a / np.linalg.norm(a), -1, 1)))
            if ecart > 3:
                self.get_logger().error(f"[{self.camera}] IMU incoherente : orientation et gravite mesuree "
                                        f"different de {ecart:.1f} deg", throttle_duration_sec=10)
            else:
                self.get_logger().info(f"[{self.camera}] IMU coherente (orientation vs gravite : {ecart:.2f} deg)",
                                       throttle_duration_sec=60)
        if len(self.imu) > 400:
            del self.imu[:100]

    def orientation_a(self, t):
        """R_monde_upper a l'instant t (slerp entre les 2 mesures IMU qui encadrent t)."""
        if not self.imu:
            return None, None
        temps = [m[0] for m in self.imu]
        i = bisect.bisect_left(temps, t)
        if i == 0 or i == len(temps):
            j = 0 if i == 0 else len(temps) - 1
            return matrice_quaternion(self.imu[j][1]), abs(temps[j] - t)
        (t0, q0), (t1, q1) = self.imu[i - 1], self.imu[i]
        return matrice_quaternion(slerp(q0, q1, (t - t0) / max(t1 - t0, 1e-9))), 0.0

    def rotation_vue(self, t):
        """R_cam_vue : rayons du repere a niveau -> repere optique de la camera."""
        R_monde_upper, ecart = self.orientation_a(t)
        if R_monde_upper is None:
            self.get_logger().warn(f"[{self.camera}] pas encore d'IMU : compensation du montage seule",
                                   throttle_duration_sec=10)
            R_monde_upper = np.eye(3)
        elif ecart > 0.2:
            self.get_logger().warn(f"[{self.camera}] IMU decalee de {ecart:.2f} s par rapport a l'image",
                                   throttle_duration_sec=10)
        R_monde_cam = R_monde_upper @ self.R_upper_cam
        bas = np.array([0.0, 0.0, -1.0])                       # gravite (monde z vers le haut)
        devant = R_monde_cam[:, 2] - (R_monde_cam[:, 2] @ bas) * bas
        if np.linalg.norm(devant) < 1e-3:                      # camera verticale : pas de cap
            return R_monde_cam.T @ R_monde_cam
        z = devant / np.linalg.norm(devant)
        x = np.cross(bas, z)
        R_monde_vue = np.column_stack([x, bas, z])
        return R_monde_cam.T @ R_monde_vue

    # ---------- projection ----------
    def projeter(self, r):
        """Modele de Mei (identique a cv2.omnidir.projectPoints), vectorise : ~20x plus rapide."""
        K, xi = self.K, float(self.xi[0, 0])
        k1, k2, p1, p2 = self.D.ravel()
        x, y, z = r[..., 0], r[..., 1], r[..., 2]
        d = z + xi
        with np.errstate(divide="ignore", invalid="ignore"):
            mx, my = x / d, y / d
        r2 = mx * mx + my * my
        rad = 1 + k1 * r2 + k2 * r2 * r2
        xd = mx * rad + 2 * p1 * mx * my + p2 * (r2 + 2 * mx * mx)
        yd = my * rad + p1 * (r2 + 2 * my * my) + 2 * p2 * mx * my
        u = K[0, 0] * xd + K[0, 1] * yd + K[0, 2]
        v = K[1, 1] * yd + K[1, 2]
        hors = (np.arccos(np.clip(z, -1, 1)) > self.angle_max) | (d <= 1e-6) | ~np.isfinite(u) | ~np.isfinite(v)
        return u.astype(np.float32), v.astype(np.float32), hors

    def table(self, R_cam_vue, l, h):
        """Table pixel de sortie -> pixel brut pour la rotation donnee."""
        pleine, reduite = self.rayons
        if self.stabilisation and self.reduction > 1:
            u, v, hors = self.projeter(reduite @ R_cam_vue.T.astype(np.float32))
            u = cv2.resize(u, (l, h), interpolation=cv2.INTER_LINEAR)
            v = cv2.resize(v, (l, h), interpolation=cv2.INTER_LINEAR)
            hors = cv2.resize(hors.astype(np.float32), (l, h), interpolation=cv2.INTER_LINEAR) > 0.01
        else:
            u, v, hors = self.projeter(pleine @ R_cam_vue.T.astype(np.float32))
        u[hors], v[hors] = -1, -1                        # -1 = hors image -> noir
        self.cartes = cv2.convertMaps(u, v, cv2.CV_16SC2)

    def rayons_sortie(self, l, h):
        """Direction 3D (repere optique : x droite, y bas, z devant) de chaque pixel de sortie,
        et matrice P qui decrit la sortie."""
        return self.rayons_sortie_aux(np.arange(l, dtype=np.float64), np.arange(h, dtype=np.float64), l, h)

    def rayons_sortie_aux(self, colonnes, lignes, l, h):
        u, v = np.meshgrid(colonnes, lignes)
        if self.projection == "perspective":
            f = (l / 2) / math.tan(math.radians(self.champ) / 2)
            P = np.array([[f, 0, l / 2], [0, f, h / 2], [0, 0, 1]])
            X, Y, Z = (u - l / 2) / f, (v - h / 2) / f, np.ones_like(u)
            return np.stack([X, Y, Z], -1), P
        lon = (u / l * 2 - 1) * self.lon                 # -lon .. +lon, gauche -> droite
        fu = l / (2 * self.lon)                          # pixels par radian (horizontal)
        if self.projection == "panorama":
            lat = (1 - v / h * 2) * self.lat             # +lat (haut) .. -lat (bas)
            fv = h / (2 * self.lat)
            Y = -np.sin(lat)
            X, Z = np.cos(lat) * np.sin(lon), np.cos(lat) * np.cos(lon)
        else:                                            # cylindrique : ligne = tan(latitude)
            t = (1 - v / h * 2) * math.tan(self.lat)
            fv = h / (2 * math.tan(self.lat))
            X, Y, Z = np.sin(lon), -t, np.cos(lon)
        P = np.array([[fu, 0, l / 2], [0, fv, h / 2], [0, 0, 1]])
        return np.stack([X, Y, Z], -1), P

    def preparer(self, l, h, frame_id):
        rayons, P = self.rayons_sortie(l, h)
        pleine = (rayons / np.linalg.norm(rayons, axis=-1, keepdims=True)).astype(np.float32)
        f = self.reduction
        # basse resolution (stabilisation) : rayons aux points que cv2.resize interpole
        reduite = self.rayons_reduits(l, h, l // f, h // f) if f > 1 else pleine
        self.rayons = (pleine, reduite)
        self.R_vue = np.eye(3)
        if not self.stabilisation:
            self.table(self.R_vue, l, h)     # vue fixe : table exacte calculee une seule fois
        info = CameraInfo()
        info.width, info.height = l, h
        info.header.frame_id = frame_id
        if self.projection == "perspective":
            # image redressee = camera pinhole parfaite, sans distorsion
            info.distortion_model = "plumb_bob"
            info.d = [0.0] * 5
        else:
            info.distortion_model = self.projection          # pas un modele pinhole : P = pixels/radian
        info.k = P.ravel().tolist()
        info.r = np.eye(3).ravel().tolist()
        info.p = np.hstack([P, np.zeros((3, 1))]).ravel().tolist()
        self.info = info
        self.get_logger().info(f"[{self.camera}] cartes de redressement pretes ({l}x{h}, P fx={P[0, 0]:.1f})")

    def rayons_reduits(self, l, h, lr, hr):
        """Rayons de sortie aux points ou cv2.resize (lr x hr -> l x h) echantillonne."""
        u = (np.arange(lr) + 0.5) * l / lr - 0.5
        v = (np.arange(hr) + 0.5) * h / hr - 0.5
        r, _ = self.rayons_sortie_aux(u, v, l, h)
        return (r / np.linalg.norm(r, axis=-1, keepdims=True)).astype(np.float32)

    def recevoir(self, msg):
        if self.rayons is None:
            self.preparer(msg.width, msg.height, msg.header.frame_id)
        if self.stabilisation:
            R = self.rotation_vue(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
            if self.cartes is None or angle_entre(R, self.R_vue) > self.seuil:
                self.R_vue = R
                self.table(R, msg.width, msg.height)
        brute = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        rect = cv2.remap(brute, self.cartes[0], self.cartes[1], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT)
        sortie = self.bridge.cv2_to_imgmsg(rect, encoding=msg.encoding)
        sortie.header = msg.header          # meme horodatage et meme repere optique
        self.info.header = msg.header
        self.pub_image.publish(sortie)
        self.pub_info.publish(self.info)


def main():
    rclpy.init()
    noeud = CalibrationIntrinseque()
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
