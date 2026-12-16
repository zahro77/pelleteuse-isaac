#!/usr/bin/env python3
"""
Noeud detection_yolo : detection et classification des objets dans l'image d'une camera (YOLO, Ultralytics).

  Entree  : /excavator/cameras/<camera>/<entree>        (image_raw = fisheye brute, ou image_rect = redressee)
  Sorties : /excavator/cameras/<camera>/yolo/detections  (vision_msgs/Detection2DArray : boite, classe, score)
            /excavator/cameras/<camera>/yolo/image       (image annotee, pour rqt_image_view / RViz2)

Modele par defaut : YOLO11m affine sur la simulation (src/vue_360/ia/modeles/yolo11m_pelle.pt, classes COCO
conservees) ; s'il n'existe pas, YOLO11m COCO d'origine (yolo11m.pt). On ne garde que les classes utiles, renommees comme dans le paquet lidar :
  person -> personne, car -> voiture, bus / truck -> engin   (parametre classes_coco)
Le meme noeud servira apres affinage sur le dataset de la simulation : parametre modele.

  ros2 run vue_360 detection_yolo.py --ros-args -p camera:=avant_gauche
  rqt_image_view /excavator/cameras/avant_gauche/yolo/image
"""
import os
import time

os.environ.setdefault("YOLO_AUTOINSTALL", "False")   # ne jamais installer de paquets pip au demarrage
os.environ.setdefault("YOLO_OFFLINE", "True")

import cv2                                            # noqa: E402
import rclpy                                          # noqa: E402
from cv_bridge import CvBridge                        # noqa: E402
from rclpy.node import Node                           # noqa: E402
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, qos_profile_sensor_data   # noqa: E402
from sensor_msgs.msg import Image                     # noqa: E402
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose           # noqa: E402
from filtres_image import FILTRES, filtrer                                                     # noqa: E402

NOMS = {0: "personne", 2: "voiture", 5: "engin", 7: "engin"}       # classes COCO -> nos classes
COULEURS = {"personne": (50, 50, 255), "voiture": (255, 150, 50), "engin": (0, 150, 255)}   # BGR


class DetectionYolo(Node):

    def __init__(self):
        super().__init__("detection_yolo")
        d = self.declare_parameter
        d("camera", "avant_gauche")
        d("prefixe_topic", "/excavator/cameras")
        d("entree", "image_raw")                      # image_raw (fisheye) ou image_rect (redressee)
        d("modele", "")                               # vide = ia/modeles/yolo11m_pelle.pt (sinon yolo11m.pt)
        d("classes_coco", [0, 2, 5, 7])               # person, car, bus, truck (vide = modele affine : toutes)
        d("seuil_score", 0.25)
        d("taille_entree", 960)                       # px, cote long donne au reseau
        d("peripherique", "auto")                     # auto / cuda / cpu
        d("filtre", "aucun")                          # debruitage avant YOLO (filtres_image.py) : aucun, median3,
                                                      # median5, bilateral, median_bilateral, nlm, median_net
        g = lambda n: self.get_parameter(n).value

        chemin = os.path.expanduser(g("modele"))
        if not chemin:
            from ament_index_python.packages import get_package_share_directory
            modeles = os.path.join(get_package_share_directory("vue_360"), "ia", "modeles")
            chemin = os.path.join(modeles, "yolo11m_pelle.pt")           # affine sur la simulation
            if not os.path.exists(chemin):
                chemin = os.path.join(modeles, "yolo11m.pt")             # COCO d'origine

        import torch
        from ultralytics import YOLO
        per = g("peripherique")
        self.device = (0 if torch.cuda.is_available() else "cpu") if per == "auto" else (0 if per == "cuda" else "cpu")
        self.modele = YOLO(chemin)
        self.coco = list(g("classes_coco"))
        if g("filtre") not in FILTRES:
            raise ValueError(f"filtre inconnu : {g('filtre')} (choix : {', '.join(FILTRES)})")
        # premiere passe a vide : charge le reseau sur le GPU (sinon la 1re image prend plusieurs secondes)
        import numpy as np
        self.modele.predict(np.zeros((g("taille_entree") * 5 // 8, g("taille_entree"), 3), np.uint8),
                            imgsz=g("taille_entree"), device=self.device, verbose=False)

        self.bridge = CvBridge()
        base = f"{g('prefixe_topic').rstrip('/')}/{g('camera')}"
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=2)
        self.pub_det = self.create_publisher(Detection2DArray, f"{base}/yolo/detections", qos)
        self.pub_img = self.create_publisher(Image, f"{base}/yolo/image", qos)
        self.create_subscription(Image, f"{base}/{g('entree')}", self.recevoir, qos_profile_sensor_data)
        self.n, self.t_cumul = 0, 0.0
        self.get_logger().info(f"YOLO {os.path.basename(chemin)} sur {'GPU' if self.device == 0 else 'CPU'} : "
                               f"{base}/{g('entree')} -> {base}/yolo/detections + yolo/image "
                               f"(seuil {g('seuil_score')}, classes COCO {self.coco or 'toutes'}, filtre {g('filtre')})")

    def p(self, nom):
        return self.get_parameter(nom).value

    def nom_classe(self, k):
        if self.coco:
            return NOMS.get(k, self.modele.names[k])
        return self.modele.names[k]                   # modele affine : ses propres noms

    def recevoir(self, msg):
        t0 = time.perf_counter()
        img = filtrer(self.p("filtre"), self.bridge.imgmsg_to_cv2(msg, "bgr8"))
        r = self.modele.predict(img, imgsz=self.p("taille_entree"), conf=self.p("seuil_score"),
                                classes=self.coco or None, device=self.device, verbose=False)[0]
        boites = r.boxes.xyxy.cpu().numpy()
        scores = r.boxes.conf.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy().astype(int)

        arr = Detection2DArray(header=msg.header)
        sortie = img.copy()
        for (x0, y0, x1, y1), s, k in zip(boites, scores, classes):
            nom = self.nom_classe(k)
            det = Detection2D(header=msg.header)
            det.bbox.center.position.x, det.bbox.center.position.y = float(x0 + x1) / 2, float(y0 + y1) / 2
            det.bbox.size_x, det.bbox.size_y = float(x1 - x0), float(y1 - y0)
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id, hyp.hypothesis.score = nom, float(s)
            det.results.append(hyp)
            arr.detections.append(det)
            c = COULEURS.get(nom, (0, 255, 0))
            cv2.rectangle(sortie, (int(x0), int(y0)), (int(x1), int(y1)), c, 2)
            txt = f"{nom} {100 * s:.0f}%"
            (lt, ht), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(sortie, (int(x0), int(y0) - ht - 6), (int(x0) + lt + 4, int(y0)), c, -1)
            cv2.putText(sortie, txt, (int(x0) + 2, int(y0) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)
        self.pub_det.publish(arr)
        im = self.bridge.cv2_to_imgmsg(sortie, "bgr8")
        im.header = msg.header
        self.pub_img.publish(im)

        self.n += 1
        self.t_cumul += time.perf_counter() - t0
        if self.n % 50 == 0:
            resume = ", ".join(f"{n} {sum(self.nom_classe(k) == n for k in classes)}"
                               for n in sorted({self.nom_classe(k) for k in classes}))
            self.get_logger().info(f"{len(boites)} objet(s) [{resume or 'rien'}], "
                                   f"{1000 * self.t_cumul / self.n:.0f} ms/image en moyenne")
            self.n, self.t_cumul = 0, 0.0


def main(args=None):
    rclpy.init(args=args)
    n = DetectionYolo()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
