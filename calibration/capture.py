import os
import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
CAMERA = "avant_gauche"
TOPIC = f"/excavator/cameras/{CAMERA}/image_raw"
DOSSIER = f"images/{CAMERA}"

class Capture(Node):
    def __init__(self):
        super().__init__("capture_calibration")
        self.bridge = CvBridge()
        self.image = None
        self.create_subscription(Image, TOPIC, self.recevoir, 10)

    def recevoir(self, msg):
        # Isaac envoie du RGB, OpenCV travaille en BGR
        self.image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
def main():
    rclpy.init()
    noeud = Capture()
    os.makedirs(DOSSIER, exist_ok=True)
    n = len(os.listdir(DOSSIER))      # reprend la numerotation si le dossier contient deja des images

    print("ESPACE = enregistrer   |   Q = quitter")
    while rclpy.ok():
        rclpy.spin_once(noeud, timeout_sec=0.05)
        if noeud.image is None:
            continue
        cv2.imshow(CAMERA, noeud.image)
        touche = cv2.waitKey(1) & 0xFF
        if touche == ord(" "):
            chemin = f"{DOSSIER}/img_{n:03d}.png"
            cv2.imwrite(chemin, noeud.image)
            print("enregistre :", chemin, noeud.image.shape)
            n += 1
        elif touche == ord("q"):
            break

    cv2.destroyAllWindows()
    noeud.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()