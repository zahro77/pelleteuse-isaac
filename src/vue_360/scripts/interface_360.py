#!/usr/bin/env python3
"""
Interface Qt de la vue 360 autour de la pelle.

Affiche une FENETRE de la vue 360 (/excavator/vue_360/panorama) :
  - cap (direction regardee) : fleches  <  >  par pas de 5 deg (clavier : fleches gauche/droite,
    Maj + fleche = 1 deg), boutons Avant / Gauche / Arriere / Droite ;
  - champ (zoom) : 30 a 180 deg, 120 deg par defaut (clavier : + / -) ;
  - mini-carte vue de dessus : la pelle, les 4 cameras et le cone de vision ;
  - echelle de cap en haut de l'image.
Cap 0 = devant la cabine ; cap positif = vers la gauche (sens trigonometrique, vu de dessus).

La fenetre est un simple decoupage du panorama : tourner ou zoomer est instantane.
"""
import math
import signal
import sys
import time

import numpy as np
import rclpy
from cv_bridge import CvBridge
from PyQt5.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt5.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import (QApplication, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout,
                             QWidget)
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

# positions des cameras (upper_carriage, m) pour la mini-carte : calibration extrinseque
CAMERAS = {"avant_gauche": (2.59, 2.25), "avant_droite": (1.34, -2.33),
           "arriere_gauche": (-4.86, 2.32), "arriere_droite": (-4.89, -2.33)}


class NoeudVue(Node):
    def __init__(self):
        super().__init__("interface_360")
        self.declare_parameter("topic", "/excavator/vue_360/panorama")
        self.declare_parameter("elev_min_deg", -20.0)
        self.declare_parameter("elev_max_deg", 30.0)
        self.declare_parameter("oeil_x", -1.45)
        self.declare_parameter("oeil_y", 0.0)
        self.bridge = CvBridge()
        self.image = None
        self.t_reception = []
        self.create_subscription(Image, self.get_parameter("topic").value, self.recevoir, qos_profile_sensor_data)

    def recevoir(self, msg):
        self.image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        self.t_reception = [t for t in self.t_reception if time.time() - t < 3] + [time.time()]

    def fps(self):
        return len(self.t_reception) / 3.0


class VueImage(QWidget):
    """Fenetre de la vue 360 + echelle de cap."""

    def __init__(self, fenetre):
        super().__init__()
        self.f = fenetre
        self.qimage = None
        self.setMinimumSize(640, 300)

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(20, 20, 20))
        if self.qimage is None:
            p.setPen(QColor(200, 200, 200))
            p.drawText(self.rect(), Qt.AlignCenter, "En attente de /excavator/vue_360/panorama ...\n"
                       "(ros2 launch vue_360 vue_360.launch.py)")
            return
        img = self.qimage.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        x0, y0 = (self.width() - img.width()) // 2, (self.height() - img.height()) // 2
        p.drawImage(x0, y0, img)
        # echelle de cap : un trait tous les 5 deg, une valeur tous les 15 deg
        cap, champ = self.f.cap, self.f.champ
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(x0, y0, img.width(), 26, QColor(0, 0, 0, 140))
        p.setFont(QFont("Sans", 9))
        a = math.ceil((cap - champ / 2) / 5) * 5
        while a <= cap + champ / 2:
            x = x0 + (cap + champ / 2 - a) / champ * img.width()     # cap positif = a gauche
            grand = a % 15 == 0
            p.setPen(QPen(QColor(255, 255, 255), 2 if grand else 1))
            p.drawLine(QPointF(x, y0), QPointF(x, y0 + (10 if grand else 5)))
            if grand:
                txt = {0: "AVANT", 90: "GAUCHE", -90: "DROITE", 180: "ARRIERE", -180: "ARRIERE"}.get(
                    ((a + 180) % 360) - 180, f"{((a + 180) % 360) - 180:+d}")
                p.drawText(QRectF(x - 40, y0 + 10, 80, 16), Qt.AlignCenter, txt)
            a += 5
        # repere central
        p.setPen(QPen(QColor(255, 200, 0), 2))
        xc = x0 + img.width() / 2
        p.drawLine(QPointF(xc, y0), QPointF(xc, y0 + 14))


class MiniCarte(QWidget):
    """Vue de dessus : pelle, cameras, cone de vision."""

    def __init__(self, fenetre):
        super().__init__()
        self.f = fenetre
        self.setFixedSize(240, 240)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(35, 35, 35))
        c = QPointF(self.width() / 2, self.height() / 2)
        echelle = 8.5                                       # pixels par metre
        ox, oy = self.f.oeil

        def ecran(x, y):                                    # avant en haut, gauche a gauche
            return QPointF(c.x() - (y - oy) * echelle, c.y() - (x - ox) * echelle)

        # cone de vision
        cap, champ = math.radians(self.f.cap), math.radians(self.f.champ)
        r = 12.0
        cone = QPolygonF([ecran(ox, oy)] + [ecran(ox + r * math.cos(cap + t), oy + r * math.sin(cap + t))
                                           for t in np.linspace(-champ / 2, champ / 2, 24)])
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(QColor(255, 200, 0, 70)))
        p.drawPolygon(cone)
        # chenilles et tourelle
        p.setBrush(QBrush(QColor(90, 90, 90)))
        for y in (3.16, -3.16):
            p.drawRect(QRectF(ecran(-0.08 + 3.8, y + 0.6), ecran(-0.08 - 3.8, y - 0.6)))
        p.setBrush(QBrush(QColor(230, 160, 30)))
        p.drawRect(QRectF(ecran(2.6, 2.3), ecran(-4.9, -2.3)))
        # fleche
        p.setPen(QPen(QColor(230, 160, 30), 5))
        p.drawLine(ecran(2.0, 0), ecran(8.5, 0))
        # cameras
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(QColor(80, 200, 255)))
        for x, y in CAMERAS.values():
            p.drawEllipse(ecran(x, y), 4, 4)
        # direction regardee
        p.setPen(QPen(QColor(255, 200, 0), 2))
        p.drawLine(ecran(ox, oy), ecran(ox + r * math.cos(cap), oy + r * math.sin(cap)))
        p.setPen(QColor(200, 200, 200))
        p.setFont(QFont("Sans", 8))
        p.drawText(QRectF(0, self.height() - 16, self.width(), 14), Qt.AlignCenter, "vue de dessus - avant en haut")


class Fenetre(QWidget):
    PAS, PAS_FIN = 5.0, 1.0

    def __init__(self, noeud):
        super().__init__()
        self.noeud = noeud
        self.cap, self.champ = 0.0, 120.0
        g = lambda n: noeud.get_parameter(n).value
        self.elev = (g("elev_min_deg"), g("elev_max_deg"))
        self.oeil = (g("oeil_x"), g("oeil_y"))
        self.derniere = None
        self.setWindowTitle("Vue 360 - Pelle")
        self.setStyleSheet("QWidget { background: #202020; color: #e0e0e0; } "
                           "QPushButton { background: #3a3a3a; border: 1px solid #555; padding: 6px 10px; "
                           "font-size: 14px; } QPushButton:pressed { background: #555; }")

        self.vue = VueImage(self)
        self.carte = MiniCarte(self)

        def bouton(texte, action, repete=False):
            b = QPushButton(texte)
            b.setFocusPolicy(Qt.NoFocus)
            b.setAutoRepeat(repete)
            b.clicked.connect(action)
            return b

        self.b_gauche = bouton("◀  5°", lambda: self.tourner(+self.PAS), True)
        self.b_droite = bouton("5°  ▶", lambda: self.tourner(-self.PAS), True)
        self.l_cap = QLabel()
        self.l_cap.setAlignment(Qt.AlignCenter)
        self.l_cap.setMinimumWidth(120)
        self.l_cap.setStyleSheet("font-size: 18px; font-weight: bold; color: #ffc800;")
        self.zoom = QSlider(Qt.Horizontal)
        self.zoom.setRange(30, 180)
        self.zoom.setSingleStep(10)
        self.zoom.setPageStep(10)
        self.zoom.setValue(int(self.champ))
        self.zoom.setFocusPolicy(Qt.NoFocus)
        self.zoom.valueChanged.connect(self.changer_champ)
        self.l_champ = QLabel()
        self.l_etat = QLabel()
        self.l_etat.setStyleSheet("color: #909090;")

        ligne = QHBoxLayout()
        ligne.addWidget(self.b_gauche)
        ligne.addWidget(self.l_cap)
        ligne.addWidget(self.b_droite)
        ligne.addSpacing(20)
        for nom, cap in (("Avant", 0), ("Gauche", 90), ("Arrière", 180), ("Droite", -90)):
            ligne.addWidget(bouton(nom, lambda _=False, c=cap: self.aller(c)))
        ligne.addSpacing(20)
        ligne.addWidget(QLabel("Champ :"))
        ligne.addWidget(self.zoom, 1)
        ligne.addWidget(self.l_champ)

        droite = QVBoxLayout()
        droite.addWidget(self.carte)
        aide = QLabel("Clavier :\n  ← / →  tourner de 5°\n  Maj + ← / →  1°\n  + / −  zoom\n"
                      "  A G R D  avant, gauche,\n           arrière, droite")
        aide.setStyleSheet("color: #a0a0a0; font-size: 12px;")
        droite.addWidget(aide)
        droite.addStretch(1)
        droite.addWidget(self.l_etat)

        haut = QHBoxLayout()
        haut.addWidget(self.vue, 1)
        haut.addLayout(droite)
        tout = QVBoxLayout(self)
        tout.addLayout(haut, 1)
        tout.addLayout(ligne)
        self.resize(1500, 720)
        self.maj_textes()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.boucle)
        self.timer.start(15)

    # ---------- commandes ----------
    def tourner(self, d):
        self.cap = ((self.cap + d + 180) % 360) - 180
        self.maj_textes()
        self.rendre()

    def aller(self, cap):
        self.cap = float(cap if cap != 180 else 180)
        self.maj_textes()
        self.rendre()

    def changer_champ(self, v):
        self.champ = float(v)
        self.maj_textes()
        self.rendre()

    def keyPressEvent(self, e):
        pas = self.PAS_FIN if e.modifiers() & Qt.ShiftModifier else self.PAS
        k = e.key()
        if k == Qt.Key_Left:
            self.tourner(+pas)
        elif k == Qt.Key_Right:
            self.tourner(-pas)
        elif k in (Qt.Key_Plus, Qt.Key_Equal):
            self.zoom.setValue(self.zoom.value() - 10)       # + = zoom avant = champ plus petit
        elif k == Qt.Key_Minus:
            self.zoom.setValue(self.zoom.value() + 10)
        elif k == Qt.Key_A:
            self.aller(0)
        elif k == Qt.Key_G:
            self.aller(90)
        elif k == Qt.Key_R:
            self.aller(180)
        elif k == Qt.Key_D:
            self.aller(-90)
        elif k in (Qt.Key_Escape, Qt.Key_Q):
            self.close()

    def maj_textes(self):
        nom = {0: "avant", 90: "gauche", -90: "droite", 180: "arrière", -180: "arrière"}.get(int(round(self.cap)), "")
        self.l_cap.setText(f"cap {self.cap:+.0f}°  {nom}")
        self.l_champ.setText(f"{self.champ:.0f}°")
        self.carte.update()

    # ---------- image ----------
    def decouper(self, pano):
        """Fenetre [cap - champ/2, cap + champ/2] du panorama (colonnes : +180 a gauche ... -180 a droite).
        Hauteur : remplit la zone d'affichage, centree pres de l'horizon."""
        H, W = pano.shape[:2]
        res = 360.0 / W
        n = max(2, int(round(self.champ / res)))
        c0 = (180.0 - (self.cap + self.champ / 2)) / res
        cols = (np.round(c0 + np.arange(n)).astype(int)) % W
        rapport = self.vue.height() / max(self.vue.width(), 1)
        h = int(min(H, max(50, n * rapport)))
        # ligne de l'horizon dans le panorama (lignes = tan(elevation))
        th, tb = math.tan(math.radians(self.elev[1])), math.tan(math.radians(self.elev[0]))
        ligne_h = th / (th - tb) * H
        l0 = int(np.clip(ligne_h - 0.45 * h, 0, H - h))
        return np.ascontiguousarray(pano[l0:l0 + h][:, cols])

    def rendre(self):
        pano = self.noeud.image
        if pano is None:
            self.vue.update()
            return
        vue = self.decouper(pano)
        h, w = vue.shape[:2]
        self.vue.qimage = QImage(vue.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self.vue.update()

    def boucle(self):
        rclpy.spin_once(self.noeud, timeout_sec=0.0)
        if self.noeud.image is not None and self.noeud.image is not self.derniere:
            self.derniere = self.noeud.image
            self.rendre()
        self.l_etat.setText(f"vue 360 : {self.noeud.fps():.1f} img/s")

    def closeEvent(self, e):
        self.timer.stop()
        e.accept()


def main():
    rclpy.init(args=sys.argv)
    noeud = NoeudVue()
    app = QApplication(sys.argv)
    signal.signal(signal.SIGINT, lambda *_: QApplication.quit())
    f = Fenetre(noeud)
    f.show()
    code = app.exec_()
    noeud.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
