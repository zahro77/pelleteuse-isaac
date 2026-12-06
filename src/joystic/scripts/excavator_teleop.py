#!/usr/bin/env python3
"""
Fenetre Qt de teleoperation clavier pour la pelle Isaac Sim (ROS 2).

Topics publies (std_msgs/Float64) :
  /excavator/cmd/{boom, stick, swing, tool, gripper_rotate,
                  claw_1, claw_2, left_track, right_track}

Clavier (AZERTY) :
  Z / S        : fleche (boom)          monter / descendre
  Q / D        : tourelle (swing)       gauche / droite
  A / R        : balancier (stick)      rentrer / sortir
  W / X        : outil (tool)           +  / -
  C / V        : rotation pince         +  / -
  F / G        : griffe 1 (claw_1)      +  / -
  H / J        : griffe 2 (claw_2)      +  / -
  B / N        : les deux griffes       ouvrir / fermer
  Fleches      : chenilles (avant / arriere / gauche / droite)
  + / -        : vitesse globale
  Espace       : ARRET D'URGENCE (tout a zero)

Mode "position" (defaut) : la touche maintenue fait evoluer une consigne de position,
                           relachee -> le joint RESTE a sa place.
                           La consigne demarre de la position reelle lue sur joint_states.
Mode "velocity"          : la touche maintenue publie +/- vitesse, relachee -> 0.
"""

import signal
import sys

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64
from sensor_msgs.msg import JointState

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QProgressBar, QGridLayout, QVBoxLayout,
    QHBoxLayout, QPushButton, QSlider, QGroupBox, QComboBox,
)

TOPIC_PREFIX = '/excavator/cmd/'

# nom du joint -> (touche +, touche -, libelle)
JOINT_KEYS = {
    'boom':           (Qt.Key_Z, Qt.Key_S, 'Fleche (boom)', 'Z / S'),
    'swing':          (Qt.Key_Q, Qt.Key_D, 'Tourelle (swing)', 'Q / D'),
    'stick':          (Qt.Key_A, Qt.Key_R, 'Balancier (stick)', 'A / R'),
    'tool':           (Qt.Key_W, Qt.Key_X, 'Outil (tool)', 'W / X'),
    'gripper_rotate': (Qt.Key_C, Qt.Key_V, 'Rotation pince', 'C / V'),
    'claw_1':         (Qt.Key_F, Qt.Key_G, 'Griffe 1', 'F / G'),
    'claw_2':         (Qt.Key_H, Qt.Key_J, 'Griffe 2', 'H / J'),
}
BOTH_CLAWS_KEYS = (Qt.Key_B, Qt.Key_N)   # ouvrir / fermer les 2 griffes
TRACK_KEYS = (Qt.Key_Up, Qt.Key_Down, Qt.Key_Left, Qt.Key_Right)


class ExcavatorTeleopNode(Node):
    def __init__(self):
        super().__init__('excavator_teleop')
        self.declare_parameter('mode', 'position')          # position | velocity
        self.declare_parameter('rate_hz', 30.0)
        self.declare_parameter('joint_speed', 0.5)           # rad/s (ou unite cmd)
        self.declare_parameter('track_speed', 1.0)
        self.declare_parameter('position_limit', 3.14)       # borne en mode position
        # inverser le sens d'un joint si besoin : ex. ['swing', 'claw_2']
        self.declare_parameter('inverted', [''])

        self.mode = self.get_parameter('mode').value
        self.rate_hz = float(self.get_parameter('rate_hz').value)
        self.joint_speed = float(self.get_parameter('joint_speed').value)
        self.track_speed = float(self.get_parameter('track_speed').value)
        self.pos_limit = float(self.get_parameter('position_limit').value)
        self.inverted = set(self.get_parameter('inverted').value) - {''}
        # correspondance commande -> joint de /excavator/joint_states ("cmd:joint")
        self.declare_parameter('joint_map', [
            'boom:revolute_lift', 'stick:revolute_tilt', 'tool:revolute_tool',
            'swing:revolute_carriage', 'gripper_rotate:revolute_gripper',
            'claw_1:revolute_claw_1', 'claw_2:revolute_claw_2'])
        self.joint_map = dict(e.split(':', 1) for e in self.get_parameter('joint_map').value if ':' in e)
        # joints dont la consigne de position a ete initialisee (on ne publie qu'eux)
        self.initialized = set()

        names = list(JOINT_KEYS) + ['left_track', 'right_track']
        self.pubs = {n: self.create_publisher(Float64, TOPIC_PREFIX + n, 10) for n in names}
        self.cmd = {n: 0.0 for n in names}          # derniere valeur publiee
        self.joint_states = {}
        self.create_subscription(JointState, '/excavator/joint_states', self._on_js, 10)
        self.get_logger().info(f'Teleop pelle demarree (mode={self.mode})')

    def _on_js(self, msg: JointState):
        for i, name in enumerate(msg.name):
            if i < len(msg.position):
                self.joint_states[name] = msg.position[i]

    def publish(self, name, value):
        self.cmd[name] = value
        out = -value if name in self.inverted else value
        self.pubs[name].publish(Float64(data=float(out)))

    def stop_all(self):
        for n in self.pubs:
            if n in ('left_track', 'right_track') or self.mode == 'velocity':
                self.publish(n, 0.0)
            elif n in self.initialized:
                self.publish(n, self.cmd[n])   # position : on garde la consigne

    def init_target(self, name):
        """Premiere commande d'un joint en mode position : partir de sa position reelle."""
        js = self.joint_map.get(name)
        pos = self.joint_states.get(js) if js else None
        if pos is not None:
            self.cmd[name] = -pos if name in self.inverted else pos
        self.initialized.add(name)


class TeleopWindow(QWidget):
    def __init__(self, node: ExcavatorTeleopNode):
        super().__init__()
        self.node = node
        self.pressed = set()
        self.scale = 1.0
        self.estop = False

        self.setWindowTitle('Commande Pelle - Isaac Sim')
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumWidth(620)
        self._build_ui()

        dt_ms = int(1000.0 / node.rate_hz)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(dt_ms)
        self.dt = dt_ms / 1000.0

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        root = QVBoxLayout(self)

        title = QLabel('Teleoperation pelle  —  cliquez dans la fenetre puis utilisez le clavier')
        title.setFont(QFont('Sans', 11, QFont.Bold))
        root.addWidget(title)

        # --- bras
        arm_box = QGroupBox('Bras / outil')
        grid = QGridLayout(arm_box)
        self.bars = {}
        self.vals = {}
        for row, (name, (_, _, label, keys)) in enumerate(JOINT_KEYS.items()):
            grid.addWidget(QLabel(f'<b>{keys}</b>'), row, 0)
            grid.addWidget(QLabel(label), row, 1)
            bar = self._make_bar()
            grid.addWidget(bar, row, 2)
            val = QLabel('0.00')
            val.setMinimumWidth(60)
            grid.addWidget(val, row, 3)
            self.bars[name], self.vals[name] = bar, val
        grid.addWidget(QLabel('<b>B / N</b>'), len(JOINT_KEYS), 0)
        grid.addWidget(QLabel('Les 2 griffes ouvrir / fermer'), len(JOINT_KEYS), 1)
        root.addWidget(arm_box)

        # --- chenilles
        track_box = QGroupBox('Chenilles  (fleches : ↑ avant  ↓ arriere  ← gauche  → droite)')
        tgrid = QGridLayout(track_box)
        for row, name in enumerate(('left_track', 'right_track')):
            tgrid.addWidget(QLabel('Gauche' if row == 0 else 'Droite'), row, 0)
            bar = self._make_bar()
            tgrid.addWidget(bar, row, 1)
            val = QLabel('0.00')
            val.setMinimumWidth(60)
            tgrid.addWidget(val, row, 2)
            self.bars[name], self.vals[name] = bar, val
        root.addWidget(track_box)

        # --- reglages
        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel('Vitesse (+/-) :'))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(10, 200)
        self.slider.setValue(100)
        self.slider.setFocusPolicy(Qt.NoFocus)
        self.slider.valueChanged.connect(self._on_slider)
        ctrl.addWidget(self.slider)
        self.scale_lbl = QLabel('100 %')
        ctrl.addWidget(self.scale_lbl)

        self.mode_box = QComboBox()
        self.mode_box.addItems(['position', 'velocity'])
        self.mode_box.setCurrentText(self.node.mode)
        self.mode_box.setFocusPolicy(Qt.NoFocus)
        self.mode_box.currentTextChanged.connect(self._on_mode)
        ctrl.addWidget(QLabel('Mode :'))
        ctrl.addWidget(self.mode_box)
        root.addLayout(ctrl)

        btns = QHBoxLayout()
        self.estop_btn = QPushButton('ARRET D\'URGENCE (Espace)')
        self.estop_btn.setFocusPolicy(Qt.NoFocus)
        self.estop_btn.setStyleSheet('background:#c62828;color:white;font-weight:bold;padding:8px;')
        self.estop_btn.clicked.connect(self._toggle_estop)
        btns.addWidget(self.estop_btn)
        reset_btn = QPushButton('Resynchroniser sur position reelle')
        reset_btn.setFocusPolicy(Qt.NoFocus)
        reset_btn.clicked.connect(self._reset_targets)
        btns.addWidget(reset_btn)
        root.addLayout(btns)

        self.status = QLabel()
        root.addWidget(self.status)
        self.js_lbl = QLabel('joint_states : en attente...')
        self.js_lbl.setStyleSheet('color:#555;font-family:monospace;')
        self.js_lbl.setWordWrap(True)
        root.addWidget(self.js_lbl)

    @staticmethod
    def _make_bar():
        bar = QProgressBar()
        bar.setRange(-100, 100)
        bar.setValue(0)
        bar.setTextVisible(False)
        bar.setFixedHeight(14)
        return bar

    # ------------------------------------------------------------ events
    def keyPressEvent(self, e):
        if e.isAutoRepeat():
            return
        k = e.key()
        if k == Qt.Key_Space:
            self._toggle_estop()
        elif k in (Qt.Key_Plus, Qt.Key_Equal):
            self.slider.setValue(self.slider.value() + 10)
        elif k == Qt.Key_Minus:
            self.slider.setValue(self.slider.value() - 10)
        else:
            self.pressed.add(k)

    def keyReleaseEvent(self, e):
        if e.isAutoRepeat():
            return
        self.pressed.discard(e.key())

    def focusOutEvent(self, e):
        # securite : si la fenetre perd le focus, on relache tout
        self.pressed.clear()
        super().focusOutEvent(e)

    def closeEvent(self, e):
        self.pressed.clear()
        self.node.stop_all()
        super().closeEvent(e)

    def _on_slider(self, v):
        self.scale = v / 100.0
        self.scale_lbl.setText(f'{v} %')

    def _on_mode(self, mode):
        self.node.mode = mode
        self.node.get_logger().info(f'Mode -> {mode}')
        self._reset_targets()

    def _toggle_estop(self):
        self.estop = not self.estop
        self.pressed.clear()
        self.node.stop_all()
        self.estop_btn.setText('REARMER (Espace)' if self.estop else 'ARRET D\'URGENCE (Espace)')

    def _reset_targets(self):
        for n in self.node.cmd:
            self.node.cmd[n] = 0.0
        self.node.initialized.clear()   # la prochaine touche repart de joint_states
        if self.node.mode == 'velocity':
            self.node.stop_all()

    # -------------------------------------------------------------- loop
    def _axis(self, k_plus, k_minus):
        return (1.0 if k_plus in self.pressed else 0.0) - (1.0 if k_minus in self.pressed else 0.0)

    def _tick(self):
        if not rclpy.ok():            # Ctrl+C dans le terminal -> on ferme proprement
            self.timer.stop()
            QApplication.quit()
            return
        rclpy.spin_once(self.node, timeout_sec=0.0)
        n = self.node

        if self.estop:
            n.stop_all()
        else:
            # --- bras
            claws_both = self._axis(*BOTH_CLAWS_KEYS)
            for name, (kp, km, _, _) in JOINT_KEYS.items():
                ax = self._axis(kp, km)
                if name in ('claw_1', 'claw_2') and ax == 0.0:
                    ax = claws_both
                speed = ax * n.joint_speed * self.scale
                if n.mode == 'velocity':
                    n.publish(name, speed)
                else:
                    if name not in n.initialized:
                        if ax == 0.0:
                            continue          # jamais touche : on ne publie rien
                        n.init_target(name)
                    target = n.cmd[name] + speed * self.dt
                    target = max(-n.pos_limit, min(n.pos_limit, target))
                    n.publish(name, target)

            # --- chenilles (toujours en vitesse)
            fwd = self._axis(Qt.Key_Up, Qt.Key_Down)
            turn = self._axis(Qt.Key_Right, Qt.Key_Left)
            left = max(-1.0, min(1.0, fwd + turn))
            right = max(-1.0, min(1.0, fwd - turn))
            ts = n.track_speed * self.scale
            n.publish('left_track', left * ts)
            n.publish('right_track', right * ts)

        self._refresh()

    def _refresh(self):
        n = self.node
        for name, bar in self.bars.items():
            v = n.cmd[name]
            if name in ('left_track', 'right_track'):
                ref = max(n.track_speed * 2.0, 1e-6)
            elif n.mode == 'position':
                ref = max(n.pos_limit, 1e-6)
            else:
                ref = max(n.joint_speed * 2.0, 1e-6)
            bar.setValue(int(max(-100, min(100, 100 * v / ref))))
            self.vals[name].setText(f'{v:+.2f}')
        state = '<span style="color:#c62828"><b>ARRET D\'URGENCE</b></span>' if self.estop \
            else '<span style="color:#2e7d32"><b>ACTIF</b></span>'
        focus = '' if self.hasFocus() else '  —  <i>cliquez dans la fenetre pour piloter</i>'
        self.status.setText(f'Etat : {state}  |  mode : {n.mode}{focus}')
        if n.joint_states:
            self.js_lbl.setText('joint_states : ' + '  '.join(
                f'{k.replace("revolute_", "")}={v:+.2f}' for k, v in n.joint_states.items()))


def main():
    rclpy.init(args=sys.argv)
    node = ExcavatorTeleopNode()
    app = QApplication(sys.argv)
    win = TeleopWindow(node)
    win.show()
    win.setFocus()
    # Ctrl+C dans le terminal : fermeture propre de la fenetre
    signal.signal(signal.SIGINT, lambda *_: QApplication.quit())
    try:
        rc = app.exec_()
    finally:
        if rclpy.ok():
            node.stop_all()
            node.destroy_node()
            rclpy.shutdown()
    sys.exit(rc)


if __name__ == '__main__':
    main()
