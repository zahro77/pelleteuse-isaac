"""
Deplace automatiquement la cible ChArUco devant les 4 cameras Owl (Isaac Sim 4.5).

Attache a /World/Calibration/Charuco par le calque calibration_auto.usda
(omni.kit.scripting). Rien ne se passe tant qu'on n'appuie pas sur Play.

Deroulement apres Play (temps = temps de simulation, celui des images ROS2) :
  1. Test du rendu (4 phases de 1,5 s, cible au centre de avant_gauche) :
     plusieurs reglages RTX Real-Time sont essayes pour reduire le grain.
     collecte_auto.py mesure chaque phase et ecrit rendu_choisi.json.
  2. Collecte : pour chaque camera, ~60 poses (centre, bords, coins, inclinaisons),
     tenues HOLD secondes chacune. Le planning est ecrit dans etat.json pour que
     collecte_auto.py sache quelle image correspond a quelle pose.
  3. Fin : la cible est rangee loin des cameras.
Au Stop, les reglages de rendu d'origine sont remis.
"""
import json
import math
import os
import random
import time

import carb
from omni.kit.scripting import BehaviorScript
from pxr import Gf, UsdGeom

ETAT = CHOIX = COURANT = MESURES = None   # fixes dans on_init : <dossier de la scene>/calibration/auto/

BASE = "/World/excavator/upper_carriage"
CAMERAS = [("avant_gauche", "owl_02"), ("avant_droite", "owl_03"),
           ("arriere_gauche", "owl_01"), ("arriere_droite", "owl")]
TAILLE = (4.9, 3.5)        # cible 7x5 cases de 0,70 m, codes ArUco 4x4 de 0,525 m
HOLD = 0.5                 # s de simulation par pose
TEST_HOLD = 1.5            # s par phase de test du rendu
ATTENTE_CHOIX = 20.0       # s (temps reel) max pour recevoir rendu_choisi.json
POSES_PAR_CAMERA = 60
SOL_MIN = 0.10             # le bas de la plaque doit rester au-dessus du sol (m)

# Essais : reglages RTX (moins de grain) + cible lumineuse "comme un ecran" (emission).
# L'emission rend le contraste de la cible independant du soleil (face a l'ombre = cases
# blanches grises sinon) ; elle ne change rien a la geometrie de la camera.
ANTI_GRAIN = {"/rtx/directLighting/sampledLighting/samplesPerPixel": 8,
              "/rtx/indirectDiffuse/enabled": False}
TESTS_RENDU = [
    dict(ANTI_GRAIN, emission=0),        # 0 : meilleur reglage de l'essai precedent
    dict(ANTI_GRAIN, emission=300),      # 1
    dict(ANTI_GRAIN, emission=1500),     # 2
    dict(ANTI_GRAIN, emission=6000),     # 3
    {"emission": 1500},                  # 4 : rendu d'origine + emission
]
SHADER = "/World/Looks/Mat_Charuco/Shader"


# "general" : centre, bords, coins (1re collecte) ; "bords" : seulement 96-114 deg de l'axe,
# la ou D etait extrapole (coins et cotes extremes de l'image) ;
# "extrinseque" : cible a des poses CONNUES dans le repere upper_carriage (comme une cible
# posee puis mesuree au tachymetre autour d'une vraie machine), ecrites dans
# poses_extrinseque.json, pour calibrer la position/orientation de chaque camera.
COLLECTE = "extrinseque"
POSES_EXTRINSEQUE = 40     # poses par camera en mode "extrinseque"


def planifier_poses():
    if COLLECTE == "bords":
        return planifier_bords()
    if COLLECTE == "extrinseque":
        return planifier_extrinseque()
    return planifier_general()


def planifier_extrinseque():
    """Cible entiere dans le champ (jusqu'a ~70 deg de l'axe), distances et inclinaisons
    variees : chaque pose donne 24 points 3D connus dans le repere upper_carriage."""
    rnd = random.Random(31)
    poses = []
    for az in (-60, -30, 0, 30, 60):
        for el in (-20, 5, 30):
            poses.append((az + rnd.uniform(-8, 8), el + rnd.uniform(-5, 5), rnd.uniform(3.0, 4.5),
                          rnd.uniform(-35, 35), rnd.uniform(-35, 35)))
    while len(poses) < POSES_EXTRINSEQUE:
        poses.append((rnd.uniform(-70, 70), rnd.uniform(-25, 40), rnd.uniform(2.8, 5.0),
                      rnd.uniform(-40, 40), rnd.uniform(-40, 40)))
    rnd.shuffle(poses)
    return poses


def planifier_bords():
    """Cible a theta = 96..114 deg de l'axe optique, dans les directions psi ou le capteur
    voit encore : cotes (psi ~ 0 / 180 deg) et diagonales vers les coins (psi ~ +-16, +-32 deg).
    psi = direction dans l'image (0 = droite, 90 = haut)."""
    rnd = random.Random(7)
    poses = []
    for theta in (96, 102, 108, 114):
        for psi in (0, 16, -16, 32, -32, 180, 164, 196, 148, 212):
            t, p = math.radians(theta), math.radians(psi)
            x, y, z = math.sin(t) * math.cos(p), math.sin(t) * math.sin(p), math.cos(t)
            az = math.degrees(math.atan2(x, z))
            el = math.degrees(math.asin(y))
            poses.append((az, el, rnd.uniform(3.0, 4.5), rnd.uniform(-20, 20), rnd.uniform(-20, 20)))
    rnd.shuffle(poses)
    return poses


def planifier_general():
    """Liste fixe (graine constante) de poses : (az, el, dist, tilt_x, tilt_y)."""
    rnd = random.Random(2026)
    poses = []
    for az in (-85, -65, -40, -15, 0, 15, 40, 65, 85):
        for el in (-30, -10, 10, 30, 50):
            centre = abs(az) <= 15 and abs(el) <= 10
            dist = rnd.uniform(3.5, 4.5) if centre else rnd.uniform(3.0, 5.0)
            poses.append((az, el, dist, rnd.uniform(-45, 45), rnd.uniform(-45, 45)))
    while len(poses) < POSES_PAR_CAMERA:
        poses.append((rnd.uniform(-95, 95), rnd.uniform(-40, 55), rnd.uniform(3.0, 5.0),
                      rnd.uniform(-50, 50), rnd.uniform(-50, 50)))
    rnd.shuffle(poses)
    return poses


class CharucoMover(BehaviorScript):

    def on_init(self):
        global ETAT, CHOIX
        scene = os.path.dirname(self.stage.GetRootLayer().realPath)
        ici = os.path.join(scene, "calibration", "auto")
        ETAT = os.path.join(ici, "etat.json")
        CHOIX = os.path.join(ici, "rendu_choisi.json")
        global COURANT, MESURES
        COURANT = os.path.join(ici, "courant.json")
        MESURES = os.path.join(ici, "poses_extrinseque.json")
        self._origine_rendu = {}
        # meme horloge que les images ROS2 (noeud ReadSimTime) : temps de simulation Isaac
        try:
            from isaacsim.core.nodes.bindings import _isaacsim_core_nodes
            self._horloge = _isaacsim_core_nodes.acquire_interface()
        except Exception as exc:   # secours : temps de la timeline
            carb.log_error(f"[calibration] horloge de simulation indisponible ({exc})")
            self._horloge = None
        self._reset()

    def _reset(self):
        self._phase = "arret"
        self._t_debut = None
        self._planning = []
        self._index = -1
        self._attente_depuis = None
        self._mesures = {"poses": {}, "cameras": {}}

    # ---------- outils ----------
    def _camera_matrix(self, owl):
        prim = self.stage.GetPrimAtPath(f"{BASE}/{owl}/camera")
        return UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)

    def _placer(self, owl, az, el, dist, tilt_x, tilt_y):
        """Pose la plaque dans la direction (az, el) de la camera ; False si elle touche le sol."""
        M = self._camera_matrix(owl)
        pos = M.ExtractTranslation()
        up = M.TransformDir(Gf.Vec3d(0, 1, 0)).GetNormalized()
        a, e = math.radians(az), math.radians(el)
        d_cam = Gf.Vec3d(math.sin(a) * math.cos(e), math.sin(e), -math.cos(a) * math.cos(e))
        d = M.TransformDir(d_cam).GetNormalized()
        z = -d
        x = Gf.Cross(up, z)
        if x.GetLength() < 1e-6:
            x = Gf.Vec3d(1, 0, 0)
        x = x.GetNormalized()
        y = Gf.Cross(z, x)
        base = Gf.Matrix4d(x[0], x[1], x[2], 0, y[0], y[1], y[2], 0, z[0], z[1], z[2], 0, 0, 0, 0, 1)
        tilt = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), tilt_x) *
                                       Gf.Rotation(Gf.Vec3d(0, 1, 0), tilt_y))
        R = tilt * base
        for k in range(10):                     # rapproche la plaque si elle touche le sol
            centre = pos + (dist - 0.2 * k) * d
            coins = [centre + R.TransformDir(Gf.Vec3d(sx * TAILLE[0] / 2, sy * TAILLE[1] / 2, 0))
                     for sx in (-1, 1) for sy in (-1, 1)]
            if min(c[2] for c in coins) > SOL_MIN:
                self._appliquer(centre, R.ExtractRotationQuat())
                return True
        return False

    def _appliquer(self, centre, quat):
        xf = UsdGeom.Xformable(self.prim)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(centre))
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(quat))
        xf.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(TAILLE[0], TAILLE[1], 1.0))

    @staticmethod
    def _lignes(M):
        """Gf.Matrix4d -> 16 nombres (convention USD : lignes, translation sur la 4e ligne)."""
        return [float(M[i][j]) for i in range(4) for j in range(4)]

    def _pose_physx(self):
        """Pose reelle (PhysX) de upper_carriage : position xyz + quaternion xyzw, ou None."""
        try:
            from omni.physx import get_physx_interface
            r = get_physx_interface().get_rigidbody_transformation(BASE)
            if r and r.get("ret_val"):
                return {"position": [float(v) for v in r["position"]],
                        "rotation_xyzw": [float(v) for v in r["rotation"]]}
        except Exception as exc:
            carb.log_warn(f"[calibration] pose PhysX indisponible ({exc})")
        return None

    def _mesurer(self, p):
        """Releve 'tachymetre' : pose de la plaque et de upper_carriage au moment de la pose k.
        Verite terrain des cameras enregistree une fois (pour VERIFIER, pas pour calibrer)."""
        upper = UsdGeom.Xformable(self.stage.GetPrimAtPath(BASE)).ComputeLocalToWorldTransform(0)
        plaque = UsdGeom.Xformable(self.prim).ComputeLocalToWorldTransform(0)
        self._mesures["poses"][str(p["k"])] = {
            "camera": p["camera"], "plaque_monde": self._lignes(plaque),
            "upper_monde": self._lignes(upper), "upper_physx": self._pose_physx()}
        if p["camera"] not in self._mesures["cameras"]:
            self._mesures["cameras"][p["camera"]] = {
                "owl": p["owl"], "camera_monde": self._lignes(self._camera_matrix(p["owl"])),
                "upper_monde": self._lignes(upper)}
        tmp = MESURES + ".tmp"
        with open(tmp, "w") as f:
            json.dump(dict(self._mesures, taille_plaque=TAILLE, convention="USD lignes (p' = p * M)"), f)
        os.replace(tmp, MESURES)

    def _ranger(self):
        self._appliquer(Gf.Vec3d(0, -60, 0.8), Gf.Quatd(1, 0, 0, 0))

    def _ecrire_etat(self, etat):
        tmp = ETAT + ".tmp"
        with open(tmp, "w") as f:
            json.dump(etat, f, indent=1)
        os.replace(tmp, ETAT)

    def _signaler(self, phase, k, camera):
        """Previent collecte_auto.py : la cible vient de passer a la pose k (synchro sans horloge)."""
        tmp = COURANT + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"phase": phase, "k": k, "camera": camera, "wall": time.time()}, f)
        os.replace(tmp, COURANT)

    def _emission(self, intensite):
        try:
            sh = self.stage.GetPrimAtPath(SHADER) if self.stage else None
        except Exception:
            return
        if not sh:
            return
        from pxr import Sdf
        tex = sh.GetAttribute("inputs:diffuse_texture").Get()
        sh.CreateAttribute("inputs:enable_emission", Sdf.ValueTypeNames.Bool).Set(intensite > 0)
        sh.CreateAttribute("inputs:emissive_color_texture", Sdf.ValueTypeNames.Asset).Set(tex)
        sh.CreateAttribute("inputs:emissive_intensity", Sdf.ValueTypeNames.Float).Set(float(intensite))

    def _regler_rendu(self, reglages):
        for chemin, valeur in reglages.items():
            if chemin == "emission":
                self._emission(valeur)
                continue
            if chemin not in self._origine_rendu:
                self._origine_rendu[chemin] = self.settings.get(chemin)
            self.settings.set(chemin, valeur)

    def _restaurer_rendu(self):
        self._emission(0)
        for chemin, valeur in self._origine_rendu.items():
            if valeur is not None:
                self.settings.set(chemin, valeur)
        self._origine_rendu = {}

    # ---------- cycle de vie ----------
    def on_play(self):
        self._reset()
        if COURANT and os.path.exists(COURANT):
            os.remove(COURANT)
        if os.path.exists(CHOIX):
            os.remove(CHOIX)
        self._phase = "test"
        carb.log_warn("[calibration] Play : test du rendu puis collecte automatique")

    def on_stop(self):
        self._restaurer_rendu()
        self._reset()
        if os.path.exists(ETAT):
            with open(ETAT) as f:
                etat = json.load(f)
            etat["phase"] = "arret"
            self._ecrire_etat(etat)

    def on_destroy(self):
        self._restaurer_rendu()

    def on_update(self, current_time, delta_time):
        if self._phase == "arret" or self._phase == "fini":
            return
        t = self._horloge.get_sim_time() if self._horloge else current_time
        if self._t_debut is None:
            # premiere image : planning du test du rendu
            self._t_debut = t
            self._test = [{"phase": i, "t0": t + 0.5 + i * TEST_HOLD, "t1": t + 0.5 + (i + 1) * TEST_HOLD,
                           "reglages": r} for i, r in enumerate(TESTS_RENDU)]
            info_rendu = {p: self.settings.get(p) for p in
                          ("/rtx/rendermode", "/rtx/post/aa/op", "/rtx/indirectDiffuse/enabled",
                           "/rtx/directLighting/sampledLighting/enabled",
                           "/rtx/directLighting/sampledLighting/samplesPerPixel")}
            self._ecrire_etat({"phase": "test", "camera_test": CAMERAS[0][0], "test": self._test,
                               "rendu_actuel": info_rendu, "poses": []})
            self._placer(CAMERAS[0][1], 0, 0, 4.0, 0, 0)

        if self._phase == "test":
            for ph in self._test:
                if ph["t0"] <= t < ph["t1"] and self._index != ph["phase"]:
                    self._restaurer_rendu()
                    self._regler_rendu(ph["reglages"])
                    self._index = ph["phase"]
                    self._signaler("test", ph["phase"], CAMERAS[0][0])
            if t >= self._test[-1]["t1"]:
                self._signaler("attente", -1, "")
                self._phase = "attente"
                self._attente_depuis = time.time()
            return

        if self._phase == "attente":
            choix = None
            if os.path.exists(CHOIX):
                with open(CHOIX) as f:
                    choix = json.load(f).get("phase", 0)
            elif time.time() - self._attente_depuis < ATTENTE_CHOIX:
                return
            self._restaurer_rendu()
            self._regler_rendu(TESTS_RENDU[choix or 0])
            carb.log_warn(f"[calibration] reglage de rendu retenu : phase {choix or 0}")
            self._demarrer_collecte(t, choix or 0)
            return

        # phase collecte
        k = int((t - self._t0) // HOLD)
        if k >= len(self._planning):
            self._ranger()
            self._signaler("fini", -1, "")
            self._phase = "fini"
            self._etat["phase"] = "fini"
            self._ecrire_etat(self._etat)
            carb.log_warn("[calibration] collecte terminee")
            return
        if k != self._index:
            self._index = k
            p = self._planning[k]
            ok = self._placer(p["owl"], p["az"], p["el"], p["dist"], p["tilt_x"], p["tilt_y"])
            if not ok:
                self._ranger()
            p["placee"] = ok
            if ok and COLLECTE == "extrinseque":
                self._mesurer(p)
            self._signaler("collecte" if ok else "saut", k, p["camera"])

    def _demarrer_collecte(self, t, choix):
        self._t0 = t + 0.5
        self._planning = []
        for camera, owl in CAMERAS:
            for az, el, dist, tx, ty in planifier_poses():
                i = len(self._planning)
                self._planning.append({"k": i, "camera": camera, "owl": owl,
                                       "t0": self._t0 + i * HOLD, "t1": self._t0 + (i + 1) * HOLD,
                                       "az": round(az, 2), "el": round(el, 2), "dist": round(dist, 2),
                                       "tilt_x": round(tx, 2), "tilt_y": round(ty, 2)})
        self._index = -1
        self._phase = "collecte"
        self._etat = {"phase": "collecte", "rendu_retenu": choix, "test": self._test,
                      "hold": HOLD, "poses": self._planning}
        self._ecrire_etat(self._etat)
