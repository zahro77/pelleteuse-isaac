#!/usr/bin/env python3
"""
Etape 6 : calibration EXTRINSEQUE des 4 cameras par rapport a upper_carriage.

Question : ou est chaque camera (position + orientation de son repere optique) dans le
repere de la tourelle (upper_carriage) ?

Pourquoi on ne recopie pas les TF publiees par Isaac : ce sont les poses NOMINALES (plan),
identiques a ce que donnerait le constructeur de la machine. La camera reelle est montee
avec une petite erreur (ici 0,5 a 1,6 deg) que seule une mesure peut trouver.

Methode (comme sur une vraie machine avec une cible posee et mesuree au tachymetre) :
  1. Isaac pose la cible ChArUco a 40 poses CONNUES autour de chaque camera ;
     poses_extrinseque.json donne T_upper_plaque pour chaque pose (le "releve").
  2. Chaque coin de la cible a donc une position 3D connue dans le repere upper_carriage :
        P_upper = T_upper_plaque * T_plaque_cible * p_cible
  3. Chaque image donne la position en pixels de ces coins ; avec le modele intrinseque
     omnidir (K, xi, D) on cherche LA pose de camera T_cam_upper qui reprojette tous les
     coins de toutes les images au bon pixel (moindres carres sur l'erreur de reprojection).
  4. On compare au nominal (TF Isaac) et a la verite terrain (scene USD) : erreur en deg et cm.

Entrees : auto/poses_extrinseque.json, images_extrinseque/<camera>/img_<k>.png,
          resultats/<camera>_omnidir.yaml
Sorties : resultats/<camera>_extrinseque.yaml et ../src/calibration/config/extrinseque/<camera>.yaml

Usage : python3 calibrer_extrinseque.py [camera ...]
"""
import json
import os
import re
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from calibrer import CAMERAS, COINS_MIN, PARAMS, SORTIE, dico

ICI = os.path.dirname(os.path.abspath(__file__))
MESURES = os.path.join(ICI, "auto", "poses_extrinseque.json")
IMAGES = os.path.join(ICI, "images_extrinseque")
GRAPHE = os.path.join(ICI, "..", "cameras_ros2_graph.usda")          # TF nominales
PAQUET = os.path.join(ICI, "..", "src", "calibration", "config", "extrinseque")

# cible de la collecte auto : 7x5 cases de 0,70 m, codes 4x4 de 0,525 m (plaque 4,9 x 3,5 m)
cible = cv2.aruco.CharucoBoard_create(7, 5, 0.70, 0.525, dico)
COINS_3D = cible.chessboardCorners.astype(np.float64)
CENTRE_CIBLE = np.array([7 * 0.70 / 2, 5 * 0.70 / 2, 0.0])
ANGLE_PNP = np.radians(75)      # rayons utilises pour l'initialisation pinhole (tan reste raisonnable)
OWL = {"avant_gauche": "owl_02", "avant_droite": "owl_03", "arriere_gauche": "owl_01", "arriere_droite": "owl"}


# ---------------------------------------------------------------- outils de geometrie
def matrice(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.ravel(t)
    return T


def inverse(T):
    return matrice(T[:3, :3].T, -T[:3, :3].T @ T[:3, 3])


def depuis_usd(lignes):
    """16 nombres USD (vecteurs lignes, translation en 4e ligne, echelle incluse)
    -> transformation rigide 4x4 classique (colonnes), echelle retiree."""
    M = np.array(lignes, dtype=np.float64).reshape(4, 4).T
    R = M[:3, :3] / np.linalg.norm(M[:3, :3], axis=0)
    U, _, Vt = np.linalg.svd(R)                      # re-orthonormalise (arrondis)
    return matrice(U @ Vt, M[:3, 3])


def ecart(Ta, Tb):
    """Ecart entre deux poses : (angle en deg, distance en cm)."""
    d = inverse(Ta) @ Tb
    angle = np.degrees(np.arccos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1)))
    return angle, 100 * np.linalg.norm(Ta[:3, 3] - Tb[:3, 3])


def moyenne_poses(Ts):
    R = sum(T[:3, :3] for T in Ts)
    U, _, Vt = np.linalg.svd(R)
    return matrice(U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt, np.mean([T[:3, 3] for T in Ts], axis=0))


# ---------------------------------------------------------------- modele intrinseque omnidir
def lire_intrinseque(camera):
    fs = cv2.FileStorage(os.path.join(ICI, SORTIE, f"{camera}_omnidir.yaml"), cv2.FILE_STORAGE_READ)
    K, xi, D = fs.getNode("K").mat(), float(fs.getNode("xi").mat()[0, 0]), fs.getNode("D").mat()
    fs.release()
    return K, xi, D


def rayons(pix, K, xi, D):
    """Pixels -> directions unitaires dans le repere optique (inverse du modele de Mei)."""
    y = (pix[:, 1] - K[1, 2]) / K[1, 1]
    x = (pix[:, 0] - K[0, 2] - K[0, 1] * y) / K[0, 0]
    m = cv2.undistortPointsIter(np.stack([x, y], 1).reshape(-1, 1, 2), np.eye(3), D.ravel(), None, None,
                                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)).reshape(-1, 2)
    r2 = np.sum(m ** 2, 1)
    k = (xi + np.sqrt(1 + (1 - xi ** 2) * r2)) / (r2 + 1)
    s = np.stack([k * m[:, 0], k * m[:, 1], k - xi], 1)
    return s / np.linalg.norm(s, axis=1, keepdims=True)


def projeter(P, T_cam_x, K, xi, D):
    # copies contigues : OpenCV lit mal les vues numpy non contigues (colonne d'une 4x4)
    rvec, _ = cv2.Rodrigues(np.ascontiguousarray(T_cam_x[:3, :3]))
    tvec = np.ascontiguousarray(T_cam_x[:3, 3]).reshape(3, 1)
    pix, _ = cv2.omnidir.projectPoints(np.ascontiguousarray(P).reshape(1, -1, 3), rvec, tvec, K, xi, D)
    return pix.reshape(-1, 2)


def affiner(P, pix, T0, K, xi, D, robuste=False):
    """Pose T_cam_x qui minimise l'erreur de reprojection omnidir de tous les points P."""
    def residus(p):
        T = matrice(cv2.Rodrigues(p[:3])[0], p[3:])
        return (projeter(P, T, K, xi, D) - pix).ravel()
    p0 = np.concatenate([cv2.Rodrigues(np.ascontiguousarray(T0[:3, :3]))[0].ravel(), T0[:3, 3]])
    r = least_squares(residus, p0, loss="huber" if robuste else "linear", f_scale=1.0, x_scale="jac")
    T = matrice(cv2.Rodrigues(r.x[:3])[0], r.x[3:])
    res = r.fun.reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum(res ** 2, 1))))
    # incertitude (1 sigma) : covariance = sigma^2 (J^T J)^-1
    sigma2 = np.sum(r.fun ** 2) / max(1, r.fun.size - 6)
    try:
        cov = np.linalg.inv(r.jac.T @ r.jac) * sigma2
    except np.linalg.LinAlgError:
        cov = np.full((6, 6), np.nan)
    return T, rms, res, cov


# ---------------------------------------------------------------- detection + pose par image
def detecter(chemin):
    gris = cv2.imread(chemin, cv2.IMREAD_GRAYSCALE)
    if gris is None:
        return None
    coins, ids, _ = cv2.aruco.detectMarkers(gris, dico, parameters=PARAMS)
    if ids is None:
        return None
    n, cc, ic = cv2.aruco.interpolateCornersCharuco(coins, ids, gris, cible)
    if not n or n < COINS_MIN:
        return None
    return COINS_3D[ic.ravel()], cc.reshape(-1, 2).astype(np.float64)


def pose_cible(obj, pix, K, xi, D):
    """T_cam_cible pour UNE image : PnP sur les rayons < 75 deg, puis affinage omnidir."""
    s = rayons(pix, K, xi, D)
    garde = np.arccos(np.clip(s[:, 2], -1, 1)) < ANGLE_PNP
    if garde.sum() < 6:
        return None
    norm = (s[garde, :2] / s[garde, 2:]).reshape(-1, 1, 2)
    ok, rvec, tvec = cv2.solvePnP(np.ascontiguousarray(obj[garde]), np.ascontiguousarray(norm), np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    T, rms, _, _ = affiner(obj, pix, matrice(cv2.Rodrigues(rvec)[0], tvec), K, xi, D)
    return T, rms


# ---------------------------------------------------------------- references (nominal / verite)
def tf_nominales():
    """TF publiees par le graphe ROS2 d'Isaac : upper_carriage -> owl -> cam_<n>_optical."""
    if not os.path.exists(GRAPHE):
        return {}
    texte = open(GRAPHE).read()
    res = {}
    for cam in CAMERAS:
        def lire(nom):
            bloc = re.search(rf'def OmniGraphNode "{nom}_{cam}"(.*?)\n        }}', texte, re.S).group(1)
            t = [float(v) for v in re.search(r"inputs:translation = \(([^)]*)\)", bloc).group(1).split(",")]
            w, x, y, z = [float(v) for v in re.search(r"inputs:rotation = \(([^)]*)\)", bloc).group(1).split(",")]
            return matrice(Rotation.from_quat([x, y, z, w]).as_matrix(), t)   # fichier USD : (w, x, y, z)
        try:
            res[cam] = lire("TF_Mount") @ lire("TF_Optical")
        except AttributeError:
            pass
    return res


def verite(mesures, camera):
    """Pose vraie du repere optique dans upper_carriage, lue dans la scene (verification)."""
    c = mesures["cameras"].get(camera)
    if not c:
        return None
    T_monde_usdcam = depuis_usd(c["camera_monde"])
    T_monde_optique = T_monde_usdcam @ matrice(np.diag([1.0, -1.0, -1.0]), np.zeros(3))  # -z devant -> z devant
    return inverse(depuis_usd(c["upper_monde"])) @ T_monde_optique


def T_monde_upper(releve):
    """Pose de la tourelle au moment du releve : PhysX (pose reellement rendue) sinon USD."""
    ph = releve.get("upper_physx")
    if ph:
        return matrice(Rotation.from_quat(ph["rotation_xyzw"]).as_matrix(), ph["position"]), "physx"
    return depuis_usd(releve["upper_monde"]), "usd"


# ---------------------------------------------------------------- sens de la cible sur la plaque
def candidats_plaque():
    """T_plaque_cible possibles : l'origine OpenCV est un coin de la cible, l'axe z sort
    (ou rentre) dans la plaque. On teste les 8 orientations, le centre de la cible etant
    toujours au centre de la plaque, et on garde celle qui rend les mesures coherentes."""
    res = []
    for retourne in (False, True):
        F = np.diag([1.0, -1.0, -1.0]) if retourne else np.eye(3)
        for k in range(4):
            R = Rotation.from_euler("z", 90 * k, degrees=True).as_matrix() @ F
            res.append((f"rot {90 * k:3d} deg{' + retournee' if retourne else ''}", matrice(R, -R @ CENTRE_CIBLE)))
    return res


def ecrire_yaml(chemin, camera, T, info):
    q = Rotation.from_matrix(T[:3, :3]).as_quat()
    rpy = Rotation.from_matrix(T[:3, :3]).as_euler("xyz", degrees=True)
    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    with open(chemin, "w") as f:
        f.write(f"# Calibration extrinseque de {camera} (calibration/calibrer_extrinseque.py)\n")
        f.write("# Pose du repere OPTIQUE (x droite, y bas, z devant) dans upper_carriage.\n")
        f.write(f"camera: {camera}\nparent_frame: upper_carriage\nchild_frame: cam_{camera}_optical_calib\n")
        f.write(f"translation: [{T[0, 3]:.6f}, {T[1, 3]:.6f}, {T[2, 3]:.6f}]   # m\n")
        f.write(f"rotation_xyzw: [{q[0]:.9f}, {q[1]:.9f}, {q[2]:.9f}, {q[3]:.9f}]\n")
        f.write(f"rpy_xyz_deg: [{rpy[0]:.4f}, {rpy[1]:.4f}, {rpy[2]:.4f}]\n")
        for cle, val in info.items():
            f.write(f"{cle}: {val}\n")


# ---------------------------------------------------------------- programme principal
def main(cameras):
    if not os.path.exists(MESURES):
        sys.exit(f"{MESURES} introuvable : lancer d'abord la collecte (COLLECTE = 'extrinseque')")
    mesures = json.load(open(MESURES))
    nominal = tf_nominales()

    # 1. detection + pose de la cible dans chaque image
    donnees = {}
    for cam in cameras:
        K, xi, D = lire_intrinseque(cam)
        liste = []
        for k, rel in sorted(mesures["poses"].items(), key=lambda kv: int(kv[0])):
            if rel["camera"] != cam:
                continue
            det = detecter(os.path.join(IMAGES, cam, f"img_{int(k):03d}.png"))
            if det is None:
                continue
            obj, pix = det
            p = pose_cible(obj, pix, K, xi, D)
            if p is None:
                continue
            T_monde_up, source = T_monde_upper(rel)
            T_upper_plaque = inverse(T_monde_up) @ depuis_usd(rel["plaque_monde"])
            liste.append(dict(k=int(k), obj=obj, pix=pix, T_cam_cible=p[0], rms=p[1],
                              T_upper_plaque=T_upper_plaque, source=source))
        donnees[cam] = (K, xi, D, liste)
        print(f"{cam:15s}: {len(liste)} images exploitables")

    # 2. sens de la cible sur la plaque : celui qui donne des poses camera coherentes
    meilleur = None
    for nom, X in candidats_plaque():
        dispersion = []
        for cam, (_, _, _, liste) in donnees.items():
            Ts = [m["T_upper_plaque"] @ X @ inverse(m["T_cam_cible"]) for m in liste]
            if len(Ts) >= 2:
                moy = moyenne_poses(Ts)
                dispersion += [ecart(moy, T)[1] for T in Ts]
        score = np.median(dispersion) if dispersion else np.inf
        if meilleur is None or score < meilleur[2]:
            meilleur = (nom, X, score)
    nom_X, X, score = meilleur
    print(f"\nCible sur la plaque : {nom_X} (dispersion mediane des poses camera {score:.2f} cm)")
    sources = {m["source"] for _, _, _, l in donnees.values() for m in l}
    print(f"Pose de upper_carriage prise depuis : {', '.join(sorted(sources))}")

    # 3. pour chaque camera : une seule pose qui explique TOUS les coins de TOUTES les images
    print(f"\n{'camera':15s} {'images':>6s} {'coins':>6s} {'RMS px':>7s} | {'calibre vs verite':>18s} | "
          f"{'nominal vs verite':>18s} | incertitude 1 sigma")
    for cam, (K, xi, D, liste) in donnees.items():
        if len(liste) < 3:
            print(f"{cam:15s} pas assez d'images")
            continue
        P = np.concatenate([(m["T_upper_plaque"] @ X @ np.c_[m["obj"], np.ones(len(m["obj"]))].T).T[:, :3]
                            for m in liste])
        pix = np.concatenate([m["pix"] for m in liste])
        T0 = moyenne_poses([m["T_upper_plaque"] @ X @ inverse(m["T_cam_cible"]) for m in liste])
        T_cam_upper, rms, res, cov = affiner(P, pix, inverse(T0), K, xi, D, robuste=True)
        # retrait des coins aberrants (> 5x l'erreur mediane) puis dernier affinage
        e = np.linalg.norm(res, axis=1)
        garde = e < max(5 * np.median(e), 1.0)
        T_cam_upper, rms, res, cov = affiner(P[garde], pix[garde], T_cam_upper, K, xi, D)
        T_upper_cam = inverse(T_cam_upper)
        sig_rot = np.degrees(np.sqrt(np.trace(cov[:3, :3])))
        sig_t = 100 * np.sqrt(np.trace(cov[3:, 3:]))

        vraie = verite(mesures, cam)
        texte_v = texte_n = "-"
        info = {"rms_px": f"{rms:.4f}", "nb_images": len(liste), "nb_coins": int(garde.sum()),
                "cible_sur_plaque": f'"{nom_X}"', "pose_upper_depuis": f'"{",".join(sorted(sources))}"'}
        if vraie is not None:
            a, d = ecart(vraie, T_upper_cam)
            texte_v = f"{a:5.2f} deg {d:5.1f} cm"
            info.update(erreur_vs_verite_deg=f"{a:.4f}", erreur_vs_verite_cm=f"{d:.3f}")
            if cam in nominal:
                a, d = ecart(vraie, nominal[cam])
                texte_n = f"{a:5.2f} deg {d:5.1f} cm"
        print(f"{cam:15s} {len(liste):6d} {garde.sum():6d} {rms:7.3f} | {texte_v:>18s} | {texte_n:>18s} | "
              f"{sig_rot:.3f} deg, {sig_t:.2f} cm")

        for chemin in (os.path.join(ICI, SORTIE, f"{cam}_extrinseque.yaml"), os.path.join(PAQUET, f"{cam}.yaml")):
            ecrire_yaml(chemin, cam, T_upper_cam, info)

    print(f"\nResultats : {SORTIE}/<camera>_extrinseque.yaml et src/calibration/config/extrinseque/<camera>.yaml")


if __name__ == "__main__":
    main(sys.argv[1:] or CAMERAS)
