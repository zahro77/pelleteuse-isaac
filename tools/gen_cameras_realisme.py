#!/usr/bin/env python3
"""
Genere cameras_realisme.usda : rend chacune des 4 cameras Owl UNIQUE, comme 4 vraies
cameras sorties d'usine et montees a la main sur la pelle.

Sans ce calque, les 4 cameras simulees sont des copies parfaites du modele NVIDIA
(meme centre optique, meme focale) montees parfaitement de niveau : les images
paraissent "trop propres" et la calibration n'a rien a trouver.

Ce calque ajoute, pour chaque camera, des ecarts realistes :
  - centre optique (cx, cy) decale de quelques pixels  (tolerance de fabrication)
  - focale legerement differente (~ +/-1 %)             (tolerance de l'objectif)
  - erreur de montage roll / pitch / yaw de 0.5 a 1.6 deg (montage reel)
Les valeurs sont fixes (pas de hasard) pour que la simulation soit reproductible.

ATTENTION : ce fichier contient la "verite terrain". Si tu veux t'entrainer a calibrer,
ne regarde les valeurs qu'APRES ta calibration, pour verifier ton resultat.

Usage : python3 tools/gen_cameras_realisme.py   (ecrit ../cameras_realisme.usda)
"""
import math
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cameras_realisme.usda")
BASE = "/World/excavator/upper_carriage"

# Valeurs nominales du modele Owl (LI_AR0234CS_GMSL2_OWL_V10), en pixels du capteur 1920x1200
CX0, CY0 = 943.99462890625, 602.3110961914062
POLY_B0 = 0.0021866457536816597          # terme lineaire du polynome f-theta (rad/pixel)
Q0 = (0.5000000000000001, 0.5, -0.5, -0.49999999999999994)  # orientation camera dans owl (w,x,y,z)

# prim owl : (nom ROS, decalage cx px, decalage cy px, ecart focale %, roll, pitch, yaw en deg)
CAMS = {
    "owl_02": ("avant_gauche",    +9.4,  -6.1, +0.8, +0.8, -1.4, +0.6),
    "owl_03": ("avant_droite",   -12.7,  +4.8, -1.1, -1.1, +0.9, -0.9),
    "owl_01": ("arriere_gauche",  +5.2, +11.3, +0.4, +0.5, +1.6, +1.2),
    "owl":    ("arriere_droite",  -7.9,  -9.6, -0.6, -0.7, -0.8, -1.5),
}


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def q_axis(axis, deg):
    h = math.radians(deg) / 2
    s = math.sin(h)
    return (math.cos(h), axis[0] * s, axis[1] * s, axis[2] * s)


def mount_error(roll, pitch, yaw):
    """Erreur de montage exprimee dans le repere owl (x devant, y gauche, z haut)."""
    q = qmul(q_axis((0, 0, 1), yaw), q_axis((0, 1, 0), pitch))
    return qmul(q, q_axis((1, 0, 0), roll))


blocks = []
for prim, (name, dcx, dcy, df, roll, pitch, yaw) in CAMS.items():
    q = qmul(mount_error(roll, pitch, yaw), Q0)
    blocks.append(f'''        over "{prim}"
        {{
            # {name} : cx {dcx:+.1f} px, cy {dcy:+.1f} px, focale {df:+.1f} %, montage roll {roll:+.1f} / pitch {pitch:+.1f} / yaw {yaw:+.1f} deg
            over "camera"
            {{
                float fthetaCx = {CX0 + dcx!r}
                float fthetaCy = {CY0 + dcy!r}
                float fthetaPolyB = {POLY_B0 / (1 + df / 100)!r}
                quatd xformOp:orient = ({q[0]!r}, {q[1]!r}, {q[2]!r}, {q[3]!r})
            }}
        }}''')

doc = f'''#usda 1.0
(
    doc = """Ecarts de fabrication et de montage des 4 cameras Owl (une camera = une camera reelle unique).
Genere par tools/gen_cameras_realisme.py - verite terrain pour verifier ta calibration.
Pour revenir aux cameras parfaites : retirer ce calque des subLayers de pelleteuse.usd."""
    metersPerUnit = 1
    upAxis = "Z"
)

over "World"
{{
    over "excavator"
    {{
        over "upper_carriage"
        {{
{chr(10).join(blocks)}
        }}
    }}
}}
'''
with open(OUT, "w") as f:
    f.write(doc)
print("ecrit", os.path.normpath(OUT))
