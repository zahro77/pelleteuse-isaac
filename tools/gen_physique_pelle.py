#!/usr/bin/env python3
"""
Genere pelleteuse_physique.usda : donne a la pelle une physique de vrai engin lourd.

Probleme d'origine : le modele (excavator_gripper_tracks_isaac45.usd) est une maquette
au 1/20 agrandie x20 dans pelleteuse.usd (19 m de long, 11 m de haut), mais ses masses
et inerties sont restees celles de la maquette : 19 kg au total, et des inerties
~400 fois trop faibles (l'agrandissement x20 ne les met pas a jour). Un engin geant
de 19 kg qui tourne "comme une plume" sautille sur les contacts du sol.

Ce calque :
  - multiplie toutes les masses par MASS_FACTOR (19 kg -> ~19 t), mêmes proportions ;
  - remet les inerties a "calculer automatiquement" : PhysX les recalcule a partir
    des formes de collision a la vraie taille et de la nouvelle masse ;
  - multiplie raideur et amortissement des moteurs d'articulation par MASS_FACTOR,
    pour que le bras reagisse au clavier exactement comme avant (meme vitesse, pas
    d'affaissement) ;
  - limite la vitesse de "depenetration" : si une chenille s'enfonce un peu dans le
    sol, PhysX la ressort doucement au lieu de l'ejecter (cause classique des rebonds).

Usage : python3 tools/gen_physique_pelle.py   (ecrit ../pelleteuse_physique.usda)
Pour annuler : retirer ./pelleteuse_physique.usda des subLayers de pelleteuse.usd.
"""
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pelleteuse_physique.usda")

MASS_FACTOR = 1000.0          # 19.3 kg -> 19.3 t (une pelle de ~20 tonnes)
MAX_DEPENETRATION = 1.0       # m/s (PhysX : 5 m/s par defaut)

# corps rigides : masse d'origine (kg, maquette) et inertie authored a remettre en "auto"
BODIES = {
    "lower_carriage": (6.5, True),
    "upper_carriage": (8.100000381469727, True),
    "lift_boom": (1.1529899835586548, True),
    "tilt_boom": (0.7762600183486938, True),
    "tool_body": (0.13699999451637268, True),
    "gripper_mount": (0.06983000040054321, True),
    "gripper_frame": (0.07586000114679337, True),
    "gripper_claw_1": (0.21595999598503113, True),
    "gripper_claw_2": (0.21595999598503113, True),
    "left_track": (1.0, False),
    "right_track": (1.0, False),
}

# moteurs d'articulation : (raideur, amortissement) d'origine
DRIVES = {
    "revolute_carriage": (20.0, 2.0),
    "revolute_lift": (30.0, 3.0),
    "revolute_tilt": (25.0, 2.5),
    "revolute_tool": (10.0, 1.0),
    "revolute_gripper": (2.0, 0.20000000298023224),
    "revolute_claw_1": (5.0, 0.30000001192092896),
    "revolute_claw_2": (5.0, 0.30000001192092896),
}

body_blocks = []
total = 0.0
for name, (mass, has_inertia) in BODIES.items():
    m = mass * MASS_FACTOR
    total += m
    inertia = ""
    if has_inertia:
        inertia = ("\n            float3 physics:diagonalInertia = (0, 0, 0)"
                   "\n            quatf physics:principalAxes = (0, 0, 0, 0)")
    body_blocks.append(f'''        over "{name}" (
            prepend apiSchemas = ["PhysxRigidBodyAPI"]
        )
        {{
            float physics:mass = {m:.1f}{inertia}
            float physxRigidBody:maxDepenetrationVelocity = {MAX_DEPENETRATION}
        }}''')

drive_blocks = []
for name, (k, d) in DRIVES.items():
    drive_blocks.append(f'''            over "{name}"
            {{
                float drive:angular:physics:stiffness = {k * MASS_FACTOR:.1f}
                float drive:angular:physics:damping = {d * MASS_FACTOR:.1f}
            }}''')

nl = "\n"
doc = f'''#usda 1.0
(
    doc = """Physique d'engin lourd pour la pelle (masse totale {total / 1000:.1f} t).
Genere par tools/gen_physique_pelle.py - voir ce script pour les explications.
Pour revenir a la physique d'origine : retirer ce calque des subLayers de pelleteuse.usd."""
    metersPerUnit = 1
    upAxis = "Z"
)

over "World"
{{
    over "excavator"
    {{
{nl.join(body_blocks)}

        over "Joints"
        {{
{nl.join(drive_blocks)}
        }}
    }}
}}
'''
with open(OUT, "w") as f:
    f.write(doc)
print("ecrit", os.path.normpath(OUT), f"- masse totale {total:.0f} kg")
