# Pelleteuse Isaac Sim + ROS 2 : téléopération et calibration de caméras fisheye

Simulation d'une pelleteuse dans **NVIDIA Isaac Sim 4.5**, pilotée par **ROS 2 Humble** :
- téléopération au clavier (fenêtre Qt) ;
- 4 caméras fisheye **Leopard Imaging Owl** (AR0234, environ 200° de champ) montées aux coins de la tourelle, en vue d'une vue 360° ;
- **calibration intrinsèque** de chaque caméra avec OpenCV, avec deux modèles : `cv2.fisheye` (Kannala-Brandt) et `cv2.omnidir` (Mei).

![Environnement de simulation](docs/environnement.png)

> Les scènes Isaac Sim (`.usd` / `.usda`) ne sont pas dans ce dépôt.

## Contenu

| Dossier | Contenu |
|---|---|
| `src/joystic/` | Paquet ROS 2 de téléopération clavier (PyQt5) |
| `calibration/` | Scripts de calibration, images et résultats |
| `calibration/auto/` | Collecte automatique des images dans Isaac : script qui déplace la cible et nœud ROS 2 qui enregistre les images |
| `calibration/images_auto/` | **182 images** de calibration (960×600) des 4 caméras, avec `journal.csv` (pose de la cible et nombre de coins détectés) |
| `calibration/resultats/` | Paramètres K et D de chaque caméra (`.yaml`) et planches de vérification |
| `tools/` | Générateurs des calques Isaac (défauts réalistes des caméras, physique d'engin lourd) |
| `people/` | Comportement des ouvriers animés (omni.anim.people) |
| `docs/` | Images de présentation |

## Téléopération (`src/joystic`)

```bash
cd ~/pelle_ws && colcon build && source install/setup.bash
ros2 launch joystic teleop.launch.py
```

| Touches | Commande |
|---|---|
| Z / S | flèche (boom) |
| Q / D | rotation de la tourelle |
| A / R | balancier (stick) |
| W / X | outil |
| C / V | rotation de la pince |
| F / G, H / J, B / N | griffes 1, 2, les deux |
| Flèches | chenilles (avancer, reculer, tourner) |
| + / − | vitesse |
| Espace | arrêt d'urgence |

Mode position : chaque articulation **garde sa position** quand on relâche la touche.

## Calibration intrinsèque

### Cible
ChArUco **7×5 cases**, dictionnaire `DICT_4X4_50`, case de 0,70 m, code de 0,525 m, sur une plaque de 4,9 × 3,5 m dans Isaac.
L'image de la cible est `calibration/auto/cible_7x5_4x4.png`.

```python
dico  = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
cible = cv2.aruco.CharucoBoard_create(7, 5, 0.70, 0.525, dico)
```

### Scripts (`calibration/`)

| Script | Rôle |
|---|---|
| `creer_charuco.py` | Génère une image de cible ChArUco |
| `capture.py` | Capture manuelle d'images depuis un topic ROS 2 (touche Espace) |
| `auto/charuco_mover.py` | (Isaac) déplace la cible devant chaque caméra : centre, bords, coins, inclinaisons |
| `auto/collecte_auto.py` | (ROS 2) garde la meilleure image de chaque pose |
| `detecter.py` | Détection des codes et des coins sur une image, avec dessin |
| `calibrer.py` | Calibration `cv2.fisheye` (K, D = k1..k4), sur les coins à moins de ~82° de l'axe |
| `calibrer_omnidir.py` | Calibration `cv2.omnidir` (K, ξ, D = k1, k2, p1, p2), sur **tout le champ** |
| `verifier.py` | Redressement d'une image par caméra et mesure de la rectitude des lignes |

```bash
cd calibration
python3 calibrer.py            # -> resultats/<camera>.yaml
python3 calibrer_omnidir.py    # -> resultats/<camera>_omnidir.yaml
python3 verifier.py            # -> resultats/verif_<camera>.png
```

### Résultats (images 960×600)

| Caméra | Modèle de Mei : fx / (1+ξ) | cx | cy | RMS | `cv2.fisheye` : fx | RMS |
|---|---|---|---|---|---|---|
| avant_gauche | 228,3 | 477,2 | 298,6 | 0,63 px | 228,4 | 0,65 px |
| avant_droite | 224,9 | 466,5 | 303,4 | 0,62 px | 225,3 | 0,64 px |
| arriere_gauche | 227,9 | 472,9 | 307,8 | 0,63 px | 228,7 | 0,52 px |
| arriere_droite | 225,7 | 466,8 | 296,3 | 0,59 px | 225,7 | 0,57 px |

- **Centre optique** : retrouvé à 1 ou 2 px près des défauts de fabrication simulés. La répétabilité, mesurée en calibrant deux moitiés des images séparément, est de 1 à 2,5 px.
- **Rectitude** : une fois redressées avec `omnidir`, les lignes droites de la cible sont droites à 0,03–0,07° près, jusqu'à environ 100° de l'axe.
- **`cv2.fisheye`** est compatible ROS (`camera_info` « equidistant »), mais il est limité à moins de 90° de l'axe. **`omnidir`** couvre tout le champ de l'objectif ; c'est ce modèle qu'on utilisera pour la vue 360°.

![Vérification](calibration/resultats/verif_avant_gauche.png)

## Vue dans Isaac Sim

![Interface Isaac Sim avec la cible de calibration](docs/environnement_isaac.png)

## Prochaines étapes
- Calibration extrinsèque : position des 4 caméras entre elles et par rapport à la pelle.
- Assemblage d'une vue 360° ou d'une vue de dessus (bird's-eye).
