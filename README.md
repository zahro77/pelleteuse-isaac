# Pelleteuse Isaac Sim + ROS 2 : téléopération et calibration de caméras fisheye

Simulation d'une pelleteuse dans **NVIDIA Isaac Sim 4.5**, pilotée par **ROS 2 Humble** :
- téléopération au clavier (fenêtre Qt) ;
- 4 caméras fisheye **Leopard Imaging Owl** (AR0234, environ 200° de champ) montées aux coins de la tourelle, en vue d'une vue 360° ;
- **calibration intrinsèque** de chaque caméra avec OpenCV, avec deux modèles : `cv2.fisheye` (Kannala-Brandt) et `cv2.omnidir` (Mei) ;
- **calibration extrinsèque** des 4 caméras par rapport à la tourelle (`upper_carriage`) ;
- paquet ROS 2 `calibration` : images redressées (perspective, panorama, cylindrique) visibles dans RViz2, TF calibrées, **stabilisation de l'horizon** avec une IMU.

![Environnement de simulation](docs/environnement.png)

> Les scènes Isaac Sim (`.usd` / `.usda`) ne sont pas dans ce dépôt.

## Contenu

| Dossier | Contenu |
|---|---|
| `src/joystic/` | Paquet ROS 2 de téléopération clavier (PyQt5) |
| `src/calibration/` | Paquet ROS 2 : nœuds `calibration_intrinseque` et `calibration_extrinseque`, paramètres dans `config/` |
| `calibration/` | Scripts de calibration (hors ROS), images et résultats |
| `calibration/auto/` | Collecte automatique des images dans Isaac : script qui déplace la cible et nœud ROS 2 qui enregistre les images |
| `calibration/images_auto/` | **182 images** de calibration (960×600) des 4 caméras, avec `journal.csv` (pose de la cible et nombre de coins détectés) |
| `calibration/images_extrinseque/` | Images de la calibration extrinsèque (cible à des poses connues) |
| `calibration/auto/poses_extrinseque.json` | Relevé des poses de la cible dans le repère `upper_carriage` (le « tachymètre ») |
| `calibration/resultats/` | Paramètres intrinsèques et extrinsèques de chaque caméra (`.yaml`) et planches de vérification |
| `tools/` | Générateurs des calques Isaac (défauts réalistes des caméras, physique d'engin lourd) |
| `people/` | Comportement des ouvriers animés (omni.anim.people) |
| `docs/` | Images de présentation |

## Aide-mémoire : toutes les commandes

À taper dans **chaque nouveau terminal** avant les commandes `ros2` :
```bash
source /opt/ros/humble/setup.bash
source ~/pelle_ws/install/setup.bash
```
(ou une fois pour toutes : `echo "source ~/pelle_ws/install/setup.bash" >> ~/.bashrc`)

### Compiler le workspace
```bash
cd ~/pelle_ws
colcon build                                   # tous les paquets
colcon build --packages-select calibration     # un seul paquet
source install/setup.bash
```

### Isaac Sim
Ouvrir `pelleteuse.usd`, choisir **RTX - Real-Time**, puis **Play**. Les caméras, l'IMU, `/clock` et les commandes de la pelle sont publiés dès le Play.
Après une modification d'un calque `.usda` : **Stop → File → Reopen (Don't Save) → Play**.

### Téléopération
```bash
ros2 launch joystic teleop.launch.py
```

### Images redressées (calibration intrinsèque) dans RViz2
```bash
ros2 launch calibration calibration_intrinseque.launch.py                                      # 4 caméras, perspective 120°
ros2 launch calibration calibration_intrinseque.launch.py projection:=panorama                 # tout le champ
ros2 launch calibration calibration_intrinseque.launch.py projection:=cylindrique
ros2 launch calibration calibration_intrinseque.launch.py projection:=panorama stabilisation:=true   # horizon à niveau (IMU)
ros2 launch calibration calibration_intrinseque.launch.py camera:=avant_gauche champ_deg:=100.0     # une seule caméra
```
Dans RViz2 : ajouter un affichage **Image** sur `/excavator/cameras/<camera>/image_rect`.

### TF calibrées (calibration extrinsèque) dans RViz2
```bash
ros2 launch calibration calibration_extrinseque.launch.py
```
Dans RViz2 : Fixed Frame `upper_carriage`, ajouter l'affichage **TF**. Les repères calibrés `cam_<camera>_optical_calib` apparaissent à côté des repères nominaux `cam_<camera>_optical`.

### Vérifications utiles
```bash
rviz2
ros2 topic list
ros2 topic hz /excavator/cameras/avant_gauche/image_raw
ros2 topic echo /excavator/imu --once
ros2 topic info /excavator/cameras/avant_gauche/image_rect -v    # doit avoir 1 seul éditeur
ros2 run tf2_ros tf2_echo upper_carriage cam_avant_gauche_optical_calib
```

### Refaire une calibration (hors ROS)
```bash
cd ~/pelle_ws/calibration
python3 calibrer.py                 # intrinsèque cv2.fisheye     -> resultats/<camera>.yaml
python3 calibrer_omnidir.py         # intrinsèque cv2.omnidir     -> resultats/<camera>_omnidir.yaml
python3 verifier.py                 # planches de vérification    -> resultats/verif_<camera>.png
python3 calibrer_extrinseque.py     # extrinsèque                 -> resultats/<camera>_extrinseque.yaml
                                    #                                + src/calibration/config/extrinseque/<camera>.yaml
cp resultats/*_omnidir.yaml ../src/calibration/config/intrinseque/   # après une nouvelle calibration intrinsèque
cd ~/pelle_ws && colcon build --packages-select calibration
```

### Collecte automatique des images (Isaac + ROS 2)
1. Choisir le mode dans `calibration/auto/charuco_mover.py` : `COLLECTE = "general"` (intrinsèque), `"bords"` (bords et coins de l'image) ou `"extrinseque"`.
2. Le calque `calibration_auto.usda` doit être dans les subLayers de `pelleteuse.usd`.
3. Lancer le collecteur (argument = dossier de sortie dans `calibration/`) :
```bash
cd ~/pelle_ws/calibration/auto
python3 -u collecte_auto.py images_auto            # ou images_bords, images_extrinseque
```
4. Dans Isaac : Reopen puis **Play**. La collecte s'arrête seule (phase « fini »), avec un bilan par caméra.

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

## Calibration extrinsèque

**But** : la pose (position + orientation) du repère optique de chaque caméra dans le repère de la tourelle `upper_carriage`.

Les TF publiées par Isaac sont les poses **nominales**, celles du plan. Elles ne contiennent pas l'erreur de montage de chaque caméra (0,5 à 1,6° simulés), qu'il faut donc **mesurer**.

**Méthode**, comme sur une vraie machine avec une cible posée puis relevée au tachymètre :
1. Isaac pose la cible à 40 positions connues autour de chaque caméra (`COLLECTE = "extrinseque"`). Chaque pose est relevée dans `upper_carriage`, en utilisant la pose PhysX réelle de la tourelle (`auto/poses_extrinseque.json`).
2. Chaque coin de la cible a ainsi une position 3D connue dans `upper_carriage`.
3. `calibrer_extrinseque.py` cherche **la** pose de caméra qui reprojette tous les coins de toutes les images au bon pixel avec le modèle omnidir (moindres carrés robustes), puis la compare au nominal et à la vérité de la scène.

| Caméra | Images | RMS | Calibré vs vérité | TF nominale vs vérité | Incertitude (1σ) |
|---|---|---|---|---|---|
| avant_gauche | 15 | 0,55 px | **0,07° / 0,7 cm** | 1,72° / 0,0 cm | 0,02° / 0,2 cm |
| avant_droite | 33 | 0,55 px | **0,10° / 0,9 cm** | 1,68° / 0,0 cm | 0,02° / 0,1 cm |
| arriere_gauche | 31 | 0,52 px | **0,25° / 1,5 cm** | 2,06° / 5,8 cm | 0,01° / 0,2 cm |
| arriere_droite | 37 | 0,52 px | **0,18° / 1,0 cm** | 3,59° / 11,5 cm | 0,02° / 0,2 cm |

La calibration est 10 à 20 fois plus juste que les TF nominales. Les résultats (translation, quaternion, roulis/tangage/lacet) sont dans `src/calibration/config/extrinseque/<camera>.yaml`.

## Paquet ROS 2 `calibration` (`src/calibration`)

### Nœud `calibration_intrinseque` (une instance par caméra)
| | Topic |
|---|---|
| Entrée | `/excavator/cameras/<camera>/image_raw` |
| Sortie | `/excavator/cameras/<camera>/image_rect`, `/excavator/cameras/<camera>/camera_info_rect` |

Paramètres principaux :
- `camera` ;
- `projection` : `perspective`, `panorama` ou `cylindrique` ;
- `champ_deg` ;
- `lon_deg` / `lat_deg` : champ du panorama ;
- `angle_max_deg` ;
- `stabilisation` ;
- `suffixe` : pour faire tourner deux projections en même temps sans qu'elles publient sur le même topic.

Le panorama est une projection équirectangulaire dont les **pôles sont à la verticale** : l'horizon et les verticales restent droits. On n'utilise pas `RECTIFY_LONGLATI` d'OpenCV, qui courbe l'horizon.

**Stabilisation sur la gravité** (`stabilisation:=true`) : une IMU sur la tourelle (`/excavator/imu`, ajoutée dans le graphe ROS 2 des caméras d'Isaac, même horloge que les images) donne l'inclinaison de la pelle. Pour chaque image :

```
rayon à niveau → R_monde_upper (IMU, interpolée à l'instant de l'image)
              → R_upper_cam   (calibration extrinsèque)
              → modèle omnidir K, ξ, D → pixel brut
```

L'horizon reste droit quand la pelle penche. La table de redressement est recalculée en 1/4 de résolution puis agrandie : environ 2,7 ms par image, pour une erreur inférieure à 0,05 px.

### Nœud `calibration_extrinseque`
- Publie les TF statiques calibrées `upper_carriage → cam_<camera>_optical_calib`.
- Publie la pose de la cible ChArUco vue par chaque caméra : `/calibration/<camera>/pose_cible`, à partir de `image_rect_perspective`.

## Vue dans Isaac Sim

![Interface Isaac Sim avec la cible de calibration](docs/environnement_isaac.png)

## Prochaines étapes : vue 360°
La géométrie est connue (intrinsèque + extrinsèque + IMU). Il reste à projeter les 4 images sur une surface commune :
1. Analyse des recouvrements entre caméras et des angles morts.
2. Masques de la machine (carrosserie, flèche) dans chaque caméra.
3. Vue de dessus (bird's-eye) : projection sur le sol.
4. Fusion des zones de recouvrement (fondu, multi-bandes).
5. Harmonisation photométrique entre caméras.
6. Panorama 360° et vue « bol » 3D.
7. Vérification par appariement de points (matching) dans les recouvrements, et affinage de l'extrinsèque.
8. Nœud ROS 2 `vue_360`.
