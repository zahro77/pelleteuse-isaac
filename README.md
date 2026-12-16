# Pelleteuse Isaac Sim + ROS 2 : vue 360°, lidar, IA caméra et fusion multicapteur

Ce projet simule une pelleteuse dans **NVIDIA Isaac Sim 4.5**, pilotée avec **ROS 2 Humble**.
Le but : donner au conducteur une **vue à 360° autour de la machine** et lui dire **ce qui l'entoure** (personnes, voitures, engins), **à quelle distance**, et **comment ça bouge**.

Ce qui fonctionne aujourd'hui :
1. la **téléopération** de la pelle au clavier ;
2. la **calibration intrinsèque** de chaque caméra (corriger la déformation du fisheye) ;
3. la **calibration extrinsèque** (savoir où est chaque caméra sur la tourelle, au centimètre près) ;
4. les **vues panoramiques** de chaque caméra, avec l'horizon gardé droit par une **IMU** quand la pelle penche ;
5. un **lidar Ouster OS0** (128 canaux, 20 Hz, ±45° vertical), synchronisé avec les caméras et l'IMU, avec **suppression du sol** et **détection d'obstacles** (paquet `lidar`) ;
6. le **stitching** : les 4 caméras assemblées en **une seule vue 360°** ;
7. une **interface Qt** pour regarder une fenêtre de 120° de cette vue et la faire tourner de 5° en 5° ;
8. des **véhicules en mouvement** (ambulance, SUV, voiture) qui roulent au hasard autour de la pelle **sans jamais se toucher** ;
9. la **classification IA des obstacles du lidar** : chaque obstacle est classé **voiture, engin ou personne** d'après la forme de son enveloppe convexe (une personne reconnue à 95 % à 42 m) ;
10. la **détection IA caméra (YOLO11m)**, affinée sur un dataset **étiqueté automatiquement** grâce à la vérité terrain de la simulation : mAP50 de **30 % → 83 %** ;
11. la **fusion multicapteur caméra + lidar**, **tardive, objet par objet** : association par **gating + algorithme hongrois**, suivi par **filtre de Kalman UKF + IMM** (ligne droite / virage). Chaque objet affiche **sa classe, sa confiance, sa distance mesurée par le lidar et le capteur qui le voit**.

![Environnement de simulation](docs/environnement.png)

![Fusion caméra + lidar : la scène dans Isaac (à gauche) et l'image de fusion (à droite)](docs/fusion_camera_lidar.jpg)

> Les scènes Isaac Sim (`.usd` / `.usda`) ne sont pas dans ce dépôt.
>
> **Lecture :** chaque titre ci-dessous est **repliable**. Cliquer sur le titre (▸) pour ouvrir la partie.

---

<details>
<summary><h2>1. Les 4 caméras</h2></summary>

Quatre caméras fisheye **Leopard Imaging Owl** (capteur AR0234, environ 200° de champ) sont posées aux quatre coins de la tourelle.
Chacune voit presque une demi-sphère, ce qui crée de grandes zones de recouvrement entre deux caméras voisines (76 à 107° à l'horizon). C'est grâce à ces recouvrements que le stitching est possible.

| Caméra | Position sur la tourelle (x, y, z) | Regarde vers |
|---|---|---|
| Avant gauche | (2,59 ; 2,25 ; 0,45) m | +33° (avant, côté gauche) |
| Avant droite | (1,34 ; −2,33 ; 1,00) m | −38° (avant, côté droit) |
| Arrière gauche | (−4,86 ; 2,32 ; 1,64) m | +127° (arrière, côté gauche) |
| Arrière droite | (−4,89 ; −2,33 ; 1,65) m | −141° (arrière, côté droit) |

Les images brutes, telles qu'elles sortent des caméras (960×600) :

![Images brutes des 4 caméras](docs/cameras_brutes.jpg)

</details>

<details>
<summary><h2>2. Calibration intrinsèque : corriger la déformation du fisheye</h2></summary>

Un fisheye courbe les lignes droites. Pour les redresser, il faut connaître précisément l'objectif de chaque caméra : focale, centre optique, distorsion.

**Comment :**
- On filme une **cible ChArUco** (damier avec des codes) de 4,9 × 3,5 m dans des dizaines de positions.
- Dans Isaac, la cible est déplacée **automatiquement** devant chaque caméra : centre, bords, coins, inclinaisons. **182 images** au total.
- OpenCV retrouve les coins du damier dans chaque image et en déduit les paramètres de l'objectif.

![La cible de calibration dans Isaac Sim](docs/environnement_isaac.png)

![Détection de la cible](calibration/detection.png)

Deux modèles ont été testés :
- **`cv2.fisheye`** est compatible ROS, mais limité à moins de 90° de l'axe.
- **`cv2.omnidir`** (modèle de Mei) couvre **tout le champ** de l'objectif. C'est celui qu'on utilise pour la suite.

| Caméra | fx / (1+ξ) | cx | cy | Erreur (RMS) |
|---|---|---|---|---|
| Avant gauche | 228,3 | 477,2 | 298,6 | 0,63 px |
| Avant droite | 224,9 | 466,5 | 303,4 | 0,62 px |
| Arrière gauche | 227,9 | 472,9 | 307,8 | 0,63 px |
| Arrière droite | 225,7 | 466,8 | 296,3 | 0,59 px |

**Résultat :** une fois redressées, les lignes droites de la cible sont droites à **0,05° près**, jusqu'à environ 100° de l'axe.

Sur la planche ci-dessous, en haut à gauche l'image brute, puis les versions redressées en perspective et en panorama :

![Vérification de la calibration](calibration/resultats/verif_avant_gauche.png)

</details>

<details>
<summary><h2>3. Calibration extrinsèque : où est chaque caméra ?</h2></summary>

Pour assembler les 4 images, il faut savoir exactement **où est chaque caméra et dans quelle direction elle regarde** par rapport à la tourelle (`upper_carriage`).

Les positions « du plan » (TF nominales) ne suffisent pas. Chaque caméra a une petite erreur de montage, simulée de 0,5 à 1,6°. Une erreur de 2° suffit à décaler les images aux coutures.

**Comment :** on fait comme sur un vrai chantier, où l'on pose une cible et on la relève au tachymètre.
1. Isaac pose la cible à 40 positions **connues** autour de chaque caméra.
2. On connaît donc la position 3D de chaque coin du damier sur la tourelle.
3. On cherche la pose de caméra qui fait retomber tous ces coins au bon pixel dans les images.

| Caméra | Erreur de la calibration | Erreur des TF du plan |
|---|---|---|
| Avant gauche | **0,07° / 0,7 cm** | 1,72° / 0,0 cm |
| Avant droite | **0,10° / 0,9 cm** | 1,68° / 0,0 cm |
| Arrière gauche | **0,25° / 1,5 cm** | 2,06° / 5,8 cm |
| Arrière droite | **0,18° / 1,0 cm** | 3,59° / 11,5 cm |

La calibration est **10 à 20 fois plus juste** que les positions du plan. Les résultats sont dans `src/calibration/config/extrinseque/<camera>.yaml`.

</details>

<details>
<summary><h2>4. Vues panoramiques de chaque caméra (+ IMU)</h2></summary>

Avec la calibration intrinsèque, chaque caméra est redressée en **panorama** :
- l'horizon et les verticales sont droits ;
- tout le champ de l'objectif est conservé.

![Vues panoramiques des 4 caméras](docs/cameras_panoramiques.jpg)

**Stabilisation avec l'IMU :** quand la pelle monte sur une bosse ou penche, les caméras penchent avec elle et l'horizon devient oblique.
- Une **IMU** sur la tourelle (`/excavator/imu`) donne l'inclinaison.
- Elle est ajoutée dans le graphe des caméras d'Isaac, donc avec la même horloge que les images.
- Pour chaque image, la table de redressement est recalculée en ~3 ms, et l'horizon reste à niveau.

</details>

<details>
<summary><h2>5. Lidar Ouster OS0</h2></summary>

Un lidar **Ouster OS0 REV7** (128 canaux, 1024 points par tour, 20 Hz, portée 0,5 à 75 m) est monté au-dessus de la cabine, à **(0,98 ; 1,55 ; 3,87) m** dans le repère de la tourelle.
C'est le modèle très grand angle de la gamme : **±45° en vertical**, contre ±22,5° pour un OS1. Il voit donc le sol de près autour de la pelle, dès ~5,7 m du lidar, au lieu de ~14 m avec un OS1 à cette hauteur.
Il est ajouté au même graphe ROS 2 que les caméras et l'IMU dans Isaac :

| Topic | Type | Repère | Fréquence |
|---|---|---|---|
| `/excavator/lidar/points` | `sensor_msgs/PointCloud2` (x, y, z) | `lidar_ouster` | 20 Hz, un tour complet (~68 000 points) par message |

- **Synchronisation** : même horloge de simulation et même cadence que les caméras. Chaque image des 4 caméras a **exactement le même horodatage** qu'un nuage lidar, et chaque nuage a une mesure IMU au même instant.
- **TF** : `upper_carriage → lidar_ouster` (statique, sans rotation). L'arbre TF est complet : `world → upper_carriage → caméras, lidar` (et `world → lift_boom, tilt_boom…` pour les pièces de la pelle). Le nuage est dans les axes de la tourelle : x avant, y gauche, z haut.
- **Vérification** : le sol est vu à **z = −1,860 m dans toutes les directions**, la même hauteur que celle mesurée par les caméras.

**Nuage brut** (à gauche la scène dans Isaac, à droite le nuage dans RViz2). On voit les anneaux du sol, la pelle et sa flèche, les colonnes, la sphère, la cible et les ouvriers. La zone vide autour de la pelle est le sol caché par le toit de la tourelle, juste sous le lidar :

![Nuage de points brut du lidar](docs/lidar_nuage_brut.jpg)

Pour le voir dans RViz2 : Fixed Frame `upper_carriage`, ajouter **PointCloud2** sur `/excavator/lidar/points` (Color Transformer : AxisColor, axe Z).

Deux réglages dans Isaac, à connaître si on remplace le lidar :
- Le lidar RTX prend la direction de visée du prim « caméra » `sensor` comme son avant. Il faut donc tourner ce prim (quaternion w, x, y, z = 0,5 ; 0,5 ; −0,5 ; −0,5), sinon le lidar tourne autour d'un axe horizontal.
- Le boîtier 3D du capteur est caché : le point de mesure est à l'intérieur, et le boîtier arrêtait tous les rayons.
- Le nœud `Lidar_points` doit garder **`frameSkipCount = 0`**. Isaac applique ce saut d'images *avant* de calculer les rayons : avec 2, le lidar ne calcule qu'une image sur trois, soit toujours le même secteur de 120° (à 20 Hz et 1/60 s par image). Le reste du tour n'est jamais mis à jour et garde de vieux points (« bruit » figé). Avec `fullScan`, le message part quand le tour est complet : 20 Hz quand même.

<details>
<summary><h3>5.1 Paquet <code>lidar</code> : suppression du sol</h3></summary>

Le nœud `suppression_sol` (paquet `src/lidar`) enlève le sol du nuage pour ne garder que les obstacles :

| Topic | Contenu | Repère |
|---|---|---|
| `/excavator/lidar/points_sans_sol` | obstacles (tout sauf le sol) | `upper_carriage`, même horodatage que le nuage brut |
| `/excavator/lidar/sol` | sol seul, pour le contrôle dans RViz2 | `upper_carriage` |

Étapes pour chaque tour du lidar :
1. Passage dans le repère de la tourelle.
2. Filtre de portée (0,5 à 75 m) et de hauteur.
3. Retrait de la tourelle elle-même : le lidar voit son toit.
4. Suppression du sol par un **plan ajusté par RANSAC** sur les points bas, puis par moindres carrés.

Avec un plan plutôt qu'un seuil horizontal, le sol reste bien enlevé quand la pelle penche. Une méthode `grille` est prévue pour un terrain de chantier non plan (tas, tranchées).

Résultat dans la simulation : sol trouvé à **z = −1,86 m, pente 0,00°**. Sur ~68 000 points par tour, il reste ~9 000 points d'obstacles, et seulement 8 à moins de 30 cm du sol. Le calcul prend 30 à 110 ms par tour.

**Nuage après suppression du sol** : il ne reste que les objets. La flèche est encore là ; c'est le nœud suivant qui la retire :

![Nuage sans le sol](docs/lidar_sans_sol.jpg)

</details>

<details>
<summary><h3>5.2 Paquet <code>lidar</code> : détection d'obstacles</h3></summary>

Le nœud `detection_obstacles` regroupe le nuage sans sol en obstacles :
1. **Exclusion de la pelle** : les points dans les boîtes du modèle 3D de la pelle (`src/vue_360/config/pelle.yaml`) sont retirés. Les boîtes sont placées avec les TF de chaque pièce, donc la flèche, le balancier et la pince ne sont jamais pris pour des obstacles, même quand ils bougent.
2. **Voxel** de 20 cm : un point (le barycentre) par cube.
3. **DBSCAN à eps adaptatif** : le rayon de voisinage grandit avec la distance au lidar, parce que les points s'espacent au loin.
4. Pour chaque obstacle : **enveloppe convexe au sol** extrudée en hauteur, taille, et distance à l'axe de rotation de la tourelle.

| Topic | Contenu |
|---|---|
| `/excavator/lidar/obstacles` | `vision_msgs/Detection3DArray` : centre et taille de chaque obstacle (repère `upper_carriage`) |
| `/excavator/lidar/obstacles_markers` | `MarkerArray` pour RViz2 : enveloppes et étiquettes `#n  distance` |
| `/excavator/lidar/obstacles_points` | points des obstacles, `intensity` = numéro de l'obstacle |

Résultat dans la simulation : ~8 600 points de la flèche retirés par tour. Les 6 objets de la scène sont trouvés : la cible, le poteau, les colonnes, la sphère et 2 ouvriers à 37 et 41 m. Le calcul prend 20 à 35 ms par tour.

**Obstacles détectés** : une enveloppe de couleur par obstacle (cible, sphère, colonnes, ouvriers). La flèche, en blanc, vient de l'affichage du nuage sans sol : ce n'est pas un obstacle, car elle n'a pas d'enveloppe :

![Obstacles détectés](docs/lidar_obstacles.jpg)

</details>

<details>
<summary><h3>5.3 Véhicules en mouvement</h3></summary>

Trois véhicules (une ambulance, un SUV et une voiture) circulent sur le chantier, pour tester le lidar avec des obstacles qui bougent.
Le script `vehicules/trafic.py` les déplace pendant le Play. Il n'y a pas de physique : chaque image, il pose simplement le véhicule à sa nouvelle place, donc la simulation reste légère.

- Chaque véhicule choisit une **destination au hasard**. Elle est toujours à plus de 20 m de la pelle (hors de portée de la flèche) et loin des obstacles fixes.
- Il y va par un **chemin calculé** (A* sur une grille), en évitant de passer sur les trajets des ouvriers.
- Il **roule comme une vraie voiture** : il ne tourne pas sur place, il accélère et freine progressivement, et ralentit dans les virages. Vitesse maximale : 12 m/s.
- **Aucun accident** : un véhicule n'avance jamais si cela le met à moins de 1 m d'un autre véhicule. En plus, il freine à l'avance si la route devant lui est occupée, et aux croisements l'un des deux laisse passer l'autre. S'ils se retrouvent nez à nez, l'un recule un peu puis change de destination.
- Il **s'arrête devant un ouvrier** qui se trouve sur sa route.
- Au Stop, chaque véhicule retourne à sa place de départ.

Testé hors Isaac sur plusieurs simulations de 15 à 30 minutes : jamais moins de 1 m entre deux véhicules.

**Véhicules vus par le lidar** : à gauche les véhicules et les ouvriers dans Isaac, à droite les obstacles détectés dans RViz2. Chaque véhicule et chaque ouvrier a sa propre enveloppe de couleur, qui suit l'objet quand il bouge :

![Véhicules détectés par le lidar](docs/lidar_vehicules.jpg)

</details>

</details>

<details>
<summary><h2>6. Détection et classification IA des obstacles (lidar)</h2></summary>

Le nœud `detection_obstacles` trouve les obstacles, mais ne sait pas **ce que** c'est. Le but de cette brique : dire pour chaque obstacle si c'est une **voiture**, un **engin** ou une **personne**, le plus loin possible de la pelle.
Deux approches ont été essayées. La première (PointPillars) n'allait pas assez loin ; la deuxième (DBSCAN + enveloppe convexe + classification par la forme) est celle qui est gardée.

<details>
<summary><h3>6.1 Première approche : PointPillars</h3></summary>

**PointPillars** est un réseau de détection 3D sur nuage de points : il découpe le sol en colonnes (« pillars »), en fait une image vue de dessus, et sort des boîtes orientées avec une classe.

1. **Modèle pré-entraîné sur KITTI** (Open3D-ML, 61,2 / 52,8 de mAP). Le nœud `detection_ia` le réimplémente en PyTorch pur, parce que les opérations compilées d'Open3D-ML ne tournent pas sur une RTX 50xx, et charge ses poids tels quels.
   Résultat : **rien n'est détecté** sur notre scène. KITTI, c'est un lidar 64 canaux à 1,73 m du sol, qui regarde devant une voiture en ville. Ici, c'est un lidar 128 canaux à ~5,7 m du sol, sur un chantier, avec des engins.
2. **Notre propre dataset, tiré de la simulation.** En simulation, on connaît la vérité terrain :
   - le script Isaac `vehicules/trafic.py` écrit, à chaque image, la boîte exacte de chaque véhicule et de chaque ouvrier (`dataset/verite_terrain.jsonl`) ;
   - le nœud `enregistrement_dataset` prend chaque nuage du lidar, la vérité terrain au même instant, ajoute la boîte du **bras** de la pelle (avec ses TF), et enregistre le tout au format OpenPCDet : points, boîtes (`labels/`), étiquette de chaque point (`etiquettes_points/`) et pose du lidar (`poses/`) ;
   - **4 classes** : voiture, engin (l'ambulance, qui a la taille d'un engin), personne, bras de la pelle ;
   - **490 tours de lidar** enregistrés pendant qu'on pilotait la pelle à la manette (rotation de la tourelle, flèche, inclinaison), pour varier les points de vue. Les boîtes tombent sur les points à 94-100 %.
3. **Ré-entraînement de PointPillars** sur ce dataset (`src/lidar/ia/entrainer.py`) : optimiseur AdamW avec un taux d'apprentissage « one cycle », augmentation (rotation, symétrie, échelle), arrêt quand la validation ne progresse plus, et sauvegarde du meilleur modèle.

   | Classe | AP (validation) |
   |---|---|
   | bras | 100 |
   | engin | 90,3 |
   | personne | 77,2 |
   | voiture | 71,8 |

**Le résultat reste limité.** Le modèle reconnaît **parfaitement le bras** de la pelle, il ne le rate jamais. Mais, en conditions réelles, il **ne trouve plus les personnes au-delà de ~26 m**, ni les **voitures et engins au-delà de ~45 m** : au loin, il reste trop peu de points par objet pour lui. Ci-dessous, une ouvrière à 29 m, que l'on reconnaît à l'œil nu dans le nuage : PointPillars ne la détecte pas (seule la détection d'obstacles la voit, `#3`) :

![PointPillars rate une personne à 29 m](docs/ia_pointpillars_personne_29m.jpg)

</details>

<details>
<summary><h3>6.2 Solution retenue : DBSCAN + enveloppe convexe + classification par la forme</h3></summary>

Au lieu de demander à un gros réseau de **trouver** les objets, on garde ce qui marche déjà très bien pour ça : le **DBSCAN** de `detection_obstacles`, qui trouve un obstacle même avec quelques points. Puis on **classe** chaque obstacle d'après la **forme de son enveloppe convexe**, avec un petit réseau de neurones.

**Ce que mesure le réseau.** Un lidar ne voit qu'**une face** d'un objet (ou deux s'il voit un coin). La vraie longueur et la vraie largeur dépendent donc de la pose de l'objet et sont inconnues. On décrit l'obstacle **du point de vue du lidar** :

| Mesure | Ce qu'elle dit |
|---|---|
| hauteur | personne ~1,5 m, voiture ~1,8 m, engin ~5 m |
| largeur vue | largeur de la face tournée vers le lidar (perpendiculaire au rayon) |
| profondeur | étendue le long du rayon : ~0 si une seule face, grande si on voit un coin |
| remplissage de la face | pleine pour un véhicule ou une personne, trouée pour un arbre |
| distance, nombre de points | « cet objet est loin, ou vu en partie » |
| surface au sol, bas et haut de l'obstacle | position et emprise |

Tailles vues par le lidar (médianes sur le dataset) :

| Classe | Hauteur | Largeur vue | Profondeur |
|---|---|---|---|
| personne | 1,4 m | 0,2 m | 0,2 m |
| voiture | 1,8 m | 5,2 m | 2,6 m |
| engin | 5,0 m | 10,7 m | 4,7 m |

**Le dataset est fabriqué automatiquement** (`src/lidar/ia/dataset_formes.py`) à partir des mêmes 490 tours : on refait exactement la chaîne de `detection_obstacles` (voxels, DBSCAN), et chaque obstacle prend la classe majoritaire de ses points d'après la vérité terrain. Résultat : **32 687 obstacles** (624 voitures, 272 engins, 305 personnes, le reste « autre » : bâtiments, poteaux, sphère, cible…).

**Le réseau** (`src/lidar/ia/entrainer_formes.py`) : 10 mesures → 64 → 64 → 4 classes, soit ~5 000 paramètres. Il s'entraîne en 15 s et tourne en numpy dans le nœud, sans GPU. Pertes pondérées (« autre » fait 97 % des obstacles), AdamW, arrêt quand la validation ne progresse plus, meilleur modèle sauvegardé. La validation se fait sur des blocs de trames jamais vus à l'entraînement :

| Classe | Rappel (trouvés) | Précision (justes) | F1 |
|---|---|---|---|
| personne | 100 % | 67 % | 80 % |
| voiture | 91 % | 82 % | 86 % |
| engin | 82 % | 69 % | 75 % |
| autre | 99 % | 99,8 % | 99 % |

Sous 60 % de confiance, l'obstacle reste un simple « obstacle », sans classe.

**Résultats dans la simulation : très satisfaisants.** Les obstacles sont trouvés aussi loin que le lidar les voit, et la classe suit : une **personne reconnue à 95 % à 42 m**, des voitures à 99-100 % entre 24 et 37 m, des engins à 98-99 % à 30-34 m. L'enveloppe convexe donne en plus la **taille exacte** de l'obstacle, ce qu'une boîte de PointPillars ne fait pas.

Couleurs dans RViz2 : **bleu** voiture, **orange** engin, **rouge** personne ; étiquette « classe, confiance, distance à l'axe de la tourelle ».

![Scène et obstacles classés](docs/classif_formes_scene.jpg)

![Engin, voiture et personnes classés](docs/classif_formes_engin_voiture.jpg)

| ![Voiture et personnes](docs/classif_formes_voiture_personnes.jpg) | ![Personne à 42 m](docs/classif_formes_personne_42m.jpg) |
|---|---|

**Limites :** de temps en temps, un objet haut et étroit (un poteau) est pris pour un engin : le dataset contient très peu d'objets de ce genre. Le suivi de la fusion (§ 11) lisse déjà la classe dans le temps ; une deuxième session d'enregistrement devrait corriger le reste.

</details>

<details>
<summary><h3>6.3 Dataset et modèles lidar dans le dépôt</h3></summary>

| Fichier | Contenu |
|---|---|
| `dataset/session_01/labels/`, `poses/`, `classes.json` | boîtes de vérité terrain et pose du lidar des 490 tours |
| `dataset/verite_terrain.jsonl` | vérité terrain brute écrite par Isaac |
| `dataset/formes.npz` | dataset de la classification par la forme (32 687 obstacles, 10 mesures chacun) |
| `dataset/modeles/classif_formes.npz` | **modèle retenu** : classification par la forme (+ `classif_formes_rapport.txt`) |
| `dataset/modeles/pointpillars_pelle.pth` | PointPillars ré-entraîné (+ historique et journal d'entraînement) |

Les nuages bruts (`points/`, 809 Mo) et les étiquettes de chaque point (`etiquettes_points/`, 53 Mo) sont trop lourds pour le dépôt. On les refait en réenregistrant une session (commandes au § 13).

</details>

</details>

<details>
<summary><h2>7. Vue 360° : le stitching des 4 caméras</h2></summary>

Le paquet `vue_360` assemble les 4 caméras en **une seule image à 360°**, vue depuis un « œil virtuel » placé au centre de la pelle, à 1,5 m du sol.

![Vue 360° assemblée](docs/vue_360.jpg)

**Comment ça marche, simplement :**
1. **Une table précalculée.** Pour chaque pixel du 360°, on calcule une fois pour toutes quelle caméra le voit le mieux et quel pixel de son image brute lire. On utilise les deux calibrations : l'extrinsèque pour trouver la caméra, l'intrinsèque pour trouver le pixel. En temps réel, il ne reste qu'un seul `cv2.remap` pour les 4 caméras.
2. **La pelle reste visible.** La flèche, le balancier et la pince sont modélisés par des boîtes 3D, mesurées dans la scène et placées avec les TF de chaque pièce. Chaque partie de la pelle est prise dans la caméra qui la voit vraiment, et la table est mise à jour quand la flèche bouge.
3. **Les coutures s'adaptent à la distance.** Deux caméras voisines sont espacées de 5 à 7 m. Un objet proche n'apparaît donc pas au même endroit dans les deux, et il pourrait disparaître ou se dédoubler à la couture. Dans chaque zone de recouvrement, le nœud compare les deux caméras (stéréo) et estime la distance des objets, de 6 m à l'infini, deux fois par seconde. La couture est recalculée à cette distance.

Les montagnes sont une image de ciel (HDRI) posée à l'infini : elles servent de repère lointain pour l'alignement.

Image de contrôle, avec une couleur par caméra (le magenta marque les parties de la pelle qu'aucune caméra ne voit) :

![Coutures du stitching](docs/vue_360_coutures.jpg)

</details>

<details>
<summary><h2>8. Interface Qt</h2></summary>

L'interface affiche une **fenêtre de 120°** prise dans la vue 360°. On la fait tourner avec les flèches.

![Interface Qt : vue avant 120°](docs/interface_qt_avant_120.jpg)

| Action | Bouton | Clavier |
|---|---|---|
| Tourner de 5° | ◀ 5° / 5° ▶ (maintenir pour répéter) | ← / → |
| Tourner de 1° | | Maj + ← / → |
| Aller à une direction | Avant, Gauche, Arrière, Droite | A, G, R, D |
| Zoom (champ de 30 à 180°) | curseur « Champ » | + / − |
| Quitter | | Échap ou Q |

En haut, une échelle de cap indique où l'on regarde. À droite, une mini-carte vue de dessus montre la pelle, les 4 caméras et le cône regardé.

| Vue gauche, 120° | Vue arrière, zoom 60° |
|---|---|
| ![Vue gauche](docs/interface_qt_gauche_120.jpg) | ![Vue arrière zoomée](docs/interface_qt_arriere_60.jpg) |

</details>

<details>
<summary><h2>9. Limite : les personnes sont trop petites dans les caméras</h2></summary>

Dans la vue 360°, les ouvriers (entre 13 et 41 m de la pelle) apparaissent **minuscules et flous**, même en zoomant.

**Le stitching n'est pas en cause : c'est la résolution des caméras.**
- Les vraies caméras Owl (AR0234) font **1920×1200**. Dans la simulation, elles ont été **réduites à 960×600**, car la carte graphique (**RTX 5060 Laptop, 8 Go**) ne suit pas avec 4 caméras en pleine résolution, Isaac Sim et la physique en même temps.
- Un fisheye répartit ~200° sur 960 pixels, soit **environ 5 pixels par degré**.
- Un ouvrier à 20 m ne fait donc qu'**environ 25 pixels de haut** dans l'image brute. Aucun traitement ne peut recréer le détail qui n'a pas été capté. Le zoom de l'interface agrandit, mais ne rend pas plus net.

![Un ouvrier dans l'image brute](docs/resolution_ouvrier.jpg)

C'est aussi la limite de la détection IA caméra (§ 10) : sous **12 pixels de haut** (au-delà de ~40 m), YOLO ne trouve plus qu'une personne sur cinq. C'est une des raisons de la **fusion avec le lidar** (§ 11), qui voit ces personnes.

**Solutions :**
- **Repasser en 1920×1200** (sur un GPU plus puissant, ou avec moins de calculs dans Isaac). C'est deux fois plus de pixels en largeur et en hauteur, donc un ouvrier deux fois plus grand. Il faudra refaire la calibration intrinsèque, mais la collecte est automatique.
- Faire tourner la détection sur **chaque caméra brute séparément**, jamais sur la vue 360° assemblée (c'est ce que fait le § 10).

**Autres limites connues :**
- Le sol à moins de ~4,5 m de la pelle n'est pas visible : les caméras regardent à l'horizontale. Les incliner de ~25° vers le bas couvrirait cette zone, la plus dangereuse.
- La distance aux coutures n'est estimée qu'au-delà de 6 m.
- Les coutures sont nettes (pas encore de fondu) et les couleurs ne sont pas harmonisées entre caméras.

</details>

<details>
<summary><h2>10. Détection IA caméra : YOLO11m affiné sur la simulation</h2></summary>

Le but : trouver dans l'image de la caméra **avant gauche** les **personnes, voitures et engins**, avec une boîte, une classe et une confiance. Cette caméra servira ensuite à la fusion avec le lidar (§ 11).

Démarche, en cinq étapes : **vérifier la calibration lidar → caméra**, **tester un modèle pré-entraîné**, **fabriquer un dataset étiqueté automatiquement**, **l'affiner**, puis **mesurer**.

<details>
<summary><h3>10.1 Vérifier la calibration lidar → caméra</h3></summary>

La fusion ne marche que si un point du lidar retombe **au bon pixel** de la caméra. Avant tout, on vérifie donc la chaîne de calibration : TF `upper_carriage ← lidar_ouster`, extrinsèque de la caméra (§ 3) et modèle de Mei (§ 2).

Le nœud `projection_lidar_camera` (paquet `vue_360`) projette chaque point du lidar dans l'image brute, avec une couleur selon la distance (rouge = près, bleu = loin) :

![Projection du nuage lidar brut sur la caméra avant gauche](docs/projection_lidar_brut.jpg)

Les ~20 000 points du sol, de la flèche, des colonnes et de la sphère tombent **exactement sur les objets** : la calibration est bonne. Le même nœud peut projeter **seulement les obstacles** (nuage `obstacles_points`, sans sol ni bruit) :

![Projection des obstacles du lidar sur la caméra](docs/projection_lidar_obstacles.jpg)

</details>

<details>
<summary><h3>10.2 Modèle pré-entraîné : YOLO11m (COCO)</h3></summary>

On part de **YOLO11m** (Ultralytics), pré-entraîné sur COCO (80 classes). On garde trois classes COCO, sans en créer de nouvelles :

| Notre classe | Classe COCO | Numéro COCO |
|---|---|---|
| personne | person | 0 |
| voiture | car | 2 |
| engin | truck (et bus) | 7 (5) |

Le nœud `detection_yolo` (paquet `vue_360`) applique le modèle sur l'image de la caméra et publie :

| Topic | Contenu |
|---|---|
| `/excavator/cameras/<camera>/yolo/detections` | `vision_msgs/Detection2DArray` : boîte, classe (personne / voiture / engin), score |
| `/excavator/cameras/<camera>/yolo/image` | image annotée |

**Résultat du modèle d'origine : mauvais.** Sur nos images, il trouve 1 personne sur 6 et **aucun engin** (mAP50 moyen : **30 %**). Les images d'Isaac (sol granuleux, fisheye, objets petits et loin) sont très différentes des photos de COCO. Il faut donc l'**affiner sur nos propres images**.

</details>

<details>
<summary><h3>10.3 Dataset caméra étiqueté automatiquement (vérité terrain)</h3></summary>

Étiqueter des centaines d'images à la main est long et imprécis. En simulation, on connaît la **position exacte de chaque objet**, et on sait où est la caméra : on peut donc **calculer** les boîtes.

Le nœud `enregistrement_dataset_camera` (paquet `vue_360`), toutes les 0,5 s :
1. lit la **vérité terrain** écrite par Isaac (`dataset/verite_terrain.jsonl`) : la boîte 3D de chaque véhicule et de chaque ouvrier, au même instant que l'image ;
2. **échantillonne les faces** de chaque boîte 3D et projette ces points dans l'image avec le **modèle de Mei** de la caméra ;
3. gère les **occultations** : un point n'est gardé que si aucun autre objet n'est devant lui (tampon de profondeur). Les objets qui cachent sont les autres boîtes, les **pièces de la pelle** (le bras, placé avec ses TF) et les **obstacles fixes** (`src/vue_360/config/obstacles_scene.yaml`) ;
4. garde la boîte si l'objet est **visible à 25 % au moins** et fait **8 pixels de haut au moins** ;
5. écrit l'image, les étiquettes au **format YOLO** et un fichier de métadonnées (distance, part visible) par image.

**Session enregistrée : 265 images, 584 boîtes**, en pilotant la pelle (rotation de la tourelle, flèche) :

| Classe | Boîtes | Hauteur médiane | Distance médiane |
|---|---|---|---|
| personne | 291 | 17 px | 40 m |
| voiture | 182 | 45 px | — |
| engin | 111 | 45 px | — |

Une image du dataset avec ses étiquettes calculées. L'engin, la voiture et les deux ouvriers sont encadrés, y compris l'ouvrier de 8 pixels de haut au loin :

![Exemple d'image étiquetée automatiquement](docs/camera_dataset_etiquettes.jpg)

</details>

<details>
<summary><h3>10.4 Augmentation et entraînement</h3></summary>

**Séparation entraînement / validation par blocs** de 20 images consécutives (une sur cinq en validation) : deux images voisines dans le temps se ressemblent trop. Les mélanger donnerait une validation trop optimiste. **60 images de validation**, jamais augmentées.

**Augmentation** (`src/vue_360/ia/augmenter_dataset.py`) : chaque image d'entraînement donne **11 versions** (l'originale + 10 variantes). On obtient **2 225 images d'entraînement**.

| Variante | Ce qu'elle apprend au modèle |
|---|---|
| éclairage | luminosité, contraste et teinte qui changent (heure, météo) |
| bruit | bruit gaussien et « poivre et sel » du capteur |
| passe-bas (flou gaussien) | objets légèrement flous (mise au point, mouvement) |
| passe-haut (renforcement des contours) | contours plus marqués |
| médian (non linéaire) | enlève le bruit impulsionnel en gardant les bords |
| bilatéral (non linéaire) | lisse les zones uniformes en gardant les contours |
| mélange | plusieurs de ces effets à la fois |
| 3 recadrages | objets **plus grands** à l'écran : aide pour les personnes lointaines |

![Les variantes d'une image](docs/camera_augmentations.jpg)

**Entraînement** (`src/vue_360/ia/entrainer_yolo.py`) :
- on part des poids COCO (**affinage**, pas un entraînement de zéro) ;
- **AdamW**, taux d'apprentissage 10⁻³ qui décroît en cosinus ;
- images en 960 px (la taille de la caméra), lots de 8 ;
- **arrêt anticipé** après **5 époques** sans progrès de la validation, et **sauvegarde du meilleur modèle** seulement.

**Aucune couche ajoutée au réseau.** On a envisagé d'ajouter des couches de convolution et des ReLU, mais ce serait contre-productif :
- les nouvelles couches partiraient de zéro, avec seulement 265 images originales pour les apprendre : **sur-apprentissage** assuré ;
- elles casseraient la tête de détection pré-entraînée, que l'on veut justement garder ;
- YOLO11 utilise déjà l'activation **SiLU**, plus douce que ReLU.

Les mêmes numéros de classes que COCO sont gardés : le modèle affiné **reste un modèle COCO**, et on peut comparer avant et après sur les mêmes classes.

Meilleur modèle à l'**époque 23** (arrêt à 28), en 44 minutes sur la RTX 5060 Laptop.

![Courbes de pertes](dataset/camera/entrainement/courbes_pertes.png)

![Courbes de précision, rappel et mAP](dataset/camera/entrainement/courbes_metriques.png)

Les pertes d'entraînement et de validation descendent ensemble jusqu'à l'époque 23. Ensuite, la validation ne progresse plus : l'arrêt anticipé coupe avant le sur-apprentissage.

</details>

<details>
<summary><h3>10.5 Résultats : avant / après l'affinage</h3></summary>

Sur les **60 images de validation** (jamais vues à l'entraînement) :

| Classe | Précision avant → après | Rappel avant → après | mAP50 avant → après |
|---|---|---|---|
| personne | 52 % → **74 %** | 17 % → **44 %** | 17 % → **56 %** |
| voiture | 85 % → **96 %** | 52 % → **98 %** | 68 % → **99,8 %** |
| engin | 0 % → **99,5 %** | 0 % → **90 %** | 4 % → **93 %** |
| **moyenne** | 46 % → **90 %** | 23 % → **77 %** | **30 % → 83 %** |

![Avant / après l'affinage](dataset/camera/entrainement/avant_apres.png)

Détections du modèle affiné sur des images de validation :

![Détections YOLO sur la validation](docs/yolo_detections.jpg)

**Voitures et engins : quasi parfaits. Personnes : limitées par leur taille à l'écran.**

| Hauteur de la personne à l'écran | Personnes trouvées |
|---|---|
| moins de 12 px (au-delà de ~40 m) | 19 % |
| 12 à 20 px | 63 % (confiance médiane 79 %) |
| plus de 35 px | 75 % |

Près de la moitié des personnes de la validation font **moins de 12 pixels**. À cette taille, il n'y a plus d'information dans l'image : c'est la résolution de la caméra (§ 9), pas le modèle.

</details>

<details>
<summary><h3>10.6 Filtres avant YOLO : essayés, pas retenus</h3></summary>

Idée : enlever le bruit de rendu d'Isaac avant de passer l'image à YOLO, pour mieux voir les personnes. Sept filtres ont été comparés sur la validation (`src/vue_360/ia/comparer_filtres.py`) :

| Filtre | Personnes trouvées | mAP50 moyen | Temps |
|---|---|---|---|
| **aucun** | 42,3 % | 82,8 % | 0 ms |
| médian 3×3 | 39,7 % | 82,3 % | 0,3 ms |
| médian 5×5 | 33,1 % | 81,8 % | 2,3 ms |
| bilatéral | 43,6 % | 82,7 % | 3,8 ms |
| médian + bilatéral | 34,1 % | 82,4 % | 4,4 ms |
| non-local means | 39,1 % | 81,6 % | 489 ms |
| médian + renforcement | 47,4 % | 83,1 % | 2,1 ms |

![Comparaison des filtres](dataset/camera/entrainement/comparaison_filtres.png)

**Conclusion : pas de vrai gain.** Les filtres qui lissent effacent aussi les petites personnes : à 10 pixels de haut, une personne ressemble à du bruit. Le meilleur (médian + renforcement) gagne 5 points de rappel, mais sur 78 personnes seulement : c'est dans la marge d'erreur. Le nœud garde donc `filtre: aucun` par défaut. Les filtres restent disponibles (paramètre `filtre` de `detection_yolo`, fichier `filtres_image.py`).

La vraie solution pour les personnes lointaines est **le lidar**, qui les voit encore à 42 m : d'où la fusion.

</details>

<details>
<summary><h3>10.7 Dataset et modèles caméra dans le dépôt</h3></summary>

| Fichier | Contenu |
|---|---|
| `dataset/camera/session_01/images/`, `labels/`, `meta/` | les 265 images d'origine, leurs étiquettes YOLO et leurs métadonnées |
| `dataset/camera/entrainement/` | courbes, comparaison avant / après, comparaison des filtres, sorties Ultralytics (matrices de confusion, courbes P/R, `results.csv`) |
| `src/vue_360/ia/modeles/yolo11m.pt` | modèle **pré-entraîné** COCO d'origine |
| `src/vue_360/ia/modeles/yolo11m_pelle.pt` | modèle **affiné** sur la simulation (utilisé par défaut) + `yolo11m_pelle_rapport.txt` |
| `src/vue_360/ia/` | scripts : augmentation, entraînement, courbes, comparaison des filtres |

Le dataset augmenté (~490 Mo) n'est pas dans le dépôt : `augmenter_dataset.py` le refait à partir des images d'origine.

</details>

</details>

<details>
<summary><h2>11. Fusion multicapteur caméra + lidar</h2></summary>

Le paquet **`fusion`** combine la caméra avant gauche (après YOLO) et le lidar (après `detection_obstacles`) en **une seule liste d'objets suivis**. Pour chaque objet, on a sa **classe**, sa **confiance**, sa **distance**, sa **vitesse**, sa **trajectoire** (ligne droite ou virage) et **le capteur qui le voit**.

![Fusion caméra + lidar](docs/fusion_camera_lidar.jpg)

<details>
<summary><h3>11.1 Pourquoi fusionner : deux capteurs complémentaires</h3></summary>

| | Lidar | Caméra (YOLO) |
|---|---|---|
| **Distance** | **mesurée**, au centimètre | **devinée** (une caméra seule ne mesure pas la profondeur) |
| **Forme, taille** | **mesurées** | approximatives |
| **Classe** | correcte de près, **incertaine au loin** (peu de points) | **très bonne** pour les voitures et engins (99,8 % et 93 %) |
| **Petits objets lointains** | voit une personne à 42 m | perd les personnes sous 12 px (~40 m) |
| **Faiblesse** | deux objets collés deviennent un seul amas | aucune distance ; trompé par une occultation |

Chacun couvre les faiblesses de l'autre. **Le lidar donne le où, la caméra confirme le quoi.**

</details>

<details>
<summary><h3>11.2 Pourquoi une fusion tardive, objet par objet</h3></summary>

Il y a trois niveaux possibles de fusion :

| Niveau | Principe | Pour notre cas |
|---|---|---|
| **précoce** (données brutes) | colorer les points du lidar avec l'image, puis un seul réseau | il faudrait un nouveau dataset et un nouveau réseau 3D. On n'a que 265 images |
| **intermédiaire** (caractéristiques) | fusionner les cartes internes des deux réseaux | même problème, et les deux réseaux deviennent liés |
| **tardive** (objets) ✅ | chaque capteur détecte ses objets, puis on fusionne les **listes d'objets** | on réutilise les deux détecteurs déjà validés (§ 6 et § 10), sans rien réentraîner |

La **fusion tardive** a été choisie pour trois raisons :
- **chaque brique reste indépendante** et se teste seule ;
- **un capteur peut tomber en panne** : l'autre continue (mode dégradé) ;
- **on sait toujours d'où vient une information**. Sur chaque objet, on affiche « lidar+camera », « lidar » ou « camera ».

C'est l'approche classique des systèmes de sécurité multicapteurs (radar + caméra en automobile, lidar + caméra en robotique).

</details>

<details>
<summary><h3>11.3 La chaîne de traitement, à chaque tour du lidar</h3></summary>

```
lidar (obstacles + points)  ──┐
                              ├─► 1. synchronisation ─► 2. projection dans l'image ─► 3. gating ─► 4. hongrois
caméra (boîtes YOLO)  ────────┘                                                                      │
                                                                                                     ▼
          8. affichage ◄── 7. suivi UKF + IMM ◄── 6. association aux pistes (Mahalanobis + hongrois) ◄── 5. mesures fusionnées
```

1. **Synchronisation.** Le tour lidar attend la détection YOLO **du même instant** (temps de simulation, écart ≤ 60 ms). YOLO est plus lent que le lidar, donc on l'attend au plus 1,5 s. Si la caméra ne répond plus pendant 4 s, la fusion passe en **mode dégradé : lidar seul**, et revient en **mode nominal** dès que la caméra reparle.
2. **Projection dans l'image.** La caméra ne mesure pas de distance : on ne peut pas mettre ses boîtes en 3D. On fait donc l'inverse, et **on amène le lidar dans l'image**. Les points de chaque obstacle lidar sont projetés avec la calibration (TF, extrinsèque, modèle de Mei), ce qui donne une boîte 2D par obstacle.
3. **Gating (porte de validation).** Avant toute association, on **interdit les paires impossibles** :
   - recouvrement des deux boîtes (**IoU ≥ 0,1**) ;
   - **hauteurs compatibles** (rapport ≤ 3 : une boîte de personne ne va pas avec un camion).
   
   Le gating évite les associations absurdes et réduit le calcul.
4. **Algorithme hongrois.** Parmi les paires autorisées, on cherche la **meilleure affectation globale un pour un** (coût = 1 − IoU). Un choix glouton (« chaque boîte YOLO prend l'obstacle le plus proche ») peut donner le même obstacle à deux boîtes, ou faire un mauvais choix qui en entraîne d'autres. Le hongrois trouve l'optimum global (`scipy.optimize.linear_sum_assignment`).
   
   **Deuxième passe** pour ce que l'IoU rate. Exemple : une voiture coupée en deux par le bras de la pelle, dont la boîte lidar ne ressemble plus à la boîte YOLO. On associe alors par **même direction** (recouvrement horizontal ≥ 50 %) **et distance cohérente** (pied de la boîte YOLO posé au sol, comparé à la distance lidar, rapport entre ½ et 2), puis de nouveau un hongrois.
5. **Mesures fusionnées.**
   - **lidar + caméra** : position du lidar. La classe vient du **produit des probabilités** des deux capteurs, ce qui revient à la règle de Bayes pour deux capteurs indépendants. Si le lidar hésite entre voiture et engin et que YOLO est sûr, la fusion suit YOLO ; si les deux sont d'accord, la confiance monte.
   - **lidar seul** : position et classe du lidar, **confiance réduite** (× 0,7). L'objet est **gardé** : une personne à 42 m que la caméra ne voit pas reste un danger.
   - **caméra seule** : la position est estimée en posant le **pied de la boîte au sol**. L'incertitude est **très allongée dans l'axe de visée** (en d², une erreur de 0,5° sur le pied donne plusieurs mètres à 40 m), et la confiance est réduite (× 0,7). Si un obstacle lidar est déjà dans cette zone d'incertitude, c'est le même objet : la mesure caméra n'est pas doublée.
6. **Association aux pistes.** Chaque piste suivie prédit où l'objet doit être. Chaque mesure est comparée à chaque prédiction par la **distance de Mahalanobis** : c'est une distance qui tient compte des incertitudes, donc un écart de 3 m dans l'axe de visée de la caméra est normal, mais pas en travers. **Gating χ² à 9,21** (99 % pour 2 dimensions), puis **hongrois**.
7. **Suivi UKF + IMM** (§ 11.4). Une piste est **confirmée après 3 mesures** (pas de fantôme d'un seul tour) et **supprimée après 1 s** sans mesure. La classe est **lissée dans le temps**, ce qui corrige les erreurs ponctuelles d'un tour.
8. **Affichage** : image, marqueurs RViz2 et liste d'objets (§ 11.5).

</details>

<details>
<summary><h3>11.4 Le filtre de Kalman : UKF + IMM</h3></summary>

**État suivi** pour chaque objet, dans le repère du monde (la pelle roule et tourne, les objets non) :

> **x = [ position x, position y, vitesse v, cap ψ, vitesse de rotation ω ]**

**Deux modèles de mouvement, sans accélération :**

| Modèle | Mouvement | Équations (pas de temps T) |
|---|---|---|
| **CV** : vitesse constante | ligne droite | x += v·cos ψ·T, y += v·sin ψ·T, ω = 0 |
| **CT** : virage coordonné | arc de cercle à vitesse constante | x += v/ω·(sin(ψ+ωT) − sin ψ), y += v/ω·(cos ψ − cos(ψ+ωT)), ψ += ωT |

Les accélérations et freinages sont absorbés par le **bruit de modèle** (σa = 2 m/s²).

**Pourquoi un UKF et pas un Kalman classique ?** Le modèle de virage contient des sinus et cosinus du cap : il n'est **pas linéaire**. Un EKF le linéarise avec des dérivées, ce qui est imprécis dans les virages serrés. L'**UKF** (« unscented ») fait passer **11 points sigma** bien choisis dans le vrai modèle, puis recalcule la moyenne et la covariance. C'est plus juste, et il n'y a aucune dérivée à écrire. Le cap est un angle : sa moyenne est calculée de façon circulaire, car la moyenne de +179° et −179° vaut 180°, pas 0°.

**Pourquoi un IMM ?** Un véhicule roule tout droit, puis tourne, puis repart tout droit. Un seul modèle est toujours faux quelque part :
- CV seul **coupe les virages** ;
- CT seul est **nerveux en ligne droite**.

L'**IMM** (« Interacting Multiple Models ») fait tourner **les deux filtres en parallèle**. À chaque tour :
1. **Mélange** : chaque filtre repart d'un mélange des deux estimations, selon la probabilité de passer d'un modèle à l'autre (97 % de rester, 3 % de changer).
2. **Prédiction et correction** de chaque filtre avec la mesure.
3. **Probabilité de chaque modèle**, mise à jour d'après sa vraisemblance : le modèle qui explique le mieux la mesure gagne du poids.
4. **Estimation finale** = moyenne pondérée des deux.

On obtient en plus l'**état du mouvement** : « ligne droite 80 % » ou « virage 80 % », affiché sur chaque objet.

**Test hors simulation** (trajectoire ligne droite → virage à 0,3 rad/s → ligne droite, 20 Hz, bruit de mesure 0,3 m) :

| Objet | Erreur de position | Erreur de vitesse | P(virage) dans le virage |
|---|---|---|---|
| véhicule | 0,15 m | 0,11 m/s | monte à 0,80, puis redescend à 0,46 |
| piéton | 0,12 m | 0,13 m/s | |

</details>

<details>
<summary><h3>11.5 Ce qu'on voit : image de fusion, RViz2, objets</h3></summary>

**L'image de fusion** (`/excavator/fusion/image`) montre :
- les **points lidar des obstacles** projetés sur la caméra, sans sol ni bruit (rouge = près, bleu = loin) ;
- un **cadre et une étiquette par objet suivi** : numéro, **classe**, **confiance**, **distance mesurée par le lidar** (capteur → point le plus proche de l'objet), et **source**.

| Couleur | Source | Signification |
|---|---|---|
| 🟩 vert | `lidar+camera` | vu par les deux capteurs : confiance la plus haute |
| 🟧 orange | `lidar` | vu par le lidar seul (hors du champ de la caméra, trop petit pour YOLO, ou objet non classé : poteau, sphère…) |
| 🟪 violet | `camera` | vu par la caméra seule (trop loin pour le lidar) : pas de distance lidar (« pas de lidar ») |

![Image de fusion : points lidar, classe, confiance, distance et source](docs/fusion_image_seule.jpg)

Sur cette image : la voiture **F72** à 41,4 m et l'engin **F58** à 66,8 m sont vus par les deux capteurs (100 %). La personne **F57** à 35,1 m est vue par le lidar seul. La personne **F47**, trop loin pour le lidar, est vue par la caméra seule (40 %). La sphère et la colonne sont des « obstacles » du lidar.

| Topic | Contenu |
|---|---|
| `/excavator/fusion/objets` | `vision_msgs/Detection3DArray`, repère `world` : id `F12`, classe, confiance, centre, taille |
| `/excavator/fusion/markers` | `MarkerArray` : boîte (pleine si lidar+caméra, transparente sinon), flèche de vitesse, texte « F12 Voiture 87 % 41,4 m / 3,2 m/s [lidar+camera] ligne droite 80 % » |
| `/excavator/fusion/image` | l'image ci-dessus |

</details>

<details>
<summary><h3>11.6 Résultats comparés à la vérité terrain</h3></summary>

Les objets suivis ont été comparés à la vérité terrain d'Isaac pendant ~30 s de simulation :

| Objet | Vu par | Erreur de position | Classe correcte |
|---|---|---|---|
| ouvrier_4 | lidar + caméra | **0,17 m** | 100 % |
| SUV | lidar + caméra | **1,15 m** | 100 % |
| ambulance (engin) | lidar + caméra | **2,1 m** | 100 % |
| sphère, colonnes | lidar | — | « obstacle » |

- L'erreur de 1 à 2 m sur les véhicules vient du lidar, qui ne voit que **la face tournée vers lui** : le centre de l'amas n'est pas le centre du véhicule. Le point le plus proche, lui, est juste : c'est lui qui donne la distance affichée.
- Les distances lidar affichées ont été vérifiées sur les obstacles fixes, dont on connaît la position : 33,7 m pour l'obstacle allongé (33 m attendus), 48,0 m pour la sphère (47,5 m attendus).
- Mode dégradé observé au démarrage : avant la première détection YOLO, la fusion part en « DEGRADE (lidar seul) », puis passe en « NOMINAL » dès que la caméra répond.

**Limites :**
- Un ouvrier **collé à un obstacle** (à moins de ~1 m du cube) est fusionné avec lui par le DBSCAN du lidar. La caméra ne le voyant pas à cet instant, il reste un « obstacle ».
- Au-delà de ~50 m, seul YOLO voit les véhicules. La distance estimée par le pied de la boîte peut alors être fausse de plusieurs mètres (7 m mesurés à 53 m). C'est pourquoi aucune distance n'est affichée sans lidar.
- Une seule caméra (avant gauche) est fusionnée pour l'instant.

</details>

</details>

<details>
<summary><h2>12. Téléopération</h2></summary>

```bash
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

Chaque articulation **garde sa position** quand on relâche la touche.

</details>

<details>
<summary><h2>13. Aide-mémoire : toutes les commandes</h2></summary>

<details>
<summary><h3>Dans chaque nouveau terminal, compiler</h3></summary>

```bash
source /opt/ros/humble/setup.bash
source ~/pelle_ws/install/setup.bash
```
Pour ne plus avoir à le faire : `echo "source ~/pelle_ws/install/setup.bash" >> ~/.bashrc`

```bash
cd ~/pelle_ws
colcon build                                   # tous les paquets
colcon build --packages-select vue_360         # un seul paquet
source install/setup.bash
```

</details>

<details>
<summary><h3>Isaac Sim, téléopération</h3></summary>

Ouvrir `pelleteuse.usd`, choisir **RTX - Real-Time**, puis **Play**. Les caméras, l'IMU, le lidar, les TF, `/clock` et les commandes de la pelle sont publiés dès le Play.
Après une modification d'un calque `.usda` : **Stop → File → Reopen (Don't Save) → Play**.

```bash
ros2 launch joystic teleop.launch.py
```

</details>

<details>
<summary><h3>Vue 360°, interface Qt, vues redressées</h3></summary>

```bash
ros2 launch vue_360 vue_360.launch.py                    # stitching + interface Qt
ros2 launch vue_360 vue_360.launch.py interface:=false   # stitching seul (affichage RViz2)
ros2 run vue_360 interface_360.py                        # interface seule
```
Dans RViz2 : `/excavator/vue_360/panorama` (vue 360°), `/excavator/vue_360/coutures` (une couleur par caméra), `/excavator/vue_360/dessus` (vue de dessus).

```bash
ros2 launch calibration calibration_intrinseque.launch.py                                      # 4 caméras, perspective 120°
ros2 launch calibration calibration_intrinseque.launch.py projection:=panorama                 # tout le champ
ros2 launch calibration calibration_intrinseque.launch.py projection:=cylindrique
ros2 launch calibration calibration_intrinseque.launch.py projection:=panorama stabilisation:=true   # horizon à niveau (IMU)
ros2 launch calibration calibration_intrinseque.launch.py camera:=avant_gauche champ_deg:=100.0     # une seule caméra
```
Dans RViz2 : ajouter un affichage **Image** sur `/excavator/cameras/<camera>/image_rect`.

</details>

<details>
<summary><h3>Lidar : sol, obstacles, classification</h3></summary>

```bash
rviz2      # Fixed Frame : upper_carriage ; Add -> PointCloud2 -> /excavator/lidar/points
ros2 topic hz /excavator/lidar/points

ros2 launch lidar lidar.launch.py              # sol + obstacles CLASSES par la forme (modele retenu)
ros2 launch lidar lidar.launch.py ia:=true     # + PointPillars en parallele (/excavator/lidar/ia/...)
```
Dans RViz2 :
- PointCloud2 sur `/excavator/lidar/points_sans_sol` et `/excavator/lidar/sol` ;
- **MarkerArray** sur `/excavator/lidar/obstacles_markers` (classes) ;
- PointCloud2 sur `/excavator/lidar/obstacles_points`, avec Color Transformer = Intensity (une couleur par obstacle).

Réglages dans `src/lidar/config/lidar.yaml`. PyTorch (pour PointPillars) : `pip install torch --index-url https://download.pytorch.org/whl/cu128` (CUDA 12.8 pour les RTX 50xx).

Refaire un dataset et les modèles lidar :
```bash
# 1. dans vehicules.usda : trafic:verite_terrain = "./dataset/verite_terrain.jsonl" (deja regle), puis Play
# 2. enregistrer pendant qu'on pilote la pelle :
ros2 run lidar enregistrement_dataset.py --ros-args -p dossier_sortie:=~/pelle_ws/dataset/session_02
# 3. classification par la forme (modele retenu) :
python3 src/lidar/ia/dataset_formes.py         # -> dataset/formes.npz (toutes les sessions)
python3 src/lidar/ia/entrainer_formes.py       # -> dataset/modeles/classif_formes.npz
# 4. (optionnel) PointPillars :
python3 src/lidar/ia/entrainer.py ~/pelle_ws/dataset/session_01 ~/pelle_ws/dataset/session_02
```

</details>

<details>
<summary><h3>Projection lidar → caméra</h3></summary>

```bash
# nuage brut (verification de la calibration)
ros2 run vue_360 projection_lidar_camera.py --ros-args -p camera:=avant_gauche -p use_sim_time:=true
# obstacles seuls (sans sol ni bruit), lidar.launch.py lance
ros2 run vue_360 projection_lidar_camera.py --ros-args -p camera:=avant_gauche \
  -p topic_lidar:=/excavator/lidar/obstacles_points -p sortie:=obstacles_superpose -p taille_point:=3 -p use_sim_time:=true
```
Dans RViz2 : **Image** sur `/excavator/cameras/avant_gauche/lidar_superpose` (ou `obstacles_superpose`).

</details>

<details>
<summary><h3>Détection IA caméra (YOLO)</h3></summary>

Installation (une fois), sans toucher à l'OpenCV et au numpy de ROS :
```bash
pip install --no-deps ultralytics==8.4.241 ultralytics-thop
pip install --no-deps torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install nvidia-ml-py
```

```bash
ros2 run vue_360 detection_yolo.py --ros-args -p camera:=avant_gauche -p use_sim_time:=true
ros2 run vue_360 detection_yolo.py --ros-args -p camera:=avant_gauche -p modele:=$HOME/pelle_ws/src/vue_360/ia/modeles/yolo11m.pt   # modele COCO d'origine
ros2 run vue_360 detection_yolo.py --ros-args -p camera:=avant_gauche -p filtre:=median_net                         # avec un filtre
```
Dans RViz2 : **Image** sur `/excavator/cameras/avant_gauche/yolo/image`.

Refaire le dataset caméra et l'entraînement :
```bash
# 1. Isaac en Play (verite terrain activee), puis enregistrer en pilotant la pelle :
ros2 run vue_360 enregistrement_dataset_camera.py --ros-args -p camera:=avant_gauche -p use_sim_time:=true
#    controle des etiquettes en direct : Image sur /excavator/cameras/avant_gauche/dataset/verif
# 2. augmentation, entrainement (fermer Isaac : il faut la memoire du GPU), courbes, filtres :
python3 src/vue_360/ia/augmenter_dataset.py     # -> dataset/camera/yolo/
python3 src/vue_360/ia/entrainer_yolo.py        # -> src/vue_360/ia/modeles/yolo11m_pelle.pt
python3 src/vue_360/ia/tracer_courbes.py        # -> dataset/camera/entrainement/*.png
python3 src/vue_360/ia/comparer_filtres.py      # -> dataset/camera/entrainement/comparaison_filtres.*
```

</details>

<details>
<summary><h3>Fusion caméra + lidar</h3></summary>

```bash
ros2 launch fusion fusion.launch.py tout:=true rviz:=true   # lidar + YOLO + fusion + RViz2 deja configure
ros2 launch fusion fusion.launch.py                         # fusion seule (lidar et YOLO lances a part)
```
Dans RViz2 : **Image** sur `/excavator/fusion/image`, **MarkerArray** sur `/excavator/fusion/markers` (Fixed Frame `world`).
Réglages dans `src/fusion/config/fusion.yaml` : synchronisation, gating, incertitudes des capteurs, UKF + IMM, et `fond_image: yolo` pour voir aussi les boîtes YOLO sous les points.

⚠ Un seul exemplaire de chaque nœud : si `lidar.launch.py` tourne déjà, ne pas mettre `tout:=true`.

</details>

<details>
<summary><h3>Calibration : TF, vérifications, refaire une calibration</h3></summary>

```bash
ros2 launch calibration calibration_extrinseque.launch.py
```
Dans RViz2 : Fixed Frame `upper_carriage`, ajouter l'affichage **TF**. Les repères calibrés `cam_<camera>_optical_calib` apparaissent à côté des repères du plan `cam_<camera>_optical`.

```bash
ros2 topic list
ros2 topic hz /excavator/cameras/avant_gauche/image_raw
ros2 topic hz /excavator/vue_360/panorama
ros2 topic echo /excavator/imu --once
ros2 topic info /excavator/cameras/avant_gauche/image_rect -v    # doit avoir 1 seul éditeur
ros2 run tf2_ros tf2_echo upper_carriage cam_avant_gauche_optical_calib
```

Refaire une calibration (hors ROS) :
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

Collecte automatique des images de calibration (Isaac + ROS 2) :
1. Choisir le mode dans `calibration/auto/charuco_mover.py` : `COLLECTE = "general"` (intrinsèque), `"bords"` (bords et coins de l'image) ou `"extrinseque"`.
2. Le calque `calibration_auto.usda` doit être dans les subLayers de `pelleteuse.usd`.
3. Lancer le collecteur (argument = dossier de sortie dans `calibration/`) :
```bash
cd ~/pelle_ws/calibration/auto
python3 -u collecte_auto.py images_auto            # ou images_bords, images_extrinseque
```
4. Dans Isaac : Reopen puis **Play**. La collecte s'arrête seule, avec un bilan par caméra.

</details>

<details>
<summary><h3>Re-mesurer la pelle pour le stitching</h3></summary>

Après une modification de la scène :
```bash
cd ~/pelle_ws/src/vue_360/scripts
LD=$(ls -d ~/isaacsim-4.5/extscache/omni.usd.libs-*/ | head -1)
PYTHONPATH=$LD LD_LIBRARY_PATH=$LD/bin:$LD ~/isaacsim-4.5/kit/python/bin/python3 mesurer_pelle.py ~/pelle_ws/pelleteuse.usd ../config/pelle.yaml
```

</details>

</details>

<details>
<summary><h2>14. Contenu du dépôt</h2></summary>

| Dossier | Contenu |
|---|---|
| `src/joystic/` | Paquet ROS 2 de téléopération au clavier (PyQt5) |
| `src/calibration/` | Paquet ROS 2 : vues redressées (perspective, panorama, cylindrique), stabilisation IMU, TF calibrées |
| `src/vue_360/` | Paquet ROS 2 : stitching des 4 caméras, interface Qt, **projection lidar → caméra**, **détection YOLO**, **enregistrement du dataset caméra** |
| `src/vue_360/ia/` | Augmentation, entraînement YOLO, courbes, comparaison des filtres ; modèles pré-entraîné et affiné (`modeles/`) |
| `src/vue_360/config/` | Réglages de la vue 360° (`vue_360.yaml`), dimensions de la pelle (`pelle.yaml`), obstacles fixes de la scène (`obstacles_scene.yaml`) |
| `src/lidar/` | Paquet ROS 2 : traitement du lidar (`suppression_sol`, `detection_obstacles` avec la classification par la forme, `detection_ia` (PointPillars), `enregistrement_dataset`) |
| `src/lidar/ia/` | Fabrication des datasets et entraînement des modèles lidar |
| `src/fusion/` | Paquet ROS 2 : **fusion caméra + lidar** (`fusion_objets.py`), UKF + IMM (`imm_ukf.py`), modèle de la caméra fisheye (`camera_modele.py`), config RViz2 |
| `dataset/` | Dataset lidar (boîtes, poses, vérité terrain) et modèles lidar |
| `dataset/camera/` | Dataset caméra étiqueté automatiquement (265 images) et résultats d'entraînement YOLO |
| `calibration/` | Scripts de calibration (hors ROS), images et résultats |
| `calibration/auto/` | Collecte automatique : script Isaac qui déplace la cible, nœud ROS 2 qui garde les meilleures images |
| `tools/` | Générateurs des calques Isaac (défauts réalistes des caméras, physique d'engin lourd) |
| `people/` | Comportement des ouvriers animés |
| `vehicules/` | Déplacement aléatoire et sans collision des véhicules (`trafic.py`) |
| `docs/` | Images du README |

</details>

<details>
<summary><h2>15. Prochaines étapes</h2></summary>

1. Caméras en **1920×1200**, puis nouvelle calibration intrinsèque : les personnes deux fois plus grandes à l'écran.
2. **Fusion sur les 4 caméras**, puis report des objets fusionnés dans la vue 360° et l'interface Qt.
3. **Zones de danger** autour du rayon de rotation de la pelle, avec alerte quand une piste y entre ou s'en approche (la vitesse estimée par l'IMM permet d'anticiper).
4. Distance caméra seule plus robuste : combiner le pied de la boîte et la **hauteur de la boîte** (taille connue de chaque classe).
5. Réentraîner YOLO en 1280 px et enregistrer une **deuxième session** (personnes plus proches, plus de poteaux et d'objets divers) pour la caméra et le lidar.
6. Caméras inclinées vers le bas, pour voir le sol proche ; fondu des coutures et harmonisation des couleurs.

</details>
