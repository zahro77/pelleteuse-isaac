# Pelleteuse Isaac Sim + ROS 2 : vue 360° avec 4 caméras fisheye et lidar

Ce projet simule une pelleteuse dans **NVIDIA Isaac Sim 4.5**, pilotée avec **ROS 2 Humble**.
Le but : donner au conducteur une **vue à 360° autour de la machine**, construite à partir de 4 caméras fisheye fixées sur la tourelle.

Ce qui fonctionne aujourd'hui :
1. la **téléopération** de la pelle au clavier ;
2. la **calibration intrinsèque** de chaque caméra (corriger la déformation du fisheye) ;
3. la **calibration extrinsèque** (savoir où est chaque caméra sur la tourelle, au centimètre près) ;
4. les **vues panoramiques** de chaque caméra, avec l'horizon gardé droit par une **IMU** quand la pelle penche ;
5. un **lidar Ouster OS0** (128 canaux, 20 Hz, ±45° vertical), synchronisé avec les caméras et l'IMU, avec **suppression du sol** et **détection d'obstacles** (paquet `lidar`) ;
6. le **stitching** : les 4 caméras assemblées en **une seule vue 360°** ;
7. une **interface Qt** pour regarder une fenêtre de 120° de cette vue et la faire tourner de 5° en 5° ;
8. des **véhicules en mouvement** (ambulance, SUV, voiture) qui roulent au hasard autour de la pelle **sans jamais se toucher**, détectés par le lidar ;
9. la **détection et classification IA des obstacles** du lidar : chaque obstacle est classé **voiture, engin ou personne** par un petit réseau de neurones qui lit la forme de son enveloppe convexe (une personne est reconnue à 95 % à 42 m).

![Environnement de simulation](docs/environnement.png)

> Les scènes Isaac Sim (`.usd` / `.usda`) ne sont pas dans ce dépôt.

---

## 1. Les 4 caméras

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

---

## 2. Calibration intrinsèque : corriger la déformation du fisheye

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

---

## 3. Calibration extrinsèque : où est chaque caméra ?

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

---

## 4. Vues panoramiques de chaque caméra (+ IMU)

Avec la calibration intrinsèque, chaque caméra est redressée en **panorama** :
- l'horizon et les verticales sont droits ;
- tout le champ de l'objectif est conservé.

![Vues panoramiques des 4 caméras](docs/cameras_panoramiques.jpg)

**Stabilisation avec l'IMU :** quand la pelle monte sur une bosse ou penche, les caméras penchent avec elle et l'horizon devient oblique.
- Une **IMU** sur la tourelle (`/excavator/imu`) donne l'inclinaison.
- Elle est ajoutée dans le graphe des caméras d'Isaac, donc avec la même horloge que les images.
- Pour chaque image, la table de redressement est recalculée en ~3 ms, et l'horizon reste à niveau.

---

## 5. Lidar Ouster OS0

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

### Paquet `lidar` : suppression du sol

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

### Paquet `lidar` : détection d'obstacles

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

### Véhicules en mouvement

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

---

## 6. Détection et classification IA des obstacles (lidar)

Le nœud `detection_obstacles` trouve les obstacles, mais ne sait pas **ce que** c'est. Le but de cette brique : dire pour chaque obstacle si c'est une **voiture**, un **engin** ou une **personne**, le plus loin possible de la pelle.
Deux approches ont été essayées. La première (PointPillars) n'allait pas assez loin ; la deuxième (DBSCAN + enveloppe convexe + classification par la forme) est celle qui est gardée.

### 6.1 Première approche : PointPillars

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

### 6.2 Solution retenue : DBSCAN + enveloppe convexe + classification par la forme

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

**Limites :** de temps en temps, un objet haut et étroit (un poteau) est pris pour un engin : le dataset contient très peu d'objets de ce genre. Un filtrage dans le temps (garder une classe seulement si elle est vue plusieurs tours de suite) et une deuxième session d'enregistrement devraient corriger ça.

### 6.3 Dataset et modèles dans le dépôt

| Fichier | Contenu |
|---|---|
| `dataset/session_01/labels/`, `poses/`, `classes.json` | boîtes de vérité terrain et pose du lidar des 490 tours |
| `dataset/verite_terrain.jsonl` | vérité terrain brute écrite par Isaac |
| `dataset/formes.npz` | dataset de la classification par la forme (32 687 obstacles, 10 mesures chacun) |
| `dataset/modeles/classif_formes.npz` | **modèle retenu** : classification par la forme (+ `classif_formes_rapport.txt`) |
| `dataset/modeles/pointpillars_pelle.pth` | PointPillars ré-entraîné (+ historique et journal d'entraînement) |

Les nuages bruts (`points/`, 809 Mo) et les étiquettes de chaque point (`etiquettes_points/`, 53 Mo) sont trop lourds pour le dépôt. On les refait en réenregistrant une session (commandes au § 11).

---

## 7. Vue 360° : le stitching des 4 caméras

Le paquet `vue_360` assemble les 4 caméras en **une seule image à 360°**, vue depuis un « œil virtuel » placé au centre de la pelle, à 1,5 m du sol.

![Vue 360° assemblée](docs/vue_360.jpg)

**Comment ça marche, simplement :**
1. **Une table précalculée.** Pour chaque pixel du 360°, on calcule une fois pour toutes quelle caméra le voit le mieux et quel pixel de son image brute lire. On utilise les deux calibrations : l'extrinsèque pour trouver la caméra, l'intrinsèque pour trouver le pixel. En temps réel, il ne reste qu'un seul `cv2.remap` pour les 4 caméras.
2. **La pelle reste visible.** La flèche, le balancier et la pince sont modélisés par des boîtes 3D, mesurées dans la scène et placées avec les TF de chaque pièce. Chaque partie de la pelle est prise dans la caméra qui la voit vraiment, et la table est mise à jour quand la flèche bouge.
3. **Les coutures s'adaptent à la distance.** Deux caméras voisines sont espacées de 5 à 7 m. Un objet proche n'apparaît donc pas au même endroit dans les deux, et il pourrait disparaître ou se dédoubler à la couture. Dans chaque zone de recouvrement, le nœud compare les deux caméras (stéréo) et estime la distance des objets, de 6 m à l'infini, deux fois par seconde. La couture est recalculée à cette distance.

Les montagnes sont une image de ciel (HDRI) posée à l'infini : elles servent de repère lointain pour l'alignement.

Image de contrôle, avec une couleur par caméra (le magenta marque les parties de la pelle qu'aucune caméra ne voit) :

![Coutures du stitching](docs/vue_360_coutures.jpg)

---

## 8. Interface Qt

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

---

## 9. Limite actuelle : les personnes sont trop petites

Dans la vue 360°, les ouvriers (entre 13 et 41 m de la pelle) apparaissent **minuscules et flous**, même en zoomant.

**Le stitching n'est pas en cause : c'est la résolution des caméras.**
- Les vraies caméras Owl (AR0234) font **1920×1200**. Dans la simulation, elles ont été **réduites à 960×600**, car la carte graphique (**RTX 5060 Laptop, 8 Go**) ne suit pas avec 4 caméras en pleine résolution, Isaac Sim et la physique en même temps.
- Un fisheye répartit ~200° sur 960 pixels, soit **environ 5 pixels par degré**.
- Un ouvrier à 20 m ne fait donc qu'**environ 25 pixels de haut** dans l'image brute. Aucun traitement ne peut recréer le détail qui n'a pas été capté. Le zoom de l'interface agrandit, mais ne rend pas plus net.

![Un ouvrier dans l'image brute](docs/resolution_ouvrier.jpg)

**Solutions :**
- **Repasser en 1920×1200** (sur un GPU plus puissant, ou avec moins de calculs dans Isaac). C'est deux fois plus de pixels en largeur et en hauteur, donc un ouvrier deux fois plus grand. Il faudra refaire la calibration intrinsèque, mais la collecte est automatique.
- Pour la **détection de personnes (YOLO)** : travailler sur chaque caméra redressée séparément, jamais sur la vue 360° assemblée, puis reporter les détections dans la vue 360°.

**Autres limites connues :**
- Le sol à moins de ~4,5 m de la pelle n'est pas visible : les caméras regardent à l'horizontale. Les incliner de ~25° vers le bas couvrirait cette zone, la plus dangereuse.
- La distance aux coutures n'est estimée qu'au-delà de 6 m.
- Les coutures sont nettes (pas encore de fondu) et les couleurs ne sont pas harmonisées entre caméras.

---

## 10. Téléopération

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

---

## 11. Aide-mémoire : toutes les commandes

### Dans chaque nouveau terminal
```bash
source /opt/ros/humble/setup.bash
source ~/pelle_ws/install/setup.bash
```
Pour ne plus avoir à le faire : `echo "source ~/pelle_ws/install/setup.bash" >> ~/.bashrc`

### Compiler
```bash
cd ~/pelle_ws
colcon build                                   # tous les paquets
colcon build --packages-select vue_360         # un seul paquet
source install/setup.bash
```

### Isaac Sim
Ouvrir `pelleteuse.usd`, choisir **RTX - Real-Time**, puis **Play**. Les caméras, l'IMU, le lidar, les TF, `/clock` et les commandes de la pelle sont publiés dès le Play.
Après une modification d'un calque `.usda` : **Stop → File → Reopen (Don't Save) → Play**.

### Téléopération
```bash
ros2 launch joystic teleop.launch.py
```

### Vue 360° et interface Qt
```bash
ros2 launch vue_360 vue_360.launch.py                    # stitching + interface Qt
ros2 launch vue_360 vue_360.launch.py interface:=false   # stitching seul (affichage RViz2)
ros2 run vue_360 interface_360.py                        # interface seule
```
Dans RViz2 : `/excavator/vue_360/panorama` (vue 360°), `/excavator/vue_360/coutures` (une couleur par caméra), `/excavator/vue_360/dessus` (vue de dessus).

### Vues redressées de chaque caméra (RViz2)
```bash
ros2 launch calibration calibration_intrinseque.launch.py                                      # 4 caméras, perspective 120°
ros2 launch calibration calibration_intrinseque.launch.py projection:=panorama                 # tout le champ
ros2 launch calibration calibration_intrinseque.launch.py projection:=cylindrique
ros2 launch calibration calibration_intrinseque.launch.py projection:=panorama stabilisation:=true   # horizon à niveau (IMU)
ros2 launch calibration calibration_intrinseque.launch.py camera:=avant_gauche champ_deg:=100.0     # une seule caméra
```
Dans RViz2 : ajouter un affichage **Image** sur `/excavator/cameras/<camera>/image_rect`.

### Lidar (RViz2)
```bash
rviz2      # Fixed Frame : upper_carriage ; Add -> PointCloud2 -> /excavator/lidar/points
ros2 topic hz /excavator/lidar/points
```

### Suppression du sol (paquet lidar)
```bash
ros2 launch lidar lidar.launch.py
```
Lance les deux nœuds : suppression du sol, puis détection d'obstacles.
Dans RViz2 :
- PointCloud2 sur `/excavator/lidar/points_sans_sol` et `/excavator/lidar/sol` ;
- **MarkerArray** sur `/excavator/lidar/obstacles_markers` ;
- PointCloud2 sur `/excavator/lidar/obstacles_points`, avec Color Transformer = Intensity (une couleur par obstacle).
Réglages dans `src/lidar/config/lidar.yaml` (méthode `plan` ou `grille`, marge au-dessus du sol, boîte de la tourelle).

### Détection et classification IA (paquet lidar)
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128   # une fois (CUDA 12.8 pour les RTX 50xx)

ros2 launch lidar lidar.launch.py              # sol + obstacles CLASSES par la forme (modele retenu)
ros2 launch lidar lidar.launch.py ia:=true     # + PointPillars en parallele (/excavator/lidar/ia/...)
```
Dans RViz2 : **MarkerArray** sur `/excavator/lidar/obstacles_markers` (classes) ; avec `ia:=true`, **MarkerArray** sur `/excavator/lidar/ia/markers`.
La classe de chaque obstacle est aussi dans `results[0]` des `Detection3D` de `/excavator/lidar/obstacles`.

Refaire un dataset et les modèles :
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

### Positions calibrées des caméras (TF dans RViz2)
```bash
ros2 launch calibration calibration_extrinseque.launch.py
```
Dans RViz2 : Fixed Frame `upper_carriage`, ajouter l'affichage **TF**. Les repères calibrés `cam_<camera>_optical_calib` apparaissent à côté des repères du plan `cam_<camera>_optical`.

### Vérifications utiles
```bash
rviz2
ros2 topic list
ros2 topic hz /excavator/cameras/avant_gauche/image_raw
ros2 topic hz /excavator/vue_360/panorama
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

### Collecte automatique des images de calibration (Isaac + ROS 2)
1. Choisir le mode dans `calibration/auto/charuco_mover.py` : `COLLECTE = "general"` (intrinsèque), `"bords"` (bords et coins de l'image) ou `"extrinseque"`.
2. Le calque `calibration_auto.usda` doit être dans les subLayers de `pelleteuse.usd`.
3. Lancer le collecteur (argument = dossier de sortie dans `calibration/`) :
```bash
cd ~/pelle_ws/calibration/auto
python3 -u collecte_auto.py images_auto            # ou images_bords, images_extrinseque
```
4. Dans Isaac : Reopen puis **Play**. La collecte s'arrête seule, avec un bilan par caméra.

### Re-mesurer la pelle pour le stitching (après une modification de la scène)
```bash
cd ~/pelle_ws/src/vue_360/scripts
LD=$(ls -d ~/isaacsim-4.5/extscache/omni.usd.libs-*/ | head -1)
PYTHONPATH=$LD LD_LIBRARY_PATH=$LD/bin:$LD ~/isaacsim-4.5/kit/python/bin/python3 mesurer_pelle.py ~/pelle_ws/pelleteuse.usd ../config/pelle.yaml
```

---

## 12. Contenu du dépôt

| Dossier | Contenu |
|---|---|
| `src/joystic/` | Paquet ROS 2 de téléopération au clavier (PyQt5) |
| `src/calibration/` | Paquet ROS 2 : vues redressées (perspective, panorama, cylindrique), stabilisation IMU, TF calibrées |
| `src/vue_360/` | Paquet ROS 2 : stitching des 4 caméras (`stitching_360.py`, `geometrie.py`, `profondeur.py`) et interface Qt (`interface_360.py`) |
| `src/lidar/` | Paquet ROS 2 : traitement du lidar (nœuds `suppression_sol`, `detection_obstacles` avec la classification par la forme, `detection_ia` (PointPillars), `enregistrement_dataset`) |
| `src/lidar/ia/` | Fabrication des datasets et entraînement des modèles (PointPillars, classification par la forme) |
| `dataset/` | Dataset lidar étiqueté de la simulation (boîtes, poses, vérité terrain) et modèles entraînés |
| `src/vue_360/config/` | Réglages de la vue 360° (`vue_360.yaml`) et dimensions de la pelle (`pelle.yaml`) |
| `calibration/` | Scripts de calibration (hors ROS), images et résultats |
| `calibration/auto/` | Collecte automatique : script Isaac qui déplace la cible, nœud ROS 2 qui garde les meilleures images |
| `calibration/images_auto/` | 182 images de calibration intrinsèque des 4 caméras |
| `calibration/images_extrinseque/` | Images de la calibration extrinsèque (cible à des positions connues) |
| `calibration/resultats/` | Paramètres de chaque caméra (`.yaml`) et planches de vérification |
| `tools/` | Générateurs des calques Isaac (défauts réalistes des caméras, physique d'engin lourd) |
| `people/` | Comportement des ouvriers animés |
| `vehicules/` | Déplacement aléatoire et sans collision des véhicules (`trafic.py`) |
| `docs/` | Images du README |

## Prochaines étapes
1. Caméras en **1920×1200**, puis nouvelle calibration intrinsèque.
2. Caméras inclinées vers le bas, pour voir le sol proche.
3. **Fondu des coutures** et harmonisation des couleurs entre caméras.
4. **Détection des personnes (YOLO)** sur chaque caméra redressée, avec la distance de chaque personne, affichée dans l'interface.
5. Lidar : **suivi des obstacles** (numéro stable d'un tour à l'autre, vitesse), **classe filtrée dans le temps**, **zones de danger** autour du rayon de rotation, puis **fusion lidar + caméras** dans la vue 360°.
6. Une deuxième session de dataset (véhicules et ouvriers plus proches, plus de poteaux et d'objets divers) pour renforcer la classe « engin ».
