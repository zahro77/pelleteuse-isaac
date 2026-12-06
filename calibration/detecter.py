#!/usr/bin/env python3
"""
Etape 4 : detecter la cible ChArUco dans UNE image et dessiner ce qu'on a trouve.

Usage : python3 detecter.py [chemin_image]
Resultat : detection.png (image annotee) + les nombres dans le terminal.
"""
import sys

import cv2

# --- 1. Charger l'image ---------------------------------------------------------
chemin = sys.argv[1] if len(sys.argv) > 1 else "images_auto/avant_gauche/img_001.png"
image = cv2.imread(chemin)                       # tableau numpy (600, 960, 3), en BGR
if image is None:
    sys.exit(f"Image introuvable : {chemin}")
gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)   # la detection travaille en niveaux de gris

# --- 2. Decrire la cible (doit correspondre EXACTEMENT a celle filmee) ------------
dico = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
cible = cv2.aruco.CharucoBoard_create(7, 5, 0.70, 0.525, dico)   # 7x5 cases, case 0,70 m, code 0,525 m

# --- 3. Trouver les codes ArUco ---------------------------------------------------
# a) avec les parametres par defaut d'OpenCV
coins, ids, rejets = cv2.aruco.detectMarkers(gris, dico)
print("parametres par defaut :", 0 if ids is None else len(ids), "codes trouves")

# b) avec des parametres plus tolerants au grain du rendu
PARAMS = cv2.aruco.DetectorParameters_create()
PARAMS.adaptiveThreshWinSizeMin = 5        # seuillage local : essaie des fenetres de 5 a 45 px
PARAMS.adaptiveThreshWinSizeMax = 45
PARAMS.adaptiveThreshWinSizeStep = 4
PARAMS.minMarkerPerimeterRate = 0.01       # accepte des codes tres petits dans l'image
PARAMS.polygonalApproxAccuracyRate = 0.08  # accepte des bords de carre un peu tordus (fisheye)
PARAMS.perspectiveRemovePixelPerCell = 8   # lit chaque petit carre du code sur 8x8 px
PARAMS.maxErroneousBitsInBorderRate = 0.6  # tolere une bordure noire abimee par le grain
coins, ids, rejets = cv2.aruco.detectMarkers(gris, dico, parameters=PARAMS)
print("parametres tolerants  :", 0 if ids is None else len(ids), "codes trouves,", len(rejets), "candidats rejetes")

if ids is None:
    sys.exit("Aucun code : impossible de trouver les coins.")

# --- 4. En deduire les coins du damier --------------------------------------------
# Chaque coin du damier est entre 2 codes : OpenCV utilise les codes voisins pour le
# localiser, puis l'affine au sous-pixel. ids_ch = numero du coin (0 a 23).
n, coins_ch, ids_ch = cv2.aruco.interpolateCornersCharuco(coins, ids, gris, cible)
print("coins du damier       :", n, "/ 24")

# --- 5. Dessiner et enregistrer ---------------------------------------------------
cv2.aruco.drawDetectedMarkers(image, coins, ids)                 # codes : contour vert + numero
if n:
    cv2.aruco.drawDetectedCornersCharuco(image, coins_ch, ids_ch, (0, 0, 255))   # coins : rouge
    print("exemple : coin", int(ids_ch[0][0]), "en (x, y) =", coins_ch[0][0].round(2), "pixels")
cv2.imwrite("detection.png", image)
print("image annotee : detection.png")
