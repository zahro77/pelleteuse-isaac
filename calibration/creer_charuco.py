import cv2
CASES_X = 8          # nombre de cases en largeur
CASES_Y = 6          # nombre de cases en hauteur
TAILLE_CASE = 0.25   # cote d'une case, en metres
TAILLE_CODE = 0.18   # cote du code ArUco dans la case, en metres
dictionnaire = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
cible = cv2.aruco.CharucoBoard_create(CASES_X, CASES_Y, TAILLE_CASE, TAILLE_CODE, dictionnaire)
image = cible.draw((2000, 1500))     # largeur, hauteur en pixels : 250 px par case
cv2.imwrite("charuco.png", image)
print("cible creee :", image.shape[1], "x", image.shape[0], "pixels")
