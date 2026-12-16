"""
Filtres de pre-traitement de l'image camera AVANT YOLO : enlever le grain "sel et poivre" du rendu
temps reel d'Isaac Sim (les filtres non lineaires gardent les contours, contrairement a un flou).

  aucun            : image brute
  median3/median5  : filtre median 3x3 / 5x5 (non lineaire) : remplace chaque pixel par la mediane
                     de ses voisins -> supprime les points isoles (sel et poivre)
  bilateral        : moyenne ponderee par la distance ET la ressemblance des couleurs (non lineaire) :
                     lisse le grain sans traverser les contours
  median_bilateral : median 3x3 puis bilateral
  nlm              : moyennes non locales (cv2.fastNlMeansDenoisingColored) : compare des petits blocs
                     de l'image ; le plus fort, mais le plus lent
  median_net       : median 3x3 puis accentuation legere des contours (rend la silhouette plus nette)
Utilise par detection_yolo.py (parametre filtre) et src/vue_360/ia/comparer_filtres.py.
"""
import cv2

FILTRES = {
    "aucun": lambda im: im,
    "median3": lambda im: cv2.medianBlur(im, 3),
    "median5": lambda im: cv2.medianBlur(im, 5),
    "bilateral": lambda im: cv2.bilateralFilter(im, 5, 40, 5),
    "median_bilateral": lambda im: cv2.bilateralFilter(cv2.medianBlur(im, 3), 5, 40, 5),
    "nlm": lambda im: cv2.fastNlMeansDenoisingColored(im, None, 7, 7, 5, 15),
    "median_net": lambda im: (lambda m: cv2.addWeighted(m, 1.6, cv2.GaussianBlur(m, (0, 0), 1.5), -0.6, 0))(
        cv2.medianBlur(im, 3)),
}


def filtrer(nom, image):
    return FILTRES[nom](image)
