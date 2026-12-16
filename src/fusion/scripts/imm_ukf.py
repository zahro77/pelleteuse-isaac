"""
Filtre de suivi : UKF (filtre de Kalman "unscented", non lineaire) + IMM (Interacting Multiple Model).

Etat commun aux deux modeles (repere monde) :  x = [px, py, v, psi, omega]
  px, py : position (m)   v : vitesse (m/s)   psi : cap (rad)   omega : vitesse de rotation (rad/s)

Deux modeles, SANS acceleration (v constante) :
  CV : vitesse constante en ligne droite  -> omega force a 0
  CT : virage a vitesse et vitesse de rotation constantes ("coordinated turn")
Les deux sont non lineaires (sin, cos du cap) : d'ou l'UKF plutot qu'un Kalman lineaire.
L'IMM fait tourner les deux filtres en parallele et pondere leurs estimations par la probabilite de
chaque modele (mise a jour a chaque mesure, matrice de transition entre modeles).

Mesure : z = [px, py] (centre de l'objet, repere monde), bruit R donne par la fusion (lidar precis,
camera seule : grande incertitude en profondeur).
"""
import math

import numpy as np


def angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def moyenne_etats(X, w):
    """Moyenne ponderee d'etats (lignes de X), le cap (indice 3) en moyenne circulaire."""
    m = w @ X
    m[3] = math.atan2(w @ np.sin(X[:, 3]), w @ np.cos(X[:, 3]))
    return m


def ecart(X, m):
    d = X - m
    d[..., 3] = (d[..., 3] + math.pi) % (2 * math.pi) - math.pi
    return d


# ---------------------------------------------------------------------- modeles de mouvement
def f_ct(x, T):
    px, py, v, psi, om = x
    if abs(om) > 1e-4:
        px += v / om * (math.sin(psi + om * T) - math.sin(psi))
        py += v / om * (-math.cos(psi + om * T) + math.cos(psi))
    else:
        px += v * T * math.cos(psi)
        py += v * T * math.sin(psi)
    return np.array([px, py, v, angle(psi + om * T), om])


def f_cv(x, T):
    px, py, v, psi, _ = x
    return np.array([px + v * T * math.cos(psi), py + v * T * math.sin(psi), v, psi, 0.0])


def bruit_processus(x, T, sigma_a, sigma_w):
    """Q = G diag(sigma_a^2, sigma_w^2) G^T : bruit d'acceleration (sur v) et de variation de omega."""
    c, s = math.cos(x[3]), math.sin(x[3])
    G = np.array([[T * T / 2 * c, 0], [T * T / 2 * s, 0], [T, 0], [0, T * T / 2], [0, T]])
    return G @ np.diag([sigma_a ** 2, sigma_w ** 2]) @ G.T + np.eye(5) * 1e-6


# ---------------------------------------------------------------------- UKF
class UKF:
    n = 5

    def __init__(self, f, sigma_a, sigma_w, alpha=0.5, beta=2.0, kappa=0.0):
        self.f, self.sigma_a, self.sigma_w = f, sigma_a, sigma_w
        n = self.n
        lam = alpha ** 2 * (n + kappa) - n
        self.c = n + lam
        self.wm = np.full(2 * n + 1, 1 / (2 * self.c))
        self.wc = self.wm.copy()
        self.wm[0] = lam / self.c
        self.wc[0] = lam / self.c + (1 - alpha ** 2 + beta)

    def sigmas(self, x, P):
        P = (P + P.T) / 2
        try:
            L = np.linalg.cholesky(self.c * P)
        except np.linalg.LinAlgError:
            L = np.linalg.cholesky(self.c * (P + np.eye(self.n) * 1e-4))
        X = np.vstack([x, x + L.T, x - L.T])
        X[:, 3] = (X[:, 3] + math.pi) % (2 * math.pi) - math.pi
        return X

    def predire(self, x, P, T):
        Y = np.array([self.f(s, T) for s in self.sigmas(x, P)])
        m = moyenne_etats(Y, self.wm)
        d = ecart(Y, m)
        P2 = (self.wc[:, None] * d).T @ d + bruit_processus(m, T, self.sigma_a, self.sigma_w)
        return m, P2

    def innovation(self, x, P, R):
        """Mesure predite (position), covariance d'innovation S, covariance croisee etat-mesure."""
        X = self.sigmas(x, P)
        Z = X[:, :2]
        zm = self.wm @ Z
        dz = Z - zm
        S = (self.wc[:, None] * dz).T @ dz + R
        C = (self.wc[:, None] * ecart(X, x)).T @ dz
        return zm, S, C

    def corriger(self, x, P, z, R):
        zm, S, C = self.innovation(x, P, R)
        K = C @ np.linalg.inv(S)
        nu = z - zm
        x2 = x + K @ nu
        x2[3] = angle(x2[3])
        P2 = P - K @ S @ K.T
        if x2[2] < 0:            # meme mouvement decrit par (-v, cap + pi) : on garde v >= 0, lisible
            J = np.diag([1.0, 1.0, -1.0, 1.0, 1.0])
            x2[2], x2[3] = -x2[2], angle(x2[3] + math.pi)
            P2 = J @ P2 @ J
        vrais = math.exp(-0.5 * nu @ np.linalg.solve(S, nu)) / (2 * math.pi * math.sqrt(max(np.linalg.det(S), 1e-12)))
        return x2, (P2 + P2.T) / 2, max(vrais, 1e-300)


# ---------------------------------------------------------------------- IMM (CV + CT)
class IMM:
    MODELES = ("CV", "CT")

    def __init__(self, z, R, cfg):
        """Piste nee a la position z (vitesse et cap inconnus : grandes incertitudes)."""
        self.filtres = [UKF(f_cv, cfg["sigma_a"], cfg["sigma_w_cv"]), UKF(f_ct, cfg["sigma_a"], cfg["sigma_w_ct"])]
        self.Pi = np.array(cfg["transition"], float)                 # P(modele j a t+1 | modele i a t)
        self.mu = np.array(cfg["mu0"], float)
        x0 = np.array([z[0], z[1], 0.0, 0.0, 0.0])
        P0 = np.diag([R[0, 0], R[1, 1], cfg["v0"] ** 2, math.pi ** 2, cfg["w0"] ** 2])
        self.x = [x0.copy(), x0.copy()]
        self.P = [P0.copy(), P0.copy()]

    def predire(self, T):
        # 1. melange : chaque filtre repart d'un etat melange selon les probabilites de transition
        cbar = self.Pi.T @ self.mu
        W = (self.Pi * self.mu[:, None]) / np.maximum(cbar[None, :], 1e-12)   # W[i, j] = P(i | j)
        X = np.array(self.x)
        xm, Pm = [], []
        for j in range(2):
            m = moyenne_etats(X, W[:, j])
            P = sum(W[i, j] * (self.P[i] + np.outer(ecart(X[i], m), ecart(X[i], m))) for i in range(2))
            xm.append(m)
            Pm.append(P)
        # 2. prediction de chaque modele
        for j, f in enumerate(self.filtres):
            self.x[j], self.P[j] = f.predire(xm[j], Pm[j], T)
        self.mu = cbar

    def innovation(self, R):
        """Mesure predite et S combinees (pour le gating de l'association)."""
        res = [f.innovation(x, P, R) for f, x, P in zip(self.filtres, self.x, self.P)]
        zm = sum(m * r[0] for m, r in zip(self.mu, res))
        S = sum(m * (r[1] + np.outer(r[0] - zm, r[0] - zm)) for m, r in zip(self.mu, res))
        return zm, S

    def corriger(self, z, R):
        L = np.zeros(2)
        for j, f in enumerate(self.filtres):
            self.x[j], self.P[j], L[j] = f.corriger(self.x[j], self.P[j], z, R)
        mu = self.mu * L
        self.mu = mu / mu.sum() if mu.sum() > 0 else np.full(2, 0.5)

    def etat(self):
        """Estimation combinee : etat, covariance, probabilites des modeles."""
        X = np.array(self.x)
        m = moyenne_etats(X, self.mu)
        P = sum(u * (Pj + np.outer(ecart(xj, m), ecart(xj, m))) for u, xj, Pj in zip(self.mu, X, self.P))
        return m, P, self.mu.copy()
