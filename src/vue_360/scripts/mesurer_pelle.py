#!/usr/bin/env python3
"""
Mesure les dimensions de la pelle dans la scene Isaac (USD) -> config/pelle.yaml

Pour chaque piece visible par les cameras (fleche, balancier, outil, pince, chenilles),
on lit les sommets de ses maillages, on les exprime dans le repere RIGIDE de la piece
(sans echelle) et on les resume par quelques boites orientees (une par troncon le long
de l'axe principal : une fleche courbee = plusieurs boites).
Le noeud stitching_360 place ensuite ces boites avec les TF de chaque piece.

A lancer avec le Python d'Isaac (pxr) :
  LD=$(ls -d ~/isaacsim-4.5/extscache/omni.usd.libs-*/ | head -1)
  PYTHONPATH=$LD LD_LIBRARY_PATH=$LD/bin:$LD ~/isaacsim-4.5/kit/python/bin/python3 \
      mesurer_pelle.py ~/pelle_ws/pelleteuse.usd ../config/pelle.yaml
"""
import sys

import numpy as np
from pxr import Usd, UsdGeom

BASE = "/World/excavator"
# piece -> nombre de troncons (boites) le long de son axe principal
PIECES = {"lift_boom": 5, "tilt_boom": 4, "tool_body": 2, "gripper_mount": 1, "gripper_frame": 1,
          "gripper_claw_1": 2, "gripper_claw_2": 2, "left_track": 3, "right_track": 3}


def rigide(M):
    """Gf.Matrix4d (convention USD lignes) -> 4x4 colonnes sans echelle."""
    A = np.array(M, dtype=np.float64).T
    R = A[:3, :3] / np.linalg.norm(A[:3, :3], axis=0)
    U, _, Vt = np.linalg.svd(R)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = U @ Vt, A[:3, 3]
    return T


def sommets_monde(prim):
    pts = []
    for p in Usd.PrimRange(prim):
        if p.IsA(UsdGeom.Mesh):
            v = UsdGeom.Mesh(p).GetPointsAttr().Get()
            if v is None or len(v) == 0:
                continue
            M = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0), dtype=np.float64)
            v = np.c_[np.array(v, dtype=np.float64), np.ones(len(v))] @ M      # convention lignes
            pts.append(v[:, :3])
    return np.concatenate(pts) if pts else None


def boites(P, n):
    """Points (N,3) -> n boites orientees (centre, axes en colonnes, demi-tailles)."""
    c = P.mean(0)
    _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
    axes = Vt.T
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1
    q = (P - c) @ axes
    bornes = np.quantile(q[:, 0], np.linspace(0, 1, n + 1))
    res = []
    for i in range(n):
        sel = (q[:, 0] >= bornes[i]) & (q[:, 0] <= bornes[i + 1])
        if sel.sum() < 4:
            continue
        lo, hi = q[sel].min(0), q[sel].max(0)
        res.append({"centre": (c + axes @ ((lo + hi) / 2)).round(4).tolist(),
                    "axes": axes.T.round(6).tolist(),            # 3 axes (lignes)
                    "demi": ((hi - lo) / 2 + 0.02).round(4).tolist()})   # +2 cm de marge
    return res


def main(scene, sortie):
    st = Usd.Stage.Open(scene)
    lignes = ["# Dimensions de la pelle (genere par scripts/mesurer_pelle.py depuis la scene USD).",
              "# Boites orientees dans le repere RIGIDE de chaque piece (m) : centre, axes (lignes), demi-tailles.",
              "pieces:"]
    for nom, n in PIECES.items():
        prim = st.GetPrimAtPath(f"{BASE}/{nom}")
        if not prim:
            print(f"{nom} : absente")
            continue
        T = rigide(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0))
        Pw = sommets_monde(prim.GetChild("visuals") or prim)
        if Pw is None:
            print(f"{nom} : pas de maillage")
            continue
        P = (np.c_[Pw, np.ones(len(Pw))] @ np.linalg.inv(T).T)[:, :3]
        b = boites(P, n)
        taille = P.max(0) - P.min(0)
        print(f"{nom:15s}: {len(P):6d} sommets, encombrement {taille.round(2)} m, {len(b)} boites")
        lignes.append(f"  {nom}:")
        for x in b:
            lignes.append(f"    - {{centre: {x['centre']}, axes: {x['axes']}, demi: {x['demi']}}}")
    with open(sortie, "w") as f:
        f.write("\n".join(lignes) + "\n")
    print("ecrit", sortie)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
