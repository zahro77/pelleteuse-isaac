#!/usr/bin/env python3
"""
Entrainement de PointPillars sur le dataset de la simulation (classes voiture, engin, personne, bras).

Dataset : dossier(s) ecrits par le noeud enregistrement_dataset (points/, labels/, etiquettes_points/, poses/).
Le modele travaille dans le repere du LIDAR, a 360 deg (pas de passes tournees comme avec KITTI) :
  - entree : nuage SANS SOL (les points etiquetes "sol" sont retires, comme le fait le noeud suppression_sol ;
    on en garde 2 % au hasard pour supporter un sol mal enleve) ;
  - sortie : boites orientees + classe + score.
Trames ou la pelle penche de plus de 3 deg : ignorees (boites "verticales" fausses dans le repere du lidar).
Validation : les derniers 20 % de l'enregistrement (decoupage dans le temps : trames voisines tres semblables).

  python3 src/lidar/ia/entrainer.py ~/pelle_ws/dataset/session_01 --epoques 60
  -> ~/pelle_ws/dataset/modeles/pointpillars_pelle.pth  (poids + config, lu par le noeud detection_ia)
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from pointpillars import PointPillars, ancres, intersection, coins_bev   # noqa: E402

CLASSES = ["voiture", "engin", "personne", "bras"]
CFG = dict(
    classes=CLASSES,
    dir_limit_offset=0,
    point_cloud_range=[-76.8, -76.8, -8.5, 76.8, 76.8, 8.5],
    voxel_size=[0.24, 0.24, 17.0],
    max_num_points=32,
    max_voxels=60000,
    output_shape=[640, 640],                     # ny, nx
    # ancres [largeur, longueur, hauteur] (moyennes du dataset) ; z = bas de la boite (sol a -5.73 m)
    sizes=[[3.62, 7.27, 2.57], [5.68, 11.43, 5.83], [0.7, 0.7, 1.85], [2.24, 14.53, 9.36]],
    ranges=[[-76.56, -76.56, -5.73, 76.56, 76.56, -5.73]] * 3 + [[-76.56, -76.56, -3.51, 76.56, 76.56, -3.51]],
    rotations=[0, 1.57],
    nms_pre=200,
    repere="lidar",                              # le noeud ramene le nuage dans le repere du lidar
)
SEUILS_IOU = [[0.45, 0.6], [0.45, 0.6], [0.2, 0.35], [0.35, 0.5]]   # [negatif, positif] par classe
IOU_AP = [0.5, 0.5, 0.25, 0.5]                                      # IoU BEV pour compter un vrai positif


# ---------------------------------------------------------------- donnees
def lire_trame(dossier, nom):
    pts = np.load(os.path.join(dossier, "points", nom + ".npy"))
    etiq = np.load(os.path.join(dossier, "etiquettes_points", nom + ".npy"))
    boites, classes = [], []
    for l in open(os.path.join(dossier, "labels", nom + ".txt")):
        v = l.split()
        if not v or v[7] not in CLASSES:
            continue
        x, y, z, dx, dy, dz, cap = map(float, v[:7])
        # format du modele : x, y, z_bas, w (largeur), l (longueur), h, r  avec cap = pi/2 - r
        boites.append([x, y, z - dz / 2, dy, dx, dz, math.pi / 2 - cap])
        classes.append(CLASSES.index(v[7]))
    return pts, etiq, np.array(boites, np.float32).reshape(-1, 7), np.array(classes, np.int64)


def inclinaison(dossier, nom):
    L = open(os.path.join(dossier, "poses", nom + ".txt")).read().split("\n")
    M = np.array([[float(v) for v in l.split()] for l in L[1:5]])
    return math.degrees(math.acos(min(1.0, max(-1.0, M[2, 2]))))


def charger(dossiers):
    trames = []
    for d in dossiers:
        d = os.path.expanduser(d)
        for f in sorted(glob.glob(os.path.join(d, "points", "*.npy"))):
            nom = os.path.basename(f)[:-4]
            if inclinaison(d, nom) > 3.0:
                continue
            pts, etiq, b, c = lire_trame(d, nom)
            sol = etiq == 1
            garde = ~sol | (np.random.rand(len(pts)) < 0.02)
            trames.append((pts[garde].astype(np.float32), b, c))
    return trames


def augmenter(pts, b, rng):
    pts, b = pts.copy(), b.copy()
    th = rng.uniform(-math.pi, math.pi)                 # rotation globale autour de z
    c, s = math.cos(th), math.sin(th)
    R = np.array([[c, -s], [s, c]], np.float32)
    pts[:, :2] = pts[:, :2] @ R.T
    b[:, :2] = b[:, :2] @ R.T
    b[:, 6] -= th                                       # cap = pi/2 - r  augmente de th
    if rng.random() < 0.5:                              # symetrie y -> -y
        pts[:, 1] *= -1
        b[:, 1] *= -1
        b[:, 6] = math.pi - b[:, 6]
    k = rng.uniform(0.95, 1.05)                         # echelle
    pts[:, :3] *= k
    b[:, :6] *= k
    return pts, b


# ---------------------------------------------------------------- cibles (comme Open3D-ML / mmdet3d)
def limite(v, offset, periode):
    return v - torch.floor(v / periode + offset) * periode


def bev_aligne(b):
    r = torch.abs(limite(b[:, 6], 0.5, math.pi))
    echange = r > math.pi / 4
    w = torch.where(echange, b[:, 4], b[:, 3])
    l = torch.where(echange, b[:, 3], b[:, 4])
    return torch.stack([b[:, 0] - w / 2, b[:, 1] - l / 2, b[:, 0] + w / 2, b[:, 1] + l / 2], 1)


def iou_aligne(a, b):
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    aa = (a[:, 2:] - a[:, :2]).prod(-1)
    ab = (b[:, 2:] - b[:, :2]).prod(-1)
    return inter / (aa[:, None] + ab[None] - inter + 1e-6)


def encoder(a, g):
    xa, ya, za, wa, la, ha, ra = a.unbind(-1)
    xg, yg, zg, wg, lg, hg, rg = g.unbind(-1)
    diag = torch.sqrt(la ** 2 + wa ** 2)
    return torch.stack([(xg - xa) / diag, (yg - ya) / diag, ((zg + hg / 2) - (za + ha / 2)) / ha,
                        torch.log(wg / wa), torch.log(lg / la), torch.log(hg / ha), rg - ra], -1)


def cibles(A, taille_classe, b, c, nc):
    """A : ancres [N, 7] ; taille_classe : classe de chaque ancre [N].
    -> etiquettes [N, nc], valides [N] (pos ou neg), positifs [N], cibles de regression [N, 7], direction [N]."""
    N = A.shape[0]
    lab = torch.zeros((N, nc), device=A.device)
    valide = torch.ones(N, dtype=torch.bool, device=A.device)
    pos = torch.zeros(N, dtype=torch.bool, device=A.device)
    reg = torch.zeros((N, 7), device=A.device)
    dirs = torch.zeros(N, dtype=torch.long, device=A.device)
    bev_a = bev_aligne(A)
    for k in range(nc):
        rows = torch.nonzero(taille_classe == k).squeeze(1)
        g = b[c == k]
        if len(g) == 0:
            continue
        iou = iou_aligne(bev_aligne(g), bev_a[rows])            # [G, Nk]
        mx, arg = iou.max(0)
        neg_t, pos_t = SEUILS_IOU[k]
        p = mx >= pos_t
        valide[rows[(mx >= neg_t) & ~p]] = False                # zone grise : ignoree
        meilleur = iou.argmax(1)                                # chaque objet a au moins une ancre
        for j in range(len(g)):
            if iou[j, meilleur[j]] > 0.05:
                p[meilleur[j]] = True
                arg[meilleur[j]] = j
        r = rows[p]
        pos[r], valide[r] = True, True
        lab[r, k] = 1.0
        gt = g[arg[p]]
        reg[r] = encoder(A[r], gt)
        dirs[r] = (limite(gt[:, 6], 0, 2 * math.pi) / math.pi).long() % 2
    return lab, valide, pos, reg, dirs


def focal(logits, cible, alpha=0.25, gamma=2.0):
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, cible, reduction="none")
    pt = p * cible + (1 - p) * (1 - cible)
    return (ce * (1 - pt) ** gamma * (alpha * cible + (1 - alpha) * (1 - cible))).sum()


def smooth_l1(x, beta=1 / 9):
    x = x.abs()
    return torch.where(x < beta, 0.5 * x ** 2 / beta, x - 0.5 * beta).sum()


def perte(modele, sorties, lots, A, taille_classe):
    cls, regp, dirp = sorties
    nc = len(CLASSES)
    total, details = 0.0, np.zeros(3)
    for i, (b, c) in enumerate(lots):
        lab, valide, pos, reg, dirs = cibles(A, taille_classe, b, c, nc)
        lc = cls[i].permute(1, 2, 0).reshape(-1, nc).float()
        lr = regp[i].permute(1, 2, 0).reshape(-1, 7).float()
        ld = dirp[i].permute(1, 2, 0).reshape(-1, 2).float()
        n = max(int(pos.sum()), 1)
        l_cls = focal(lc[valide], lab[valide]) / n
        if pos.any():
            pr, tg = lr[pos], reg[pos]
            pr = torch.cat([pr[:, :6], torch.sin(pr[:, 6:]) * torch.cos(tg[:, 6:])], 1)
            tg = torch.cat([tg[:, :6], torch.cos(lr[pos][:, 6:]) * torch.sin(tg[:, 6:])], 1)
            l_reg = 2.0 * smooth_l1(pr - tg) / n
            l_dir = 0.2 * F.cross_entropy(ld[pos], dirs[pos], reduction="sum") / n
        else:
            l_reg = l_dir = lr.sum() * 0
        total = total + l_cls + l_reg + l_dir
        details += [float(l_cls), float(l_reg), float(l_dir)]
    return total / len(lots), details / len(lots)


# ---------------------------------------------------------------- evaluation (AP en vue de dessus)
def iou_tourne(a, b):
    inter = intersection(coins_bev(a), coins_bev(b))
    return inter / max(a[3] * a[4] + b[3] * b[4] - inter, 1e-9)


def evaluer(modele, trames, device, seuil=0.05):
    modele.eval()
    detections = {k: [] for k in range(len(CLASSES))}
    n_gt = np.zeros(len(CLASSES), int)
    with torch.no_grad():
        for idx, (pts, b, c) in enumerate(trames):
            cls, reg, dirs = modele([torch.from_numpy(pts).to(device)])
            pb, ps, pc = modele.boites(cls[0], reg[0], dirs[0], seuil_score=seuil)
            for k in range(len(CLASSES)):
                gts = b[c == k]
                n_gt[k] += len(gts)
                pris = np.zeros(len(gts), bool)
                for j in np.argsort(-ps):
                    if pc[j] != k:
                        continue
                    ious = [iou_tourne(pb[j], g) for g in gts]
                    m = int(np.argmax(ious)) if ious else -1
                    ok = m >= 0 and ious[m] >= IOU_AP[k] and not pris[m]
                    if ok:
                        pris[m] = True
                    detections[k].append((ps[j], ok))
    ap = []
    for k in range(len(CLASSES)):
        d = sorted(detections[k], key=lambda x: -x[0])
        tp = np.cumsum([x[1] for x in d]) if d else np.zeros(0)
        rappel = tp / max(n_gt[k], 1)
        precision = tp / np.arange(1, len(tp) + 1) if len(tp) else np.zeros(0)
        pts_r = np.linspace(0, 1, 41)[1:]                     # AP 40 points (comme KITTI)
        ap.append(np.mean([precision[rappel >= r].max() if (rappel >= r).any() else 0 for r in pts_r]))
    modele.train()
    return np.array(ap), n_gt


# ---------------------------------------------------------------- boucle
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dossiers", nargs="+")
    ap.add_argument("--epoques", type=int, default=80, help="maximum (arret anticipe avant)")
    ap.add_argument("--lot", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-3, help="taux d'apprentissage maximal (One-Cycle)")
    ap.add_argument("--patience", type=int, default=5, help="epoques sans amelioration avant l'arret")
    ap.add_argument("--montee", type=float, default=0.4, help="part de l'entrainement ou le taux monte")
    ap.add_argument("--sortie", default="~/pelle_ws/dataset/modeles/pointpillars_pelle.pth")
    ap.add_argument("--validation", type=float, default=0.2)
    ap.add_argument("--limite", type=int, default=0, help="test : nombre de trames max")
    args = ap.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    trames = charger(args.dossiers)
    if args.limite:
        trames = trames[::max(1, len(trames) // args.limite)][:args.limite]
    nv = int(len(trames) * args.validation)
    entr, val = trames[:-nv], trames[-nv:]
    comptes = np.bincount(np.concatenate([c for _, _, c in entr]), minlength=len(CLASSES))
    print(f"{len(trames)} trames (pelle a plat) : {len(entr)} entrainement, {len(val)} validation ; "
          f"boites d'entrainement : " + ", ".join(f"{n} {k}" for n, k in zip(comptes, CLASSES)))

    modele = PointPillars(CFG).to(device).train()
    H, W = CFG["output_shape"][0] // 2, CFG["output_shape"][1] // 2
    A = ancres(CFG, (H, W), device)
    R, S = len(CFG["rotations"]), len(CFG["sizes"])
    taille_classe = (torch.arange(A.shape[0], device=device) // R) % S
    # Optimiseur : AdamW + One-Cycle (recette de reference de PointPillars dans OpenPCDet / MMDetection3D) :
    #  - le taux monte de lr/10 a lr pendant "montee" de l'entrainement puis redescend tres bas (cosinus) ;
    #  - le momentum (beta1) varie en sens inverse (0.95 -> 0.85 -> 0.95) ;
    #  - weight decay "decouple" (AdamW) : regularisation propre, sans gener Adam.
    opt = torch.optim.AdamW(modele.parameters(), lr=args.lr, betas=(0.95, 0.99), weight_decay=0.01)
    pas = args.epoques * math.ceil(len(entr) / args.lot)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=pas, pct_start=args.montee,
                                                div_factor=10, base_momentum=0.85, max_momentum=0.95)
    # arret anticipe : compte seulement apres le pic du taux (avant, l'AP oscille naturellement)
    debut_patience = int(math.ceil(args.montee * args.epoques))
    attente, historique = 0, []
    scaler = torch.amp.GradScaler()
    sortie = os.path.expanduser(args.sortie)
    os.makedirs(os.path.dirname(sortie), exist_ok=True)
    meilleur = -1
    for ep in range(1, args.epoques + 1):
        t0 = time.time()
        ordre = rng.permutation(len(entr))
        cumul, n = np.zeros(3), 0
        for i in range(0, len(ordre), args.lot):
            lots_pts, lots_b = [], []
            for j in ordre[i:i + args.lot]:
                pts, b, c = entr[j]
                pts, b = augmenter(pts, b, rng)
                lots_pts.append(torch.from_numpy(pts).to(device))
                lots_b.append((torch.from_numpy(b).to(device), torch.from_numpy(c).to(device)))
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                sorties = modele(lots_pts)
            loss, det = perte(modele, sorties, lots_b, A, taille_classe)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(modele.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            cumul += det
            n += 1
        msg = (f"epoque {ep:3d}/{args.epoques}  perte cls {cumul[0] / n:.3f} boite {cumul[1] / n:.3f} "
               f"dir {cumul[2] / n:.3f}  ({time.time() - t0:.0f} s)")
        aps, n_gt = evaluer(modele, val, device)
        msg += f"  lr {sched.get_last_lr()[0]:.1e} | AP val : " + \
            ", ".join(f"{k} {100 * a:.1f}" for k, a in zip(CLASSES, aps)) + f" | moy {100 * aps.mean():.1f}"
        historique.append({"epoque": ep, "perte": (cumul / n).tolist(), "ap": aps.tolist()})
        if aps.mean() > meilleur:
            meilleur, attente = aps.mean(), 0
            torch.save({"cfg": CFG, "model_state_dict": modele.state_dict(), "epoque": ep,
                        "ap": dict(zip(CLASSES, aps.tolist()))}, sortie)
            msg += "  -> MEILLEUR, sauvegarde"
        elif ep > debut_patience:
            attente += 1
            msg += f"  (pas d'amelioration {attente}/{args.patience})"
        print(msg, flush=True)
        with open(sortie.replace(".pth", "_historique.json"), "w") as f:
            json.dump(historique, f, indent=1)
        if attente >= args.patience:
            print(f"arret anticipe : {args.patience} epoques sans amelioration", flush=True)
            break
    print(f"meilleur AP moyen {100 * meilleur:.1f} -> {sortie}")


if __name__ == "__main__":
    main()
