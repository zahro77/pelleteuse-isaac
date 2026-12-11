#!/usr/bin/env python3
"""
Entrainement du classifieur par forme (dataset/formes.npz de dataset_formes.py).

  Reseau   : MLP 10 -> 64 -> 64 -> 4 (autre, voiture, engin, personne), ReLU, dropout 0.1
  Pertes   : entropie croisee ponderee (poids = 1 / racine(frequence)) : "autre" est ~97 % des amas
  Optim.   : AdamW (lr 3e-3, wd 1e-3) + cosinus ; augmentation : bruit de 4 % sur les dimensions
  Validation : blocs de 25 trames consecutives (1 bloc sur 5) -> jamais une trame voisine d'une trame
               d'entrainement. Critere : F1 moyen sur les 4 classes. Meilleur modele sauve,
               arret si pas de progres pendant --patience epoques.

  python3 src/lidar/ia/entrainer_formes.py   -> dataset/modeles/classif_formes.npz (+ _rapport.txt)
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn


def f1_par_classe(conf):
    tp = np.diag(conf).astype(float)
    p = tp / np.maximum(conf.sum(0), 1)
    r = tp / np.maximum(conf.sum(1), 1)
    return 2 * p * r / np.maximum(p + r, 1e-9), p, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.expanduser("~/pelle_ws/dataset/formes.npz"))
    ap.add_argument("--sortie", default=os.path.expanduser("~/pelle_ws/dataset/modeles/classif_formes.npz"))
    ap.add_argument("--epoques", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--lot", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--puissance_poids", type=float, default=0.5, help="poids de classe = frequence^-p")
    a = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)

    d = np.load(a.dataset)
    X, Y, trame, classes = d["X"], d["Y"], d["trame"], [str(c) for c in d["classes"]]
    nc = len(classes)
    val = (trame // 25) % 5 == 2
    Xa, Ya, Xv, Yv = X[~val], Y[~val], X[val], Y[val]
    print(f"entrainement {len(Xa)} amas, validation {len(Xv)} : " +
          ", ".join(f"{c} {int((Ya == k).sum())}/{int((Yv == k).sum())}" for k, c in enumerate(classes)))

    moy, ect = Xa.mean(0), Xa.std(0) + 1e-6
    freq = np.bincount(Ya, minlength=nc) / len(Ya)
    poids = np.maximum(freq, 1e-4) ** -a.puissance_poids
    poids = torch.tensor(poids / poids.mean(), dtype=torch.float32)

    reseau = nn.Sequential(nn.Linear(X.shape[1], 64), nn.ReLU(), nn.Dropout(0.1),
                           nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, nc))
    opt = torch.optim.AdamW(reseau.parameters(), lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epoques)
    perte = nn.CrossEntropyLoss(weight=poids)
    norm = lambda x: torch.tensor((x - moy) / ect, dtype=torch.float32)
    xv = norm(Xv)

    meilleur, etat, ep_meilleur, conf_meilleure = -1, None, 0, None
    for ep in range(a.epoques):
        reseau.train()
        ordre = np.random.permutation(len(Xa))
        for i in range(0, len(ordre), a.lot):
            k = ordre[i:i + a.lot]
            x = Xa[k].copy()
            x[:, :4] *= 1 + 0.04 * np.random.randn(len(k), 1)        # meme facteur : forme gardee
            opt.zero_grad()
            l = perte(reseau(norm(x)), torch.tensor(Ya[k]))
            l.backward()
            opt.step()
        sched.step()
        reseau.eval()
        with torch.no_grad():
            pv = reseau(xv).argmax(1).numpy()
        conf = np.zeros((nc, nc), int)
        np.add.at(conf, (Yv, pv), 1)
        f1 = f1_par_classe(conf)[0].mean()
        if f1 > meilleur:
            meilleur, ep_meilleur, conf_meilleure = f1, ep, conf
            etat = {k: v.clone() for k, v in reseau.state_dict().items()}
        if ep % 10 == 0 or ep == ep_meilleur:
            print(f"epoque {ep:3d}  perte {l.item():.3f}  F1 val {100 * f1:.1f} %  (meilleur {100 * meilleur:.1f} % a {ep_meilleur})")
        if ep - ep_meilleur >= a.patience:
            print(f"arret : pas de progres depuis {a.patience} epoques")
            break

    reseau.load_state_dict(etat)
    lin = [m for m in reseau if isinstance(m, nn.Linear)]
    os.makedirs(os.path.dirname(a.sortie), exist_ok=True)
    np.savez(a.sortie, classes=np.array(classes), moyenne=moy.astype(np.float32), ecart=ect.astype(np.float32),
             n_couches=len(lin), **{f"W{i}": m.weight.detach().numpy() for i, m in enumerate(lin)},
             **{f"b{i}": m.bias.detach().numpy() for i, m in enumerate(lin)})

    f1, p, r = f1_par_classe(conf_meilleure)
    lignes = [f"meilleur modele : epoque {ep_meilleur}, F1 moyen validation {100 * meilleur:.1f} %", "",
              f"{'classe':9s} {'precision':>9s} {'rappel':>7s} {'F1':>6s}"]
    lignes += [f"{c:9s} {100 * p[k]:8.1f}% {100 * r[k]:6.1f}% {100 * f1[k]:5.1f}%" for k, c in enumerate(classes)]
    lignes += ["", "matrice de confusion (ligne = verite, colonne = prediction) : " + " ".join(classes)]
    lignes += [f"{c:9s} " + " ".join(f"{v:6d}" for v in conf_meilleure[k]) for k, c in enumerate(classes)]
    rapport = "\n".join(lignes)
    open(a.sortie.replace(".npz", "_rapport.txt"), "w").write(rapport + "\n")
    print("\n" + rapport + f"\n\n-> {a.sortie}")


if __name__ == "__main__":
    main()
