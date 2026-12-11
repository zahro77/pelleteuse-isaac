"""
PointPillars (KITTI : Pedestrian, Cyclist, Car) en PyTorch PUR, pour l'inference.

Reproduction fidele du modele torch d'Open3D-ML (ml3d/torch/models/point_pillars.py, lui-meme
derive de MMDetection3D, licence Apache 2.0) : memes couches, memes noms -> les poids officiels
  pointpillars_kitti_202012221652utc.pth  (KITTI BEV / 3D AP "moderate" : 61.2 / 52.8)
se chargent tels quels (load_state_dict strict).

Pourquoi pas Open3D-ML directement : ses operateurs compiles (voxelisation, NMS) sont lies a une
version precise de torch qui ne supporte pas les GPU recents (RTX 50xx, sm_120). Ici, voxelisation
et NMS sont ecrits en torch / numpy : n'importe quelle version recente de torch convient.

Convention des boites en sortie (repere "KITTI velodyne" : x avant, y gauche, z haut,
capteur a 1.73 m au-dessus du sol) : [x, y, z_bas, w, l, h, r]
  - (x, y) centre, z_bas = bas de la boite ;
  - l = longueur, le long de (sin r, cos r) ; w = largeur, le long de (cos r, -sin r) ;
    => cap de la longueur dans le plan = pi/2 - r.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CLASSES = ["Pedestrian", "Cyclist", "Car"]

CONFIG_KITTI = dict(
    classes=CLASSES,
    dir_limit_offset=1,          # comportement Open3D-ML (poids KITTI)
    point_cloud_range=[0, -39.68, -3, 69.12, 39.68, 1],
    voxel_size=[0.16, 0.16, 4],
    max_num_points=32,
    max_voxels=40000,
    output_shape=[496, 432],
    ranges=[[0, -39.68, -0.6, 70.4, 39.68, -0.6],
            [0, -39.68, -0.6, 70.4, 39.68, -0.6],
            [0, -39.68, -1.78, 70.4, 39.68, -1.78]],
    sizes=[[0.6, 0.8, 1.73], [0.6, 1.76, 1.73], [1.6, 3.9, 1.56]],
    rotations=[0, 1.57],
    nms_pre=100,
)


# ---------------------------------------------------------------- voxelisation (piliers)
def voxeliser(points, cfg):
    """points (N, 4) [x, y, z, intensite] -> piliers (P, M, 4), nb points (P,), coords (P, 3) [z, y, x].
    Equivalent a open3d.ml.torch.ops.voxelize : points dans [min, max), au plus M points par pilier."""
    pmin = torch.tensor(cfg["point_cloud_range"][:3], device=points.device)
    pmax = torch.tensor(cfg["point_cloud_range"][3:], device=points.device)
    vs = torch.tensor(cfg["voxel_size"], device=points.device)
    M = cfg["max_num_points"]
    dedans = ((points[:, :3] >= pmin) & (points[:, :3] < pmax)).all(1)
    points = points[dedans]
    grille = ((pmax - pmin) / vs).long()                      # 432, 496, 1
    ijk = ((points[:, :3] - pmin) / vs).long()
    ok = (ijk[:, 0] < grille[0]) & (ijk[:, 1] < grille[1])
    points, ijk = points[ok], ijk[ok]
    if len(points) == 0:
        return points.new_zeros((0, M, 4)), points.new_zeros((0,), dtype=torch.long), \
            points.new_zeros((0, 3), dtype=torch.long)
    cle = ijk[:, 1] * grille[0] + ijk[:, 0]                   # numero de pilier (y, x)
    ordre = torch.argsort(cle, stable=True)
    cle, points, ijk = cle[ordre], points[ordre], ijk[ordre]
    uniq, inverse, comptes = torch.unique_consecutive(cle, return_inverse=True, return_counts=True)
    if len(uniq) > cfg["max_voxels"]:
        garde = inverse < cfg["max_voxels"]
        points, ijk, inverse = points[garde], ijk[garde], inverse[garde]
        uniq, comptes = uniq[:cfg["max_voxels"]], comptes[:cfg["max_voxels"]]
    debut = torch.cumsum(comptes, 0) - comptes
    rang = torch.arange(len(points), device=points.device) - debut[inverse]
    garde = rang < M
    piliers = points.new_zeros((len(uniq), M, points.shape[1]))
    piliers[inverse[garde], rang[garde]] = points[garde]
    nb = torch.clamp(comptes, max=M)
    premier = ijk[debut]
    coords = torch.stack([premier[:, 2], premier[:, 1], premier[:, 0]], 1)   # z, y, x
    return piliers, nb, coords


# ---------------------------------------------------------------- reseau (noms = Open3D-ML)
class PFNLayer(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.norm = nn.BatchNorm1d(out_channels, eps=1e-3, momentum=0.01)
        self.linear = nn.Linear(in_channels, out_channels, bias=False)

    def forward(self, x):
        x = self.linear(x)
        x = self.norm(x.permute(0, 2, 1).contiguous()).permute(0, 2, 1).contiguous()
        return torch.max(F.relu(x), dim=1, keepdim=True)[0]


class PillarFeatureNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.pfn_layers = nn.ModuleList([PFNLayer(4 + 5, 64)])
        self.vx, self.vy = cfg["voxel_size"][:2]
        self.x_offset = self.vx / 2 + cfg["point_cloud_range"][0]
        self.y_offset = self.vy / 2 + cfg["point_cloud_range"][1]

    def forward(self, features, num_points, coors):
        moy = features[:, :, :3].sum(1, keepdim=True) / num_points.type_as(features).view(-1, 1, 1)
        f_cluster = features[:, :, :3] - moy
        f_center = features[:, :, :2].clone()
        f_center[:, :, 0] -= coors[:, 3].type_as(features).unsqueeze(1) * self.vx + self.x_offset
        f_center[:, :, 1] -= coors[:, 2].type_as(features).unsqueeze(1) * self.vy + self.y_offset
        features = torch.cat([features, f_cluster, f_center], -1)
        masque = torch.arange(features.shape[1], device=features.device).view(1, -1) < num_points.view(-1, 1)
        features = features * masque.unsqueeze(-1).type_as(features)
        for pfn in self.pfn_layers:
            features = pfn(features)
        return features.squeeze(1)


class SECOND(nn.Module):
    def __init__(self, in_channels=64, out_channels=(64, 128, 256), layer_nums=(3, 5, 5), strides=(2, 2, 2)):
        super().__init__()
        entrees = [in_channels, *out_channels[:-1]]
        blocs = []
        for i, n in enumerate(layer_nums):
            b = [nn.Conv2d(entrees[i], out_channels[i], 3, bias=False, stride=strides[i], padding=1),
                 nn.BatchNorm2d(out_channels[i], eps=1e-3, momentum=0.01), nn.ReLU(inplace=True)]
            for _ in range(n):
                b += [nn.Conv2d(out_channels[i], out_channels[i], 3, bias=False, padding=1),
                      nn.BatchNorm2d(out_channels[i], eps=1e-3, momentum=0.01), nn.ReLU(inplace=True)]
            blocs.append(nn.Sequential(*b))
        self.blocks = nn.ModuleList(blocs)

    def forward(self, x):
        sorties = []
        for b in self.blocks:
            x = b(x)
            sorties.append(x)
        return sorties


class SECONDFPN(nn.Module):
    def __init__(self, in_channels=(64, 128, 256), out_channels=(128, 128, 128), strides=(1, 2, 4)):
        super().__init__()
        self.deblocks = nn.ModuleList([
            nn.Sequential(nn.ConvTranspose2d(in_channels[i], out_channels[i], strides[i], stride=strides[i], bias=False),
                          nn.BatchNorm2d(out_channels[i], eps=1e-3, momentum=0.01), nn.ReLU(inplace=True))
            for i in range(len(in_channels))])

    def forward(self, x):
        return torch.cat([d(x[i]) for i, d in enumerate(self.deblocks)], 1)


class Anchor3DHead(nn.Module):
    def __init__(self, num_classes=3, num_anchors=6, feat_channels=384):
        super().__init__()
        self.conv_cls = nn.Conv2d(feat_channels, num_anchors * num_classes, 1)
        self.conv_reg = nn.Conv2d(feat_channels, num_anchors * 7, 1)
        self.conv_dir_cls = nn.Conv2d(feat_channels, num_anchors * 2, 1)
        # initialisation (utile seulement pour un entrainement depuis zero) : score de depart 1 %
        nn.init.normal_(self.conv_cls.weight, std=0.01)
        nn.init.constant_(self.conv_cls.bias, -float(np.log(99)))
        nn.init.normal_(self.conv_reg.weight, std=0.01)
        nn.init.zeros_(self.conv_reg.bias)

    def forward(self, x):
        return self.conv_cls(x), self.conv_reg(x), self.conv_dir_cls(x)


def ancres(cfg, taille, device):
    """Ancres [H*W*3*2, 7] dans l'ordre (y, x, taille, rotation), comme Anchor3DRangeGenerator."""
    H, W = taille
    res = []
    for r, s in zip(cfg["ranges"], cfg["sizes"]):
        z = torch.linspace(r[2], r[5], 1, device=device)
        y = torch.linspace(r[1], r[4], H, device=device)
        x = torch.linspace(r[0], r[3], W, device=device)
        rot = torch.tensor(cfg["rotations"], device=device, dtype=torch.float32)
        gx, gy, gz, gr = torch.meshgrid(x, y, z, rot, indexing="ij")        # [W, H, 1, R]
        s = torch.tensor(s, device=device).view(1, 1, 1, 1, 3).expand(W, H, 1, len(cfg["rotations"]), 3)
        a = torch.cat([gx[..., None], gy[..., None], gz[..., None], s, gr[..., None]], -1)  # [W,H,1,R,7]
        res.append(a.permute(2, 1, 0, 3, 4).unsqueeze(3))                   # [1,H,W,1,R,7]
    return torch.cat(res, 3).reshape(-1, 7)


def decoder(a, d):
    xa, ya, za, wa, la, ha, ra = a.unbind(-1)
    xt, yt, zt, wt, lt, ht, rt = d.unbind(-1)
    za = za + ha / 2
    diag = torch.sqrt(la ** 2 + wa ** 2)
    hg = torch.exp(ht) * ha
    return torch.stack([xt * diag + xa, yt * diag + ya, zt * ha + za - hg / 2,
                        torch.exp(wt) * wa, torch.exp(lt) * la, hg, rt + ra], -1)


# ---------------------------------------------------------------- NMS sur boites tournees (BEV)
def coins_bev(b):
    """Coins (4, 2) de l'empreinte d'une boite [x, y, z, w, l, h, r]."""
    x, y, w, l, r = b[0], b[1], b[3], b[4], b[6]
    u = np.array([np.cos(r), -np.sin(r)]) * w / 2      # axe largeur
    v = np.array([np.sin(r), np.cos(r)]) * l / 2       # axe longueur
    c = np.array([x, y])
    return np.array([c + u + v, c - u + v, c - u - v, c + u - v])


def aire(p):
    return 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))


def intersection(p, q):
    """Aire de l'intersection de deux polygones convexes (Sutherland-Hodgman)."""
    def cote(a, b, pt):
        return (b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0])
    if cote(p[0], p[1], p[2]) < 0:
        p = p[::-1]
    if cote(q[0], q[1], q[2]) < 0:
        q = q[::-1]
    sortie = list(p)
    for i in range(len(q)):
        a, b = q[i], q[(i + 1) % len(q)]
        entree, sortie = sortie, []
        for j in range(len(entree)):
            c, d = entree[j], entree[(j + 1) % len(entree)]
            sc, sd = cote(a, b, c), cote(a, b, d)
            if sc >= 0:
                sortie.append(c)
            if sc * sd < 0:
                t = sc / (sc - sd)
                sortie.append(c + t * (d - c))
        if not sortie:
            return 0.0
    return aire(np.array(sortie)) if len(sortie) >= 3 else 0.0


def nms_bev(boites, scores, seuil):
    ordre = np.argsort(-scores)
    coins = [coins_bev(b) for b in boites]
    aires = boites[:, 3] * boites[:, 4]
    garde = []
    for i in ordre:
        ok = True
        for j in garde:
            inter = intersection(coins[i], coins[j])
            if inter / max(aires[i] + aires[j] - inter, 1e-9) > seuil:
                ok = False
                break
        if ok:
            garde.append(i)
    return np.array(garde, dtype=int)


# ---------------------------------------------------------------- modele complet
class PointPillars(nn.Module):
    def __init__(self, cfg=CONFIG_KITTI):
        super().__init__()
        self.cfg = cfg
        self.voxel_encoder = PillarFeatureNet(cfg)
        self.backbone = SECOND()
        self.neck = SECONDFPN()
        self.classes = list(cfg.get("classes", CLASSES))
        self.bbox_head = Anchor3DHead(len(self.classes), len(cfg["sizes"]) * len(cfg["rotations"]))
        self._ancres = None

    def charger(self, chemin):
        etat = torch.load(chemin, map_location="cpu", weights_only=False)
        etat = etat.get("model_state_dict", etat)
        self.load_state_dict(etat, strict=True)
        return self

    @staticmethod
    def depuis_fichier(chemin):
        """Poids KITTI d'Open3D-ML, ou modele entraine ici (le fichier contient alors sa config "cfg")."""
        etat = torch.load(chemin, map_location="cpu", weights_only=False)
        m = PointPillars(etat.get("cfg", CONFIG_KITTI))
        m.load_state_dict(etat.get("model_state_dict", etat), strict=True)
        return m

    def forward(self, nuages):
        """nuages : liste de tenseurs (N_i, 4) -> sorties brutes du reseau (cls, reg, dir) [B, C, H, W]."""
        ny, nx = self.cfg["output_shape"]
        cartes = []
        for pts in nuages:
            piliers, nb, coords = voxeliser(pts, self.cfg)
            canvas = pts.new_zeros((64, ny * nx))
            if len(piliers):
                f = self.voxel_encoder(piliers, nb, F.pad(coords, (1, 0)))
                canvas[:, coords[:, 1] * nx + coords[:, 2]] = f.t().to(canvas.dtype)
            cartes.append(canvas.view(64, ny, nx))
        x = self.neck(self.backbone(torch.stack(cartes)))
        return self.bbox_head(x)

    @torch.no_grad()
    def boites(self, cls, reg, dirs, seuil_score=0.3, seuil_nms=0.01):
        """Sorties d'UNE image du lot (C, H, W) -> boites (K, 7), scores (K,), classes (K,) en numpy."""
        H, W = cls.shape[-2:]
        na = len(self.cfg["sizes"]) * len(self.cfg["rotations"])
        if self._ancres is None or self._ancres.shape[0] != H * W * na or self._ancres.device != cls.device:
            self._ancres = ancres(self.cfg, (H, W), cls.device)
        a = self._ancres
        nc = len(self.classes)
        scores = cls.permute(1, 2, 0).reshape(-1, nc).sigmoid()
        reg = reg.permute(1, 2, 0).reshape(-1, 7)
        dir_sc = dirs.permute(1, 2, 0).reshape(-1, 2).argmax(-1)
        if scores.shape[0] > self.cfg["nms_pre"]:
            _, top = scores.max(1)[0].topk(self.cfg["nms_pre"])
            a, reg, scores, dir_sc = a[top], reg[top], scores[top], dir_sc[top]
        b = decoder(a, reg)
        # orientation : periode pi + bit de direction (comme Anchor3DHead.get_bboxes_single)
        r = b[:, 6]
        r = r - torch.floor(r / np.pi + self.cfg.get("dir_limit_offset", 1)) * np.pi
        b[:, 6] = r + np.pi * dir_sc.to(b.dtype)
        b, scores = b.cpu().numpy(), scores.cpu().numpy()
        res_b, res_s, res_c = [], [], []
        for c in range(nc):
            m = scores[:, c] > seuil_score
            if not m.any():
                continue
            idx = np.nonzero(m)[0]
            k = idx[nms_bev(b[idx], scores[idx, c], seuil_nms)]
            res_b.append(b[k]), res_s.append(scores[k, c]), res_c.append(np.full(len(k), c))
        if not res_b:
            return np.zeros((0, 7)), np.zeros(0), np.zeros(0, int)
        return np.concatenate(res_b), np.concatenate(res_s), np.concatenate(res_c)
