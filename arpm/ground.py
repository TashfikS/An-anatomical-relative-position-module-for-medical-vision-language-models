"""ARPM v2 grounding branch: dense, query-conditioned occupancy maps from frozen vision-encoder patch features.

features : {layer: (B, G, G, C)} from arpm.vitfeat.vit_grid (G = 32 for Qwen2.5-VL at 448 px)
queries  : (K, d) or (B, K, d) query embeddings (Stage A: one learned embedding per structure class)
output   : occupancy logits (B, K, G, G)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.c = nn.Conv2d(d, d, 3, padding=1)
        self.n = nn.GroupNorm(16, d)

    def forward(self, x):
        return x + F.gelu(self.n(self.c(x)))


class GroundHead(nn.Module):
    def __init__(self, c_in, n_layers, d=256, grid=32, depth=4, n_classes=None):
        super().__init__()
        self.proj = nn.ModuleList([nn.Sequential(nn.LayerNorm(c_in), nn.Linear(c_in, d)) for _ in range(n_layers)])
        self.pos = nn.Parameter(torch.zeros(1, d, grid, grid))
        self.trunk = nn.Sequential(*[ConvBlock(d) for _ in range(depth)])
        self.film = nn.Linear(d, 2 * d)
        self.out = nn.Conv2d(d, d, 1)
        self.bias = nn.Parameter(torch.tensor(-2.0))
        self.cls = nn.Parameter(torch.randn(n_classes, d) * 0.02) if n_classes else None
        self.grid = grid

    def encode(self, feats):
        x = sum(p(f.float()) for p, f in zip(self.proj, feats))        # (B, G, G, d)
        x = x.permute(0, 3, 1, 2) + self.pos
        return self.out(self.trunk(x))                                    # (B, d, G, G)

    def forward(self, feats, queries=None):
        z = self.encode(feats)
        q = self.cls if queries is None else queries
        if q.dim() == 2:
            q = q.unsqueeze(0).expand(z.shape[0], -1, -1)                # (B, K, d)
        return torch.einsum("bdhw,bkd->bkhw", z, q) / z.shape[1] ** 0.5 + self.bias


def centroids(prob, mode="thresh", thr=0.5):
    """prob (B, K, G, G) -> (B, K, 2) normalized (x, y) in [0, 1]; soft / thresholded (argmax fallback) / argmax."""
    B, K, G, _ = prob.shape
    ys, xs = torch.meshgrid(torch.arange(G, device=prob.device), torch.arange(G, device=prob.device), indexing="ij")
    XY = torch.stack([(xs.flatten() + .5) / G, (ys.flatten() + .5) / G], -1).float()   # (G*G, 2)
    w = prob.flatten(2).float()
    am = F.one_hot(w.argmax(-1), G * G).float()
    if mode == "argmax":
        w = am
    elif mode == "thresh":
        wt = w * (w > thr).float()
        w = torch.where(wt.sum(-1, keepdim=True) == 0, am, wt)
    return (w @ XY) / (w.sum(-1, keepdim=True) + 1e-6)


def occupancy_all(lab, lut, K, grid=32, mid=128):
    """lab (B, S, S) uint8 label ids -> (B, K, grid, grid) area fractions. lut: (256,) long, id -> class index or -1."""
    x = F.interpolate(lab[:, None].float(), size=(mid, mid), mode="nearest")[:, 0].long()
    idx = lut[x]                                                          # (B, mid, mid), -1 = background/unknown
    oh = F.one_hot(idx.clamp_min(0), K).float() * (idx >= 0).float()[..., None]
    return F.adaptive_avg_pool2d(oh.permute(0, 3, 1, 2), grid)


def ground_loss(logits, occ, pos_weight=3.0):
    bce = F.binary_cross_entropy_with_logits(logits, occ, pos_weight=torch.tensor(pos_weight, device=logits.device))
    p = torch.sigmoid(logits).flatten(2); t = occ.flatten(2)
    present = t.sum(-1) > 0
    dice = 1 - (2 * (p * t).sum(-1) + 1) / (p.sum(-1) + t.sum(-1) + 1)
    return bce + (dice[present].mean() if present.any() else 0 * bce), dict(bce=float(bce), dice=float(dice[present].mean()) if present.any() else 0.0)
