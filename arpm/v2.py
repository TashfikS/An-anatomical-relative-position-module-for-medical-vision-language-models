"""ARPM v2: parse -> ground -> reason -> fuse, with the VLM frozen (protocol Part II).

Inputs per item (one frozen forward over [image, question]):
  Q (B, T, D), qmask    LLM hidden states of the question tokens at layer lq   (parser input)
  feats [(B, G, G, C)]  frozen vision-encoder patch features, G = 32       (grounding input)
  zs_logit (B,)         the frozen VLM's own answer log-odds, log P(yes)/P(no) over the format's answer tokens
Pipeline:
  parser    4 learned slots (subject, object, relation, orientation) cross-attend over Q
            -> p(subject class), p(object class) over the K structure classes, p(relation) over 10 relations + presence,
               p(g) over the 8 declared display transforms
  ground    GroundHead -> occupancy P (B, K, G, G) for ALL classes; smooth-thresholded centroids C (B, K, 2),
            presence pi (B, K) = max occupancy
  reason    cA = p_a . C, cB = p_b . C, delta = cA - cB (display frame)
            image relations   : s_r = sign_r * delta[axis_r]
            patient relations : s_r = sign_r * (sum_g p(g) R(g)^-1 delta)[axis_r]    (exact D4 action)
            module logit  m = kappa * sum_{r relational} p(r) s_r / sum p(r)   (+ presence branch alpha (pi_a - tau))
  fuse      final logit = w . [zs_logit, m, |m| z, conf, 1]  (learned 5-parameter late fusion; the frozen VLM keeps the
            last word only when the module abstains or is unsure)
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .qa import IMG_REL, PAT_REL, R as R_np, inverse as inv_np
from .ground import GroundHead

RELS = list(IMG_REL) + list(PAT_REL) + ["presence"]
RELS_GATE = RELS + ["none"]                 # "none": not a spatial/presence question -> module abstains
REL_IDX = {r: i for i, r in enumerate(RELS_GATE)}


def _rel_tables(rels):
    ax = torch.tensor([IMG_REL.get(r, PAT_REL.get(r, (0, 0)))[0] for r in rels])
    sg = torch.tensor([float(IMG_REL.get(r, PAT_REL.get(r, (0, 0)))[1]) for r in rels])
    is_pat = torch.tensor([r in PAT_REL for r in rels])
    is_rel = torch.tensor([r in IMG_REL or r in PAT_REL for r in rels])
    return ax, sg, is_pat, is_rel


def smooth_centroids(P, xy, t=0.5, k=20.0):
    """P (B, K, N) occupancy probs; weights P * sigmoid(k (P - t)), with a small soft term so empty maps fall back to
    the soft centroid. Returns (B, K, 2)."""
    w = P * torch.sigmoid(k * (P - t)) + 1e-3 * P
    return (w @ xy) / (w.sum(-1, keepdim=True) + 1e-6)


class ARPM2(nn.Module):
    def __init__(self, D, c_in, n_layers, K, d=512, heads=8, reader_layers=2, grid=32, gd=256, gdepth=4, gate=False):
        super().__init__()
        self.K, self.G, self.gate = K, grid, gate
        self.rels = RELS_GATE if gate else RELS
        self.qproj = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d))
        self.slots = nn.Parameter(torch.randn(4, d) * 0.02)
        layer = nn.TransformerDecoderLayer(d, heads, 4 * d, batch_first=True, norm_first=True, dropout=0.0)
        self.reader = nn.TransformerDecoder(layer, reader_layers)
        self.ent = nn.Linear(d, K)
        self.rel = nn.Linear(d, len(self.rels))
        self.ori = nn.Linear(d, 8)
        self.ground = GroundHead(c_in, n_layers, d=gd, grid=grid, depth=gdepth, n_classes=K)
        self.log_kappa = nn.Parameter(torch.tensor(float(np.log(30.0))))
        self.alpha = nn.Parameter(torch.tensor(10.0)); self.tau = nn.Parameter(torch.tensor(0.5))
        self.fuse = nn.Linear(4, 1)
        with torch.no_grad():                               # start as "module verdict, VLM as weak prior"
            self.fuse.weight.copy_(torch.tensor([[0.2, 1.0, 0.0, 0.0]])); self.fuse.bias.zero_()
        ys, xs = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
        self.register_buffer("xy", torch.stack([(xs.flatten() + .5) / grid, (ys.flatten() + .5) / grid], -1).float())
        self.register_buffer("Rinv", torch.tensor(np.stack([R_np(inv_np(g)) for g in range(8)]), dtype=torch.float32))
        ax, sg, is_pat, is_rel = _rel_tables(self.rels)
        for n, v in dict(r_ax=ax, r_sg=sg, r_pat=is_pat, r_rel=is_rel).items():
            self.register_buffer(n, v)

    def parse(self, Q, qmask):
        q = self.qproj(Q.float())
        s = self.reader(self.slots.unsqueeze(0).expand(Q.shape[0], -1, -1), q, memory_key_padding_mask=~qmask.bool())
        return dict(ent_a=self.ent(s[:, 0]), ent_b=self.ent(s[:, 1]), rel=self.rel(s[:, 2]), ori=self.ori(s[:, 3]))

    def forward(self, Q, qmask, feats, zs_logit, gt=None):
        """gt (optional, for oracle analyses): dict with any of a, b (class idx), rel (idx), g (int) as LongTensors."""
        p = self.parse(Q, qmask)
        pa, pb = p["ent_a"].softmax(-1), p["ent_b"].softmax(-1)
        pr, pg = p["rel"].softmax(-1), p["ori"].softmax(-1)
        if gt is not None:
            if "a" in gt: pa = F.one_hot(gt["a"], self.K).float()
            if "b" in gt: pb = F.one_hot(gt["b"], self.K).float()
            if "rel" in gt: pr = F.one_hot(gt["rel"], len(self.rels)).float()
            if "g" in gt: pg = F.one_hot(gt["g"], 8).float()
        gl = self.ground(feats)                                         # (B, K, G, G)
        P = torch.sigmoid(gl.float()).flatten(2)
        C = smooth_centroids(P, self.xy)                                # (B, K, 2)
        pi = P.max(-1).values                                           # (B, K)
        cA, cB = torch.einsum("bk,bkc->bc", pa, C), torch.einsum("bk,bkc->bc", pb, C)
        delta = cA - cB
        d_pat = torch.einsum("bg,gij,bj->bi", pg, self.Rinv, delta)
        d_r = torch.where(self.r_pat.view(1, -1, 1), d_pat.unsqueeze(1), delta.unsqueeze(1))      # (B, R, 2)
        s_r = self.r_sg * torch.gather(d_r, 2, self.r_ax.view(1, -1, 1).expand(d_r.shape[0], -1, 1)).squeeze(-1)
        w_rel = pr * self.r_rel.float()
        kappa = self.log_kappa.exp()
        m_rel = kappa * (w_rel * s_r).sum(-1) / w_rel.sum(-1).clamp_min(1e-6)
        pres_a = (pa * pi).sum(-1)
        m_pres = self.alpha * (pres_a - self.tau)
        p_presence = pr[:, REL_IDX["presence"]]
        m = (1 - p_presence) * m_rel + p_presence * m_pres
        conf = torch.minimum((pa * pi).sum(-1), (pb * pi).sum(-1))                     # grounding presence of both
        x = torch.stack([zs_logit.float(), m, m * conf, conf], -1)
        final = self.fuse(x).squeeze(-1)
        p_none = pr[:, REL_IDX["none"]] if self.gate else torch.zeros_like(final)
        final = p_none * zs_logit.float() + (1 - p_none) * final          # abstain -> frozen VLM answer unchanged
        return dict(final=final, p_none=p_none, m=m, ground_logits=gl, C=C, pi=pi, cA=cA, cB=cB, p_rel=pr, p_g=pg,
                    ent_a=p["ent_a"], ent_b=p["ent_b"], rel_logits=p["rel"], ori_logits=p["ori"], conf=conf)


def v2_losses(o, occ, a_idx, b_idx, rel_idx, g_idx, label, w=None):
    """occ (B, K, G, G) area-fraction targets for all classes; label (B,) {0, 1}."""
    from .ground import ground_loss
    w = w or {}
    lg, gparts = ground_loss(o["ground_logits"].float(), occ)
    y = label.float()
    l_final = F.binary_cross_entropy_with_logits(o["final"], y)
    l_mod = F.binary_cross_entropy_with_logits(o["m"], y)
    l_ent = F.cross_entropy(o["ent_a"].float(), a_idx, ignore_index=-100) + F.cross_entropy(o["ent_b"].float(), b_idx, ignore_index=-100)
    l_rel = F.cross_entropy(o["rel_logits"].float(), rel_idx)
    l_ori = F.cross_entropy(o["ori_logits"].float(), g_idx, ignore_index=-100)
    loss = (l_final + w.get("mod", 1.0) * l_mod + w.get("ground", 1.0) * lg
            + w.get("parse", 0.5) * (l_ent + l_rel + l_ori))
    parts = dict(final=float(l_final), mod=float(l_mod), ground=float(lg), dice=gparts["dice"], ent=float(l_ent),
                 rel=float(l_rel), ori=float(l_ori))
    return loss, parts
