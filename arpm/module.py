"""ARPM: Anatomical Relative-Position Module for a frozen VLM.

Inputs (all from one no-grad forward of the frozen VLM over [image, question]):
  V  (B, N=G*G, D)  hidden states at the image-token positions of LLM layer lv (raster order)
  Q  (B, T, D)      hidden states of the question tokens at LLM layer lq, with mask qmask (B, T)
Pipeline:
  slot reader      3 learned queries (subject, object, frame) cross-attend over Q        -> s_A, s_B, s_F
  grounding head   bilinear(V, s_e) + 3x3 conv refinement on the token grid             -> occupancy o_e (B, N)
  geometry         occupancy-weighted centroid c_e, spread, presence; delta = c_A - c_B (display frame)
  frame operator   p(frame | s_F) over {image, patient, none}; p(g | s_F) over D4;
                   delta_patient = sum_g p(g) R(g)^-1 delta   (exact group action, no learned weights)
  evidence tokens  Fourier/sign features of the frame-mapped geometry -> n_ev tokens in LLM embedding space,
                   scaled to the embedding RMS and gated; appended after the question.
Variants (cfg.variant): 'arpm' | 'mlp_frame' (learned frame map) | 'implicit' (no explicit geometry) |
                        'oracle' (GT centroids) | 'random' (geometry shuffled across the batch)
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn

from .qa import R as R_np, inverse as inv_np


def d4_inverse_mats():
    return torch.tensor(np.stack([R_np(inv_np(g)) for g in range(8)]), dtype=torch.float32)


class ARPM(nn.Module):
    def __init__(self, D, d=512, n_ev=4, grid=16, heads=8, reader_layers=2, variant="arpm", emb_rms=1.0,
                 gate_init=0.1, n_freq=6):
        super().__init__()
        self.D, self.d, self.n_ev, self.G, self.variant = D, d, n_ev, grid, variant
        self.vproj = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d))
        self.qproj = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d))
        self.pos = nn.Parameter(torch.randn(grid * grid, d) * 0.02)
        self.slots = nn.Parameter(torch.randn(3, d) * 0.02)
        layer = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.reader = nn.TransformerDecoder(layer, reader_layers)
        dz = 256
        self.gv, self.gs, self.gb = nn.Linear(d, dz), nn.Linear(d, dz), nn.Linear(d, dz)
        self.gconv = nn.Sequential(nn.Conv2d(dz, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, 64, 3, padding=1), nn.GELU(),
                                   nn.Conv2d(64, 1, 3, padding=1))
        self.frame_head = nn.Linear(d, 3)   # image / patient / none
        self.g_head = nn.Linear(d, 8)
        self.register_buffer("Rinv", d4_inverse_mats(), persistent=False)
        ys, xs = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
        xy = torch.stack([(xs.flatten() + 0.5) / grid, (ys.flatten() + 0.5) / grid], -1)
        self.register_buffer("xy", xy, persistent=False)
        self.register_buffer("freqs", 2.0 ** torch.arange(n_freq) * math.pi, persistent=False)
        if variant == "mlp_frame":
            self.frame_mlp = nn.Sequential(nn.Linear(2 + d, 256), nn.GELU(), nn.Linear(256, 2))
        fdim = 8 + 4 * n_freq + 4 + 4 + 1   # see _features
        if variant == "implicit":
            self.imp = nn.Sequential(nn.LayerNorm(3 * d), nn.Linear(3 * d, d), nn.GELU())
            in_dim = d
        else:
            in_dim = fdim
        self.ev = nn.Sequential(nn.Linear(in_dim, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, n_ev * D))
        self.ev_norm = nn.LayerNorm(D, elementwise_affine=False)
        self.ev_pos = nn.Parameter(torch.randn(n_ev, D) * 0.02)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        self.emb_rms = float(emb_rms)

    # ------------------------------------------------------------------ parts
    def read_slots(self, Q, qmask):
        q = self.qproj(Q.float())
        sl = self.slots.unsqueeze(0).expand(Q.shape[0], -1, -1)
        return self.reader(sl, q, memory_key_padding_mask=~qmask.bool())

    def ground(self, V, s):
        """V (B,N,d) projected visual tokens, s (B,2,d) entity slots -> logits (B,2,N)."""
        B, N, _ = V.shape
        z = Fnn.gelu(self.gv(V).unsqueeze(1) * self.gs(s).unsqueeze(2) + self.gb(V).unsqueeze(1))  # (B,2,N,dz)
        z = z.reshape(B * 2, self.G, self.G, -1).permute(0, 3, 1, 2)
        return self.gconv(z).reshape(B, 2, N)

    def geometry(self, logits):
        o = torch.sigmoid(logits.float())                     # (B,2,N)
        m = o.sum(-1, keepdim=True) + 1e-4
        c = (o.unsqueeze(-1) * self.xy).sum(2) / m             # (B,2,2) display coords in [0,1]
        var = (o * ((self.xy.unsqueeze(0).unsqueeze(0) - c.unsqueeze(2)) ** 2).sum(-1)).sum(-1, keepdim=True) / m
        pres = o.max(-1).values                                 # (B,2)
        return c, var.squeeze(-1).sqrt(), pres

    def _fourier(self, x):
        a = x.unsqueeze(-1) * self.freqs
        return torch.cat([torch.sin(a), torch.cos(a)], -1).flatten(-2)

    def _features(self, d_out, cA, cB, spread, pres):
        """41-d geometric descriptor of the frame-mapped displacement (n_freq=6)."""
        mag = d_out.norm(dim=-1, keepdim=True)
        return torch.cat([d_out * 4.0, torch.tanh(d_out * 5.0), torch.tanh(d_out * 20.0), torch.tanh(d_out * 50.0),
                          self._fourier(d_out), (cA - 0.5) * 2, (cB - 0.5) * 2, spread, pres, mag], -1)

    def frame_map(self, delta, cA, cB, fr_logits, g_logits, sF):
        p_fr = torch.softmax(fr_logits.float(), -1)
        p_g = torch.softmax(g_logits.float(), -1)
        if self.variant == "mlp_frame":
            d_pat = self.frame_mlp(torch.cat([delta, sF.float()], -1))
            cAp, cBp = cA, cB
        else:
            M = torch.einsum("bg,gij->bij", p_g, self.Rinv)
            d_pat = torch.einsum("bij,bj->bi", M, delta)
            cAp = torch.einsum("bij,bj->bi", M, cA - 0.5) + 0.5
            cBp = torch.einsum("bij,bj->bi", M, cB - 0.5) + 0.5
        w_img, w_pat = p_fr[:, :1], p_fr[:, 1:2]
        s = (w_img + w_pat).clamp_min(1e-6)
        d_out = (w_img * delta + w_pat * d_pat) / s
        cAo = (w_img * cA + w_pat * cAp) / s
        cBo = (w_img * cB + w_pat * cBp) / s
        return d_out, cAo, cBo, p_fr

    # ------------------------------------------------------------------ forward
    def forward(self, V, Q, qmask, gt_c=None, hard_none=False):
        B = V.shape[0]
        s = self.read_slots(Q, qmask)                           # (B,3,d)
        sE, sF = s[:, :2], s[:, 2]
        v = self.vproj(V.float()) + self.pos
        logits = self.ground(v, sE)
        c_pred, spread, pres = self.geometry(logits)
        c = gt_c.float() if (self.variant == "oracle" and gt_c is not None) else c_pred
        cA, cB = c[:, 0], c[:, 1]
        delta = cA - cB
        if self.variant == "random":
            perm = torch.randperm(B, device=delta.device)
            delta, cA, cB = delta[perm], cA[perm], cB[perm]
        fr_logits, g_logits = self.frame_head(sF), self.g_head(sF)
        d_out, cAo, cBo, p_fr = self.frame_map(delta, cA, cB, fr_logits, g_logits, sF)
        if self.variant == "implicit":
            att = torch.softmax(logits.float(), -1)                         # (B,2,N)
            pooled = torch.einsum("ben,bnd->bed", att, v)                    # position-encoded visual summary
            h = self.imp(torch.cat([pooled[:, 0], pooled[:, 1], sF.float()], -1))
        else:
            h = self._features(d_out, cAo, cBo, spread, pres)
        ev = self.ev(h).reshape(B, self.n_ev, self.D)
        ev = (self.ev_norm(ev) + self.ev_pos) * self.emb_rms
        on = 1.0 - p_fr[:, 2]
        if hard_none:
            on = (on > 0.5).float()
        ev = ev * (torch.tanh(self.gate) * on).view(B, 1, 1)
        return dict(ev=ev, ground_logits=logits, c=c_pred,
                    pres=pres, fr_logits=fr_logits, g_logits=g_logits, d_out=d_out, p_fr=p_fr)


def occupancy_targets(lab_t, ids_a, ids_b, G=16):
    """lab_t: (B,S,S) uint8 label maps already in displayed orientation; returns (B,2,G*G) area fractions."""
    out = []
    for ids in (ids_a, ids_b):
        m = (lab_t == ids.view(-1, 1, 1)).float().unsqueeze(1)
        out.append(Fnn.adaptive_avg_pool2d(m, G).flatten(1))
    return torch.stack(out, 1)


def arpm_losses(o, tgt_occ, gt_c, frame_t, g_t, is_patient, w_ground=1.0, w_c=1.0, w_frame=0.5, c_mask=None):
    lg = o["ground_logits"].float()
    bce = Fnn.binary_cross_entropy_with_logits(lg, tgt_occ, pos_weight=torch.tensor(5.0, device=lg.device))
    p = torch.sigmoid(lg)
    dice = 1 - (2 * (p * tgt_occ).sum(-1) + 1) / (p.sum(-1) + tgt_occ.sum(-1) + 1)
    if c_mask is None:
        c_mask = torch.ones(gt_c.shape[0], dtype=torch.bool, device=gt_c.device)
    lc = (Fnn.smooth_l1_loss(o["c"].float()[c_mask], gt_c.float()[c_mask], beta=0.02) if c_mask.any() else lg.new_zeros(()))
    lf = Fnn.cross_entropy(o["fr_logits"].float(), frame_t)
    if is_patient.any():
        lgd = Fnn.cross_entropy(o["g_logits"].float()[is_patient], g_t[is_patient])
    else:
        lgd = lg.new_zeros(())
    total = w_ground * (bce + dice.mean()) + w_c * lc + w_frame * (lf + lgd)
    return total, dict(bce=bce.item(), dice=dice.mean().item(), lc=float(lc), lf=lf.item(), lg=float(lgd))
