"""Detector + rules agent baseline (re-implementation in the spirit of arXiv:2608.21140, extended to frames).

  seg     : 2D U-Net on 256 px slices, one channel per structure id (multi-label sigmoid), trained on the same
            TotalSeg-RP training slices (random D4 augmentation) that supervise ARPM's grounding head.
  parser  : regex over the *training* templates/orientation statements + structure-name lexicon; on failure, the frozen
            VLM is prompted (text only) to emit JSON {subject, object, relation, frame, orientation}.
  rules   : centroid of predicted masks -> displacement -> (patient frame) R(g)^-1 -> sign test.
"""
import json, re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import qa
from .tsdata import ID2NAME

CIDS = sorted(ID2NAME)
CIDX = {c: i for i, c in enumerate(CIDS)}


def _blk(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, n_out=len(CIDS), w=(32, 64, 128, 256, 320)):
        super().__init__()
        self.enc = nn.ModuleList([_blk(1 if i == 0 else w[i - 1], w[i]) for i in range(len(w))])
        self.up = nn.ModuleList([nn.ConvTranspose2d(w[i], w[i - 1], 2, stride=2) for i in range(len(w) - 1, 0, -1)])
        self.dec = nn.ModuleList([_blk(2 * w[i - 1], w[i - 1]) for i in range(len(w) - 1, 0, -1)])
        self.head = nn.Conv2d(w[0], n_out, 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for u, d, s in zip(self.up, self.dec, reversed(skips[:-1])):
            x = d(torch.cat([u(x), s], 1))
        return self.head(x)


def seg_targets(lab):
    """lab (B,H,W) long -> (B,C,H,W) float one-hot over CIDS."""
    t = torch.zeros(lab.shape[0], len(CIDS), *lab.shape[1:], device=lab.device)
    for c, i in CIDX.items():
        t[:, i] = (lab == c).float()
    return t


def centroid(prob, cid, thr=0.5):
    """prob (C,H,W) numpy; returns normalized (x, y) or None if absent."""
    m = prob[CIDX[cid]] > thr
    if m.sum() < 4:
        return None
    ys, xs = np.nonzero(m)
    H, W = m.shape
    return np.array([xs.mean() / (W - 1), ys.mean() / (H - 1)])


# ------------------------------------------------------------------ parsing
NAME2CID = {}
for c in CIDS:
    NAME2CID[qa.mirp_name(c)] = c
REL_PATTERNS = []
for rel, ts in list(qa.T_IMG_TRAIN.items()) + list(qa.T_PAT_TRAIN.items()):
    for t in ts:
        frame = "image" if rel in qa.IMG_REL else "patient"
        rx = "^" + re.escape(t).replace(re.escape("{a}"), "(?P<a>.+?)").replace(re.escape("{b}"), "(?P<b>.+?)") + "$"
        REL_PATTERNS.append((re.compile(rx, re.I), rel, frame))
DECL2G = {v: g for g, v in qa.DECL_TRAIN.items()}


def rule_parse(prompt):
    q = prompt.split("\nQ: ", 1)[-1].strip()
    for rx, rel, frame in REL_PATTERNS:
        m = rx.match(q)
        if m and m.group("a") in NAME2CID and m.group("b") in NAME2CID:
            g = 0
            if frame == "patient":
                hits = [g_ for s, g_ in DECL2G.items() if s in prompt]
                if len(hits) != 1:
                    return None
                g = hits[0]
            return dict(a=NAME2CID[m.group("a")], b=NAME2CID[m.group("b")], rel=rel, frame=frame, g=g, how="rule")
    return None


ORIENT_OPTS = "\n".join(f"{g}: {qa.DECL_TRAIN[g]}" for g in range(8))
REL_OPTS = ["left", "right", "above", "below", "patient_right", "patient_left", "anterior", "posterior", "superior", "inferior"]


def llm_parse_prompt(prompt):
    names = "; ".join(sorted(NAME2CID))
    return ("You convert a radiology question into JSON. Fields: \"subject\" and \"object\" (exact names from the list), "
            "\"relation\" (one of " + ", ".join(REL_OPTS) + "; 'left/right/above/below' mean on-screen directions, the "
            "patient_* and anatomical terms mean the patient's own frame; the subject is the structure whose position is asked "
            "about relative to the object), "
            "\"orientation\" (integer code of the display orientation statement; 0 if none):\n" + ORIENT_OPTS +
            "\nStructure names: " + names + "\n\nText:\n" + prompt + "\n\nReturn only the JSON object.")


def parse_llm_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    a, b, rel = NAME2CID.get(str(d.get("subject", "")).lower()), NAME2CID.get(str(d.get("object", "")).lower()), d.get("relation")
    if a is None or b is None or rel not in REL_OPTS:
        return None
    try:
        g = int(d.get("orientation", 0))
    except Exception:
        g = 0
    frame = "image" if rel in qa.IMG_REL else "patient"
    return dict(a=a, b=b, rel=rel, frame=frame, g=g if 0 <= g < 8 else 0, how="llm")


def rule_answer(parse, cA, cB):
    if parse is None or cA is None or cB is None:
        return None
    d = np.asarray(cA) - np.asarray(cB)
    if parse["frame"] == "image":
        axis, sgn = qa.IMG_REL[parse["rel"]]
    else:
        axis, sgn = qa.PAT_REL[parse["rel"]]
        d = qa.R(qa.inverse(parse["g"])) @ d
    return int(sgn * d[axis] > 0)
