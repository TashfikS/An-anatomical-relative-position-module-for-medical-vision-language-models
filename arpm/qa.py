"""TotalSeg-RP question generation and dihedral (D4) display geometry.

Display coordinates: x = column (right on screen), y = row (down on screen). Centered coords u = x - (S-1)/2, v = y - (S-1)/2.
D4 element g in 0..7: flip = g // 4, k = g % 4;  image' = np.rot90(np.fliplr(image) if flip else image, k)
  (np.rot90 is counter-clockwise).  Point map: (u, v) -> R_g (u, v) with F = diag(-1, 1), Rccw = [[0, 1], [-1, 0]],
  R_g = Rccw^k @ F^flip.
Canonical display (g = 0) is radiological: screen-left = patient right; top = anterior (axial) / superior (coronal).
Patient-frame truth = R_declared^{-1} (c_A - c_B) in canonical coordinates.
"""
import hashlib, random
import numpy as np
from .tsdata import ID2NAME

F = np.array([[-1, 0], [0, 1]], dtype=np.float64)
RCCW = np.array([[0, 1], [-1, 0]], dtype=np.float64)


def R(g):
    flip, k = divmod(g, 4)
    M = np.linalg.matrix_power(RCCW, k) @ (F if flip else np.eye(2))
    return M


def compose(h, g):
    """Return element e with R(e) = R(h) @ R(g)."""
    M = R(h) @ R(g)
    for e in range(8):
        if np.allclose(R(e), M):
            return e
    raise ValueError


def inverse(g):
    for e in range(8):
        if np.allclose(R(e) @ R(g), np.eye(2)):
            return e


def apply_img(a, g):
    flip, k = divmod(g, 4)
    return np.ascontiguousarray(np.rot90(np.fliplr(a) if flip else a, k))


def apply_pt(xy, g, S):
    c = (S - 1) / 2.0
    uv = np.asarray(xy, dtype=np.float64) - c
    return (R(g) @ uv) + c


HFLIP = 4  # g=4: fliplr only

# ----------------------------------------------------------------------------------------------- naming
def mirp_name(cid):
    n = ID2NAME[cid]
    special = {"portal_vein_and_splenic_vein": "portal vein and splenic vein", "vertebrae": "vertebrae",
               "rib_left": "left rib", "rib_right": "right rib"}
    if n in special:
        return special[n]
    p = n.split("_")
    if p[-1] in ("left", "right"):
        return p[-1] + " " + " ".join(p[:-1])
    return " ".join(p)


SYNONYMS = {  # held-out lexical variants (test only)
    "inferior vena cava": "IVC", "gallbladder": "gall bladder", "urinary bladder": "bladder",
    "left lung upper lobe": "upper lobe of the left lung", "right lung upper lobe": "upper lobe of the right lung",
    "left lung lower lobe": "lower lobe of the left lung", "right lung lower lobe": "lower lobe of the right lung",
    "right lung middle lobe": "middle lobe of the right lung", "left kidney": "kidney on the left",
    "right kidney": "kidney on the right", "aorta": "aortic lumen", "spinal cord": "cord within the spinal canal",
    "esophagus": "oesophagus", "small bowel": "small intestine", "vertebrae": "vertebral body",
    "left adrenal gland": "left suprarenal gland", "right adrenal gland": "right suprarenal gland",
    "portal vein and splenic vein": "portal venous confluence", "heart": "cardiac silhouette",
    "stomach": "gastric body", "left iliopsoas": "left psoas", "right iliopsoas": "right psoas",
}

# ----------------------------------------------------------------------------------------------- orientation statements
DECL_TRAIN = {
    0: "The slice is displayed in standard radiological orientation.",
    1: "The slice has been rotated 90 degrees counter-clockwise from standard radiological orientation.",
    2: "The slice has been rotated 180 degrees from standard radiological orientation.",
    3: "The slice has been rotated 90 degrees clockwise from standard radiological orientation.",
    4: "The slice has been flipped horizontally (left-right mirrored) relative to standard radiological orientation.",
    5: "The slice has been flipped horizontally and then rotated 90 degrees counter-clockwise relative to standard radiological orientation.",
    6: "The slice has been flipped vertically (upside-down mirrored) relative to standard radiological orientation.",
    7: "The slice has been flipped horizontally and then rotated 90 degrees clockwise relative to standard radiological orientation.",
}
DECL_HELDOUT = {
    0: "Display convention: usual radiological view, no reorientation applied.",
    1: "Note: the picture was turned a quarter turn to the left before display.",
    2: "Note: the picture is shown upside down (half-turn rotation).",
    3: "Note: the picture was turned a quarter turn to the right before display.",
    4: "Note: the picture was mirrored left-to-right before display.",
    5: "Note: the picture was mirrored left-to-right, then turned a quarter turn to the left.",
    6: "Note: the picture was mirrored top-to-bottom before display.",
    7: "Note: the picture was mirrored left-to-right, then turned a quarter turn to the right.",
}
# sanity: g=6 (flip + rot180) equals a vertical flip; g=5/7 are the two transposes.

# ----------------------------------------------------------------------------------------------- relation templates
# image-frame relations: (relation, axis, sign) ; truth: sign * delta[axis] > 0 with delta = c_A - c_B in displayed coords
IMG_REL = {"left": (0, -1), "right": (0, +1), "above": (1, -1), "below": (1, +1)}
# patient-frame relations in canonical display coords
PAT_REL = {"patient_right": (0, -1), "patient_left": (0, +1), "anterior": (1, -1), "posterior": (1, +1),
           "superior": (1, -1), "inferior": (1, +1)}
PLANE_PAT = {"axial": ["patient_right", "patient_left", "anterior", "posterior"],
             "coronal": ["patient_right", "patient_left", "superior", "inferior"]}

T_IMG_TRAIN = {
    "left": ["Is the {a} to the left of the {b}?", "In this image, is the {a} located to the left of the {b}?"],
    "right": ["Is the {a} to the right of the {b}?", "In this image, is the {a} located to the right of the {b}?"],
    "above": ["Is the {a} above the {b}?", "In this image, is the {a} located above the {b}?"],
    "below": ["Is the {a} below the {b}?", "In this image, is the {a} located below the {b}?"],
}
T_IMG_HELD = {  # includes argument-swapped phrasings: subject appears second
    "left": ["On the screen, does the {a} lie further left than the {b}?", "Is the {b} positioned to the right of where the {a} is?"],
    "right": ["On the screen, does the {a} lie further right than the {b}?", "Is the {b} positioned to the left of where the {a} is?"],
    "above": ["Looking at the picture, is the {a} positioned higher than the {b}?", "Is the {b} lower in the picture than the {a}?"],
    "below": ["Looking at the picture, is the {a} positioned lower than the {b}?", "Is the {b} higher in the picture than the {a}?"],
}
HELD_SWAPPED = {"Is the {b} positioned to the right of where the {a} is?", "Is the {b} positioned to the left of where the {a} is?",
                "Is the {b} lower in the picture than the {a}?", "Is the {b} higher in the picture than the {a}?"}
T_PAT_TRAIN = {
    "patient_right": ["Is the {a} located to the patient's right of the {b}?", "Anatomically, is the {a} on the patient's right side relative to the {b}?"],
    "patient_left": ["Is the {a} located to the patient's left of the {b}?", "Anatomically, is the {a} on the patient's left side relative to the {b}?"],
    "anterior": ["Is the {a} anterior to the {b}?", "Anatomically, does the {a} lie anterior to the {b}?"],
    "posterior": ["Is the {a} posterior to the {b}?", "Anatomically, does the {a} lie posterior to the {b}?"],
    "superior": ["Is the {a} superior to the {b}?", "Anatomically, does the {a} lie superior to the {b}?"],
    "inferior": ["Is the {a} inferior to the {b}?", "Anatomically, does the {a} lie inferior to the {b}?"],
}
T_PAT_HELD = {
    "patient_right": ["From the patient's own perspective, is the {a} further to the right than the {b}?"],
    "patient_left": ["From the patient's own perspective, is the {a} further to the left than the {b}?"],
    "anterior": ["Is the {a} more ventral than the {b}?"],
    "posterior": ["Is the {a} more dorsal than the {b}?"],
    "superior": ["Is the {a} more cranial than the {b}?"],
    "inferior": ["Is the {a} more caudal than the {b}?"],
}
CONTEXT = {"axial": "The image is a 2D axial slice of a CT scan with soft tissue windowing.",
           "coronal": "The image is a 2D coronal slice of a CT scan with soft tissue windowing."}
CONTEXT_MRI = {"axial": "The image is a 2D axial slice of an MRI scan.", "coronal": "The image is a 2D coronal slice of an MRI scan."}
FMT = {"01": ("Answer strictly with '1' for Yes or '0' for No.", ("0", "1")),
       "yn": ("Answer with Yes or No only.", ("No", "Yes"))}


def lateralized(cid):
    n = ID2NAME[cid]
    return n.endswith("_left") or n.endswith("_right") or "_left_" in n or "_right_" in n


def pair_heldout(a, b, frac=0.15):
    k = "|".join(sorted([mirp_name(a), mirp_name(b)]))
    return int(hashlib.md5(k.encode()).hexdigest(), 16) % 1000 < frac * 1000


def candidates(stats, min_area=150):
    return [int(c) for c, s in stats.items() if s["ncomp"] == 1 and s["area"] >= min_area and int(c) in ID2NAME]


def make_item(meta, rng, split, frame=None, mirrored=False, heldout_text=False, synonyms=False, pair_mode="train",
              S=512, margin=12.0, modality="ct", fmt=None, max_tries=30, g_fixed=None):
    """Build one QA item from a slice-meta dict. pair_mode: 'train' (exclude held-out pairs) | 'heldout' | 'any'."""
    stats = {int(k): v for k, v in meta["stats"].items()}
    cands = candidates(stats)
    if mirrored:  # situs-inversus-like mirroring is only well posed for structures whose name carries no side
        cands = [c for c in cands if not lateralized(c)]
    if len(cands) < 2:
        return None
    plane = meta["plane"]
    frame = frame or rng.choice(["image", "patient"])
    for _ in range(max_tries):
        a, b = rng.sample(cands, 2)
        ho = pair_heldout(a, b)
        if (pair_mode == "train" and ho) or (pair_mode == "heldout" and not ho):
            continue
        g_decl = rng.randrange(8) if g_fixed is None else int(g_fixed)
        g_act = compose(g_decl, HFLIP) if mirrored else g_decl  # mirror in canonical frame, then display transform
        cA = apply_pt([stats[a]["cx"], stats[a]["cy"]], g_act, S)
        cB = apply_pt([stats[b]["cx"], stats[b]["cy"]], g_act, S)
        d_img = cA - cB
        if frame == "image":
            rel = rng.choice(list(IMG_REL))
            axis, sgn = IMG_REL[rel]
            d_eval = d_img
            tmpl = rng.choice((T_IMG_HELD if heldout_text else T_IMG_TRAIN)[rel])
        else:
            rel = rng.choice(PLANE_PAT[plane])
            axis, sgn = PAT_REL[rel]
            d_eval = R(inverse(g_decl)) @ d_img
            tmpl = rng.choice((T_PAT_HELD if heldout_text else T_PAT_TRAIN)[rel])
        if abs(d_eval[axis]) < margin:
            continue
        label = int(sgn * d_eval[axis] > 0)
        # canonical-anatomy answer (what the population prior / canonical display would say)
        d_can = np.array([stats[a]["cx"] - stats[b]["cx"], stats[a]["cy"] - stats[b]["cy"]])
        prior_label = int(sgn * d_can[axis] > 0)
        na, nb = mirp_name(a), mirp_name(b)
        if synonyms:
            na, nb = SYNONYMS.get(na, na), SYNONYMS.get(nb, nb)
        swapped = tmpl in HELD_SWAPPED
        q = tmpl.format(a=na, b=nb)
        ctx = (CONTEXT_MRI if modality == "mri" else CONTEXT)[plane]
        f = fmt or rng.choice(list(FMT))
        if frame == "image":
            pre = ctx + " Ignore anatomical correctness; answer about what the image shows."
        else:
            pre = ctx + " " + (DECL_HELDOUT if heldout_text else DECL_TRAIN)[g_decl] + " Answer in the patient's anatomical frame."
        prompt = f"{pre} {FMT[f][0]}\nQ: {q}"
        return dict(key=meta["key"], shard=meta["shard"], sid=meta["sid"], plane=plane, split=split, frame=frame, rel=rel,
                    a=a, b=b, name_a=na, name_b=nb, g_act=int(g_act), g_decl=int(g_decl), mirrored=bool(mirrored),
                    heldout_pair=bool(ho), heldout_text=bool(heldout_text), synonyms=bool(synonyms), swapped=bool(swapped),
                    question=q, prompt=prompt, fmt=f, target=FMT[f][1][label], label=label, prior_label=prior_label,
                    conflict=bool(label != prior_label), cA=[float(x) / (S - 1) for x in cA],
                    cB=[float(x) / (S - 1) for x in cB], modality=modality)
    return None
