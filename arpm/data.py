"""Slice store + deterministic TotalSeg-RP item sets."""
import glob, io, json, os, random, tarfile
import numpy as np
from PIL import Image
from . import qa
from .splits import split_of
from .tsdata import ID2NAME


def find_dirs(base, name, max_depth=6):
    """All directories called `name` under base (base may contain a glob, e.g. '/kaggle/input/*')."""
    hits = []
    for b in sorted(glob.glob(base)) or [base]:
        b = b.rstrip("/")
        for root, dirs, _ in os.walk(b, followlinks=True):
            if root[len(b):].count(os.sep) >= max_depth:
                dirs[:] = []; continue
            if os.path.basename(root) == name:
                hits.append(root); dirs[:] = []
    return sorted(set(hits))


class SliceStore:
    def __init__(self, root, prefix="ct"):
        self.metas, self.blobs = [], {}
        for mp in sorted(glob.glob(os.path.join(root, f"{prefix}_meta.jsonl"))):
            self.metas += [json.loads(l) for l in open(mp)]
        for tp in sorted(glob.glob(os.path.join(root, f"{prefix}_*.tar"))):
            with tarfile.open(tp) as tf:
                for m in tf.getmembers():
                    if m.isfile():
                        self.blobs[m.name] = tf.extractfile(m).read()
        self.metas.sort(key=lambda m: m["key"])          # deterministic regardless of shard write order
        self.by_key = {m["key"]: m for m in self.metas}

    def arrays(self, key, g=0):
        img = np.array(Image.open(io.BytesIO(self.blobs[key + ".img.png"])))
        lab = np.array(Image.open(io.BytesIO(self.blobs[key + ".lab.png"])))
        return qa.apply_img(img, g), qa.apply_img(lab, g)


PRESENCE_T = ["Is the {a} visible in this slice?", "Does this image show the {a}?"]


def presence_item(meta, rng, split, modality="ct", fmt=None):
    stats = {int(k): v for k, v in meta["stats"].items()}
    present = qa.candidates(stats)
    absent = [c for c in ID2NAME if c not in stats]
    if not present or not absent:
        return None
    lab = rng.random() < 0.5
    a = rng.choice(present) if lab else rng.choice(absent)
    g = rng.randrange(8)
    f = fmt or rng.choice(list(qa.FMT))
    na = qa.mirp_name(a)
    ctx = (qa.CONTEXT_MRI if modality == "mri" else qa.CONTEXT)[meta["plane"]]
    q = rng.choice(PRESENCE_T).format(a=na)
    if lab:
        c = qa.apply_pt([stats[a]["cx"], stats[a]["cy"]], g, 512) / 511.0
        c = [float(c[0]), float(c[1])]
    else:
        c = [0.5, 0.5]
    return dict(key=meta["key"], sid=meta["sid"], plane=meta["plane"], split=split, frame="none", rel="presence", a=a, b=a,
                name_a=na, name_b=na, g_act=g, g_decl=g, mirrored=False, heldout_pair=False, heldout_text=False,
                synonyms=False, swapped=False, question=q, prompt=f"{ctx} {qa.FMT[f][0]}\nQ: {q}", fmt=f,
                target=qa.FMT[f][1][int(lab)], label=int(lab), prior_label=int(lab), conflict=False, cA=c, cB=c,
                modality=modality, has_c=bool(lab))


def gen_set(metas, n, seed, split, balance=True, p_patient=0.5, p_mirror=0.25, p_presence=0.0, **kw):
    rng = random.Random(seed)
    pool = [m for m in metas if split_of(m["sid"]) == split] if split in ("train", "dev", "test") else list(metas)
    out, tries = [], 0
    while len(out) < n and tries < n * 50:
        tries += 1
        m = rng.choice(pool)
        want = len(out) % 2
        if rng.random() < p_presence:
            it = presence_item(m, rng, split, modality=kw.get("modality", "ct"), fmt=kw.get("fmt"))
        else:
            frame = kw.get("frame") or ("patient" if rng.random() < p_patient else "image")
            mir = kw.get("mirrored", None)
            mir = (rng.random() < p_mirror) if (mir is None and frame == "patient") else bool(mir)
            kk = {k: v for k, v in kw.items() if k not in ("frame", "mirrored")}
            it = qa.make_item(m, rng, split, frame=frame, mirrored=mir, **kk)
            if it is not None:
                it["has_c"] = True
        if it is None or (balance and it["label"] != want):
            continue
        it["shard"] = m.get("shard")
        out.append(it)
    for i, it in enumerate(out):
        it["uid"] = f"{split}-{seed}-{i}"
    return out


def gen_d4(metas, n_groups, seed, split="test", frame="image"):
    """Groups of 8 items: same slice, pair, relation and template under all 8 display transforms."""
    rng = random.Random(seed)
    pool = [m for m in metas if split_of(m["sid"]) == split] if split in ("train", "dev", "test") else list(metas)
    out, g_id, tries = [], 0, 0
    while g_id < n_groups and tries < n_groups * 40:
        tries += 1
        m = rng.choice(pool); s0 = rng.randrange(10 ** 9)
        grp = []
        for g in range(8):
            it = qa.make_item(m, random.Random(s0), split, frame=frame, pair_mode="any", g_fixed=g, fmt="yn")
            if it is None:
                break
            grp.append(it)
        if len(grp) < 8 or len({(i["a"], i["b"], i["rel"], i["question"]) for i in grp}) != 1:
            continue
        for it in grp:
            it.update(group=g_id, has_c=True, shard=m.get("shard"))
        out += grp; g_id += 1
    for i, it in enumerate(out):
        it["uid"] = f"d4{frame[0]}-{seed}-{i}"
    return out


def dev_sets(metas):
    """Dev-subject analyses for ARPM v2 development (protocol Part II). dev_id equals standard_sets()['dev']."""
    return {"dev_id": gen_set(metas, 1200, 2001, "dev", pair_mode="train"),
            "dev_pair": gen_set(metas, 600, 2002, "dev", pair_mode="heldout"),
            "dev_para": gen_set(metas, 600, 2003, "dev", pair_mode="train", heldout_text=True),
            "dev_syn": gen_set(metas, 600, 2004, "dev", pair_mode="any", synonyms=True),
            "dev_mirror": gen_set(metas, 400, 2005, "dev", pair_mode="any", frame="patient", mirrored=True),
            "dev_d4_img": gen_d4(metas, 50, 2008, split="dev", frame="image"),
            "dev_d4_pat": gen_d4(metas, 50, 2009, split="dev", frame="patient")}


def new_sets(metas):
    """TotalSeg-RP-New final test sets (protocol Part II v2.1); items carry src='new'."""
    S = {"new_id": gen_set(metas, 3000, 5001, "new", pair_mode="any"),
         "new_para": gen_set(metas, 1500, 5003, "new", pair_mode="any", heldout_text=True),
         "new_syn": gen_set(metas, 1500, 5004, "new", pair_mode="any", synonyms=True),
         "new_mirror": gen_set(metas, 1000, 5005, "new", pair_mode="any", frame="patient", mirrored=True),
         "new_d4_img": gen_d4(metas, 150, 5008, split="new", frame="image"),
         "new_d4_pat": gen_d4(metas, 150, 5009, split="new", frame="patient")}
    for v in S.values():
        for it in v:
            it["src"] = "new"
    return S


def augment_train(items, seed=2202, p_retext=0.5, p_wrap=0.3):
    """v2.2 training augmentation (protocol III.1): re-word a fraction of image/patient-frame items with AUG wording.
    Deterministic in `seed`, so v2.2 and LoRA-aug receive identical items. Presence items are left unchanged."""
    import random as _r
    from .text_v22 import retext
    rng = _r.Random(seed); out = []
    for it in items:
        if it.get("frame") in ("image", "patient") and rng.random() < p_retext:
            out.append(retext(it, rng, "aug", p_wrap))
        else:
            out.append(it)
    return out


def pros_sets(metas):
    """v2.2 prospective test sets on TotalSeg-RP-New scans: unseen wording (PROS templates), plain and wrapped."""
    import random as _r
    from .text_v22 import retext
    a = gen_set(metas, 1500, 5101, "new", pair_mode="any"); b = gen_set(metas, 1500, 5102, "new", pair_mode="any")
    ra, rb = _r.Random(5111), _r.Random(5112)
    S = {"new_pros": [retext(it, ra, "pros", 0.0) for it in a], "new_pros_wrap": [retext(it, rb, "pros", 1.0) for it in b]}
    for k, v in S.items():
        for i, it in enumerate(v):
            it["uid"] = f"{k}-{i}"; it["src"] = "new"
    return S


def fingerprint(S):
    import hashlib
    return {k: hashlib.md5(json.dumps([(i["key"], i["a"], i["b"], i["rel"], i["g_act"], i["label"], i["prompt"]) for i in v]).encode()).hexdigest()[:10]
            for k, v in S.items()}


def standard_sets(metas, n_train=16000, seed=0, mri_metas=None):
    S = {}
    S["train"] = gen_set(metas, n_train, 1000 + seed, "train", pair_mode="train", p_presence=0.1)
    S["dev"] = gen_set(metas, 1200, 2001, "dev", pair_mode="train")
    S["test_id"] = gen_set(metas, 3000, 3001, "test", pair_mode="train")
    S["test_pair"] = gen_set(metas, 1500, 3002, "test", pair_mode="heldout")
    S["test_para"] = gen_set(metas, 1500, 3003, "test", pair_mode="train", heldout_text=True)
    S["test_syn"] = gen_set(metas, 1000, 3004, "test", pair_mode="any", synonyms=True)
    S["test_mirror"] = gen_set(metas, 1000, 3005, "test", pair_mode="any", frame="patient", mirrored=True)
    S["test_presence"] = gen_set(metas, 600, 3006, "test", p_presence=1.0)
    S["test_d4_img"] = gen_d4(metas, 150, 3008, frame="image")
    S["test_d4_pat"] = gen_d4(metas, 150, 3009, frame="patient")
    if mri_metas:
        S["test_mri"] = gen_set(mri_metas, 1500, 3007, "all", pair_mode="any", modality="mri")
    return S
