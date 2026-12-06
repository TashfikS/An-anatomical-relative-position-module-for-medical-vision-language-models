# Kaggle GPU job: ARPM v2 (protocol Part II). Train on the SAME counterfactual training items as LoRA/v1 (standard_sets
# train, 1 epoch), evaluate on DEV analyses only. Test/MIRP evaluation is refused unless final=1 AND freeze=<git hash>.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import subprocess, time, glob, random, math, traceback, io, re
if CFG.get("pip", "1") == "1":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.1", "accelerate>=1.0"], check=False)
import torch, numpy as np
import torch.nn.functional as F
from PIL import Image
OUT = _W
INP = CFG.get("inp", "/kaggle/input/*")
LOG = open(os.path.join(OUT, "log.txt"), "a")
def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
from arpm.vlm import VLM
from arpm.data import SliceStore, standard_sets, dev_sets, fingerprint, find_dirs, gen_set, gen_d4, new_sets
from arpm import qa, vitfeat as V
from arpm.ground import occupancy_all
from arpm.v2 import ARPM2, v2_losses, REL_IDX
from arpm.tsdata import ID2NAME

SEED = int(CFG.get("seed", 0)); random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
BS, EBS = int(CFG.get("bs", 8)), int(CFG.get("ebs", 16))
LQ = int(CFG.get("lq", 16)); LAYERS = [int(x) for x in CFG.get("layers", "7,15,23,31").split(",")]
N_TRAIN = int(CFG.get("n_train", 16000)); EPOCHS = float(CFG.get("epochs", 1))
T0 = time.time(); BUDGET = float(CFG.get("hours", 11.0)) * 3600
FINAL = CFG.get("final", "0") == "1"
EVAL_SETS = CFG.get("eval_sets", "dev_id,dev_pair,dev_para,dev_syn,dev_mirror,dev_d4_img,dev_d4_pat").split(",")
if not FINAL:
    assert all(s.startswith("dev") for s in EVAL_SETS), "development runs may only evaluate dev analyses"
else:
    assert CFG.get("freeze"), "final evaluation requires the frozen-design git hash (freeze=...)"


def find_file(rel):
    hits = sorted(p for b in glob.glob(INP) for p in glob.glob(os.path.join(b, "**", rel), recursive=True))
    assert hits, f"not found under {INP}: {rel}"
    return hits[0]


store = SliceStore(find_dirs(INP, "tsrp")[0], "ct")
mr = find_dirs(INP, "tsmri"); mstore = SliceStore(mr[0], "mri") if mr else None
sets = standard_sets(store.metas, n_train=N_TRAIN, seed=0, mri_metas=mstore.metas if mstore else None)
sets.update(dev_sets(store.metas))
log({k: len(v) for k, v in sets.items()}, "fingerprint", fingerprint(sets))

if CFG.get("aug", "0") == "1":                       # protocol III.1 (v2.2 / LoRA-aug): identical augmented training items
    from arpm.data import augment_train
    sets["train"] = augment_train(sets["train"])
    log("v2.2 text augmentation", sum(it.get("text_set") == "aug" for it in sets["train"]), "of", len(sets["train"]),
        "fingerprint", fingerprint({"train": sets["train"]}))

vlm = VLM(CFG.get("model", "qwen25vl7b"), dtype=getattr(torch, CFG.get("dtype", "float16")), device_map=CFG.get("device_map", "auto"))
dev = vlm.model.lm_head.weight.device if hasattr(vlm.model, "lm_head") else torch.device("cuda:0")
vis_dev = next(V.visual_of(vlm).parameters()).device
tok_ids = {f: [vlm.tok.encode(t, add_special_tokens=False)[0] for t in qa.FMT[f][1]] for f in qa.FMT}
CIDS = sorted(ID2NAME); K = len(CIDS); CI = {c: i for i, c in enumerate(CIDS)}
lut = torch.full((256,), -1, dtype=torch.long)
for c, i in CI.items(): lut[c] = i
lut = lut.to(dev)


def arrays(it):
    return (mstore if it.get("modality") == "mri" else store).arrays(it["key"], it["g_act"])


def zs_logit(l, fmts):
    ids = torch.tensor([tok_ids[f] for f in fmts], device=l.device)
    l2 = torch.gather(l.float(), 1, ids)
    return (l2[:, 1] - l2[:, 0])


def frozen_inputs(items):
    arrs = [None if "img" in it else arrays(it) for it in items]
    ims = [Image.open(io.BytesIO(it["img"])).convert("RGB") if a is None else Image.fromarray(a[0]).convert("RGB")
           for it, a in zip(items, arrs)]
    with torch.no_grad():
        P = vlm.prefix(ims, [it["prompt"] for it in items], lv=0, lq=LQ)
        z = zs_logit(vlm.suffix_logits(P, None), [it["fmt"] for it in items]).to(dev)
        Q, qm = P["Q"].to(dev), P["qmask"].to(dev)
        del P
        f = V.vit_grid(vlm, ims, LAYERS)
        feats = [f[l].to(dev) for l in LAYERS]
    lab = None if any(a is None for a in arrs) else \
        torch.stack([torch.from_numpy(np.ascontiguousarray(a[1]).astype(np.uint8)) for a in arrs]).to(dev)
    return Q, qm, feats, z, lab


C_IN = V.vit_grid(vlm, [Image.fromarray(store.arrays(store.metas[0]["key"], 0)[0])], LAYERS[:1])[LAYERS[0]].shape[-1]
module = ARPM2(vlm.hidden_size, C_IN, len(LAYERS), K, d=int(CFG.get("d", 512)), gd=int(CFG.get("gd", 256)),
               gdepth=int(CFG.get("gdepth", 4)), gate=CFG.get("gate", "0") == "1").to(dev)
if CFG.get("init_ground"):
    sd = torch.load(find_file(CFG["init_ground"]), map_location=dev)
    miss = module.ground.load_state_dict(sd, strict=True); log("loaded Stage-A grounding head", CFG["init_ground"])
n_par = sum(p.numel() for p in module.parameters()); log("ARPM2 params", n_par, "layers", LAYERS, "c_in", C_IN)
W = dict(mod=float(CFG.get("w_mod", 1.0)), ground=float(CFG.get("w_ground", 1.0)), parse=float(CFG.get("w_parse", 0.5)))


from arpm.agent import NAME2CID
REL_RX = [("left", r"\bleft\b"), ("right", r"\bright\b"), ("above", r"\babove\b"), ("below", r"\bbelow\b")]


def ext_fields(it):
    """Fill a/b/rel/g for external items (MIRP: image-frame relation from the question; general VQA: 'none')."""
    if "a" in it and "rel" in it:
        return it
    it = dict(it)
    if it.get("src") in ("slake_yn", "vqarad_yn", "general"):
        it.update(a=None, b=None, rel="none", g_decl=None); return it
    q = it.get("question", "").lower()
    rels = [r for r, rx in REL_RX if re.search(rx, q)]
    it.update(a=NAME2CID.get(str(it.get("name_a", "")).lower()), b=NAME2CID.get(str(it.get("name_b", "")).lower()),
              rel=rels[0] if len(rels) == 1 else "none", g_decl=None)
    return it


def targets(items):
    t = lambda xs: torch.tensor(xs, device=dev)
    items = [ext_fields(it) for it in items]
    return (t([CI[it["a"]] if it.get("a") in CI else -100 for it in items]), t([CI[it["b"]] if it.get("b") in CI else -100 for it in items]),
            t([REL_IDX[it["rel"]] for it in items]), t([it["g_decl"] if it.get("g_decl") is not None else -100 for it in items]),
            t([it["label"] for it in items]))


SPATIAL_RX = re.compile(r"\b(left|right|above|below|superior|inferior|anterior|posterior|upper|lower|top|bottom)\b", re.I)


def load_general(split):
    """Closed yes/no questions of SLAKE (English) and VQA-RAD. split 'train' -> gate training (spatial wording excluded);
    'test' -> preservation evaluation + the laterality flip test."""
    import pandas as pd, requests
    base = {"slake_yn": "https://huggingface.co/datasets/mdwiratathya/SLAKE-vqa-english/resolve/main/data/",
            "vqarad_yn": "https://huggingface.co/datasets/flaviagiammarino/vqa-rad/resolve/main/data/"}
    files = {"train": {"slake_yn": ["train-00000-of-00002.parquet", "train-00001-of-00002.parquet"],
                       "vqarad_yn": ["train-00000-of-00001-eb8844602202be60.parquet"]},
             "test": {"slake_yn": ["test-00000-of-00001.parquet"], "vqarad_yn": ["test-00000-of-00001-e5bc3d208bb4deeb.parquet"]}}[split]
    out = {"lat_orig": [], "lat_flip": []} if split == "test" else {}
    for name, fl in files.items():
        d = pd.concat([pd.read_parquet(io.BytesIO(requests.get(base[name] + f, timeout=300).content)) for f in fl], ignore_index=True)
        a = d.answer.astype(str).str.lower().str.strip()
        d = d[a.isin(["yes", "no"])].reset_index(drop=True)
        items = []
        for i, r in d.iterrows():
            q = r.question.strip(); q = q[0].upper() + q[1:]
            if split == "train" and SPATIAL_RX.search(q):
                continue
            it = dict(uid=f"{name}-{split}-{i}", img=r.image["bytes"], prompt=f"Answer with Yes or No only.\nQ: {q}",
                      question=q, label=int(str(r.answer).lower().strip() == "yes"), fmt="yn", src=name)
            items.append(it)
            if split == "test" and re.search(r"\b(left|right)\b", q, re.I):
                out["lat_orig"].append(dict(it, uid=f"lat-{name}-{i}", src="general"))
                sw = re.sub(r"\b(left|right|Left|Right)\b", lambda m: {"left": "right", "right": "left", "Left": "Right", "Right": "Left"}[m.group(1)], q)
                im = Image.open(io.BytesIO(r.image["bytes"])); bb = io.BytesIO(); im.transpose(Image.FLIP_LEFT_RIGHT).save(bb, format="PNG")
                out["lat_flip"].append(dict(it, uid=f"latf-{name}-{i}", src="general", img=bb.getvalue(), prompt=f"Answer with Yes or No only.\nQ: {sw}"))
        out[name] = items
    return out


GEN_TRAIN = []
if CFG.get("gate", "0") == "1":
    G = load_general("train"); GEN_TRAIN = G["slake_yn"] + G["vqarad_yn"]
    log("gate training items", {k: len(v) for k, v in G.items()})
# ------------------------------------------------------------------ train
if CFG.get("train", "1") == "1":
    tr = sets["train"]
    steps = int(math.ceil(len(tr) * EPOCHS / BS))
    g_params = list(module.ground.parameters()); gid = {id(p) for p in g_params}
    o_params = [p for p in module.parameters() if id(p) not in gid]
    lr = float(CFG.get("lr", 3e-4)); lr_g = float(CFG.get("lr_ground", 1e-4 if CFG.get("init_ground") else 1e-3))
    opt = torch.optim.AdamW([dict(params=o_params, lr=lr), dict(params=g_params, lr=lr_g)], weight_decay=0.01)
    warm = min(200, max(1, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    order = list(range(len(tr))); rng = random.Random(SEED); hist = []
    log("train steps", steps, "lr", lr, "lr_ground", lr_g)
    t1 = time.time()
    for step in range(steps):
        if time.time() - T0 > BUDGET * float(CFG.get("train_frac", 0.6)):
            log("time budget reached at step", step); break
        if step * BS % len(tr) < BS: rng.shuffle(order)
        items = [tr[order[(step * BS + j) % len(tr)]] for j in range(BS)]
        Q, qm, feats, z, lab = frozen_inputs(items)
        module.train()
        o = module(Q, qm, feats, z)
        occ = occupancy_all(lab, lut, K)
        loss, parts = v2_losses(o, occ, *targets(items), w=W)
        if GEN_TRAIN:
            gi = [GEN_TRAIN[rng.randrange(len(GEN_TRAIN))] for _ in range(int(CFG.get("gate_bs", 2)))]
            with torch.no_grad():
                Pg = vlm.prefix([Image.open(io.BytesIO(it["img"])).convert("RGB") for it in gi], [it["prompt"] for it in gi], lv=0, lq=LQ)
                Qg, qmg = Pg["Q"].to(dev), Pg["qmask"].to(dev); del Pg
            pg_ = module.parse(Qg, qmg)
            lgate = F.cross_entropy(pg_["rel"].float(), torch.full((len(gi),), REL_IDX["none"], device=dev))
            loss = loss + float(CFG.get("w_gate", 0.5)) * lgate; parts["gate"] = float(lgate)
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0); opt.step(); sched.step()
        y = torch.tensor([it["label"] for it in items], device=dev)
        hist.append(dict(step=step, loss=float(loss), gn=float(gn), acc_final=float(((o["final"] > 0).long() == y).float().mean()),
                         acc_mod=float(((o["m"] > 0).long() == y).float().mean()), acc_zs=float(((z > 0).long() == y).float().mean()), **parts))
        if step % 50 == 0:
            h = hist[-50:]
            log(f"step {step}/{steps} {round(time.time() - t1)}s", {k: round(float(np.mean([x[k] for x in h])), 4) for k in h[-1] if k != "step"},
                "kappa", round(float(module.log_kappa.exp()), 2), "fuse", [round(v, 3) for v in module.fuse.weight.flatten().tolist()])
    torch.save(module.state_dict(), os.path.join(OUT, "arpm2_module.pt"))
    json.dump(hist, open(os.path.join(OUT, "train_hist.json"), "w"))
elif CFG.get("init_ckpt"):
    module.load_state_dict(torch.load(find_file(CFG["init_ckpt"]), map_location=dev)); log("loaded", CFG["init_ckpt"])


# ------------------------------------------------------------------ evaluate
@torch.no_grad()
def evaluate(name, items):
    module.eval()
    fout = open(os.path.join(OUT, f"pred_{name}.jsonl"), "w")
    acc = {"final": [], "mod": [], "zs": [], "final_gtparse": []}
    for j in range(0, len(items), EBS):
        ch = items[j:j + EBS]
        Q, qm, feats, z, lab = frozen_inputs(ch)
        o = module(Q, qm, feats, z)
        a, b, r, g, y = targets(ch)
        nrel = len(module.rels)
        okgt = (a >= 0) & (b >= 0) & (r < nrel)
        og = module(Q, qm, feats, z, gt=dict(a=a.clamp_min(0), b=b.clamp_min(0), rel=torch.where(r < nrel, r, 0), g=g.clamp_min(0)))
        og["final"] = torch.where(okgt, og["final"], o["final"]); og["m"] = torch.where(okgt, og["m"], o["m"])
        pa, pb = o["ent_a"].argmax(-1), o["ent_b"].argmax(-1)
        for k, it in enumerate(ch):
            rec = dict(uid=it.get("uid"), label=it["label"], zs=float(z[k]), m=float(o["m"][k]), final=float(o["final"][k]),
                       final_gtparse=float(og["final"][k]), m_gtparse=float(og["m"][k]), conf=float(o["conf"][k]),
                       p_none=float(o["p_none"][k]), src=it.get("src", it.get("exp")),
                       parse_a=bool(pa[k] == a[k]), parse_b=bool(pb[k] == b[k]), parse_rel=bool(o["p_rel"][k].argmax() == r[k]) if int(r[k]) < nrel else None,
                       parse_g=bool(o["p_g"][k].argmax() == g[k]), cA=o["cA"][k].tolist(), cB=o["cB"][k].tolist(),
                       group=it.get("group"), frame=it.get("frame"), rel=it.get("rel"), modality=it.get("modality", "ct"))
            fout.write(json.dumps(rec) + "\n")
            for key, v in (("final", rec["final"]), ("mod", rec["m"]), ("zs", rec["zs"]), ("final_gtparse", rec["final_gtparse"])):
                acc[key].append(int((v > 0) == bool(it["label"])))
    fout.close()
    res = {k: float(np.mean(v)) for k, v in acc.items()}; res["n"] = len(items)
    return res


if FINAL:
    nr = find_dirs(INP, "tsrpnew")
    if nr:
        nstore = SliceStore(nr[0], "ct")
        _arrays_old = arrays
        def arrays(it):
            return nstore.arrays(it["key"], it["g_act"]) if it.get("src") == "new" else _arrays_old(it)
        newsets = new_sets(nstore.metas)
        sets.update(newsets); log("fresh test sets", {k: len(v) for k, v in newsets.items()}, "fingerprint", fingerprint(newsets))
        if CFG.get("pros", "0") == "1":
            from arpm.data import pros_sets
            PS = pros_sets(nstore.metas); sets.update(PS); log("prospective sets", {k: len(v) for k, v in PS.items()}, "fingerprint", fingerprint(PS))
    if CFG.get("mirp", "1") == "1":
        from arpm import mirp
        M = mirp.load(log=log)
        for exp, its in M.items(): sets["mirp_" + exp] = its
    if CFG.get("general", "1") == "1":
        sets.update(load_general("test"))
    log("final evaluation, frozen design", CFG["freeze"], {k: len(v) for k, v in sets.items() if k in EVAL_SETS})

summary = {}
DEADLINE = float(CFG.get("deadline", 0))          # epoch seconds; sets not started before it are skipped (declared order)
for s in EVAL_SETS:
    if DEADLINE and time.time() > DEADLINE:
        log("DEADLINE reached; skipped set", s); continue
    if s not in sets: log("missing set", s); continue
    try:
        summary[s] = evaluate(s, sets[s]); log("EVAL", s, summary[s])
    except Exception as e:
        log("EVALFAIL", s, repr(e), traceback.format_exc()[-1200:])
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
log("ALL DONE", round(time.time() - T0), "params", n_par)
