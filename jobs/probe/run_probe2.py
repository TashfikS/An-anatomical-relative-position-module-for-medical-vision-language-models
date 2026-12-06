# Kaggle GPU job: PROBE V2 (protocol amendment v1.1) - linear and MLP+conv localization probes, three readouts on frozen visual tokens (headroom gate).
# For layers L in CFG["layers"], extract image-token hidden states for train/test slices (random D4 transform per slice),
# fit a linear per-token multi-label probe (area-fraction targets), then score relation questions from probe centroids.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import subprocess, time, glob, random, math
if CFG.get("pip", "1") == "1":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.1", "accelerate>=1.0"], check=False)
import torch, numpy as np
import torch.nn.functional as Fnn
from PIL import Image
OUT = _W
from arpm.data import find_dirs
INP = CFG.get("inp", "/kaggle/input/*")
LOG = open(os.path.join(OUT, "log.txt"), "a")
def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
from arpm.vlm import VLM, GRID
from arpm.data import SliceStore, gen_set
from arpm.splits import split_of
from arpm import qa
from arpm.tsdata import ID2NAME

random.seed(0); torch.manual_seed(0)
store = SliceStore(find_dirs(INP, "tsrp")[0], "ct")
layers = [int(x) for x in CFG.get("layers", "0,8").split(",")]
NTR, NTE = int(CFG.get("n_tr", 2400)), int(CFG.get("n_te", 600))
vlm = VLM(CFG["model"], dtype=getattr(torch, CFG.get("dtype", "float16")), device_map=CFG.get("device_map", "auto"))
CIDS = sorted(ID2NAME); cidx = {c: i for i, c in enumerate(CIDS)}
rng = random.Random(0)
tr_m = [m for m in store.metas if split_of(m["sid"]) == "train"]; te_m = [m for m in store.metas if split_of(m["sid"]) == "test"]
tr_s = [(m, rng.randrange(8)) for m in rng.sample(tr_m, min(NTR, len(tr_m)))]
te_s = [(m, rng.randrange(8)) for m in rng.sample(te_m, min(NTE, len(te_m)))]


def targets(lab):
    t = torch.zeros(len(CIDS), GRID * GRID)
    L = torch.from_numpy(lab.astype(np.int64))
    for c in np.unique(lab):
        if c in cidx:
            t[cidx[c]] = Fnn.adaptive_avg_pool2d((L == int(c)).float()[None, None], GRID).flatten()
    return t


@torch.no_grad()
def extract(samples, bs=8):
    feats = None; tg = []
    for i in range(0, len(samples), bs):
        ch = samples[i:i + bs]
        ims, labs = [], []
        for m, g in ch:
            img, lab = store.arrays(m["key"], g); ims.append(Image.fromarray(img).convert("RGB")); labs.append(lab)
        prompts = ["Describe the anatomical structures visible in this slice."] * len(ch)
        enc = vlm.to_dev(vlm.batch(ims, prompts))
        out = vlm.model(**enc, output_hidden_states=True, use_cache=False)
        msk = enc["input_ids"] == vlm.image_token_id
        if feats is None:
            Dh = out.hidden_states[0].shape[-1]
            feats = {l: torch.empty(len(samples), GRID * GRID, Dh, dtype=torch.float16) for l in layers}
        for l in layers:
            feats[l][i:i + len(ch)] = out.hidden_states[l][msk].view(len(ch), GRID * GRID, -1).half().cpu()
        del out
        tg += [targets(lb) for lb in labs]
        if i % 400 == 0: log("extract", i, len(samples))
    return feats, torch.stack(tg)


t0 = time.time()
Ftr, Ttr = extract(tr_s); Fte, Tte = extract(te_s)
log("extracted", {l: tuple(v.shape) for l, v in Ftr.items()}, round(time.time() - t0))
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class MLPConv(torch.nn.Module):
    """Probe v2 head (b): per-token MLP 3584->512->GELU->K, then one 3x3 conv over the 16x16 grid."""
    def __init__(self, D, K):
        super().__init__()
        self.mlp = torch.nn.Sequential(torch.nn.Linear(D, 512), torch.nn.GELU(), torch.nn.Linear(512, K))
        self.conv = torch.nn.Conv2d(K, K, 3, padding=1)
    def forward(self, x):                      # x (b, N, D) -> logits (b, N, K)
        h = self.mlp(x); b, N, K = h.shape
        h = h.transpose(1, 2).reshape(b, K, GRID, GRID)
        return self.conv(h).reshape(b, K, N).transpose(1, 2)


def fit(X, Y, kind, steps, lr):
    D = X.shape[-1]; K = len(CIDS)
    head = (torch.nn.Linear(D, K) if kind == "linear" else MLPConv(D, K)).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    N = X.shape[0]; g = torch.Generator().manual_seed(0); t0 = time.time()
    for step in range(steps):
        b = torch.randint(0, N, (32,), generator=g)
        x = X[b].to(dev).float(); x = Fnn.layer_norm(x, x.shape[-1:])
        y = Y[b].to(dev).transpose(1, 2)  # (b,N,C)
        loss = Fnn.binary_cross_entropy_with_logits(head(x), (y > 0.3).float(), pos_weight=torch.tensor(3.0, device=dev))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 1000 == 0: log("fit", kind, step, round(float(loss), 4), round(time.time() - t0))
    return head


ys, xs = torch.meshgrid(torch.arange(GRID), torch.arange(GRID), indexing="ij")
XY = torch.stack([(xs.flatten() + .5) / GRID, (ys.flatten() + .5) / GRID], -1)


def centroids(P, mode="soft"):  # P (n,N,C) probabilities -> (n,C,2)
    w = P.transpose(1, 2)                                     # (n,C,N)
    am = Fnn.one_hot(w.argmax(-1), w.shape[-1]).float()
    if mode == "argmax":
        w = am
    elif mode == "thresh":
        wt = w * (w > 0.5).float()
        none = wt.sum(-1, keepdim=True) == 0
        w = torch.where(none, am, wt)
    return (w.unsqueeze(-1) * XY).sum(2) / (w.sum(-1, keepdim=True) + 1e-6)


# relation items on the test slices, scored from probe centroids (image frame; patient frame with known declared g)
items = []
for k, (m, g) in enumerate(te_s):
    r2 = random.Random(k)
    for frame in ("image", "patient"):
        it = qa.make_item(m, r2, "test", frame=frame, pair_mode="any", g_fixed=g)
        if it is not None:
            assert it["g_act"] == g
            items.append((k, it))
log("probe items", len(items))
del vlm; torch.cuda.empty_cache()
res = {}
STEPS = int(CFG.get("steps", 4000))
for l in layers:
    for kind, lr in (("linear", 2e-3), ("mlpconv", 1e-3)):
        torch.manual_seed(0)
        head = fit(Ftr[l], Ttr, kind, STEPS, lr).eval()
        with torch.no_grad():
            P = torch.cat([torch.sigmoid(head(Fnn.layer_norm(Fte[l][j:j + 64].to(dev).float(), Fte[l].shape[-1:]))).cpu()
                           for j in range(0, len(Fte[l]), 64)])
            yb = (Tte.transpose(1, 2) > 0.3).float()
            inter = (P > 0.5).float().mul(yb).sum((0, 1)); uni = ((P > 0.5).float() + yb).clamp(max=1).sum((0, 1))
            miou = float((inter / uni.clamp_min(1))[uni > 0].mean())
        for mode in ("soft", "thresh", "argmax"):
            C = centroids(P, mode)
            corr = {"image": [], "patient": []}; cerr = []
            for k, it in items:
                ia, ib = cidx[it["a"]], cidx[it["b"]]
                ca, cb = C[k, ia].numpy(), C[k, ib].numpy()
                cerr.append(float(np.linalg.norm(ca - np.array(it["cA"]))))
                d = ca - cb
                if it["frame"] == "image":
                    axis, sgn = qa.IMG_REL[it["rel"]]
                else:
                    axis, sgn = qa.PAT_REL[it["rel"]]; d = qa.R(qa.inverse(it["g_decl"])) @ d
                corr[it["frame"]].append(int((sgn * d[axis] > 0) == bool(it["label"])))
            key = f"L{l}_{kind}_{mode}"
            res[key] = dict(layer=l, head=kind, readout=mode, miou=miou, acc_image=float(np.mean(corr["image"])),
                            n_image=len(corr["image"]), acc_patient=float(np.mean(corr["patient"])),
                            n_patient=len(corr["patient"]), centroid_err_median=float(np.median(cerr)))
            log("CELL", key, res[key])
            json.dump(res, open(os.path.join(OUT, "probe_v2.json"), "w"), indent=1)
json.dump(res, open(os.path.join(OUT, "probe_v2.json"), "w"), indent=1)
log("ALL DONE", round(time.time() - t0))
