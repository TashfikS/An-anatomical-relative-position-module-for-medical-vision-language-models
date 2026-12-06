# Kaggle GPU job: ARPM v2 Stage A (protocol Part II). Train a dense grounding head on frozen Qwen2.5-VL vision-encoder
# patch features (32x32, multi-layer) with TotalSegmentator masks; evaluate relation accuracy on DEV ONLY from
# predicted centroids with the TRUE parse (go/no-go: >= 85%).
import subprocess, time, random, math, traceback
if CFG.get("pip", "1") == "1":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.1", "accelerate>=1.0"], check=False)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch, numpy as np
import torch.nn.functional as F
from PIL import Image
OUT = _W
INP = CFG.get("inp", "/kaggle/input/*")
LOG = open(os.path.join(OUT, "log.txt"), "a")
def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
from arpm.vlm import VLM
from arpm.data import SliceStore, gen_set, gen_d4, find_dirs
from arpm.splits import split_of
from arpm import qa, vitfeat as V
from arpm.ground import GroundHead, centroids, occupancy_all, ground_loss
from arpm.tsdata import ID2NAME

T0 = time.time(); HOURS = float(CFG.get("hours", 8.0))
random.seed(0); torch.manual_seed(int(CFG.get("seed", 0)))
store = SliceStore(find_dirs(INP, "tsrp")[0], "ct")
log("slices", len(store.metas))
vlm = VLM(CFG.get("model", "qwen25vl7b"), dtype=getattr(torch, CFG.get("dtype", "float16")), device_map=CFG.get("device_map", "auto"))
LAYERS = [int(x) for x in CFG.get("layers", "7,15,23,31").split(",")]
vis = V.visual_of(vlm); dev = next(vis.parameters()).device
# ---- layout checks (must pass before any training) ----
chk_ims = [Image.fromarray(store.arrays(m["key"], g)[0]) for m, g in zip(store.metas[:4], [0, 1, 4, 6])]
if vlm.family == "gemma3":
    d0 = V.check_order_siglip(vlm, chk_ims); log("siglip order max|diff|", d0)
    assert d0 < 1e-3, "SigLIP patch order check failed"
else:
    r_ok, r_tr = V.check_layout(vlm, chk_ims); d_reg, d_rep = V.check_order(vlm, chk_ims)
    log("layout r", r_ok, "transposed r", r_tr, "| order max|diff| regroup", d_reg, "replicate", d_rep)
    assert r_ok > 0.99 and r_ok > r_tr and d_reg < 1e-2 and d_rep < 1e-2, "patch layout check failed"

FEAT = CFG.get("feat", "vit")             # "vit": encoder patch grid (ARPM v2); "llm": LLM image-token states (ablation)
if FEAT == "llm":
    from arpm.vlm import GRID as _LG

    @torch.no_grad()
    def llm_grid(ims, layers):
        """{layer: (B, 32, 32, D)}: LLM hidden states of the 16x16 image tokens (raster), nearest-upsampled 2x."""
        enc = vlm.to_dev(vlm.batch(ims, [""] * len(ims)))
        out = vlm.model(**enc, output_hidden_states=True, use_cache=False)
        msk = enc["input_ids"] == vlm.image_token_id
        B = len(ims); res = {}
        for l in layers:
            t = out.hidden_states[l][msk].view(B, _LG, _LG, -1).to(dev)
            res[l] = t.repeat_interleave(2, 1).repeat_interleave(2, 2)
        return res, out.hidden_states[0][msk].view(B * _LG * _LG, -1)
    # layout check: layer-0 image-token states must equal the encoder's official (raster-order) output
    _, h0 = llm_grid(chk_ims, [0])
    pv, thw = V.pixel_inputs(vlm, chk_ims)
    ref = vis(pv.to(dev, dtype=next(vis.parameters()).dtype), grid_thw=thw.to(dev))
    d_llm = float((h0.to(dev).float() - ref.float()).abs().max()); log("LLM image-token order max|diff| vs encoder output", d_llm)
    assert d_llm < 1e-2, "LLM image-token layout check failed"
CIDS = sorted(ID2NAME); K = len(CIDS)
lut = torch.full((256,), -1, dtype=torch.long)
for i, c in enumerate(CIDS): lut[c] = i
lut = lut.to(dev)
C_IN = (llm_grid(chk_ims[:1], LAYERS[:1])[0] if FEAT == "llm" else V.vit_grid(vlm, chk_ims[:1], LAYERS[:1]))[LAYERS[0]].shape[-1]
head = GroundHead(C_IN, len(LAYERS), d=int(CFG.get("d", 256)), grid=32, depth=int(CFG.get("depth", 4)), n_classes=K).to(dev)
log("head params", sum(p.numel() for p in head.parameters()), "K", K, "layers", LAYERS, "c_in", C_IN, "feat", FEAT)

tr_m = [m for m in store.metas if split_of(m["sid"]) == "train"]
STEPS, BS = int(CFG.get("steps", 6000)), int(CFG.get("bs", 16))
opt = torch.optim.AdamW(head.parameters(), lr=float(CFG.get("lr", 1e-3)), weight_decay=1e-4)
warm = min(200, max(1, STEPS // 10))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / STEPS))))
rng = random.Random(int(CFG.get("seed", 0)))


def batch_feats(ms_gs):
    ims, labs = [], []
    for m, g in ms_gs:
        I, L = store.arrays(m["key"], g); ims.append(Image.fromarray(I)); labs.append(torch.from_numpy(np.ascontiguousarray(L).astype(np.uint8)))
    f = llm_grid(ims, LAYERS)[0] if FEAT == "llm" else V.vit_grid(vlm, ims, LAYERS)
    return [f[l] for l in LAYERS], torch.stack(labs).to(dev)


hist = []
t1 = time.time()
for step in range(STEPS):
    if time.time() - T0 > HOURS * 3600 * 0.7:
        log("time budget: stop training at", step); break
    ms = [(rng.choice(tr_m), rng.randrange(8)) for _ in range(BS)]
    feats, lab = batch_feats(ms)
    occ = occupancy_all(lab, lut, K)
    logits = head(feats)
    loss, parts = ground_loss(logits.float(), occ)
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step(); sched.step()
    if step % 100 == 0:
        hist.append(dict(step=step, loss=float(loss), **parts))
        log(f"step {step}/{STEPS} loss {float(loss):.4f} {parts} {round(time.time() - t1)}s")
torch.save(head.state_dict(), os.path.join(OUT, "ground_head.pt"))
json.dump(hist, open(os.path.join(OUT, "train_hist.json"), "w"))

# ---------------- DEV evaluation (true parse) ----------------
head.eval()
sets = {"dev_id": gen_set(store.metas, 1200, 2001, "dev", pair_mode="train"),
        "dev_pair": gen_set(store.metas, 600, 2002, "dev", pair_mode="heldout"),
        "dev_mirror": gen_set(store.metas, 400, 2005, "dev", pair_mode="any", frame="patient", mirrored=True),
        "dev_d4_img": gen_d4(store.metas, 50, 2008, split="dev", frame="image"),
        "dev_d4_pat": gen_d4(store.metas, 50, 2009, split="dev", frame="patient")}
REL = lambda it: it.get("rel") in qa.IMG_REL or it.get("rel") in qa.PAT_REL
need = sorted({(it["key"], it["g_act"]) for v in sets.values() for it in v if REL(it)})
log("dev items", {k: len(v) for k, v in sets.items()}, "unique (slice,g)", len(need))
PRED = {}; inter = torch.zeros(K); uni = torch.zeros(K)
with torch.no_grad():
    for j in range(0, len(need), BS):
        ch = need[j:j + BS]
        feats, lab = batch_feats([(store.by_key[k], g) for k, g in ch])
        P = torch.sigmoid(head(feats).float())
        occ = occupancy_all(lab, lut, K)
        pb, tb = (P > 0.5).float(), (occ > 0.3).float()
        inter += (pb * tb).sum((0, 2, 3)).cpu(); uni += ((pb + tb) > 0).float().sum((0, 2, 3)).cpu()
        C = {md: centroids(P, md).cpu().numpy() for md in ("soft", "thresh", "argmax")}
        for b, kg in enumerate(ch):
            PRED[kg] = {md: C[md][b] for md in C}
miou = float((inter / uni.clamp_min(1))[uni > 0].mean())
res = {"miou": miou}
recs = []
for sname, items in sets.items():
    for md in ("soft", "thresh", "argmax"):
        corr = {"image": [], "patient": []}; cerr = []
        for it in items:
            if not REL(it): continue
            C = PRED[(it["key"], it["g_act"])][md]
            ca, cb = C[CIDS.index(it["a"])], C[CIDS.index(it["b"])]
            d = ca - cb
            if it["frame"] == "image": ax, sg = qa.IMG_REL[it["rel"]]
            else: ax, sg = qa.PAT_REL[it["rel"]]; d = qa.R(qa.inverse(it["g_decl"])) @ d
            ok = int((sg * d[ax] > 0) == bool(it["label"]))
            corr[it["frame"]].append(ok); cerr.append(float(np.linalg.norm(ca - np.array(it["cA"]))))
            if md == "thresh":
                area = store.by_key[it["key"]]["stats"].get(str(it["a"]), {}).get("area", 0)
                recs.append(dict(set=sname, frame=it["frame"], ok=ok, a=it["a"], b=it["b"], area_a=area,
                                 plane=it.get("plane"), group=it.get("group")))
        allc = corr["image"] + corr["patient"]
        res[f"{sname}_{md}"] = dict(acc=float(np.mean(allc)), n=len(allc),
                                     acc_image=float(np.mean(corr["image"])) if corr["image"] else None,
                                     acc_patient=float(np.mean(corr["patient"])) if corr["patient"] else None,
                                     cerr_median=float(np.median(cerr)))
        log("DEV", sname, md, res[f"{sname}_{md}"])
json.dump(res, open(os.path.join(OUT, "stageA.json"), "w"), indent=1)
with open(os.path.join(OUT, "stageA_items.jsonl"), "w") as f:
    for r in recs: f.write(json.dumps(r) + "\n")
log("ALL DONE", round(time.time() - T0), "mIoU", round(miou, 3))
