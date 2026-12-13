# Kaggle GPU job: detector(segmenter)+rules agent baseline. Trains a 2D U-Net on TotalSeg-RP train slices, parses questions
# with rules (training templates) and the frozen VLM as fallback parser, answers with deterministic geometry.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import subprocess, time, io, glob, random, math, traceback, re
if CFG.get("pip", "1") == "1":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.1", "accelerate>=1.0"], check=False)
import torch, numpy as np
import torch.nn.functional as F
from PIL import Image
OUT = _W
from arpm.data import find_dirs
INP = CFG.get("inp", "/kaggle/input/*")
LOG = open(os.path.join(OUT, "log.txt"), "a")
def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
from arpm.data import SliceStore, standard_sets, fingerprint, PRESENCE_T
from arpm.splits import split_of
from arpm import qa, agent as AG
from arpm.vlm import VLM

random.seed(0); torch.manual_seed(0); np.random.seed(0)
store = SliceStore(find_dirs(INP, "tsrp")[0], "ct")
mr = find_dirs(INP, "tsmri")
mstore = SliceStore(mr[0], "mri") if (mr and CFG.get("mri", "1") == "1") else None
sets = standard_sets(store.metas, n_train=int(CFG.get("n_train", 16000)), mri_metas=mstore.metas if mstore else None)
nr = find_dirs(INP, "tsrpnew"); nstore = SliceStore(nr[0], "ct") if nr else None
if nstore is not None and CFG.get("new_sets", "0") == "1":
    from arpm.data import new_sets
    _NS = new_sets(nstore.metas); sets.update(_NS)
    print("fresh test sets", {k: len(v) for k, v in _NS.items()}, "fingerprint", fingerprint(_NS), flush=True)
log({k: len(v) for k, v in sets.items()}, "fingerprint", fingerprint(sets))
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
PX = int(CFG.get("px", 256))

# ------------------------------------------------------------------ segmenter training
net = AG.UNet().to(dev)
tr_keys = [m["key"] for m in store.metas if split_of(m["sid"]) == "train"]
STEPS = int(CFG.get("seg_steps", 6000)); BS = int(CFG.get("seg_bs", 16))
if CFG.get("init_unet"):          # reuse the segmenter of an earlier agent run (upstream kernel output)
    _hits = sorted(p for b in glob.glob(INP) for p in glob.glob(os.path.join(b, "**", CFG["init_unet"]), recursive=True))
    net.load_state_dict(torch.load(_hits[0], map_location=dev)); STEPS = 0; log("loaded U-Net", _hits[0])
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=STEPS, pct_start=0.05) if STEPS > 0 else None
scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")


def batch_arrays(keys, gs, st=store):
    ims, labs = [], []
    for k, g in zip(keys, gs):
        i, l = st.arrays(k, g)
        ims.append(np.array(Image.fromarray(i).resize((PX, PX), Image.BILINEAR)))
        labs.append(np.array(Image.fromarray(l).resize((PX, PX), Image.NEAREST)))
    x = torch.tensor(np.stack(ims), dtype=torch.float32, device=dev)[:, None] / 255.0
    return x, torch.tensor(np.stack(labs).astype(np.int64), device=dev)


t0 = time.time()
for step in range(STEPS):
    keys = random.sample(tr_keys, BS); gs = [random.randrange(8) for _ in keys]
    x, lab = batch_arrays(keys, gs)
    y = AG.seg_targets(lab)
    with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        lo = net(x)
    lo = lo.float(); p = torch.sigmoid(lo)
    present = y.sum((2, 3)) > 0
    dice = 1 - (2 * (p * y).sum((2, 3)) + 1) / (p.sum((2, 3)) + y.sum((2, 3)) + 1)
    loss = F.binary_cross_entropy_with_logits(lo, y) + (dice * present).sum() / present.sum().clamp_min(1)
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    if step % 250 == 0:
        log("seg step", step, round(float(loss), 4), round(time.time() - t0))
net.eval()
torch.save(net.state_dict(), os.path.join(OUT, "unet.pt"))

# ------------------------------------------------------------------ parser LLM (frozen backbone, text only)
vlm = VLM(CFG.get("model", "qwen25vl7b"), dtype=getattr(torch, CFG.get("dtype", "float16")), device_map=CFG.get("device_map", "auto"))


@torch.no_grad()
def llm_parse(prompts):
    out = []
    for i in range(0, len(prompts), 8):
        ch = prompts[i:i + 8]
        texts = [vlm.proc.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": AG.llm_parse_prompt(p)}]}],
                                              add_generation_prompt=True, tokenize=False) for p in ch]
        enc = vlm.tok(texts, return_tensors="pt", padding=True).to(vlm.embed.weight.device)
        g = vlm.model.generate(**enc, max_new_tokens=96, do_sample=False)
        out += vlm.tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return out


@torch.no_grad()
def seg_probs(images):
    x = torch.tensor(np.stack([np.array(Image.fromarray(i).convert("L").resize((PX, PX), Image.BILINEAR)) for i in images]),
                     dtype=torch.float32, device=dev)[:, None] / 255.0
    with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        return torch.sigmoid(net(x).float()).cpu().numpy()


PRES_RX = [re.compile("^" + re.escape(t).replace(re.escape("{a}"), "(?P<a>.+?)") + "$", re.I) for t in PRESENCE_T]


def evaluate(name, items, images_fn):
    if CFG.get("limit_eval"):
        items = items[:int(CFG["limit_eval"])]
    prompts = [it["prompt"] for it in items]
    parses = [AG.rule_parse(p) for p in prompts]
    pres = []
    for p in prompts:
        q = p.split("\nQ: ", 1)[-1].strip(); hit = None
        for rx in PRES_RX:
            m = rx.match(q)
            if m and m.group("a") in AG.NAME2CID: hit = AG.NAME2CID[m.group("a")]
        pres.append(hit)
    need = [i for i, (pa, pr) in enumerate(zip(parses, pres)) if pa is None and pr is None]
    if need:
        txt = llm_parse([prompts[i] for i in need])
        for i, t in zip(need, txt):
            parses[i] = AG.parse_llm_json(t)
    corr = []; corr_gt = []; fout = open(os.path.join(OUT, f"pred_{name}.jsonl"), "w")
    for i in range(0, len(items), 32):
        ch = items[i:i + 32]; P = seg_probs(images_fn(ch))
        for j, it in enumerate(ch):
            k = i + j; pa = parses[k]
            if pres[k] is not None:
                c = AG.centroid(P[j], pres[k]); ans = int(c is not None); how = "presence"
            else:
                cA = AG.centroid(P[j], pa["a"]) if pa else None
                cB = AG.centroid(P[j], pa["b"]) if pa else None
                ans = AG.rule_answer(pa, cA, cB); how = pa["how"] if pa else "parse_fail"
            ok = int(ans == it["label"]) if ans is not None else 0   # failures count as wrong (no abstention credit)
            corr.append(ok)
            # true parse + the agent's own segmenter (separates parse errors from localization errors)
            ans_gt = None
            if it.get("rel") in AG.REL_OPTS and it.get("a") is not None and it.get("b") is not None:
                gp = dict(a=it["a"], b=it["b"], rel=it["rel"], frame="image" if it["rel"] in qa.IMG_REL else "patient",
                          g=it.get("g_decl", 0), how="gt")
                ans_gt = AG.rule_answer(gp, AG.centroid(P[j], it["a"]), AG.centroid(P[j], it["b"]))
            if ans_gt is not None or it.get("rel") in AG.REL_OPTS:
                corr_gt.append(int(ans_gt == it["label"]) if ans_gt is not None else 0)
            fout.write(json.dumps(dict(uid=it["uid"], label=it["label"], ans=ans, how=how, ans_gtparse=ans_gt,
                                       parse_ok=parse_correct(pa, it))) + "\n")
    fout.close()
    return dict(n=len(corr), acc=float(np.mean(corr)), llm_parsed=len(need),
                acc_gtparse=float(np.mean(corr_gt)) if corr_gt else None, n_gtparse=len(corr_gt))


def parse_correct(pa, it):
    """Semantic check: the parse implies the same yes/no answer as the item under the item's true geometry."""
    if pa is None or "cA" not in it or it.get("rel") == "presence":
        return None
    return AG.rule_answer(pa, it["cA"], it["cB"]) == it["label"]


def ts_images(ch):
    return [(nstore if it.get("src") == "new" else mstore if it.get("modality") == "mri" else store).arrays(it["key"], it["g_act"])[0] for it in ch]


summary = {}
for s in CFG.get("eval_sets", "dev,test_id,test_pair,test_para,test_syn,test_mirror,test_presence,test_d4_img,test_d4_pat,test_mri").split(","):
    if s in sets:
        try:
            summary[s] = evaluate(s, sets[s], ts_images); log("EVAL", s, summary[s])
        except Exception as e:
            log("EVALFAIL", s, repr(e), traceback.format_exc()[-800:])
        json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
log("ALL DONE", round(time.time() - t0), summary)
