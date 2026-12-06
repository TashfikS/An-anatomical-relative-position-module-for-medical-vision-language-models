# Kaggle GPU job: train + evaluate one method on one frozen backbone.
# methods: arpm (variants: arpm|mlp_frame|implicit|oracle|random) | lora | lora_loc | zs | textcoord
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import subprocess, time, io, tarfile, glob, random, traceback, math
if CFG.get("pip", "1") == "1":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.1", "accelerate>=1.0", "peft==0.17.1"], check=False)
import torch, numpy as np
import torch.nn.functional as Fnn
from PIL import Image
OUT = _W
from arpm.data import find_dirs


def find_file(rel):
    """Locate a file from an upstream kernel output anywhere under INP (Kaggle mounts kernels under nested paths)."""
    hits = sorted(p for b in glob.glob(INP) for p in glob.glob(os.path.join(b, "**", rel), recursive=True))
    assert hits, f"not found under {INP}: {rel}"
    return hits[0]
INP = CFG.get("inp", "/kaggle/input/*")
LOG = open(os.path.join(OUT, "log.txt"), "a")
def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
import transformers
log("torch", torch.__version__, "tf", transformers.__version__, "gpus", torch.cuda.device_count(), "cfg", {k: v for k, v in CFG.items()})
from arpm.vlm import VLM
from arpm.data import SliceStore, standard_sets
from arpm.module import ARPM, occupancy_targets, arpm_losses
from arpm import qa

SEED = int(CFG.get("seed", 0)); random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
METHOD = CFG.get("method", "arpm"); VARIANT = CFG.get("variant", "arpm")
BS = int(CFG.get("bs", 8)); EBS = int(CFG.get("ebs", 16))
LV, LQ = int(CFG.get("lv", 0)), int(CFG.get("lq", 16))
N_TRAIN = int(CFG.get("n_train", 16000)); EPOCHS = float(CFG.get("epochs", 1))
LIMIT_EVAL = int(CFG.get("limit_eval", 0)); TIME_BUDGET = float(CFG.get("hours", 11.0)) * 3600
T_START = time.time()

# ------------------------------------------------------------------ data
roots = find_dirs(INP, "tsrp")
log("data roots", roots, find_dirs(INP, "tsmri"), find_dirs(INP, "mirp"))
store = SliceStore(roots[0], "ct")
mri_roots = find_dirs(INP, "tsmri")
mstore = SliceStore(mri_roots[0], "mri") if (mri_roots and CFG.get("mri", "1") == "1") else None
log("slices", len(store.metas), "mri", len(mstore.metas) if mstore else 0)
sets = standard_sets(store.metas, n_train=N_TRAIN, seed=SEED if CFG.get("seed_data", "0") == "1" else 0,
                     mri_metas=mstore.metas if mstore else None)
from arpm.data import fingerprint
if CFG.get("dev_analyses", "0") == "1":
    from arpm.data import dev_sets
    sets.update({k: v for k, v in dev_sets(store.metas).items() if k != "dev_id"})
log({k: len(v) for k, v in sets.items()}, "fingerprint", fingerprint(sets))
if CFG.get("aug", "0") == "1":                       # protocol III.1 (v2.2 / LoRA-aug): identical augmented training items
    from arpm.data import augment_train
    sets["train"] = augment_train(sets["train"])
    log("v2.2 text augmentation", sum(it.get("text_set") == "aug" for it in sets["train"]), "of", len(sets["train"]),
        "fingerprint", fingerprint({"train": sets["train"]}))
json.dump({k: v[:3] for k, v in sets.items()}, open(os.path.join(OUT, "set_examples.json"), "w"), indent=1)


nroots = find_dirs(INP, "tsrpnew")
nstore = SliceStore(nroots[0], "ct") if nroots else None
if nstore is not None and CFG.get("new_sets", "0") == "1":
    from arpm.data import new_sets
    NS = new_sets(nstore.metas); sets.update(NS)
    log("fresh test sets", {k: len(v) for k, v in NS.items()}, "fingerprint", fingerprint(NS))
    if CFG.get("pros", "0") == "1":
        from arpm.data import pros_sets
        PS = pros_sets(nstore.metas); sets.update(PS); log("prospective sets", {k: len(v) for k, v in PS.items()}, "fingerprint", fingerprint(PS))


def item_arrays(it):
    if it.get("src") == "new":
        return nstore.arrays(it["key"], it["g_act"])
    st = mstore if it.get("modality") == "mri" else store
    return st.arrays(it["key"], it["g_act"])


def load_mirp():
    from arpm import mirp
    return mirp.load(log=log)


# ------------------------------------------------------------------ model
vlm = VLM(CFG["model"], dtype=getattr(torch, CFG.get("dtype", "float16")), device_map=CFG.get("device_map", "auto"))
dev_last = vlm.model.lm_head.weight.device if hasattr(vlm.model, "lm_head") else torch.device("cuda:0")
tok_ids = {f: [vlm.tok.encode(t, add_special_tokens=False)[0] for t in qa.FMT[f][1]] for f in qa.FMT}
log("loaded", CFG["model"], "tok_ids", tok_ids, "dev_last", dev_last)
D = vlm.hidden_size
emb_rms = float(vlm.embed.weight.float().pow(2).mean().sqrt())


def p_yes(logits, fmts):
    ids = torch.tensor([tok_ids[f] for f in fmts], device=logits.device)
    l2 = torch.gather(logits.float(), 1, ids)
    return torch.softmax(l2, -1)[:, 1]


SEMSAM = None


def semsam_tables(Ks=(8, 16, 32)):
    """MIS-SemSam (Yu et al., 2026, arXiv:2603.14579) neighbourhoods for the answer tokens only: cosine top-K over content
    tokens (base vocabulary ids, excluding special/added tokens), weights = max(0, cos)."""
    E = vlm.embed.weight
    nC = vlm.tok.vocab_size
    En = Fnn.normalize(E[:nC].float(), dim=-1)
    tabs = {}
    for f, ids in tok_ids.items():
        for t in ids:
            sim = En @ En[t]
            v, i = sim.topk(max(Ks))
            tabs[t] = {K: (i[:K].to(dev_last), v[:K].clamp_min(0).to(dev_last)) for K in Ks}
    log("semsam neighbours", {vlm.tok.decode([t]): vlm.tok.convert_ids_to_tokens(tabs[t][8][0].tolist()) for t in tabs})
    return tabs


def semsam_p(logits, fmts, K):
    pr = torch.softmax(logits.float().to(dev_last), -1)
    out = []
    for b, f in enumerate(fmts):
        sc = [float((pr[b, SEMSAM[t][K][0]] * SEMSAM[t][K][1]).sum()) for t in tok_ids[f]]
        out.append(sc[1] / max(sc[0] + sc[1], 1e-12))
    return out


def target_ids(items):
    return torch.tensor([tok_ids[it["fmt"]][it["label"]] for it in items], device=dev_last)


module = None
TRAINING_LORA = False
if METHOD == "arpm":
    module = ARPM(D, d=int(CFG.get("d", 512)), n_ev=int(CFG.get("n_ev", 4)), variant=VARIANT, emb_rms=emb_rms).to(dev_last)
    if CFG.get("init_ckpt"):
        ck = find_file(CFG["init_ckpt"])
        module.load_state_dict(torch.load(ck, map_location=dev_last)); log("loaded ARPM checkpoint", ck)
    log("ARPM params", sum(p.numel() for p in module.parameters()))
elif METHOD in ("lora", "lora_loc"):
    from peft import LoraConfig, get_peft_model
    r = int(CFG.get("lora_r", 8))
    lcfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05,
                      target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")
    if CFG.get("init_adapter"):
        from peft import PeftModel
        ad = os.path.dirname(find_file(CFG["init_adapter"] + "/adapter_config.json"))
        vlm.model = PeftModel.from_pretrained(vlm.model, ad, is_trainable=CFG.get("train", "1") == "1"); log("loaded LoRA adapter", ad)
    else:
        vlm.model = get_peft_model(vlm.model, lcfg)
    for n, p in vlm.model.named_parameters():
        if p.requires_grad: p.data = p.data.float()
    vlm.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    vlm.model.enable_input_require_grads()
    log("LoRA params", sum(p.numel() for p in vlm.model.parameters() if p.requires_grad))


def full_logits(items, images, targets=None, keep=None):
    """Standard forward for zs/lora. targets: list of target strings to teacher-force (training); returns logits for them."""
    prompts = [it["prompt"] for it in items]
    texts = [vlm.chat_text(p) + (t if targets else "") for p, t in zip(prompts, targets or [""] * len(prompts))]
    ims = [vlm.prep_image(i) for i in images]
    kw = dict(images_kwargs=dict(crop_to_patches=False)) if vlm.family == "internvl" else {}
    if vlm.family == "gemma3":
        ims = [[i] for i in ims]                     # Gemma 3 processor: one image list per sample
    enc = vlm.to_dev(vlm.proc(text=texts, images=ims, return_tensors="pt", padding=True, **kw))
    if keep is None:
        keep = 1 if not targets else 1 + max(len(vlm.tok(t, add_special_tokens=False)["input_ids"]) for t in targets)
    out = vlm.model(**enc, use_cache=False, logits_to_keep=keep)
    return out.logits, enc


def rgb(a):
    return Image.fromarray(a).convert("RGB")


# ------------------------------------------------------------------ training
def loc_target(it):
    x, y = it["cA"]
    return f"({int(round(x * 100))}, {int(round(y * 100))})"


LOC_T = "Where is the center of the {a} in this image? Answer as (x, y) in percent of the image width and height, measured from the top-left corner."


def train():
    tr = sets["train"]
    steps = int(math.ceil(len(tr) * EPOCHS / BS))
    params = [p for p in (module.parameters() if module is not None else vlm.model.parameters()) if p.requires_grad]
    lr = float(CFG.get("lr", 2e-4 if METHOD == "arpm" else 1e-4))
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    warm = min(200, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
    order = list(range(len(tr))); rng = random.Random(SEED)
    log("train steps", steps, "lr", lr)
    global TRAINING_LORA
    t0 = time.time(); hist = []
    if METHOD in ("lora", "lora_loc"):
        TRAINING_LORA = True; vlm.model.train()
        log("lora train mode", vlm.model.training, "gc", getattr(vlm.model.get_base_model(), "is_gradient_checkpointing", None))
    # ---- resumable training (LoRA): full state every CK steps; resume replays the identical data order
    CK = int(CFG.get("ckpt_every", 0)); start = 0
    named = [(n, p) for n, p in (module.named_parameters() if module is not None else vlm.model.named_parameters()) if p.requires_grad]
    if CFG.get("resume"):
        ck = torch.load(find_file(CFG["resume"]), map_location="cpu", weights_only=False)
        with torch.no_grad():
            for n, p in named:
                p.copy_(ck["params"][n].to(p.device, p.dtype))
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        torch.set_rng_state(ck["rng_cpu"])
        if torch.cuda.is_available() and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        start = ck["step"] + 1; hist = ck["hist"]
        for s_ in range(start):                     # replay shuffles so the remaining batches are identical
            if s_ * BS % len(tr) < BS: rng.shuffle(order)
        log("RESUMED from", CFG["resume"], "at step", start)
    def save_ckpt(step):
        st = dict(step=step, hist=hist, params={n: p.detach().cpu() for n, p in named}, opt=opt.state_dict(),
                  sched=sched.state_dict(), scaler=scaler.state_dict(), rng_cpu=torch.get_rng_state(),
                  rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        tmp = os.path.join(OUT, "train_ckpt.pt.tmp"); torch.save(st, tmp); os.replace(tmp, os.path.join(OUT, "train_ckpt.pt"))
        log("checkpoint saved at step", step)
    for step in range(start, steps):
        if time.time() - T_START > TIME_BUDGET * float(CFG.get("train_frac", 0.6)):
            log("time budget reached in training at step", step); break
        if step * BS % len(tr) < BS: rng.shuffle(order)
        idx = [order[(step * BS + j) % len(tr)] for j in range(BS)]
        items = [tr[i] for i in idx]
        arrs = [item_arrays(it) for it in items]
        images = [rgb(a[0]) for a in arrs]
        if METHOD == "arpm":
            P = vlm.prefix(images, [it["prompt"] for it in items], lv=LV, lq=LQ)
            gt_c = torch.tensor([[it["cA"], it["cB"]] for it in items], device=dev_last)
            o = module(P["V"].to(dev_last), P["Q"].to(dev_last), P["qmask"].to(dev_last), gt_c=gt_c)
            logits = vlm.suffix_logits(P, o["ev"])
            lm = Fnn.cross_entropy(logits.to(dev_last), target_ids(items))
            lab_t = torch.tensor(np.stack([a[1] for a in arrs]), device=dev_last)
            occ = occupancy_targets(lab_t, torch.tensor([it["a"] for it in items], device=dev_last),
                                    torch.tensor([it["b"] for it in items], device=dev_last))
            fr_t = torch.tensor([{"image": 0, "patient": 1, "none": 2}[it["frame"]] for it in items], device=dev_last)
            g_t = torch.tensor([it["g_decl"] for it in items], device=dev_last)
            isp = fr_t == 1
            hasc = torch.tensor([it.get("has_c", True) for it in items], device=dev_last)
            aux, parts = arpm_losses(o, occ, gt_c, fr_t, g_t, isp, c_mask=hasc,
                                     w_ground=float(CFG.get("w_ground", 1.0)), w_c=float(CFG.get("w_c", 1.0)))
            loss = lm + aux
        else:
            targets = [it["target"] for it in items]
            if METHOD == "lora_loc":   # interleave a centroid-text item per QA item (same slice, same transform)
                loc_items = []
                for it in items:
                    if not it.get("has_c", True): continue
                    ctx = qa.CONTEXT[it["plane"]]
                    loc_items.append(dict(it, prompt=f"{ctx}\n{LOC_T.format(a=it['name_a'])}", target=loc_target(it)))
                items2 = items + loc_items; images2 = images + [rgb(item_arrays(it)[0]) for it in loc_items]
                targets = [it["target"] for it in items2]
            else:
                items2, images2 = items, images
            opt.zero_grad(set_to_none=True)
            MB = int(CFG.get("micro_bs", 4)); tot = 0.0
            for m0 in range(0, len(targets), MB):
                it_m, im_m, tg_m = items2[m0:m0 + MB], images2[m0:m0 + MB], targets[m0:m0 + MB]
                logits, enc = full_logits(it_m, im_m, tg_m)
                lm_ = 0
                for b, t in enumerate(tg_m):
                    tid = vlm.tok(t, add_special_tokens=False)["input_ids"]
                    L = len(tid)
                    lg = logits[b, -L - 1:-1].float()
                    lm_ = lm_ + Fnn.cross_entropy(lg, torch.tensor(tid, device=lg.device), reduction="sum") / L
                lm_ = lm_ / len(targets)
                scaler.scale(lm_).backward(); tot += float(lm_)
                del logits, enc, lm_
            loss = lm = torch.tensor(tot); parts = {}
        if METHOD == "arpm":
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        hist.append(dict(step=step, loss=float(loss), lm=float(lm), gn=float(gn), **parts))
        if step % 50 == 0:
            h = hist[-50:]
            log(f"step {step}/{steps} loss {np.mean([x['loss'] for x in h]):.4f} lm {np.mean([x['lm'] for x in h]):.4f} "
                f"gn {np.mean([x['gn'] for x in h]):.2f} {round(time.time() - t0)}s",
                {k: round(float(np.mean([x[k] for x in h if k in x])), 4) for k in ("bce", "dice", "lc", "lf", "lg") if k in h[-1]},
                "gate", float(torch.tanh(module.gate)) if module is not None else "")
        if step > 0 and step % int(CFG.get("dev_every", 500)) == 0:
            acc = evaluate("dev", sets["dev"][:400], write=False)
            log("DEV", step, acc)
        if CK and (step + 1) % CK == 0 and step + 1 < steps:
            save_ckpt(step)
            if CFG.get("_test_stop_at") and step + 1 >= int(CFG["_test_stop_at"]):
                raise SystemExit("test stop after checkpoint")
    json.dump(hist, open(os.path.join(OUT, "train_hist.json"), "w"))
    if module is not None:
        torch.save(module.state_dict(), os.path.join(OUT, "arpm_module.pt"))
    else:
        vlm.model.save_pretrained(os.path.join(OUT, "lora_adapter"))


# ------------------------------------------------------------------ evaluation
def tc_prompt(it):
    xa, ya = it["cA"]; xb, yb = it["cB"]
    hint = (f"Structure centers in this image (x from the left edge, y from the top edge, in percent): "
            f"{it['name_a']}: ({xa * 100:.0f}, {ya * 100:.0f}); {it['name_b']}: ({xb * 100:.0f}, {yb * 100:.0f}).")
    return it["prompt"].replace("\nQ: ", f"\n{hint}\nQ: ", 1) if "\nQ: " in it["prompt"] else it["prompt"] + "\n" + hint


@torch.no_grad()
def evaluate(name, items, write=True):
    if module is not None: module.eval()
    vlm.model.eval()
    fout = open(os.path.join(OUT, f"pred_{name}.jsonl"), "w") if write else None
    corr = []; corr0 = []
    for i in range(0, len(items), EBS):
        ch = items[i:i + EBS]
        if "img" in ch[0]:
            images = [Image.open(io.BytesIO(it["img"])).convert("RGB") for it in ch]
        else:
            images = [rgb(item_arrays(it)[0]) for it in ch]
        fmts = [it["fmt"] for it in ch]
        recs = [dict(uid=it["uid"], label=it["label"]) for it in ch]
        try:
            if METHOD == "arpm":
                P = vlm.prefix(images, [it["prompt"] for it in ch], lv=LV, lq=LQ)
                l0 = vlm.suffix_logits(P, None); vlm.crop_cache(P)
                gt_c = torch.tensor([[it["cA"], it["cB"]] for it in ch], device=dev_last) if VARIANT == "oracle" else None
                o = module(P["V"].to(dev_last), P["Q"].to(dev_last), P["qmask"].to(dev_last), gt_c=gt_c, hard_none=True)
                l1 = vlm.suffix_logits(P, o["ev"]); vlm.crop_cache(P)
                py0, py1 = p_yes(l0, fmts).cpu(), p_yes(l1, fmts).cpu()
                closed = (o["p_fr"][:, 2] > 0.5).cpu()          # hard gate: no evidence tokens at all -> backbone output
                py1 = torch.where(closed, py0, py1)
                for r, a, b, c, fr, g, cl in zip(recs, py0.tolist(), py1.tolist(), o["c"].cpu().tolist(), o["p_fr"].cpu().tolist(),
                                                 torch.softmax(o["g_logits"].float(), -1).argmax(-1).cpu().tolist(), closed.tolist()):
                    r.update(p_zs=a, p=b, c_pred=c, p_frame=fr, g_pred=g, gate_closed=bool(cl))
            else:
                its = ch
                if METHOD == "textcoord":
                    its = [dict(it, prompt=tc_prompt(it)) for it in ch]
                logits, _ = full_logits(its, images)
                py = p_yes(logits[:, -1], fmts).cpu()
                if METHOD == "semsam":
                    p8, p16, p32 = (semsam_p(logits[:, -1], fmts, K) for K in (8, 16, 32))
                    for r, a, x8, x16, x32 in zip(recs, py.tolist(), p8, p16, p32): r.update(p=x16, p_greedy=a, p_k8=x8, p_k32=x32)
                else:
                    for r, a in zip(recs, py.tolist()): r.update(p=a)
        except Exception as e:
            log("EVALFAIL", name, i, repr(e), traceback.format_exc()[-600:])
            if "CUDA error" in repr(e) or "AcceleratorError" in repr(e):
                log("FATAL CUDA fault: stopping all evaluation; re-run the remaining sets in a fresh session")
                if fout: fout.close()
                json.dump(dict(summary, _cuda_fault=name), open(os.path.join(OUT, "summary.json"), "w"), indent=1)
                os._exit(3)
            continue
        for r in recs:
            corr.append(int((r["p"] > 0.5) == r["label"]))
            if "p_zs" in r: corr0.append(int((r["p_zs"] > 0.5) == r["label"]))
            if fout: fout.write(json.dumps(r) + "\n")
    if fout: fout.close()
    if module is not None: module.train()
    if TRAINING_LORA: vlm.model.train()     # gradient checkpointing in HF is only active in training mode
    res = dict(n=len(corr), acc=float(np.mean(corr)) if corr else None)
    if corr0: res["acc_zs"] = float(np.mean(corr0))
    return res


summary = {}
if METHOD == "semsam":
    SEMSAM = semsam_tables()
if METHOD in ("arpm", "lora", "lora_loc") and CFG.get("train", "1") == "1":
    train()
    TRAINING_LORA = False; vlm.model.eval()
eval_sets = CFG.get("eval_sets", "dev,test_id,test_pair,test_para,test_syn,test_mirror,test_presence,test_d4_img,test_d4_pat,test_mri").split(",")
for s in eval_sets:
    if s in sets:
        its = sets[s][:LIMIT_EVAL] if LIMIT_EVAL else sets[s]
        summary[s] = evaluate(s, its); log("EVAL", s, summary[s])
        json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
if CFG.get("mirp", "1") == "1":
    M = load_mirp()
    for exp, its in M.items():
        if LIMIT_EVAL: its = its[:LIMIT_EVAL]
        if time.time() - T_START > TIME_BUDGET: log("time budget: skip", exp); break
        summary["mirp_" + exp] = evaluate("mirp_" + exp, its); log("EVAL", exp, summary["mirp_" + exp])
        json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
# ------------------------------------------------------------------ general medical VQA preservation + clinical laterality flip test
def load_general():
    import pandas as pd, requests, re as _re
    srcs = {"slake_yn": "https://huggingface.co/datasets/mdwiratathya/SLAKE-vqa-english/resolve/main/data/test-00000-of-00001.parquet",
            "vqarad_yn": "https://huggingface.co/datasets/flaviagiammarino/vqa-rad/resolve/main/data/test-00000-of-00001-e5bc3d208bb4deeb.parquet"}
    out = {"lat_orig": [], "lat_flip": []}
    for name, url in srcs.items():
        b = requests.get(url, timeout=300).content
        d = pd.read_parquet(io.BytesIO(b))
        a = d.answer.astype(str).str.lower().str.strip()
        d = d[a.isin(["yes", "no"])].reset_index(drop=True)
        items = []
        for i, r in d.iterrows():
            q = r.question.strip(); q = q[0].upper() + q[1:]
            lab = int(str(r.answer).lower().strip() == "yes")
            it = dict(uid=f"{name}-{i}", img=r.image["bytes"], prompt=f"Answer with Yes or No only.\nQ: {q}", label=lab, fmt="yn",
                      cA=[0.5, 0.5], cB=[0.5, 0.5], name_a="", name_b="", src=name)
            items.append(it)
            if _re.search(r"\b(left|right)\b", q, _re.I):
                out["lat_orig"].append(dict(it, uid=f"lat-{name}-{i}"))
                sw = _re.sub(r"\b(left|right|Left|Right)\b", lambda m: {"left": "right", "right": "left", "Left": "Right", "Right": "Left"}[m.group(1)], q)
                im = Image.open(io.BytesIO(r.image["bytes"])); bb = io.BytesIO(); im.transpose(Image.FLIP_LEFT_RIGHT).save(bb, format="PNG")
                out["lat_flip"].append(dict(it, uid=f"latf-{name}-{i}", img=bb.getvalue(), prompt=f"Answer with Yes or No only.\nQ: {sw}"))
        out[name] = items
    return out


if CFG.get("general", "1") == "1" and METHOD != "textcoord":
    try:
        G = load_general()
        for k, its in G.items():
            if LIMIT_EVAL: its = its[:LIMIT_EVAL]
            summary[k] = evaluate(k, its); log("EVAL", k, summary[k])
            json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    except Exception as e:
        log("GENERALFAIL", repr(e), traceback.format_exc()[-800:])
# save the items (without image bytes) for offline analysis
json.dump({k: [{kk: vv for kk, vv in it.items() if kk != "img"} for it in v] for k, v in sets.items() if k != "train"},
          open(os.path.join(OUT, "eval_items.json"), "w"))
log("ALL DONE", round(time.time() - T_START), summary)
