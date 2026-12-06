# Kaggle GPU job: MedGemma-4B-IT smoke test (protocol III.2). fp32 on T4x2 unless dtype is given.
# Pass: finite LLM hidden states + SigLIP patch grids on 10 slices, exact SigLIP order check, valid 0/1 answers,
# zero-shot accuracy near 50% on test_id items; records speed and memory for planning.
import subprocess, time, traceback
if CFG.get("pip", "1") == "1":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.1", "accelerate>=1.0"], check=False)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch, numpy as np
from PIL import Image
OUT = _W
INP = CFG.get("inp", "/kaggle/input/*")
LOG = open(os.path.join(OUT, "log.txt"), "a")
def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
from arpm.vlm import VLM
from arpm.data import SliceStore, standard_sets, find_dirs, fingerprint
from arpm import vitfeat as V

res = {}
try:
    store = SliceStore(find_dirs(INP, "tsrp")[0], "ct")
    S = standard_sets(store.metas, n_train=100); log("test_id fp", fingerprint({"test_id": S["test_id"]}))
    t = time.time()
    vlm = VLM(CFG.get("model", "medgemma4b"), dtype=getattr(torch, CFG.get("dtype", "float32")), device_map="auto")
    res["load_s"] = round(time.time() - t); res["gpus"] = torch.cuda.device_count()
    res["mem_GB"] = [round(torch.cuda.memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())]
    log("loaded", res, "px", vlm.px, "digits", vlm.digit_ids, "hidden", vlm.hidden_size)
    its = S["test_id"][:10]; ims = [Image.fromarray(store.arrays(it["key"], it["g_act"])[0]) for it in its]
    res["siglip_order_diff"] = V.check_order_siglip(vlm, ims[:4])
    f = V.vit_grid(vlm, ims, [6, 13, 20, 26])
    res["grid"] = {k: list(v.shape) for k, v in f.items()}; res["grid_finite"] = all(bool(torch.isfinite(v).all()) for v in f.values())
    P = vlm.prefix(ims[:4], [it["prompt"] for it in its[:4]], lv=0, lq=int(CFG.get("lq", 19)))
    res["Q_shape"] = list(P["Q"].shape); res["Q_finite"] = bool(torch.isfinite(P["Q"]).all()); res["V_finite"] = bool(torch.isfinite(P["V"]).all())
    log("checks", res)
    # zero-shot accuracy + timing
    N = int(CFG.get("n_zs", 400)); bs = int(CFG.get("bs", 4)); items = S["test_id"][:N]
    corr, mass, t = [], [], time.time()
    for i in range(0, len(items), bs):
        ch = items[i:i + bs]
        p1, m, txt = vlm.answer01([Image.fromarray(store.arrays(it["key"], it["g_act"])[0]) for it in ch], [it["prompt"] for it in ch],
                                  gen_tokens=3 if i == 0 else 0)
        if txt: log("sample generations", txt)
        corr += [int((float(a) > 0.5) == bool(it["label"])) for a, it in zip(p1, ch)]; mass += [float(x) for x in m]
        res["nan_p1"] = res.get("nan_p1", 0) + int(torch.isnan(p1).sum())
    res["zs_acc"] = float(np.mean(corr)); res["n_zs"] = len(corr); res["mass01_median"] = float(np.median(mass))
    res["s_per_item"] = round((time.time() - t) / len(items), 3)
    res["peak_GB"] = [round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())]
    res["attn_impl"] = str(getattr(vlm.model.config, "_attn_implementation", None))
    # cost of one Stage-A-style feature pass (batch of 16)
    t = time.time(); _ = V.vit_grid(vlm, ims[:8] * 2, [6, 13, 20, 26]); torch.cuda.synchronize(); res["grid_s_per16"] = round(time.time() - t, 2)
    res["PASS"] = bool(res["siglip_order_diff"] < 1e-3 and res["grid_finite"] and res["Q_finite"] and res["V_finite"]
                       and res["nan_p1"] == 0 and res["mass01_median"] > 0.5 and 0.40 <= res["zs_acc"] <= 0.65)
except Exception as e:
    res["error"] = repr(e); log("FAIL", repr(e), traceback.format_exc()[-1500:])
json.dump(res, open(os.path.join(OUT, "smoke.json"), "w"), indent=1)
log("ALL DONE", res)
