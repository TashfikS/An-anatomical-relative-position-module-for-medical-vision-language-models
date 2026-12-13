# Kaggle GPU job: zero-shot MIRP evaluation of one frozen VLM (official MIRP prompt; logit + generated answers).
import subprocess, time, io, tarfile, glob, random, traceback
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.1", "accelerate>=1.0"], check=False)
import torch, numpy as np, requests
from PIL import Image
OUT = _W
from arpm.data import find_dirs
INP = CFG.get("inp", "/kaggle/input/*")
LOG = open(os.path.join(OUT, "log.txt"), "a")
def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
import transformers
log("torch", torch.__version__, "tf", transformers.__version__, "gpus", torch.cuda.device_count(),
    [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
from arpm.vlm import VLM

PROMPT = ("The image is a 2D axial slice of an abdominal CT scan with soft tissue windowing. "
          "Answer strictly with '1' for Yes or '0' for No. No explanations, no additional text. "
          "Your output must contain exactly one character: '1' or '0'."
          "Ignore anatomical correctness; focus solely on what the image shows.\n"
          "Example:\n"
          "Q: {exq} A: {exa}\n"
          "Now answer the real question:\n\n"
          "Q: {q}")


def load_mirp():
    files = {}
    if CFG.get("smoke") == "1":
        B = "https://raw.githubusercontent.com/Wolfda95/MIRP_Benchmark/main/1_dataset_guide/"
        api = requests.get("https://api.github.com/repos/Wolfda95/MIRP_Benchmark/git/trees/main?recursive=1").json()
        for t in api["tree"]:
            p = t["path"]
            if t["type"] == "blob" and (p.startswith("1_dataset_guide/RQ1/") or p.startswith("1_dataset_guide/RQ2/image_dots")
                                         or p == "1_dataset_guide/RQ2/qa_dots.json"):
                files[p] = requests.get(B + p[len("1_dataset_guide/"):]).content
    elif not [t for d in find_dirs(INP, "mirp") for t in glob.glob(d + "/mirp_*.tar")]:
        import zipfile
        url = "https://huggingface.co/datasets/DanielSantakWolf/MIRP_Your_Other_Left/resolve/main/MIRP_Dataset.zip"
        zp = "/tmp/mirp.zip"; t0_ = time.time()
        with requests.get(url, stream=True, timeout=600) as r:
            with open(zp, "wb") as f:
                for c in r.iter_content(16 << 20): f.write(c)
        log("mirp zip", os.path.getsize(zp), round(time.time() - t0_), "s")
        z = zipfile.ZipFile(zp)
        for n in z.namelist():
            if not n.endswith("/") and "__MACOSX" not in n and (n.endswith(".json") or "/RQ1/" in n or "images_dots" in n):
                files[n] = z.read(n)
        os.remove(zp)
    else:
        for tp in sorted(t for d in find_dirs(INP, "mirp") for t in glob.glob(d + "/mirp_*.tar")):
            with tarfile.open(tp) as tf:
                for m in tf.getmembers():
                    if m.isfile():
                        files[m.name] = tf.extractfile(m).read()
    log("mirp files", len(files))

    def find(suffix):
        c = [k for k in files if k.endswith(suffix) and "__MACOSX" not in k]
        assert len(c) == 1, (suffix, c[:5])
        return c[0]
    out = {}
    for exp, qa_suf, img_dir in (("RQ1", "RQ1/qa.json", "RQ1/images/"), ("RQ2dots", "RQ2/qa_dots.json", "RQ2/images_dots/")):
        qk = find(qa_suf)
        qa = json.loads(files[qk])
        root = qk[: -len(qa_suf)]
        imgs = {e["filename"]: files.get(root + img_dir + e["filename"]) for e in qa}
        qa = [e for e in qa if imgs[e["filename"]] is not None]
        out[exp] = (qa, imgs)
        log(exp, len(qa), "imgs", sum(v is not None for v in imgs.values()))
    return out, files


data, allfiles = load_mirp()
for k in allfiles:
    if "center_of_anatomical" in k:
        open(os.path.join(OUT, "anatomy_centres.json"), "wb").write(allfiles[k])
del allfiles

key = CFG["model"]
t0 = time.time()
vlm = VLM(key)
log("loaded", key, round(time.time() - t0), "s", "devmap", str(getattr(vlm.model, "hf_device_map", ""))[:300])
BS = int(CFG.get("bs", 8))
GEN = int(CFG.get("gen", 12))
conds = CFG.get("conds", "RQ1:text_first,RQ1:image_first,RQ2dots:text_first").split(",")
limit = int(CFG.get("limit", 0))
fout = open(os.path.join(OUT, f"zs_{key}.jsonl"), "a")
for cond in conds:
    exp, order = cond.split(":")
    qa, imgs = data[exp]
    names = [e["filename"] for e in qa]
    byname = {e["filename"]: e for e in qa}
    random.seed(2025)
    items = [(e, random.choice([n for n in names if n != e["filename"]])) for e in qa]
    if limit: items = items[:limit]
    t1 = time.time(); n = 0
    for i in range(0, len(items), BS):
        chunk = items[i:i + BS]
        ims, prompts, metas = [], [], []
        for e, other in chunk:
            qd = e["question_answer"][0]; exd = byname[other]["question_answer"][0]
            ims.append(Image.open(io.BytesIO(imgs[e["filename"]])))
            prompts.append(PROMPT.format(exq=exd["question"], exa=exd["answer"], q=qd["question"]))
            metas.append(dict(exp=exp, order=order, filename=e["filename"], question=qd["question"], answer=qd["answer"],
                              o1=qd["object1_name"], o2=qd["object2_name"], rf=e.get("rotate_flip_short"),
                              c=[qd["object1_center_x"], qd["object1_center_y"], qd["object2_center_x"], qd["object2_center_y"]]))
        try:
            p1, mass, texts = vlm.answer01(ims, prompts, gen_tokens=GEN, image_first=(order == "image_first"))
        except Exception as ex_:
            log("BATCHFAIL", repr(ex_), traceback.format_exc()[-800:]); continue
        for m, a, b, t in zip(metas, p1.tolist(), mass.tolist(), texts):
            m.update(model=key, p1=a, mass01=b, text=t); fout.write(json.dumps(m) + "\n")
        n += len(chunk)
        if (i // BS) % 50 == 0:
            fout.flush(); log(cond, n, "/", len(items), round(time.time() - t1), "s")
    fout.flush(); log("DONE", cond, n, round(time.time() - t1), "s")
log("ALL DONE", round(time.time() - t0))
