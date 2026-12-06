"""MIRP benchmark loader (Wolf et al., 2025; CC BY 4.0). Downloads the official zip from Hugging Face inside the job.

Full-release layout: MIRP_Dataset/RQ1/{qa.json, images/}, MIRP_Dataset/RQ2/{qa_dots.json, images_dots/}, ...
(the GitHub dataset guide uses 'image_dots'; both spellings are accepted).
Images are 8-bit RGB(A) 512x512 PNGs.
"""
import io, json, os, random, time, zipfile

URL = "https://huggingface.co/datasets/DanielSantakWolf/MIRP_Your_Other_Left/resolve/main/MIRP_Dataset.zip"
PROMPT = ("The image is a 2D axial slice of an abdominal CT scan with soft tissue windowing. "
          "Answer strictly with '1' for Yes or '0' for No. No explanations, no additional text. "
          "Your output must contain exactly one character: '1' or '0'."
          "Ignore anatomical correctness; focus solely on what the image shows.\n"
          "Example:\n"
          "Q: {exq} A: {exa}\n"
          "Now answer the real question:\n\n"
          "Q: {q}")
EXPS = {"RQ1": ("RQ1/qa.json", ("RQ1/images/",)), "RQ2dots": ("RQ2/qa_dots.json", ("RQ2/images_dots/", "RQ2/image_dots/"))}


def download(path="/tmp/mirp.zip", log=print):
    import requests
    if not os.path.exists(path):
        t0 = time.time()
        with requests.get(URL, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(path, "wb") as f:
                for c in r.iter_content(16 << 20):
                    f.write(c)
        log("mirp zip", os.path.getsize(path), round(time.time() - t0), "s")
    return zipfile.ZipFile(path)


def load(exps=("RQ1", "RQ2dots"), log=print, seed=2025):
    """Returns {exp: [item]} with item = dict(uid, exp, img(bytes), prompt, label, fmt, question, name_a, name_b, rf, cA, cB)."""
    from PIL import Image
    z = download(log=log)
    names = set(z.namelist())
    out = {}
    for exp in exps:
        qa_suf, img_dirs = EXPS[exp]
        qk = [n for n in names if n.endswith(qa_suf) and "__MACOSX" not in n]
        assert len(qk) == 1, (exp, qk)
        root = qk[0][: -len(qa_suf)]
        Q = json.loads(z.read(qk[0]))
        idir = [d for d in img_dirs if any(n.startswith(root + d) for n in names)]
        assert idir, (exp, "no image dir")
        byname = {e["filename"]: e for e in Q}
        fns = [e["filename"] for e in Q]
        rng = random.Random(seed)
        items = []
        for e in Q:
            other = rng.choice([n for n in fns if n != e["filename"]])
            p = root + idir[0] + e["filename"]
            if p not in names:
                continue
            b = z.read(p)
            W, H = Image.open(io.BytesIO(b)).size
            qd = e["question_answer"][0]; ex = byname[other]["question_answer"][0]
            items.append(dict(uid=f"{exp}-{e['filename']}", exp=exp, img=b, sid=e.get("base_name", e["filename"]), label=int(qd["answer"]), fmt="01",
                              prompt=PROMPT.format(exq=ex["question"], exa=ex["answer"], q=qd["question"]),
                              question=qd["question"], name_a=qd["object1_name"], name_b=qd["object2_name"],
                              rf=e.get("rotate_flip_short"),
                              cA=[qd["object1_center_x"] / (W - 1), qd["object1_center_y"] / (H - 1)],
                              cB=[qd["object2_center_x"] / (W - 1), qd["object2_center_y"] / (H - 1)]))
        log("mirp", exp, len(items), "of", len(Q), "dir", idir[0])
        out[exp] = items
    return out
