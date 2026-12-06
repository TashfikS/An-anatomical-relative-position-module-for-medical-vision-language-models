# Kaggle CPU job: build TotalSeg-RP slices (CT), TotalSeg-MRI slices, and repack MIRP. CFG/_FILES injected by build_kernel.
import subprocess, time, io, tarfile, threading, queue, traceback, zipfile, shutil
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nibabel"], check=False)
import numpy as np, requests
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
import arpm.tsdata as T

OUT = _W
LOG = open(os.path.join(OUT, "build_log.txt"), "a")
def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

log("disk", shutil.disk_usage(OUT), shutil.disk_usage("/tmp"), "cpus", os.cpu_count())


def png_bytes(a):
    b = io.BytesIO(); Image.fromarray(a).save(b, format="PNG", compress_level=6); return b.getvalue()


class Shards:
    def __init__(self, prefix, max_bytes=700 << 20):
        self.prefix, self.max, self.i, self.n, self.tf = prefix, max_bytes, 0, 0, None
        self.lock = threading.Lock(); self.meta = open(prefix + "_meta.jsonl", "w"); self._open()
    def _open(self):
        if self.tf: self.tf.close()
        self.name = f"{self.prefix}_{self.i:03d}.tar"; self.tf = tarfile.open(self.name, "w"); self.size = 0; self.i += 1
    def add(self, key, meta, img, lab):
        with self.lock:
            for suf, arr in (("img", img), ("lab", lab)):
                b = png_bytes(arr); ti = tarfile.TarInfo(f"{key}.{suf}.png"); ti.size = len(b)
                self.tf.addfile(ti, io.BytesIO(b)); self.size += len(b)
            meta = dict(meta, key=key, shard=os.path.basename(self.name)); self.meta.write(json.dumps(meta) + "\n"); self.n += 1
            if self.size > self.max: self._open()
    def close(self):
        self.tf.close(); self.meta.close()


def ct_job():
    os.makedirs(os.path.join(OUT, CFG.get("outname", "tsrp")), exist_ok=True)
    sess = requests.Session()
    members = T.remote_members(sess, size=int(CFG["zip_size"]))
    log("members", len(members))
    subs = [s for s in CFG["subjects"].split(",") if s in members]
    if CFG.get("limit"): subs = subs[:int(CFG["limit"])]
    sh = Shards(os.path.join(OUT, CFG.get("outname", "tsrp"), "ct"))
    q = queue.Queue(maxsize=8)

    def dl(s):
        try:
            st, en = members[s]["span"]; return s, T.fetch_span(sess, st, en)
        except Exception as e:
            log("DLFAIL", s, repr(e)); return s, None

    def producer():
        with ThreadPoolExecutor(3) as ex:
            for item in ex.map(dl, subs): q.put(item)
        q.put(None)
    threading.Thread(target=producer, daemon=True).start()

    def work(item):
        s, b = item
        files = T.split_members(b, members[s]["span"][0], members[s]["files"])
        return s, T.process_subject(files, s)

    done = fail = 0; t0 = time.time(); futs = []

    def drain(block=False):
        nonlocal done, fail
        for f in [f for f in futs if block or f.done()]:
            futs.remove(f)
            try:
                s, sl = f.result()
                for m, I, L in sl: sh.add(f"{s}_{m['plane'][:3]}{m['index']:04d}", m, I, L)
                done += 1
            except Exception as e:
                fail += 1; log("PROCFAIL", repr(e), traceback.format_exc()[-400:])
    with ThreadPoolExecutor(3) as px:
        while True:
            it = q.get()
            if it is None: break
            if it[1] is None: fail += 1; continue
            while len(futs) >= 6:
                time.sleep(0.5); drain()
            futs.append(px.submit(work, it)); drain()
            if (done + fail) % 50 == 0: log("ct progress", done, fail, sh.n, round(time.time() - t0))
        drain(block=True)
    sh.close(); log("CT DONE subjects", done, "fail", fail, "slices", sh.n, "sec", round(time.time() - t0))


def mri_job():
    url = "https://zenodo.org/records/11367005/files/TotalsegmentatorMRI_dataset_v100.zip?download=1"
    zp = "/tmp/tsmri.zip"
    with requests.get(url, stream=True, timeout=600) as r:
        with open(zp, "wb") as f:
            for c in r.iter_content(8 << 20): f.write(c)
    log("mri zip", os.path.getsize(zp))
    z = zipfile.ZipFile(zp); names = z.namelist()
    os.makedirs(os.path.join(OUT, "tsmri"), exist_ok=True)
    json.dump(names[:300], open(os.path.join(OUT, "tsmri", "names_sample.json"), "w"))
    for n in names:
        if n.endswith("meta.csv"): open(os.path.join(OUT, "tsmri", "meta.csv"), "wb").write(z.read(n))
    bysub = {}
    for n in names:
        p = n.split("/")
        if n.endswith(".nii.gz"):
            sid = [x for x in p if x.startswith("s") and len(x) == 5]
            if sid: bysub.setdefault(sid[0], []).append(n)
    log("mri subjects", len(bysub))
    sh = Shards(os.path.join(OUT, "tsmri", "mri")); ok = 0
    for s, L in sorted(bysub.items()):
        try:
            files = {}
            for n in L:
                b = z.read(n)
                if n.endswith("mri.nii.gz"): files[f"{s}/ct.nii.gz"] = b
                elif "/segmentations/" in n: files[f"{s}/segmentations/{n.split('/')[-1]}"] = b
            sl = T.process_subject(files, s, modality="mri", min_struct=3)
            for m, I, L2 in sl: sh.add(f"{s}_{m['plane'][:3]}{m['index']:04d}", m, I, L2)
            ok += 1
        except Exception as e:
            log("MRIFAIL", s, repr(e))
    sh.close(); os.remove(zp); log("MRI DONE", ok, sh.n)


def mirp_job():
    url = "https://huggingface.co/datasets/DanielSantakWolf/MIRP_Your_Other_Left/resolve/main/MIRP_Dataset.zip"
    zp = "/tmp/mirp.zip"
    with requests.get(url, stream=True, timeout=600) as r:
        with open(zp, "wb") as f:
            for c in r.iter_content(8 << 20): f.write(c)
    log("mirp zip", os.path.getsize(zp))
    z = zipfile.ZipFile(zp); names = z.namelist()
    os.makedirs(os.path.join(OUT, "mirp"), exist_ok=True)
    json.dump([n for n in names if not n.endswith(".png")] + names[:100], open(os.path.join(OUT, "mirp", "names_sample.json"), "w"))
    keep = [n for n in names if not n.endswith("/") and (n.endswith(".json") or "/RQ1/" in n or "image_dots" in n)]
    log("mirp keep", len(keep), "of", len(names))
    tf = None; size = 0; i = 0
    for n in keep:
        if tf is None or size > (700 << 20):
            if tf: tf.close()
            tf = tarfile.open(os.path.join(OUT, "mirp", f"mirp_{i:03d}.tar"), "w"); size = 0; i += 1
        b = z.read(n); ti = tarfile.TarInfo(n); ti.size = len(b); tf.addfile(ti, io.BytesIO(b)); size += len(b)
    tf.close(); os.remove(zp); log("MIRP DONE", len(keep))


threads = []
for j in CFG.get("jobs", "ct,mri,mirp").split(","):
    f = {"ct": ct_job, "mri": mri_job, "mirp": mirp_job}[j]
    def run(f=f, j=j):
        try: f()
        except Exception as e: log("JOBFAIL", j, repr(e), traceback.format_exc()[-1500:])
    t = threading.Thread(target=run); t.start(); threads.append(t)
for t in threads: t.join()
log("ALL DONE")
