"""Build a self-contained Kaggle script: embeds arpm/*.py (base64) + a runner body + baked-in config.
usage: python jobs/build_kernel.py <runner.py> <out_dir> <kernel_slug> <owner> key=value ...
"""
import base64, json, os, sys, glob

runner, out_dir, slug, owner = sys.argv[1:5]
cfg = dict(a.split("=", 1) for a in sys.argv[5:])
gpu = cfg.pop("_gpu", "1") == "1"
srcs = [x for x in cfg.pop("_sources", "").split(";") if x]
dsrcs = [x for x in cfg.pop("_datasets", "").split(";") if x]
for k in list(cfg):
    if cfg[k].startswith("@env:"):                 # secret from the environment (e.g. @env:HF_TOKEN); never written to queue files
        cfg[k] = os.environ[cfg[k][5:]]
    elif cfg[k].startswith("@"):
        cfg[k] = open(cfg[k][1:]).read().strip()
files = {os.path.basename(p): base64.b64encode(open(p, "rb").read()).decode() for p in sorted(glob.glob("arpm/*.py"))}
head = (
    "import os, sys, base64, json\n"
    f"CFG = json.loads({json.dumps(json.dumps(cfg))})\n"
    f"_FILES = json.loads({json.dumps(json.dumps(files))})\n"
    "_W = '/kaggle/working' if os.path.isdir('/kaggle/working') else os.path.abspath('./kout')\n"
    "os.makedirs(os.path.join(_W, 'arpm'), exist_ok=True)\n"
    "for _n, _b in _FILES.items():\n"
    "    open(os.path.join(_W, 'arpm', _n), 'wb').write(base64.b64decode(_b))\n"
    "sys.path.insert(0, _W)\n"
    "if 'hf_token' in CFG: os.environ['HF_TOKEN'] = CFG.pop('hf_token')   # gated weights (read-only token, never logged)\n"
)
os.makedirs(out_dir, exist_ok=True)
open(os.path.join(out_dir, "script.py"), "w").write(head + open(runner).read())
meta = {"id": f"{owner}/{slug}", "title": slug, "code_file": "script.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_internet": True,
        "dataset_sources": dsrcs, "competition_sources": [], "kernel_sources": srcs}
if gpu:
    meta["machine_shape"] = "NvidiaTeslaT4"
json.dump(meta, open(os.path.join(out_dir, "kernel-metadata.json"), "w"))
print("built", out_dir, "gpu", gpu, "sources", srcs, "files", list(files), "cfgkeys", list(cfg))
