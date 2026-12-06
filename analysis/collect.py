"""Collect per-item predictions from all fetched Kaggle runs into one long table.

Run metadata comes from tools/jobs.json (key=value config of each push). Output: results/all_preds.parquet.
"""
import glob, json, os, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def run_meta(slug, jobs):
    kv = dict(x.split("=", 1) for x in jobs.get(slug, {}).get("kv", []) if "=" in x)
    runner = jobs.get(slug, {}).get("runner", "")
    method = "agent" if "run_agent" in runner else kv.get("method", "zs")
    variant = kv.get("variant", "arpm") if method == "arpm" else ""
    if method in ("lora", "lora_loc"):
        variant = "r" + kv.get("lora_r", "8")
    return dict(run=slug, method=method, variant=variant, model=kv.get("model", "qwen25vl7b"), seed=int(kv.get("seed", 0)),
                n_train=int(kv.get("n_train", 16000)), lv=kv.get("lv", "0"), lq=kv.get("lq", "16"), n_ev=kv.get("n_ev", "4"),
                w_ground=kv.get("w_ground", "1.0"))


def load(dirs=None):
    jobs = json.load(open(os.path.join(ROOT, "tools/jobs.json")))
    rows = []
    dirs = dirs or sorted(glob.glob(os.path.join(ROOT, "results", "*")))
    for d in dirs:
        slug = os.path.basename(d)
        preds = glob.glob(os.path.join(d, "pred_*.jsonl"))
        if not preds or slug not in jobs:
            continue
        meta = run_meta(slug, jobs)
        items = {}
        ip = os.path.join(d, "eval_items.json")
        if os.path.exists(ip):
            for s, its in json.load(open(ip)).items():
                for it in its:
                    items[it["uid"]] = it
        for pf in preds:
            s = os.path.basename(pf)[5:-6]
            for l in open(pf):
                r = json.loads(l)
                if "p" in r:
                    corr = int((r["p"] > 0.5) == bool(r["label"]))
                else:
                    corr = int(r.get("ans") is not None and r["ans"] == r["label"])
                it = items.get(r["uid"], {})
                rows.append(dict(meta, set=s, uid=r["uid"], label=r["label"], correct=corr, p=r.get("p"), p_zs=r.get("p_zs"),
                                 sid=it.get("sid", r["uid"]), frame=it.get("frame"), rel=it.get("rel"), conflict=it.get("conflict"),
                                 group=it.get("group"), g_decl=it.get("g_decl"), swapped=it.get("swapped"), how=r.get("how"),
                                 plane=it.get("plane")))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = load()
    df.to_parquet(os.path.join(ROOT, "results", "all_preds.parquet"))
    print(df.groupby(["method", "variant", "model", "seed", "set"]).correct.agg(["mean", "size"]).round(3).to_string())
