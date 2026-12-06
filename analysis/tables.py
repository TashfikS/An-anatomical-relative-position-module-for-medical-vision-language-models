"""Paper tables + paired statistics from results/all_preds.parquet (protocol section 5)."""
import json, os, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from arpm import stats as S

GEN = ["test_pair", "test_para", "test_syn", "test_mirror", "test_mri"]
ALL = ["test_id"] + GEN + ["test_d4_img", "test_d4_pat", "test_presence", "mirp_RQ1", "mirp_RQ2dots",
                           "slake_yn", "vqarad_yn", "lat_orig", "lat_flip"]
TBL = os.path.join(ROOT, "results", "tables"); os.makedirs(TBL, exist_ok=True)


def label(r):
    m, v = r["method"], r["variant"]
    base = {"zs": "Zero-shot (orientation in prompt)", "textcoord": "Oracle coordinates as text", "agent": "Segmenter + rules agent",
            "semsam": "MIS-SemSam decoding",
            "lora": f"LoRA {v}", "lora_loc": f"LoRA {v} + localization text"}.get(m, f"ARPM ({v})" if v != "arpm" else "ARPM")
    if m in ("arpm", "lora", "lora_loc") and int(r.get("n_train", 16000)) != 16000:
        base += f" [n={int(r['n_train'])}]"
    if m == "arpm" and float(r.get("w_ground", 1.0)) == 0:
        base += " [no grounding loss]"
    return base


def named(df, model):
    d = df[df.model == model].copy(); d["name"] = d.apply(label, axis=1); return d


def acc_table(df, model):
    d = named(df, model)
    per_seed = d.groupby(["name", "seed", "set"]).correct.mean().reset_index()
    agg = per_seed.groupby(["name", "set"]).correct.agg(["mean", "std", "count"]).reset_index()
    agg["cell"] = agg.apply(lambda r: f"{100 * r['mean']:.1f}" + (f" ± {100 * r['std']:.1f}" if r["count"] > 1 else ""), axis=1)
    return agg.pivot(index="name", columns="set", values="cell").reindex(columns=[c for c in ALL if c in set(agg.set)])


def paired(df, model, a="ARPM", sets=None):
    """ARPM (majority over seeds) vs every other method on identical items; Holm across the 5 generalization splits."""
    sets = sets or ["test_id"] + GEN
    d = named(df, model)
    maj = d.groupby(["name", "set", "uid"]).agg(correct=("correct", "mean"), sid=("sid", "first")).reset_index()
    maj["correct"] = (maj.correct > 0.5).astype(int)
    out = []
    for b in sorted(set(maj.name) - {a}):
        for s in sets:
            x = maj[(maj.name == a) & (maj.set == s)].set_index("uid"); y = maj[(maj.name == b) & (maj.set == s)].set_index("uid")
            u = x.index.intersection(y.index)
            if len(u) < 20:
                continue
            n01, n10, p = S.mcnemar_exact(x.loc[u, "correct"].values, y.loc[u, "correct"].values)
            dl, lo, hi = S.cluster_bootstrap_diff(x.loc[u, "correct"].values, y.loc[u, "correct"].values, x.loc[u, "sid"].values)
            out.append(dict(A=a, B=b, set=s, n=len(u), diff_pp=100 * dl, ci_lo=100 * lo, ci_hi=100 * hi, a_only=n10, b_only=n01, p=p))
    o = pd.DataFrame(out)
    if len(o):
        o["p_holm"] = np.nan
        for b in o.B.unique():
            m = (o.B == b) & o.set.isin(GEN)
            if m.sum():
                o.loc[m, "p_holm"] = S.holm(o.loc[m, "p"].values)
    return o


def d4(df, model):
    d = named(df, model); d = d[d.set.isin(["test_d4_img", "test_d4_pat"])]
    rows = [dict(name=n, seed=sd, set=s, consistency=S.d4_consistency(g.group.values, g.correct.values)[0])
            for (n, sd, s), g in d.groupby(["name", "seed", "set"])]
    return pd.DataFrame(rows).groupby(["name", "set"]).consistency.mean().unstack() * 100 if rows else pd.DataFrame()


def conflict(df, model):
    d = named(df, model); d = d[d.set.isin(["test_id"] + GEN)].dropna(subset=["conflict"])
    return d.groupby(["name", "conflict"]).correct.mean().unstack() * 100


def preservation(df, model, sets=("slake_yn", "vqarad_yn")):
    """Answer-change rate vs the zero-shot backbone on general medical VQA (same items)."""
    d = named(df, model); d = d[d.set.isin(sets)].dropna(subset=["p"])
    z = d[d.method == "zs"].groupby(["set", "uid"]).p.first()
    rows = []
    for (n, sd), g in d[d.method != "zs"].groupby(["name", "seed"]):
        g = g.set_index(["set", "uid"]); u = g.index.intersection(z.index)
        if len(u):
            rows.append(dict(name=n, seed=sd, changed=float(((g.loc[u, "p"] > .5) != (z.loc[u] > .5)).mean() * 100),
                             acc=float(g.loc[u, "correct"].mean() * 100)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = pd.read_parquet(os.path.join(ROOT, "results", "all_preds.parquet"))
    for model in df.model.unique():
        print("\n##", model)
        for nm, fn in (("acc", acc_table), ("paired", paired), ("d4", d4), ("conflict", conflict), ("preservation", preservation)):
            t = fn(df, model)
            if len(t):
                t.to_csv(os.path.join(TBL, f"{nm}_{model}.csv")); print(f"-- {nm}"); print(t.round(3).to_string())
