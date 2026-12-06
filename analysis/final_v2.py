"""Final comparison ARPM v2 vs LoRA r8 vs zero-shot (protocol Part II, v2.1; analysis fixed before final v2 results).

Primary family (Holm, m = 7): new_id, new_para, new_syn, new_mirror, new_d4_img, new_d4_pat, mirp_RQ1.
For each primary set:
  - accuracy mean +- s.d. over seeds 0-2 for v2 and LoRA;
  - exact McNemar v2 vs LoRA on the per-item majority vote over the 3 seeds (primary test, Holm-corrected);
  - exact McNemar per seed pair (v2 seed s vs LoRA seed s), reported unadjusted;
  - difference of majority-vote accuracy with a 10,000-sample cluster-bootstrap 95% CI (clusters = subjects for
    TotalSeg-RP-New; MIRP: items, because subject ids are not in the prediction files).
Secondary: D4 consistency (fraction of 8-transform groups all correct), SLAKE / VQA-RAD preservation (v2 vs zs),
laterality flip test, earlier test splits, MIRP RQ2-dots.
Usage: python analysis/final_v2.py <out_dir> [--v2 run0,run1,run2] [--lora run0,run1,run2] [--zs run]
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from arpm import stats as S
from arpm.data import new_sets

PRIMARY = ["new_id", "new_para", "new_syn", "new_mirror", "new_d4_img", "new_d4_pat", "mirp_RQ1"]
SECONDARY = ["mirp_RQ2dots", "slake_yn", "vqarad_yn", "lat_orig", "lat_flip", "test_id", "test_pair", "test_para",
             "test_syn", "test_mirror", "test_presence", "test_d4_img", "test_d4_pat", "test_mri"]
R = "results"


def load_pred(run, s):
    p = f"{R}/{run}/pred_{s}.jsonl"
    if not os.path.exists(p):
        return None
    out = {}
    for l in open(p):
        r = json.loads(l)
        if "final" in r:                                   # ARPM v2: log-odds
            yes = r["final"] > 0
        else:                                              # LoRA / zero-shot: P(yes)
            yes = r["p"] > 0.5
        uid = r["uid"].replace("slake_yn-test-", "slake_yn-").replace("vqarad_yn-test-", "vqarad_yn-")  # v2 runner naming
        out[uid] = int(yes == bool(r["label"]))
    return out


def new_meta():
    metas = sorted([json.loads(l) for l in open(f"{R}/arpm-databuild-new/tsrpnew/ct_meta.jsonl")], key=lambda m: m["key"])
    meta = {}
    for name, items in new_sets(metas).items():
        for it in items:
            meta[it["uid"]] = dict(sid=it["sid"], group=it.get("group"))
    ev = f"{R}/arpm-lora8-qwen25-s0-ev/eval_items.json"          # earlier test splits (same generator and seeds)
    if os.path.exists(ev):
        for name, items in json.load(open(ev)).items():
            for it in items:
                if "sid" in it:
                    meta.setdefault(it["uid"], dict(sid=it["sid"], group=it.get("group")))
    return meta


def cluster_of(u, meta):
    if u in meta:
        return meta[u]["sid"]
    if u.startswith("RQ"):                                    # MIRP: source scan, e.g. RQ1-amos_0002.nii_slice-20_...
        return u.split("-", 1)[1].split("_slice")[0]
    return u


def majority(dicts, uids):
    return np.array([int(sum(d[u] for d in dicts) * 2 > len(dicts)) for u in uids])


def compare(set_name, v2runs, loraruns, zsrun, meta):
    V = [load_pred(r, set_name) for r in v2runs]; L = [load_pred(r, set_name) for r in loraruns]
    Z = load_pred(zsrun, set_name) if zsrun else None
    V = [d for d in V if d]; L = [d for d in L if d]
    if not V:
        return None
    uids = sorted(set.intersection(*[set(d) for d in V + L + ([Z] if Z else [])]))
    row = dict(set=set_name, n=len(uids), n_v2_seeds=len(V), n_lora_seeds=len(L))
    acc = lambda d: 100 * np.mean([d[u] for u in uids])
    va = [acc(d) for d in V]; row.update(v2_mean=np.mean(va), v2_sd=np.std(va, ddof=1) if len(va) > 1 else np.nan, v2_seeds=va)
    if Z:
        row["zs"] = acc(Z)
    if L:
        la = [acc(d) for d in L]; row.update(lora_mean=np.mean(la), lora_sd=np.std(la, ddof=1) if len(la) > 1 else np.nan, lora_seeds=la)
        mv, ml = majority(V, uids), majority(L, uids)
        n01, n10, p = S.mcnemar_exact(ml, mv)              # n01 = LoRA wrong & v2 right; n10 = LoRA right & v2 wrong
        row.update(v2_mv=100 * mv.mean(), lora_mv=100 * ml.mean(), v2_only=n01, lora_only=n10, p_mv=p)
        row["p_seed"] = [S.mcnemar_exact(np.array([L[i][u] for u in uids]), np.array([V[i][u] for u in uids]))[2]
                         for i in range(min(len(V), len(L)))]
        cl = [cluster_of(u, meta) for u in uids]
        d, lo, hi = S.cluster_bootstrap_diff(mv, ml, cl)
        row.update(diff_mv=100 * d, ci_lo=100 * lo, ci_hi=100 * hi, n_clusters=len(set(cl)))
    if set_name.endswith(("d4_img", "d4_pat")) and uids[0] in meta:
        g = [meta[u]["group"] for u in uids]
        row["v2_d4cons"] = [100 * S.d4_consistency(g, [d[u] for u in uids])[0] for d in V]
        if L:
            row["lora_d4cons"] = [100 * S.d4_consistency(g, [d[u] for u in uids])[0] for d in L]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--v2", default="arpm-v2-final-qwen25-s0,arpm-v2-final-qwen25-s1,arpm-v2-final-qwen25-s2")
    ap.add_argument("--lora", default="arpm-lora8-qwen25-s0-newev,arpm-lora8-qwen25-s1-newev,arpm-lora8-qwen25-s2-newev")
    ap.add_argument("--lora_mirp", default="arpm-lora8-qwen25-s0-ev,arpm-lora8-qwen25-s1-ev,arpm-lora8-qwen25-s2-ev")
    ap.add_argument("--zs", default="arpm-zs-qwen25-newev")
    ap.add_argument("--zs_other", default="arpm-zs-qwen25-ext")
    a = ap.parse_args()
    meta = new_meta()
    v2 = a.v2.split(","); rows = []
    for s in PRIMARY + SECONDARY:
        new = s.startswith("new_")
        lora = a.lora.split(",") if new else a.lora_mirp.split(",")
        zs = a.zs if new else a.zs_other
        r = compare(s, v2, lora, zs, meta)
        if r:
            r["primary"] = s in PRIMARY; rows.append(r)
    prim = [r for r in rows if r["primary"] and "p_mv" in r]
    for r, ph in zip(prim, S.holm([r["p_mv"] for r in prim])):
        r["p_mv_holm"] = float(ph)
    os.makedirs(a.out, exist_ok=True)
    json.dump(rows, open(os.path.join(a.out, "final_v2.json"), "w"), indent=1, default=float)
    f = lambda x: "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.1f}"
    with open(os.path.join(a.out, "final_v2.md"), "w") as fh:
        fh.write("| set | n | zero-shot | LoRA r8 (mean ± s.d.) | ARPM v2 (mean ± s.d.) | Δ majority vote [95% CI] | v2-only / LoRA-only | p (Holm) |\n|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            ph = r.get("p_mv_holm", r.get("p_mv"))
            fh.write(f"| {r['set']}{' *' if r['primary'] else ''} | {r['n']} | {f(r.get('zs'))} | "
                     f"{f(r.get('lora_mean'))} ± {f(r.get('lora_sd'))} | {f(r['v2_mean'])} ± {f(r['v2_sd'])} | "
                     f"{f(r.get('diff_mv'))} [{f(r.get('ci_lo'))}, {f(r.get('ci_hi'))}] | {r.get('v2_only', '–')} / {r.get('lora_only', '–')} | "
                     f"{'–' if ph is None else f'{ph:.2g}'} |\n")
        fh.write("\n* primary family (Holm, m = 7). p: exact McNemar on the per-item majority vote over seeds.\n")
    print(open(os.path.join(a.out, "final_v2.md")).read())


if __name__ == "__main__":
    main()
