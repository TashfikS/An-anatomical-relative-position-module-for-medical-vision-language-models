"""Part III analyses, exactly as declared in protocol/PROTOCOL.md (III.1, III.1a, III.4).

III.1: majority vote over seeds 0-2 per item; exact McNemar; Holm over the 4 tests
       (v2.2 vs v2 and v2.2 vs LoRA-aug, on new_pros and new_pros_wrap).
       The Part II primary family is re-reported for v2.2 vs LoRA-aug (no new claims).
III.4: single-seed LoRA r32 / LoRA+loc vs each ARPM v2 seed; per-seed exact McNemar, unadjusted.
Output: results/part3/part3.json and part3.md
"""
import json, os, sys
import numpy as np
sys.path.insert(0, ".")
from arpm import stats as S

OUT = "results/part3"; os.makedirs(OUT, exist_ok=True)
PRIMARY = ["new_id", "new_para", "new_syn", "new_mirror", "new_d4_img", "new_d4_pat", "mirp_RQ1"]
PROS = ["new_pros", "new_pros_wrap"]


def norm(u):
    return u.replace("slake_yn-test-", "slake_yn-").replace("vqarad_yn-test-", "vqarad_yn-")


def correct(path):
    out = {}
    for l in open(path):
        r = json.loads(l)
        if "final" in r: y = r["final"] > 0
        elif "p" in r: y = r["p"] > 0.5
        else: y = r["p1"] > 0.5
        out[norm(r["uid"])] = int(y == bool(r["label"]))
    return out


def runs(prefix_fmt, s, seeds=(0, 1, 2)):
    R = []
    for k in seeds:
        p = f"results/{prefix_fmt.format(k=k)}/pred_{s}.jsonl"
        if not os.path.exists(p):
            return None
        R.append(correct(p))
    return R


def mv(R, uids):
    """Majority vote of correctness over seeds (odd number of seeds)."""
    return np.array([int(sum(r[u] for r in R) * 2 > len(R)) for u in uids])


def compare(A, B, s, nameA, nameB):
    """A, B: lists of per-seed correctness dicts. Returns a row; diff = B - A."""
    uids = sorted(set.intersection(*[set(r) for r in A + B]))
    a, b = mv(A, uids), mv(B, uids)
    b_only, a_only, p = S.mcnemar_exact(a, b)   # first value = items only B gets right
    return dict(set=s, A=nameA, B=nameB, n=len(uids),
                acc_A=[100 * np.mean([r[u] for u in uids]) for r in A],
                acc_B=[100 * np.mean([r[u] for u in uids]) for r in B],
                mv_A=100 * a.mean(), mv_B=100 * b.mean(), diff_mv=100 * (b.mean() - a.mean()),
                B_only=int(b_only), A_only=int(a_only), p=p)


rows = []
V2, V22, LA = "arpm-v2-pros-qwen25-s{k}", "arpm-v22-final-qwen25-s{k}", "arpm-loraaug-qwen25-s{k}-ev"
# ---- III.1 confirmatory family (4 tests)
fam = []
for s in PROS:
    v22 = runs(V22, s); la = runs(LA, s); v2 = runs(V2, s)
    if v2 is not None:
        fam.append(compare(v2, v22, s, "v2", "v2.2"))
    fam.append(compare(la, v22, s, "LoRA-aug", "v2.2"))
complete = len(fam) == 4
if complete:
    for r, ph in zip(fam, S.holm([r["p"] for r in fam])):
        r["p_holm"] = ph
for r in fam:
    r["family"] = "III.1" + ("" if complete else " (INCOMPLETE: v2 prospective runs missing)")
rows += fam
# ---- re-report: Part II primary family, v2.2 vs LoRA-aug (no new claims)
rep = [compare(runs(LA, s), runs(V22, s), s, "LoRA-aug", "v2.2") for s in PRIMARY + ["mirp_RQ2dots", "slake_yn", "vqarad_yn", "lat_orig", "lat_flip"]]
for r, ph in zip(rep[:7], S.holm([r["p"] for r in rep[:7]])):
    r["p_holm"] = ph
for r in rep:
    r["family"] = "re-report (Part II family, v2.2 vs LoRA-aug)" if r["set"] in PRIMARY else "secondary"
rows += rep
# ---- III.4: single-seed stronger baselines vs each ARPM v2 seed (unadjusted)
V2F = "arpm-v2-final-qwen25-s{k}"
for base, name in [("arpm-lora32-qwen25-s0-newev", "LoRA r32"), ("arpm-loraloc8-qwen25-s0-newev", "LoRA r8 + loc")]:
    for s in PRIMARY + ["mirp_RQ2dots"]:
        b = correct(f"results/{base}/pred_{s}.jsonl"); v = runs(V2F, s)
        per = []
        for k, vk in enumerate(v):
            u = sorted(set(b) & set(vk))
            x, y = np.array([b[i] for i in u]), np.array([vk[i] for i in u])
            v_only, b_only, p = S.mcnemar_exact(x, y)
            per.append(dict(seed=k, n=len(u), base=100 * x.mean(), v2=100 * y.mean(), v2_only=int(v_only), base_only=int(b_only), p=p))
        rows.append(dict(set=s, A=name, B="v2 (per seed)", family="III.4", per_seed=per))

json.dump(rows, open(f"{OUT}/part3.json", "w"), indent=1, default=float)
L = ["# Part III results (analysis/part3.py)", ""]
for fam_name in ["III.1", "re-report", "secondary", "III.4"]:
    sel = [r for r in rows if r["family"].startswith(fam_name)]
    if not sel:
        continue
    L += [f"## {sel[0]['family']}", ""]
    if fam_name == "III.4":
        L += ["| set | baseline | seed | n | baseline % | v2 % | p |", "|---|---|---|---|---|---|---|"]
        for r in sel:
            for q in r["per_seed"]:
                L.append(f"| {r['set']} | {r['A']} | {q['seed']} | {q['n']} | {q['base']:.1f} | {q['v2']:.1f} | {q['p']:.2g} |")
    else:
        L += ["| set | A | B | n | A per seed | B per seed | MV A | MV B | diff | p | p Holm |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sel:
            L.append(f"| {r['set']} | {r['A']} | {r['B']} | {r['n']} | {' / '.join(f'{x:.1f}' for x in r['acc_A'])} | "
                     f"{' / '.join(f'{x:.1f}' for x in r['acc_B'])} | {r['mv_A']:.1f} | {r['mv_B']:.1f} | {r['diff_mv']:+.1f} | "
                     f"{r['p']:.2g} | {r.get('p_holm', float('nan')):.2g} |")
    L.append("")
open(f"{OUT}/part3.md", "w").write("\n".join(L))
print("\n".join(L))
