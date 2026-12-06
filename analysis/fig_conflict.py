"""Figure: accuracy on conflict vs non-conflict items (Qwen2.5-VL-7B, unseen scans). Bars = 3-seed majority vote
(the numbers quoted in the text); dots = individual seeds. Run from the repo root."""
import json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

E = json.load(open("results/arpm-mg-lora8-s0-final/eval_items.json"))


def corr(p):
    out = {}
    for l in open(p):
        r = json.loads(l)
        y = (r["final"] > 0) if "final" in r else ((r["p"] > 0.5) if "p" in r else r["p1"] > 0.5)
        out[r["uid"]] = int(y == bool(r["label"]))
    return out


METHODS = [("ARPM (ours)", "results/arpm-v2-final-qwen25-s{k}/pred_{s}.jsonl", (0, 1, 2), "#1f5fa8"),
           ("LoRA r8", "results/arpm-lora8-qwen25-s{k}-newev/pred_{s}.jsonl", (0, 1, 2), "#9a9a9a"),
           ("Zero-shot", "results/arpm-zs-qwen25-newev/pred_{s}.jsonl", (0,), "#d9d9d9")]
SETS = [("new_id", "Main"), ("new_mirror", "Mirrored\nanatomy"), ("new_d4_img", "Transformed,\nimage frame"),
        ("new_d4_pat", "Transformed,\npatient frame")]


def stats(s, conflict):
    items = {x["uid"]: x for x in E[s] if x["conflict"] == conflict}
    res = {}
    for name, fmt, seeds, _ in METHODS:
        C = [corr(fmt.format(k=k, s=s)) for k in seeds]
        u = sorted(set(items) & set(C[0]))
        if not u:
            res[name] = None; continue
        per = [100 * np.mean([c[x] for x in u]) for c in C]
        mv = 100 * np.mean([int(sum(c[x] for c in C) * 2 > len(C)) for x in u])
        res[name] = dict(mv=mv, per=per, n=len(u))
    return res


def make(out="paper/figs/conflict.pdf"):
    D = {(s, c): stats(s, c) for s, _ in SETS for c in (True, False)}
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.6), sharey=True, gridspec_kw=dict(width_ratios=[3, 4], wspace=0.06))
    w = 0.26
    for ax, conflict, sets in ((axes[0], True, SETS[:3]), (axes[1], False, SETS)):
        for i, (s, lab) in enumerate(sets):
            r = D[(s, conflict)]
            for j, (name, _, _, col) in enumerate(METHODS):
                v = r[name]
                x = i + (j - 1) * w
                ax.bar(x, v["mv"], w * 0.92, color=col, edgecolor="#1f5fa8" if j == 0 else "none", lw=0.6, zorder=2)
                if len(v["per"]) > 1:
                    ax.scatter([x] * len(v["per"]), v["per"], s=6, color="black", zorder=3, lw=0)
            ax.text(i, 101, f"n={r['ARPM (ours)']['n']}", ha="center", va="bottom", fontsize=6, color="#444444")
        ax.axhline(50, ls="--", lw=0.7, color="#555555", zorder=1)
        ax.set_xticks(range(len(sets)), [l for _, l in sets])
        ax.set_ylim(0, 110); ax.set_yticks([0, 25, 50, 75, 100])
        ax.margins(x=0.04)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title("Canonical anatomy wrong (conflict items)", loc="left")
    axes[1].set_title("Canonical anatomy right (non-conflict items)", loc="left")
    axes[0].set_ylabel("Accuracy (%)")
    axes[1].text(1.0, 50, " chance", fontsize=6, color="#555555", va="center", ha="left", transform=mpl.transforms.blended_transform_factory(axes[1].transAxes, axes[1].transData))
    handles = [mpl.patches.Patch(facecolor=c, edgecolor="#1f5fa8" if k == 0 else "none", label=n)
               for k, (n, _, _, c) in enumerate(METHODS)]
    handles.append(mpl.lines.Line2D([], [], ls="none", marker="o", ms=2.5, color="black", label="single seed"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.13))
    fig.savefig(out, bbox_inches="tight"); fig.savefig(out.replace(".pdf", ".png"), dpi=300, bbox_inches="tight")
    return fig, D
