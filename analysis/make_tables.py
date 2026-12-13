"""Generate paper tables (LaTeX) directly from result files. Run from the repo root: python analysis/make_tables.py
Every number in paper/tables/*.tex comes from this script; nothing is typed by hand."""
import json, os

OUT = "paper/tables"
os.makedirs(OUT, exist_ok=True)
F = json.load(open("results/final_v2/final_v2.json"))
ROW = {r["set"]: r for r in F}
NAMES = {"new_id": "Main (unseen scans)", "new_para": "Held-out paraphrases", "new_syn": "Synonyms",
         "new_mirror": "Mirrored anatomy", "new_d4_img": "D4, image frame", "new_d4_pat": "D4, patient frame",
         "mirp_RQ1": "MIRP RQ1 (external)", "mirp_RQ2dots": "MIRP RQ2, dot markers", "slake_yn": "SLAKE (closed)",
         "vqarad_yn": "VQA-RAD (closed)", "test_id": "In-distribution", "test_pair": "Held-out pairs",
         "test_para": "Held-out paraphrases", "test_syn": "Synonyms", "test_mirror": "Mirrored anatomy",
         "test_presence": "Presence", "test_d4_img": "D4, image frame", "test_d4_pat": "D4, patient frame",
         "test_mri": "MRI (modality shift)"}


def f1(x):
    return "--" if x is None else f"{x:.1f}"


def pfmt(p):
    if p is None:
        return "--"
    if p < 1e-4:
        e = f"{p:.1e}".split("e"); return f"${e[0]}\\times10^{{{int(e[1])}}}$"
    return f"{p:.2g}" if p < 0.1 else f"{p:.2f}"


def agent_acc():
    p = "results/arpm-agent-qwen25-newev/summary.json"
    return {k: 100 * v["acc"] for k, v in json.load(open(p)).items()} if os.path.exists(p) else {}


def main_table():
    A = agent_acc()
    sets = ["new_id", "new_para", "new_syn", "new_mirror", "new_d4_img", "new_d4_pat", "mirp_RQ1"]
    L = [r"\begin{table*}[t]", r"\centering", r"\small",
         r"\caption{Primary comparison on unseen data (Qwen2.5-VL-7B, frozen). Accuracy (\%), mean $\pm$ s.d. over three "
         r"seeds. $\Delta$: ARPM\,v2 $-$ LoRA on per-item majority votes, 95\% CI from a cluster bootstrap over subjects "
         r"(MIRP: source scans). $p$: exact McNemar on majority votes, Holm-corrected over the seven primary sets. "
         r"Agent: segmenter + rule-based parser + geometry (Section~\ref{sec:setup}).}",
         r"\label{tab:main}",
         r"\begin{tabular}{lrrrrrrr}", r"\toprule",
         r"Test set & $n$ & Zero-shot & Agent & LoRA r8 & ARPM\,v2 & $\Delta$ [95\% CI] & $p_{\mathrm{Holm}}$ \\", r"\midrule"]
    for s in sets:
        r = ROW[s]
        best = r["v2_mean"] > r["lora_mean"]
        v2 = f"{r['v2_mean']:.1f} $\\pm$ {r['v2_sd']:.1f}"; lo = f"{r['lora_mean']:.1f} $\\pm$ {r['lora_sd']:.1f}"
        if r["p_mv_holm"] < 0.05:
            v2, lo = (f"\\textbf{{{v2}}}", lo) if best else (v2, f"\\textbf{{{lo}}}")
        L.append(f"{NAMES[s]} & {r['n']} & {f1(r['zs'])} & {f1(A.get(s))} & {lo} & {v2} & "
                 f"{r['diff_mv']:+.1f} [{r['ci_lo']:.1f}, {r['ci_hi']:.1f}] & {pfmt(r['p_mv_holm'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(f"{OUT}/main.tex", "w").write("\n".join(L) + "\n")


def secondary_table():
    sets = ["mirp_RQ2dots", "slake_yn", "vqarad_yn", "test_id", "test_pair", "test_para", "test_syn", "test_mirror",
            "test_presence", "test_d4_img", "test_d4_pat", "test_mri"]
    L = [r"\begin{table*}[t]", r"\centering", r"\footnotesize",
         r"\caption{Secondary analyses (Qwen2.5-VL-7B). Accuracy (\%), mean over three seeds. Rows below the rule use "
         r"the original test splits, which had been evaluated before ARPM\,v2 was designed (reported for completeness). "
         r"$p$: unadjusted exact McNemar on majority votes.}", r"\label{tab:secondary}",
         r"\begin{tabular}{lrrrrr}", r"\toprule", r"Set & $n$ & Zero-shot & LoRA r8 & ARPM\,v2 & $p$ \\", r"\midrule"]
    for s in sets:
        r = ROW[s]
        if s == "test_id":
            L.append(r"\midrule")
        L.append(f"{NAMES[s]} & {r['n']} & {f1(r.get('zs'))} & {r['lora_mean']:.1f} & {r['v2_mean']:.1f} & {pfmt(r['p_mv'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(f"{OUT}/secondary.tex", "w").write("\n".join(L) + "\n")


def lingshu_table():
    pv = "results/arpm-v2-final-lingshu-s0/summary.json"
    if not os.path.exists(pv):
        return
    V = json.load(open(pv)); Z = json.load(open("results/arpm-zs-lingshu-newev/summary.json"))
    Lr = json.load(open("results/arpm-lora8-lingshu-s0-newev/summary.json"))
    sets = ["new_id", "new_para", "new_syn", "new_mirror", "new_d4_img", "new_d4_pat"]
    L = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
         r"\caption{Backbone transfer to Lingshu-7B (medical fine-tune of Qwen2.5-VL; frozen ARPM\,v2 design, single "
         r"seed). Accuracy (\%) on the unseen-scan sets.}", r"\label{tab:lingshu}",
         r"\begin{tabular}{lrrr}", r"\toprule", r"Set & Zero-shot & LoRA r8 & ARPM\,v2 \\", r"\midrule"]
    for s in sets:
        L.append(f"{NAMES[s]} & {100 * Z[s]['acc']:.1f} & {100 * Lr[s]['acc']:.1f} & {100 * V[s]['final']:.1f} \\\\")
    L.append(r"\midrule")
    for s in ["slake_yn", "vqarad_yn"]:
        L.append(f"{NAMES[s]} & {100 * V[s]['zs']:.1f} & -- & {100 * V[s]['final']:.1f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(f"{OUT}/lingshu.tex", "w").write("\n".join(L) + "\n")


def medgemma_table():
    p = "results/medgemma_v2_vs_lora.json"
    if not os.path.exists(p):
        return
    M = {r["set"]: r for r in json.load(open(p))}
    Z = json.load(open("results/arpm-mg-v2-s0-combined/summary.json"))
    sets = ["new_id", "new_para", "new_syn", "new_mirror", "new_d4_img", "new_d4_pat", "mirp_RQ1"]
    L = [r"\begin{table*}[t]", r"\centering", r"\footnotesize",
         r"\caption{Transfer to a second architecture: MedGemma-4B (SigLIP encoder, Gemma\,3 decoder; frozen ARPM\,v2 "
         r"design, bf16, single seed). Accuracy (\%). $p$: exact McNemar ARPM\,v2 vs LoRA, Holm over the seven sets.}",
         r"\label{tab:medgemma}", r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"Set & $n$ & Zero-shot & LoRA r8 & ARPM\,v2 & $p_{\mathrm{Holm}}$ \\", r"\midrule"]
    for s_ in sets:
        r = M[s_]; zs = 100 * Z[s_]["zs"]
        v2, lo = f"{r['v2']:.1f}", f"{r['lora']:.1f}"
        if r["p_holm"] < 0.05:
            v2, lo = (f"\\textbf{{{v2}}}", lo) if r["v2"] > r["lora"] else (v2, f"\\textbf{{{lo}}}")
        L.append(f"{NAMES[s_]} & {r['n']} & {zs:.1f} & {lo} & {v2} & {pfmt(r['p_holm'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(f"{OUT}/medgemma.tex", "w").write("\n".join(L) + "\n")


def v22_table():
    R = json.load(open("results/part3/part3.json"))
    fam = [r for r in R if r["family"] == "III.1"]
    rep = [r for r in R if r["family"].startswith("re-report") or (r["family"] == "secondary" and r["set"] == "mirp_RQ2dots")]
    L = [r"\begin{table*}[t]", r"\centering", r"\footnotesize",
         r"\caption{Exploratory parser augmentation (Qwen2.5-VL-7B, three seeds each). Accuracy (\%) of the per-item "
         r"three-seed majority vote, with the per-seed range in parentheses; the vote can exceed every single seed. "
         r"Top: the declared family (exact McNemar, Holm over four tests); the prospective sets were written before "
         r"the runs. Bottom: re-report of the Part~II family, v2.2 vs LoRA-aug (Holm over seven; MIRP retrospective), "
         r"and MIRP RQ2 with dot markers.}",
         r"\label{tab:v22}", r"\begin{tabular}{llrrrr}", r"\toprule",
         r"Set & Comparator (A) & $n$ & A & ARPM\,v2.2 & $p_{\mathrm{Holm}}$ \\", r"\midrule"]
    rng = lambda xs: f"({min(xs):.1f}--{max(xs):.1f})"
    names = {"new_pros": "Prospective, plain", "new_pros_wrap": "Prospective, wrapped", "mirp_RQ2dots": "MIRP RQ2 (dots)"}
    def row(r):
        a, b = f"{r['mv_A']:.1f} {rng(r['acc_A'])}", f"{r['mv_B']:.1f} {rng(r['acc_B'])}"
        p = r.get("p_holm", r["p"])
        if p < 0.05:
            if r["diff_mv"] > 0: b = r"\textbf{" + b + "}"
            else: a = r"\textbf{" + a + "}"
        star = "" if "p_holm" in r else r"$^\dagger$"
        return f"{names.get(r['set'], NAMES.get(r['set'], r['set']))} & {r['A']} & {r['n']} & {a} & {b} & {pfmt(p)}{star} " + r"\\"
    L += [row(r) for r in fam] + [r"\midrule"] + [row(r) for r in rep]
    L += [r"\bottomrule", r"\multicolumn{6}{l}{$^\dagger$ unadjusted.}", r"\end{tabular}", r"\end{table*}"]
    open(f"{OUT}/v22.tex", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main_table(); secondary_table(); lingshu_table(); medgemma_table(); v22_table()
    print(sorted(os.listdir(OUT)))
