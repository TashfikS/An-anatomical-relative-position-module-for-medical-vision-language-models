"""Figure: ARPM overview. Real TotalSeg-RP slice (s0004_axi0252) under a declared horizontal flip (g = 4).
The grounding inset shows the TRUE masks of the two queried structures as an illustration of occupancy maps
(stated in the caption). Run from the repo root."""
import sys
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
sys.path.insert(0, ".")
from arpm.data import SliceStore
from arpm.tsdata import ID2NAME
from arpm import qa

BLUE, BLUE_L, GRAY, GRAY_L = "#1f5fa8", "#dce7f5", "#7a7a7a", "#eeeeee"
C_A, C_B = "#e08a00", "#7b3fa0"          # spleen (A), liver (B)


def make(out="paper/figs/method.pdf", key="s0004_axi0252", g=4):
    st = SliceStore("data_local/mini/kout/tsrp", "ct")
    n2i = {v: k for k, v in ID2NAME.items()}
    A, B = n2i["spleen"], n2i["liver"]
    I, L = st.arrays(key, g)
    fig = plt.figure(figsize=(7.16, 3.0))
    ov = fig.add_axes([0, 0, 1, 1]); ov.set_xlim(0, 1); ov.set_ylim(0, 1); ov.axis("off")

    def box(x, y, w, h, text, fc, ec, bold=False, size=7):
        ov.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", fc=fc, ec=ec, lw=0.8))
        ov.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, fontweight="bold" if bold else "normal")

    def arrow(x0, y0, x1, y1, col="#333333", rad=0.0):
        ov.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=0.8, color=col, shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))

    # ---- input
    ax = fig.add_axes([0.01, 0.40, 0.17, 0.17 * 7.16 / 3.0]); ax.imshow(I, cmap="gray"); ax.axis("off")
    ov.text(0.01, 0.97, "Input", fontsize=8, fontweight="bold", va="top")
    ov.text(0.01, 0.36, "Q: The slice has been flipped\nhorizontally. Is the spleen\nto the patient's left of\nthe liver?", fontsize=6.3,
            va="top", family="DejaVu Sans")
    # ---- frozen backbone
    box(0.23, 0.70, 0.15, 0.13, "Vision encoder\n(frozen)", GRAY_L, GRAY)
    box(0.23, 0.17, 0.15, 0.13, "Language model\n(frozen)", GRAY_L, GRAY)
    arrow(0.19, 0.72, 0.23, 0.765); arrow(0.19, 0.30, 0.23, 0.235)
    # ---- ARPM region
    ov.add_patch(FancyBboxPatch((0.415, 0.04), 0.575, 0.90, boxstyle="round,pad=0.004,rounding_size=0.015", fc="none",
                                ec=BLUE, lw=0.8, ls=(0, (4, 2))))
    ov.text(0.425, 0.925, "ARPM (trainable, 14.5 M parameters)", fontsize=7.5, color=BLUE, fontweight="bold", va="top")
    # grounding
    box(0.44, 0.66, 0.14, 0.20, "Dense\ngrounding\n(32×32, 4 layers)", BLUE_L, BLUE)
    arrow(0.38, 0.765, 0.44, 0.765)
    ax2 = fig.add_axes([0.61, 0.555, 0.125, 0.125 * 7.16 / 3.0])
    ax2.imshow(I, cmap="gray")
    for cid, col in ((A, C_A), (B, C_B)):
        msk = (L == cid)
        rgba = np.zeros(msk.shape + (4,)); rgba[msk] = mpl.colors.to_rgba(col, 0.55); ax2.imshow(rgba)
        ys, xs = np.nonzero(msk); ax2.plot(xs.mean(), ys.mean(), "o", ms=3.5, mfc=col, mec="white", mew=0.6)
    ca = np.array(np.nonzero(L == A)[::-1]).mean(1); cb = np.array(np.nonzero(L == B)[::-1]).mean(1)
    ax2.annotate("", xy=ca, xytext=cb, arrowprops=dict(arrowstyle="-|>", color="white", lw=0.9))
    ax2.axis("off")
    ov.text(0.67, 0.535, "spleen", color=C_A, fontsize=6.3, ha="right", va="top")
    ov.text(0.675, 0.535, "liver", color=C_B, fontsize=6.3, ha="left", va="top")
    arrow(0.58, 0.76, 0.605, 0.76)
    # parser
    box(0.44, 0.12, 0.14, 0.22, "Question\nparser\n(4 slots)", BLUE_L, BLUE)
    arrow(0.38, 0.235, 0.44, 0.235)
    ov.text(0.605, 0.33, "A = spleen\nB = liver\nr = patient-left\ng = horizontal flip", fontsize=6.3, va="top")
    arrow(0.58, 0.23, 0.60, 0.23)
    # reasoner
    box(0.77, 0.52, 0.20, 0.30,
        "Exact $D_4$ reasoner\n\n$\\Delta = \\hat{c}_A - \\hat{c}_B$\n$\\Delta_{\\rm pat} = R_g^{-1}\\Delta$\n→ verdict $m$", BLUE_L, BLUE)
    arrow(0.75, 0.70, 0.77, 0.70); arrow(0.71, 0.24, 0.80, 0.52, rad=0.25)
    # fusion
    box(0.77, 0.12, 0.20, 0.26, "Fusion + applicability gate\n$\\tilde z = f(z_0, m, \\gamma)$\n$z = \\pi_r(\\mathrm{none})\\,z_0$\n$\;+\,(1-\\pi_r(\\mathrm{none}))\\,\\tilde z$", BLUE_L, BLUE, size=6.5)
    arrow(0.87, 0.52, 0.87, 0.38)
    ov.plot([0.30, 0.30, 0.80], [0.17, 0.085, 0.085], color=GRAY, lw=0.8)
    arrow(0.80, 0.085, 0.80, 0.12, col=GRAY)
    ov.text(0.53, 0.075, "backbone answer log-odds $z_0$", fontsize=6.3, color=GRAY, ha="center", va="top")
    ov.text(0.87, -0.005, "Answer: Yes", fontsize=7.5, fontweight="bold", ha="center", va="top")
    arrow(0.87, 0.12, 0.87, 0.0)
    fig.savefig(out, bbox_inches="tight"); fig.savefig(out.replace(".pdf", ".png"), dpi=300, bbox_inches="tight")
    return fig, dict(ca=ca, cb=cb, d=ca - cb)
