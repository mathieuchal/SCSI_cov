import json, os, sys
import numpy as np
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # toys/ (plotstyle)
from plotstyle import *

setup()
plt.rcParams.update({"font.size": 6, "axes.titlesize": 6.4, "axes.labelsize": 6, "xtick.labelsize": 5, "ytick.labelsize": 5,
                     "legend.fontsize": 5.2, "pdf.fonttype": 42, "axes.titlelocation": "left", "lines.linewidth": 1.4})
PNG = "figs"
os.makedirs(PNG, exist_ok=True)

def save(fig, name):
    fig.savefig(f"{PNG}/{name}.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    print("wrote", f"{PNG}/{name}.png")

# one representative run per toy -- (train.json stem, bare toy name for the oracle file, panel title).
# Same architecture family (ResNet/MLP) across all 7 for an apples-to-apples read, EXCEPT ar1 which only
# has the small baseline MLP (hidden=256/depth=4) on file, not a hidden=1024/depth=10 "resnet10" run.
RUNS = [
    ("iw_ri_d16_inf_resnet10",    "iw_ri_d16_inf",    "IW, RI"),
    ("iw_nonri_d16_inf_resnet10", "iw_nonri_d16_inf", "IW, non-RI"),
    ("factor_d16_inf_resnet10",   "factor_d16_inf",   "Factor model"),
    ("ar1_d16_inf_mlp",           "ar1_d16_inf",       "AR(1) (small net: hidden=256/depth=4)"),
    ("iso_diag_d16_inf_resnet10", "iso_diag_d16_inf", "Iso-diagonal"),
    ("hetero_d16_inf_resnet10",   "hetero_d16_inf",   "Heteroskedastic"),
    ("diag_d16_inf_resnet10",     "diag_d16_inf",     "Diagonal"),
]

def fig_toy_logscore_d16():
    fig, axs = plt.subplots(1, len(RUNS), figsize=(2.3 * len(RUNS), 2.3))
    axs = axs.ravel()
    for i, (stem, toy, title) in enumerate(RUNS):
        ax = axs[i]
        tr = json.load(open(f"results/toys/{stem}_train.json")); o = json.load(open(f"results/toys/{toy}_logscore.json"))
        ls = {int(k): v for k, v in tr["val_curve"].items()}; ks = sorted(ls)
        orc = o["oracle"]["value"]; gap = np.array([ls[k] - orc for k in ks]); iw = o["iw_ml"]["value"] - orc
        ax.axhline(0, color=INK, lw=1.3)
        ax.axhline(iw, color=ORANGE, lw=1.4, ls=(0, (4, 2)))
        ax.plot(ks, gap, "-o", color=BLUE, ms=2.6)
        ksel, kls = tr["best_k"], max(ls, key=ls.get)
        if kls != ksel:
            ax.plot([kls], [ls[kls] - orc], "D", ms=4.6, mfc="none", mec=INK3, mew=1.0)
        ax.plot([ksel], [ls[ksel] - orc], "o", ms=7, mfc="none", mec=INK, mew=1.2)
        lo, hi = min(gap.min(), iw, 0.0), max(gap.max(), iw, 0.0)
        pad = 0.10 * (hi - lo) if hi > lo else 1.0
        ax.set_ylim(lo - pad, hi + pad)
        kmax = max(ks); step = 12 if kmax <= 24 else 40 if kmax >= 120 else 20
        ax.set_xlim(-0.03 * kmax, 1.03 * kmax); ax.set_xticks(np.arange(0, kmax + 1, step)); ax.set_xlabel("EM iteration $k$")
        ax.set_title(title)
        if i == 0:
            ax.set_ylabel("val. log-score $-$ oracle\n(nats / task)")
    h = [plt.Line2D([], [], color=BLUE, marker="o", ms=3.5), plt.Line2D([], [], color=ORANGE, ls=(0, (4, 2))), plt.Line2D([], [], color=INK, lw=1.3),
         plt.Line2D([], [], color=INK, marker="o", mfc="none", mew=1.2, ms=6.5, ls="none"), plt.Line2D([], [], color=INK3, marker="D", mfc="none", mew=1.0, ms=4.6, ls="none")]
    fig.legend(h, ["SC-SI", "IW conjugate (ML-fitted)", "oracle posterior", "checkpoint selected", "log-score maximiser (if different)"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03), columnspacing=1.0, handlelength=1.6)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); save(fig, "fig_toy_logscore_d16")


if __name__ == "__main__":
    fig_toy_logscore_d16()
