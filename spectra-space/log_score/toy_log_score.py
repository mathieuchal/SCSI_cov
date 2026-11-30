import json, os, re, sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patheffects as pe
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # toys/ (plotstyle, toy_eval)
from plotstyle import *
from toy_eval import STATS, w1_norm

setup()
plt.rcParams.update({"font.size": 6, "axes.titlesize": 6.4, "axes.labelsize": 6, "xtick.labelsize": 5, "ytick.labelsize": 5,
                     "legend.fontsize": 5.2, "pdf.fonttype": 42, "axes.titlelocation": "left", "lines.linewidth": 1.4})
PNG = "figs"                                                                     
os.makedirs(PNG, exist_ok=True)                                                  
AR1 = "ar1_d8_inf"               
LIGHT_BLUE, LIGHT_ORANGE = "#79aee8", "#f2a88e"

def save(fig, name, fmt="pdf"):
    fig.savefig(f"{PNG}/{name}.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    print("wrote", f"{PNG}/{name}.png")

def fig_toy_logscore():
    toys = [("iw_ri_d8_inf", "IW, RI"), ("iw_nonri_d8_inf", "IW, non-RI"), ("factor_d8_inf", "Factor model"), ("ar1_d8_inf", "AR(1)"), ("iso_diag_d8_inf", "Iso-diagonal"), ("hetero_d8_inf", "Heteroskedastik"), ("diag_d8_inf", "Diagonal")]
    fig, axs = plt.subplots(1, len(toys), figsize=(2.3 * len(toys), 2.3))
    axs = axs.ravel()
    for i, (ax, (t, title)) in enumerate(zip(axs, toys)):
        tr = json.load(open(f"results/toys/{t}_train.json")); o = json.load(open(f"results/toys/{t}_logscore.json"))
        # use the big-J-rescored curve when available (log_score_scsi.py's eval_scsi_checkpoints_log_score) -- its J matches
        # o["J"] by construction (shared top-level field, see log_score_oracle.py), less finite-J log-mean-exp
        # bias than the raw training-time curve.
        ls = {int(k): v for k, v in tr["val_curve"].items()}; ks = sorted(ls)
        orc = o["oracle"]["value"]; gap = np.array([ls[k] - orc for k in ks]); iw = o["iw_ml"]["value"] - orc
        ax.axhline(0, color=INK, lw=1.3)
        ax.axhline(iw, color=ORANGE, lw=1.4, ls=(0, (4, 2)))
        ax.plot(ks, gap, "-o", color=BLUE, ms=2.6)
        ksel, kls = tr["best_k"], max(ls, key=ls.get)
        if kls != ksel:
            ax.plot([kls], [ls[kls] - orc], "D", ms=4.6, mfc="none", mec=INK3, mew=1.0)
        ax.plot([ksel], [ls[ksel] - orc], "o", ms=7, mfc="none", mec=INK, mew=1.2)
        # robust ylim: always include 0 (the axhline) and both the full gap range and the IW line,
        # regardless of sign -- the previous version assumed gap/iw were negative (SC-SI/IW-fit below
        # the oracle), which breaks (inverted/degenerate ylim) for toys where the oracle itself scores
        # worse (e.g. factor_d8_inf, where the HMC reference posterior happens to score below both
        # methods on this validation pair).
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
    fig.legend(h, ["SC-SI", "IW conjugate (ML-fitted)", "oracle posterior", "checkpoint selected (worst-case PIT-KS)", "log-score maximiser (if different)"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.17), columnspacing=1.0, handlelength=1.6)
    fig.tight_layout(rect=(0, 0.0, 1, 1)); save(fig, "fig_toy_logscore")


if __name__ == "__main__":
    fig_toy_logscore()
