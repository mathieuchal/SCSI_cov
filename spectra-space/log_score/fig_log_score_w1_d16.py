"""d=16, N=80, ResNetDrift -- log-score (top row) vs real W1-mean (bottom row) trajectories, for 7 toys.
Shows directly where log-score-based checkpoint selection diverges from the real posterior-accuracy
optimum -- the central finding of this round of experiments."""
import json, os, sys
import numpy as np
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # toys/ (plotstyle)
from plotstyle import *

setup()
plt.rcParams.update({"font.size": 7, "axes.titlesize": 8.5, "axes.labelsize": 7.5, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 7, "lines.linewidth": 1.5, "lines.markersize": 3.2})
PNG = "figs"
os.makedirs(PNG, exist_ok=True)
TAG = "resnet"

TOYS = [("iw_ri_d16_inf", "IW, RI"), ("iw_nonri_d16_inf", "IW, non-RI"), ("factor_d16_inf", "Factor model"),
        ("hetero_d16_inf", "Heteroskedastik"), ("diag_d16_inf", "Diagonal"), ("iso_diag_d16_inf", "Iso-diag"),
        ("ar1_d16_inf", "AR(1)")]

SCRATCH = "/tmp/claude-1000/-home-ubuntu/1da65912-dd2b-4257-b733-c3cb7e2743c8/scratchpad"
W1_MAIN = json.load(open(f"{SCRATCH}/w1_sweep_d16_results.json"))
W1_DIAG = json.load(open(f"{SCRATCH}/w1_sweep_d16_diag_results.json"))
# o["oracle"] (as written to {toy}_logscore.json at the time this figure was built) is severely
# finite-J-biased for the toys below (SC-SI appears to beat the oracle at small J -- confirmed NOT a bug:
# see session notes). Use the much-less-biased J=2^20 oracle score instead, where it was feasible to
# compute (exact-posterior toys only -- HMC-based toys would take hours/days at this J).
ORACLE_BIGJ = json.load(open(f"{SCRATCH}/oracle_bigJ_d16.json"))
IWML_BIGJ = json.load(open(f"{SCRATCH}/iwml_bigJ_d16.json"))
SCSI_BIGJ = json.load(open(f"{SCRATCH}/scsi_ar1_bigJ.json"))  # {"k": {"J", "score"}} -- ar1, single-checkpoint override
SCSI_IW_BIGJ = json.load(open(f"{SCRATCH}/scsi_curve_bigJ_d16.json"))  # {toy: {"k": score}} -- iw_ri/iw_nonri override

def save(fig, name):
    fig.savefig(f"{PNG}/{name}.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    print("wrote", f"{PNG}/{name}.png")


def fig_logscore_w1_d16():
    fig, axs = plt.subplots(2, 7, figsize=(12.8, 6.0), sharex=False)
    for j, (t, title) in enumerate(TOYS):
        tr = json.load(open(f"results/toys/{t}_{TAG}_train.json"))
        o = json.load(open(f"results/toys/{t}_logscore.json"))
        orc, iw_ml = o["oracle"]["value"], o["iw_ml"]["value"]
        big_j = t in ORACLE_BIGJ
        if big_j:
            orc = ORACLE_BIGJ[t]                                    # replace with the J=2^20 oracle estimate
        if t in IWML_BIGJ:
            iw_ml = IWML_BIGJ[t]                                    # replace with the J=2^20 IW-ML estimate
        ls = {int(k): v - orc for k, v in tr["val_curve"].items()}; ks_ls = sorted(ls)
        k_sel = tr["best_k"]
        if t == "ar1_d16_inf":
            for k_str, entry in SCSI_BIGJ.items():                   # SC-SI's own point(s), de-biased at J=65536
                if int(k_str) in ls:
                    ls[int(k_str)] = entry["score"] - orc
        if t in SCSI_IW_BIGJ:
            for k_str, score in SCSI_IW_BIGJ[t].items():              # SC-SI's own point(s), de-biased at J=65536
                k_int = int(k_str)
                if k_int in ls and -1e4 < (score - orc) < 1e4:
                    # guard: untrained/early checkpoints can hit a heavy-tailed single-sample MC
                    # blowup at J=65536 (one draw dominates log-mean-exp) -- fall back to raw J=64
                    # rather than plot a nonsensical outlier (seen e.g. at iw_nonri_d16_inf k=0).
                    ls[k_int] = score - orc

        w1src = W1_DIAG if t == "diag_d16_inf" else {"curve": W1_MAIN[t]["curve"]}
        w1 = {int(k): v for k, v in w1src["curve"].items()}; ks_w1 = sorted(w1)
        k_w1best = min(w1, key=w1.get)

        # --- top row: validation log-score minus the oracle posterior's own score, vs k --- #
        axT = axs[0, j]
        axT.axhline(0, color=INK, lw=1.3)
        axT.axhline(iw_ml - orc, color=ORANGE, lw=1.2, ls=(0, (4, 2)))
        axT.plot(ks_ls, [ls[k] for k in ks_ls], "-o", color=BLUE)
        axT.plot([k_sel], [ls[k_sel]], "o", ms=7.5, mfc="none", mec=INK, mew=1.3)
        axT.set_title(title)
        kmax = max(ks_ls); axT.set_xlim(-0.03 * kmax, 1.03 * kmax)
        if j == 0: axT.set_ylabel("val. log-score $-$ oracle\n(nats / task)")

        # --- bottom row: real W1-mean (vs oracle posterior) vs k --- #
        axB = axs[1, j]
        axB.plot(ks_w1, [w1[k] for k in ks_w1], "-o", color=AQUA)
        axB.plot([k_w1best], [w1[k_w1best]], "D", ms=5.2, mfc="none", mec=INK, mew=1.3)
        # mark, on the W1 curve, where the log-score's own pick lands
        if k_sel in w1:
            axB.plot([k_sel], [w1[k_sel]], "o", ms=7.5, mfc="none", mec=INK, mew=1.3)
        axB.set_xlabel("EM iteration $k$")
        if j == 0: axB.set_ylabel("real W1-mean\n(vs oracle posterior)")

    h = [plt.Line2D([], [], color=BLUE, marker="o", ms=4), plt.Line2D([], [], color=ORANGE, lw=1.2, ls=(0, (4, 2))),
         plt.Line2D([], [], color=AQUA, marker="o", ms=4),
         plt.Line2D([], [], color=INK, marker="o", mfc="none", mew=1.3, ms=7, ls="none"),
         plt.Line2D([], [], color=INK, marker="D", mfc="none", mew=1.3, ms=5.5, ls="none")]
    fig.legend(h, ["val. log-score $-$ oracle (SC-SI)", "IW conjugate (ML-fitted)", "real W1-mean",
                   "log-score-selected checkpoint", "true W1-minimiser (if different)"],
               loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06), columnspacing=1.2, handlelength=1.8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig_logscore_w1_d16")


if __name__ == "__main__":
    fig_logscore_w1_d16()
