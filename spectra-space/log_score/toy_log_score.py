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

DEFAULT_TOYS = [("iw_ri_d8_inf", "IW, RI"), ("iw_nonri_d8_inf", "IW, non-RI"), ("factor_d8_inf", "Factor model"),
                ("ar1_d8_inf", "AR(1)"), ("iso_diag_d8_inf", "Iso-diagonal"), ("hetero_d8_inf", "Heteroskedastik"),
                ("diag_d8_inf", "Diagonal")]


def save(fig, name):
    fig.savefig(f"{PNG}/{name}.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    print("wrote", f"{PNG}/{name}.png")


def table_block(toy, title, tag, tr, o, w):
    k = tr["best_k"]
    orc, iw_ls, scsi_ls = o["oracle"]["value"], o["iw_ml"]["value"], o["scsi"]["value"]
    floor, iw_w1, scsi_w1 = w["floor"], w["iw_ml_w1"], w["scsi"]["value"]
    return (f"=== {tag or 'model'}: {toy} ({title}, N={tr['N']}, d={tr['d']}) ===\n"
            f"  best_k = {k}\n"
            f"  log-score   oracle={orc:9.4f}   iw_ml={iw_ls:9.4f}   scsi={scsi_ls:9.4f}   gap={scsi_ls - orc:+8.4f}\n"
            f"  W1          floor={floor:8.4f}   iw_ml={iw_w1:8.4f}   scsi={scsi_w1:8.4f}\n")


def fig_toy_logscore(toys=DEFAULT_TOYS, tag="", results_dir="results/toys", name="fig_toy_logscore"):
    """Combined log-score + W1 convergence-curve figure (one column per toy) plus a plain-text summary
    table, generalized to an arbitrary toy list/tag/results_dir -- same structure and conventions as the
    now-deleted toy_report_spectral_follmer.py (which this absorbed; call with
    toys=[("iw_ri_d8_inf","IW, RI"),("iso_diag_d8_inf","Iso-diagonal")], tag="spectral_follmer",
    results_dir="results/toys_M=-1", name="fig_spectral_follmer" to reproduce it exactly). stem =
    f"{toy}_{tag}" if tag else toy for the per-run train.json; {toy}_logscore.json/{toy}_W1_mean.json are
    toy-level (no tag) as usual. The table is written to {PNG}/{name with "fig_" replaced by "table_"}.txt"""
    fig, axs = plt.subplots(2, len(toys), figsize=(2.3 * len(toys), 2.3 * 2), squeeze=False)
    blocks = []
    for i, (t, title) in enumerate(toys):
        stem = f"{t}_{tag}" if tag else t
        tr = json.load(open(f"{results_dir}/{stem}_train.json"))
        o = json.load(open(f"{results_dir}/{t}_logscore.json"))
        w = json.load(open(f"{results_dir}/{t}_W1_mean.json"))
        best_k = tr["best_k"]
        blocks.append(table_block(t, title, tag, tr, o, w))

        # row 0: validation log-score curve, as a gap to the oracle (0 = matches oracle exactly) --
        # uses the big-J-rescored curve when available (log_score_scsi.py's eval_scsi_checkpoints_log_score),
        # less finite-J log-mean-exp bias than the raw training-time curve.
        ls = {int(k): v for k, v in tr["val_curve"].items()}; ks = sorted(ls)
        orc = o["oracle"]["value"]; iw_gap = o["iw_ml"]["value"] - orc
        gap = np.array([ls[k] - orc for k in ks])
        a0 = axs[0, i]
        a0.axhline(0, color=INK, lw=1.3)
        a0.axhline(iw_gap, color=ORANGE, lw=1.4, ls=(0, (4, 2)))
        a0.plot(ks, gap, "-o", color=BLUE, ms=2.6)
        a0.plot([best_k], [ls[best_k] - orc], "o", ms=7, mfc="none", mec=INK, mew=1.2)
        # robust ylim: always include 0 (the axhline) and both the full gap range and the IW line,
        # regardless of sign -- a naive ylim assuming gap/iw_gap are always negative (SC-SI/IW-fit below
        # the oracle) breaks (inverted/degenerate ylim) for a toy where the oracle itself scores worse
        # (e.g. factor_d8_inf, where the HMC reference posterior happens to score below both methods).
        lo, hi = min(gap.min(), iw_gap, 0.0), max(gap.max(), iw_gap, 0.0)
        pad = 0.10 * (hi - lo) if hi > lo else 1.0
        a0.set_ylim(lo - pad, hi + pad)
        kmax = max(ks); step = 12 if kmax <= 24 else 40 if kmax >= 120 else 20
        a0.set_xlim(-0.03 * kmax, 1.03 * kmax); a0.set_xticks(np.arange(0, kmax + 1, step))
        a0.set_title(title)
        if i == 0:
            a0.set_ylabel("val. log-score $-$ oracle\n(nats / task)")

        # row 1: mean W1 vs the reference posterior
        wc = tr["w1_curve"]
        w1 = {int(k): v for k, v in wc["checkpoints"].items()}; wks = sorted(w1)
        a1 = axs[1, i]
        a1.axhline(w["iw_ml_w1"], color=ORANGE, lw=1.4, ls=(0, (4, 2)))
        a1.axhline(w["floor"], color=INK, lw=1.1, ls=(0, (2, 1.5)))
        a1.plot(wks, [w1[k] for k in wks], "-o", color=BLUE, ms=2.6)
        a1.plot([best_k], [w1[best_k]], "o", ms=7, mfc="none", mec=INK, mew=1.2)
        a1.set_xlabel("EM iteration $k$")
        if i == 0:
            a1.set_ylabel("mean W1\n(vs reference posterior)")

    h = [plt.Line2D([], [], color=BLUE, marker="o", ms=3.5), plt.Line2D([], [], color=ORANGE, ls=(0, (4, 2))),
         plt.Line2D([], [], color=INK, ls=(0, (2, 1.5))), plt.Line2D([], [], color=INK, marker="o", mfc="none", mew=1.2, ms=6.5, ls="none")]
    fig.legend(h, ["SC-SI", "IW conjugate (ML-fitted)", "sampling-noise floor (W1 only)", "selected checkpoint (best_k)"],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.05), columnspacing=1.2, handlelength=1.6)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); save(fig, name)

    txt = f"{PNG}/{name.replace('fig_', 'table_', 1)}.txt"
    with open(txt, "w") as f:
        f.write("\n".join(blocks))
    print("wrote", txt)


if __name__ == "__main__":
    fig_toy_logscore()
