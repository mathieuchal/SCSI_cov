"""Same figure as toy_logscore_w1_curve.py (median-W1 version, heteroskedastic toy left out), with the spectral-chart
SC-SI runs (charts.Spec, tag spectral_follmer, trained by train_spectral.sh) overlaid in green in the IW-RI and iso-diagonal
columns: log-score gap to the oracle (top) and W1 (bottom), along training. Also writes a summary table at best_k
(the last checkpoint) of the spectral and production runs, the oracle and IW-ML.

Inputs: in results/spectra-space/toys_M=-1/, the spectral run's {toy}_spectral_follmer_train.json, "val_curve"
(log-score trajectory on the production runs' validation pairs, at J=2e5: the blue curves are at J=2e6) and
"w1_curve_median", and its {toy}_logscore.json / {toy}_W1.json, entry "scsi_spectral_follmer" (best_k, log-score at
J=2e6); in results/log-space/toys_M=-1/ (the base figure), the production run "scsi", "oracle"/"oracle_exact" and
"iw_ml" (the same references and pairs). Gap = mean log-score - mean oracle (same pairs: the mean of the paired gaps).

    python toy_logscore_w1_curve_spectral.py     -> figs/spectra-space/toys_M=-1/logscore_w1_vs_k_d8_spectral.png,
                                                    figs/spectra-space/toys_M=-1/toy_spectral_table.txt
"""
import json
import numpy as np
import matplotlib.pyplot as plt
import toy_logscore_w1_curve as base
from backend.plotstyle import AQUA
import paths
from evaluation.logscore import paired

GREEN = AQUA
TAG = "spectral_follmer"                                     # the spectral runs (train_spectral.sh)
SPECTRAL_TOYS = ["iw_ri_d8_inf", "iso_diag_d8_inf"]
TOYS = [t for t in base.TOYS if t[0] != "hetero_d8_inf"]
SPEC = paths.res_dir("inf", "spectra-space")               # the spectral runs; base.R: the production runs
OUT = f"{paths.figs_dir('inf', 'spectra-space')}/logscore_w1_vs_k_d8_spectral.png"
TABLE = f"{paths.figs_dir('inf', 'spectra-space')}/toy_spectral_table.txt"


def oracle(o):
    """the oracle entry of a {toy}_logscore.json: the closed form for the conjugate IW toys, else the Monte-Carlo one"""
    return o["oracle_exact"] if "oracle_exact" in o else o["oracle"]


def curves():
    """{column title: (k log-score, gap to the oracle, k W1, W1)} of the spectral runs (checkpoints k > 0)"""
    out = {}
    for toy in SPECTRAL_TOYS:
        tr = json.load(open(f"{SPEC}/{toy}_{TAG}_train.json"))
        orc = oracle(json.load(open(f"{base.R}/{toy}_logscore.json")))["mean"]
        vc = {int(k): v for k, v in tr["val_curve"].items() if int(k) > 0}
        w1 = {int(k): v for k, v in tr["w1_curve_median"].items() if int(k) > 0}
        k_ls, k_w1 = sorted(vc), sorted(w1)
        out[dict(base.TOYS)[toy]] = (k_ls, [vc[k] - orc for k in k_ls], k_w1, [w1[k] for k in k_w1])
    return out


def table():
    """best_k log-score (J=2e6) and W1 of the spectral and production runs, with the oracle and IW-ML"""
    rows = []
    for toy in SPECTRAL_TOYS:
        L, W = json.load(open(f"{base.R}/{toy}_logscore.json")), json.load(open(f"{base.R}/{toy}_W1.json"))
        Ls, Ws = json.load(open(f"{SPEC}/{toy}_logscore.json")), json.load(open(f"{SPEC}/{toy}_W1.json"))
        L[f"scsi_{TAG}"] = Ls[f"scsi_{TAG}"]                                  # the spectral run, next to the others
        for agg in ("mean", "median"):
            W[agg][f"scsi_{TAG}"] = Ws[agg][f"scsi_{TAG}"]
        orc = oracle(L)
        rows.append(f"{toy}  (oracle {'exact' if 'oracle_exact' in L else 'MC'} {orc['mean']:.3f}; log-score gap = method - "
                    f"oracle, paired se, J={L['J']:.0e}".replace("e+0", "e") + f", {L['n_val']} pairs; W1 / ref sd, mean | median "
                    f"over the test tasks)")
        for lab, key in (("SC-SI spectral", f"scsi_{TAG}"), ("SC-SI", "scsi"), ("IW-ML", "iw_ml"), ("oracle floor", "oracle")):
            ls = L.get(key) if key != "oracle" else None
            k = f"k={ls['k']}" if ls and "k" in ls else ""
            gap = "{:+.3f} +- {:.3f}".format(*paired(ls, orc)) if ls else ""
            rows.append(f"  {lab:15s} {k:7s} log-score gap {gap:18s}  W1 {W['mean'][key]['value']:.3f} | {W['median'][key]['value']:.3f}")
    open(TABLE, "w").write("\n".join(rows) + "\n")
    print("\n".join(rows)); print("saved", TABLE)


def overlay(fig):
    """green curves in the columns of the spectral toys (found by their titles and y-ranges), then the legend"""
    close = lambda a, b: np.allclose(a, b, atol=1e-9)
    for title, (k_ls, g_ls, k_w1, y_w1) in curves().items():
        tt = (title, title.replace(" -- ", "\n"))                               # the base figure may wrap the title
        top = [a for a in fig.axes if {a.get_title("left"), a.get_title(), a.get_title("right")} & set(tt)][0]
        x0, x1 = top.get_position().x0, top.get_position().x1
        for a in fig.axes:
            if abs(a.get_position().x0 - x0) > 1e-3 or abs(a.get_position().x1 - x1) > 1e-3:
                continue
            yl = a.get_ylim()
            if close(yl, base.LS_MAIN) or close(yl, base.LS_STRIP):
                a.plot(k_ls, g_ls, color=GREEN, lw=2, marker="o", ms=2.5, zorder=4)
            elif close(yl, base.W1_MAIN) or close(yl, base.W1_STRIP):
                a.plot(k_w1, y_w1, color=GREEN, lw=2, marker="o", ms=3, zorder=4)
    for lg in list(fig.legends):
        lg.remove()
    h = [plt.Line2D([], [], color=base.BLUE, lw=2), plt.Line2D([], [], color=GREEN, lw=2),
         plt.Line2D([], [], color=base.ORANGE, lw=1.4, ls=(0, (4, 2)))]
    fig.legend(h, ["SC-SI", "SC-SI spectral", "IW conjugate (ML-fitted)"], loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.01))


if __name__ == "__main__":
    base.main(out=OUT, agg="median", toys=TOYS, overlay=overlay)
    table()
