"""Finance figure of the paper -> figs/fig_finance.png (7.4 in wide, 300 dpi).

  (a) min-variance portfolio: mean log(realised variance / OAS) with month-block bootstrap 95% CI, and annualised
      volatility; OAS is the reference
  (b) coverage of the 50/80/95% central predictive intervals of forward variances, 12-month rolling (no LW-NLS)
  (c) tempered (N_forward) matrix log-score gain over the sample covariance (nats / 21-day window)
  (d) daily-return log-score gain over the sample covariance (nats / day): Gaussian, and Student-t with nu fitted per fold

OAS, LW-NLS and RIE (BBP, Bun-Bouchaud-Potters rotationally invariant estimator) use, in every panel, the sample size n
tuned by fin_exp.py on each fold's validation pairs (--shrink_n tuned).

Log-scores (c, d): SC-SI and IW-ML with J = 2e5 posterior draws per case (fin_exp.py --J).

Inputs: results/{RUN}_results.json and _arrays.npz (fin_exp.py --select tscore).
Nothing is recomputed except the bootstrap intervals of panel (a).

    python fin_paper_fig.py
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patheffects as pe

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "log-space", "toys"))            # shared code: the backend
from backend.plotstyle import *
from backend.scores import bootstrap_ci

setup()
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.4, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
                     "legend.fontsize": 6.2, "pdf.fonttype": 42, "axes.titlelocation": "left", "lines.linewidth": 1.4})
RUN = "fin_d12_nw63_s0_mlp_w1024_d4_neff03_nfe6_o30_selT"     # MLP-4 w1024, 30 EM iters; N=19 / N_forward=6 (coverage calibration, s=0.3);
                                                               # checkpoint per fold = max validation Student-t daily log-score
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "figs", "fig_finance.png")
LIGHT_BLUE = "#79aee8"
LEVELS = (0.5, 0.8, 0.95)


LINES = (("LW_nonlinear_shrinkage", YELLOW, 0.7), ("BBP", MAGENTA, 0.7), ("OAS_shrinkage", AQUA, 0.7), ("IW", ORANGE, 0.8),
         ("SC-SI", BLUE, 1.25))                                   # the time series of panels (c), (d): method, colour, width
COV_LINES = (("SCM", GRAY, 0.7),) + LINES[1:]                     # panel (b): the sample covariance instead of LW-NLS
CRISES = [("dot-com", "2000-03-01", "2002-10-01"), ("GFC", "2007-12-01", "2009-06-30"), ("COVID", "2020-02-15", "2020-05-01")]
ORDER = ["SCM", "LW nonlinear shrinkage", "BBP", "PCA K=GD (plug-in)", "OAS shrinkage", "IW post. mean", "SC-SI Stein-opt.",
         "SC-SI post. mean"]                                      # panel (a), top to bottom
LABEL = {"SCM": "sample cov.", "LW nonlinear shrinkage": "LW-NLS, tuned n", "BBP": "RIE (BBP), tuned n",
         "PCA K=GD (plug-in)": "PCA, GD rule", "OAS shrinkage": "OAS, tuned n (ref.)", "IW post. mean": "IW post. mean",
         "SC-SI Stein-opt.": "SC-SI Stein-opt.", "SC-SI post. mean": "SC-SI post. mean"}
COL = {"SCM": GRAY, "LW nonlinear shrinkage": YELLOW, "BBP": MAGENTA, "PCA K=GD (plug-in)": GRAY, "OAS shrinkage": AQUA,
       "IW post. mean": ORANGE, "SC-SI Stein-opt.": LIGHT_BLUE, "SC-SI post. mean": BLUE}
YL = {0.5: ((0.15, 0.85), [0.3, 0.5, 0.7]), 0.8: ((0.45, 1.06), [0.6, 0.8, 1.0]), 0.95: ((0.7, 1.03), [0.8, 0.9, 1.0])}


def fig_finance():
    res = json.load(open(f"{RES}/{RUN}_results.json")); z = np.load(f"{RES}/{RUN}_arrays.npz", allow_pickle=True)
    dates = z["dates"].astype("datetime64[D]"); meta, fold = z["meta"], z["fold"]; end = meta[:, 1]
    ue = np.unique(end); mi = np.searchsorted(ue, end); t = dates[ue]; nm_ = len(ue); cnt = np.bincount(mi, minlength=nm_)
    bym = lambda x: np.bincount(mi, weights=x, minlength=nm_) / cnt                    # mean over the cases of each month

    def roll(x, w=12):
        k = np.ones(w); return np.convolve(x, k, "same") / np.convolve(np.ones_like(x), k, "same")
    refit = [t[np.searchsorted(ue, end[fold == f].min())] for f in (1, 2)]
    pit = {n: z["pit_" + n] for n in ("SC-SI", "IW", "OAS_shrinkage", "SCM", "BBP")}
    inside = lambda p, lv: ((p > (1 - lv) / 2) & (p < 1 - (1 - lv) / 2))     # central interval of the predictive law
    cov = {lv: {n: roll(bym(inside(p, lv).mean(1))) for n, p in pit.items()} for lv in LEVELS}
    for lv in LEVELS:
        print(f"    overall {lv:.0%} coverage: " + "  ".join(f"{n} {inside(p, lv).mean():.3f}" for n, p in pit.items()))
    # gains over the sample covariance, 12-month rolling: tempered (N_forward) matrix log-score (nats / window), and the
    # Gaussian and Student-t (nu per fold) log-scores of the forward daily returns (nats / day)
    gain = {p: {n: roll(bym(z[p + n] - z[p + "SCM"])) for n, _, _ in LINES} for p in ("ll_", "dl_", "dt_")}
    nu_lab = "/".join(f"{float(v):g}" for v in z["nu_hat"])
    V = {n: z[f"var_{i}"] for i, n in enumerate(res["mv"])}         # panel (a): per-case realised variances
    mv = {n: dict(log_var_ratio_vs_OAS=bootstrap_ci(np.log(v / V["OAS shrinkage"]), end), ann_vol=np.sqrt(252 * v.mean())) for n, v in V.items()}
    for n in ("SC-SI Stein-opt.", "SC-SI post. mean", "LW nonlinear shrinkage", "BBP", "IW post. mean"):
        print(f"    {n:24s} {mv[n]['log_var_ratio_vs_OAS'][0]:+.4f}  vol {mv[n]['ann_vol']:.2f}%")
    rc = {"font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "normal", "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8.5}
    with plt.rc_context(rc):
        nb = len(LEVELS)
        H = 2.55 + (0.45 if nb > 1 else 0) + 0.35
        fig = plt.figure(figsize=(7.4, H))
        gs = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.75], height_ratios=[1.0 if nb == 1 else 1.9, 1, 1.7], hspace=0.48,
                              wspace=0.34, left=0.135, right=0.995, top=1 - 0.2 / H, bottom=0.78 / H)
        a0 = fig.add_subplot(gs[:, 0])
        sb = gs[0, 1].subgridspec(nb, 1, hspace=0.08)
        a1s = [fig.add_subplot(sb[0])]
        a1s += [fig.add_subplot(sb[i], sharex=a1s[0]) for i in range(1, nb)]
        a1 = a1s[0]; a2 = fig.add_subplot(gs[1, 1], sharex=a1)
        sd = gs[2, 1].subgridspec(2, 1, hspace=0.08)                            # (d): Gaussian strip on top, Student-t below
        a3, a4 = fig.add_subplot(sd[0], sharex=a1), fig.add_subplot(sd[1], sharex=a1)

        # (a) min-variance portfolio
        ys = np.arange(len(ORDER))[::-1]
        for y, n in zip(ys, ORDER):
            m, lo, hi_ = mv[n]["log_var_ratio_vs_OAS"]
            a0.plot([lo, hi_], [y, y], color=COL[n], lw=2.0, solid_capstyle="round"); a0.plot(m, y, "o", color=COL[n], ms=5, mec=SURFACE, mew=0.8)
        a0.axvline(0, color=AQUA, lw=1.3)
        halo = [pe.withStroke(linewidth=2.6, foreground=SURFACE)]                # hides the OAS reference line behind the text
        for y, n in zip(ys, ORDER):                                              # annualised volatility, right of the x=0 OAS line
            a0.text(max(mv[n]["log_var_ratio_vs_OAS"][2] + 0.006, 0.009), y, f"{mv[n]['ann_vol']:.2f}%", ha="left", va="center", fontsize=7.4, color=INK2, path_effects=halo)
        a0.set_xlim(-0.055, 0.205); a0.set_ylim(-0.6, len(ORDER) - 0.4); a0.set_xticks([-0.05, 0, 0.05, 0.10, 0.15])
        a0.set_yticks(ys); a0.set_yticklabels([LABEL[n] for n in ORDER], fontsize=7.4); a0.grid(axis="y", visible=False)
        a0.set_xlabel("mean log(realised var. / OAS)"); a0.set_title("(a) Min-variance portfolio", loc="center")
        for a in {*a1s, a2, a3, a4}:
            for _, d0, d1 in CRISES:
                a.axvspan(np.datetime64(d0), np.datetime64(d1), color="#dcdcda", alpha=0.7, lw=0, zorder=0)
            for r in refit:
                a.axvline(r, color=INK3, lw=0.8, ls=(0, (2, 3)))

        # (b) coverage, one strip per level
        for a, lv in zip(a1s, LEVELS):
            for n, c, lw in COV_LINES:
                a.plot(t, cov[lv][n], color=c, lw=lw)
            a.axhline(lv, color=INK, lw=0.9, ls=(0, (4, 2)))
            (ylo, yhi), yt = YL.get(lv, ((0.0, 1.05), [0, 0.5, 1]))
            a.set_ylim(ylo, yhi); a.set_yticks(yt)
            if nb > 1:
                a.set_yticks([lv]); a.set_yticklabels([f"{lv:.0%}"])          # one tick: the nominal level of this strip
            plt.setp(a.get_xticklabels(), visible=False)
        (ylo, yhi), _ = YL.get(LEVELS[0], ((0.0, 1.05), None))
        for lab, d0, d1 in CRISES:
            a1.text(np.datetime64(d0) + (np.datetime64(d1) - np.datetime64(d0)) // 2, yhi - 0.015 * (yhi - ylo), lab, ha="center", va="top", fontsize=6.6, color=INK2)
        a1s[nb // 2].set_ylabel("coverage")
        a1.set_title("(b) Interval coverage of forward variances (" + ", ".join(f"{lv:.0%}" for lv in LEVELS) + ")" if nb > 1
                     else f"(b) {LEVELS[0]:.0%} interval coverage of forward variances", loc="center")

        # (c) tempered log-score gain, (d) daily-return log-score gains
        for a, p in ((a2, "ll_"), (a3, "dl_"), (a4, "dt_")):
            for n, c, lw in LINES:
                a.plot(t, gain[p][n], color=c, lw=lw)
            a.axhline(0, color=GRAY, lw=0.8)
        a2.set_ylabel("nats"); a2.set_title("(c) Tempered log-score gain vs sample cov. (nats / window)", loc="center")
        a3.set_title("(d) Daily-return log-score gain vs sample cov. (nats / day)", loc="center")
        plt.setp(a2.get_xticklabels(), visible=False); plt.setp(a3.get_xticklabels(), visible=False)
        tg = gain["dt_"]
        a4.set_ylim(min(0, min(np.nanmin(v) for v in tg.values())) - 0.05, max(np.nanmax(v) for v in tg.values()) * 1.45)   # headroom for the strip label
        a4.set_yticks([0, 0.5])                                           # no top tick: it would collide with the strip above
        for a, lab in ((a3, "Gaussian"), (a4, f"Student-t, ν={nu_lab}")):
            a.text(0.005, 0.93, lab, transform=a.transAxes, ha="left", va="top", fontsize=7, color=INK2,
                   path_effects=[pe.withStroke(linewidth=2.4, foreground=SURFACE)])
        fig.text(a3.get_position().x0 - 0.05, (a3.get_position().y1 + a4.get_position().y0) / 2, "nats / day", rotation=90, ha="center", va="center", fontsize=8.5, color=INK2)
        a4.set_xlim(t[0] - np.timedelta64(20, "D"), t[-1] + np.timedelta64(20, "D")); a4.xaxis.set_major_locator(mdates.YearLocator(5)); a4.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        h = [plt.Line2D([], [], color=c, lw=3.5) for c in (GRAY, AQUA, YELLOW, MAGENTA, ORANGE, BLUE)]
        fig.legend(h, ["sample cov.", "OAS", "LW-NLS", "RIE (BBP)", "IW conj", "SC-SI"], loc="lower center", ncol=6, bbox_to_anchor=(0.5, 0.0), columnspacing=1.6, handlelength=1.4)
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        fig.savefig(OUT, dpi=300, bbox_inches="tight"); plt.close(fig); print("wrote", OUT)


if __name__ == "__main__":
    fig_finance()
