"""EEG tables of the paper: split-half coverage, log-score gains and classification (EEG, 5-fold subject-disjoint CV pooled over the 109 subjects).

Reads the per-case PIT values of eeg_exp2.py (results/{SP}_cv{K}f{f}_wide_splithalf_k{k}_arrays.npz, k = the fold's
kbest from results/{RP}_cv{K}f{f}_wide_results.json) and writes
  * results/{RP}_cv{K}_splithalf_coverage_ci.json : 80% coverage per statistic and method, with 95% subject-bootstrap CIs
    (2000 resamples, one resample set per statistic shared by all methods), and the paired SC-SI margins
    scsi_minus = cov_SC-SI - cov_b and abs_err_scsi_minus = |cov_SC-SI - 0.8| - |cov_b - 0.8|;
  * figs/eeg_paper_tables.txt : the six LaTeX tables (text file, as finance/figs/fin_paper_tables.txt)
      tab:eeg_cov_sh          80% coverage of the six statistics, with CIs;
      tab:eeg_dircov          directional-variance coverage at 50/80/95%, with CIs;
      tab:eeg_dircov_margin   paired margin |cov_SC-SI - s| - |cov_b - s| for directional variances, with CIs;
      tab:eeg_cov_delta       Delta = |cov_b - s| - |cov_SC-SI - s| for the six statistics at s = 0.50/0.80/0.95.
      tab:eeg_logscore        log-score gain vs sample cov., next window and split-half, with CIs (from {RP}_cv{K}_nextwindow.json
                              and _splithalf.json, written by eeg_cv_pool_calib.py: same numbers as panel (a) of fig_eeg);
      tab:eeg_classif         open/closed classification: accuracy (all, 80%, 50% kept), NLL, ECE, and SC-SI minus baseline
                              with CIs and Wilcoxon p (from {RP}_cv{K}_wide_classification.json, written by eeg_cv_classif.py).
A coverage is the fraction of cases whose PIT falls in the central interval ((1-s)/2, 1-(1-s)/2); for directional
variances a case's value is the mean over its 11 directions.  Methods are matched by name, so adding a method leaves
every number of the others unchanged.

Usage: python eeg_tables.py [--results_prefix RP] [--splithalf_prefix SP] [--folds K]
Needs \\usepackage{booktabs,multirow,makecell,graphicx}.
"""
import argparse, json, os
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--results_prefix", default="eeg_w4_s0_k1.0_e0.65_rvlogscore")
ap.add_argument("--splithalf_prefix", default="eeg_w4_s0_k1.0_e0.65_rv")
ap.add_argument("--folds", type=int, default=5)
args = ap.parse_args()
RP, SP, K = args.results_prefix, args.splithalf_prefix, args.folds

kb = [json.load(open(f"results/{RP}_cv{K}f{f}_wide_results.json"))["kbest"] for f in range(K)]
A = [np.load(f"results/{SP}_cv{K}f{f}_wide_splithalf_k{kb[f]}_arrays.npz", allow_pickle=True) for f in range(K)]
keys = list(A[0]["pit_keys"])
get = lambda k: np.concatenate([a[f"pit_{keys.index(k)}"] for a in A], 0)
sub = np.concatenate([a["meta"][:, 0] for a in A]); dsub = np.concatenate([a["dist_sub"] for a in A])

O = "SC-SI (ours)"
SHORT = {"Sample cov.": "sample cov.", "Linear shrinkage (OAS)": "OAS", "Nonlinear shrinkage (LW)": "LW-NLS",
         "RIE (BBP)": "BBP-RIE", "IW conjugate (ML-fitted)": "IW conj.", O: "SC-SI"}
TEX = {"Sample cov.": "Sample cov.", "Linear shrinkage (OAS)": "OAS", "Nonlinear shrinkage (LW)": "LW-NLS",
       "RIE (BBP)": "BBP-RIE", "IW conjugate (ML-fitted)": "IW conj.", O: "SC-SI (ours)"}
M = [m for m in SHORT if f"dir|{m}" in keys]                      # methods present in the arrays, in table order
BL = [m for m in M if m != O]
STATS = [("dir. var.", "dir|{}", sub)] + [(fn, "fun|" + fn + "|{}", sub) for fn in
         ("log det C", "log C[Oz,Oz]", "top-eigenvalue share", "log cond. number")] + [("open-vs-closed dist.", "dist|{}", dsub)]
HEAD = r"\makecell{directional\\variances} & $\log\det C$ & $\log C_{\mathrm{Oz,Oz}}$ & \makecell{top-eigenvalue\\share} & \makecell{$\log$ cond.\\number} & \makecell{open--closed\\distance}"
HEAD_S = r"\makecell{dir.\\var.} & $\log\det C$ & $\log C_{\mathrm{Oz,Oz}}$ & \makecell{top-eig.\\share} & \makecell{$\log$\\cond.} & \makecell{open--closed\\dist.}"
LEVELS = (0.5, 0.8, 0.95)


def indicators(pat, lv):
    """per-case in-interval indicator (dir: mean over the directions of the case) for every method."""
    lo, hi = (1 - lv) / 2, 1 - (1 - lv) / 2
    ind = {m: ((get(pat.format(m)) > lo) & (get(pat.format(m)) < hi)).astype(float) for m in M}
    return {m: (v.mean(1) if v.ndim == 2 else v) for m, v in ind.items()}


def boots(s, rng):
    us = np.unique(s); by = {u: np.where(s == u)[0] for u in us}
    return [np.concatenate([by[u] for u in rng.choice(us, len(us))]) for _ in range(2000)]


def cis(ind, s, lv, B_):
    """{method: {cov, scsi_minus, abs_err_scsi_minus}} with (point, 2.5%, 97.5%) for each."""
    ci = lambda f: tuple(float(x) for x in (f(np.arange(len(s))), *np.percentile([f(i) for i in B_], [2.5, 97.5])))
    out = {}
    for m in M:
        out[m] = {"cov": ci(lambda i: ind[m][i].mean())}
        if m != O:
            out[m]["scsi_minus"] = ci(lambda i: ind[O][i].mean() - ind[m][i].mean())
            out[m]["abs_err_scsi_minus"] = ci(lambda i: abs(ind[O][i].mean() - lv) - abs(ind[m][i].mean() - lv))
    return out


# ------------------------------------------------------------------------------------------------ #
# 80% coverage with CIs, all statistics (JSON)
# ------------------------------------------------------------------------------------------------ #
rng = np.random.default_rng(0)                  # one resample set per statistic, drawn in STATS order
C80, BOOT = {}, {}
for lab, pat, s in STATS:
    BOOT[lab] = boots(s, rng)
    C80[lab] = cis(indicators(pat, 0.8), s, 0.8, BOOT[lab])
path = f"results/{RP}_cv{K}_splithalf_coverage_ci.json"
json.dump({lab: {SHORT[m]: {k: list(v) for k, v in d.items()} for m, d in C80[lab].items()} for lab in C80}, open(path, "w"), indent=1)
print("wrote", path)

# directional variances at 50/80/95% (same resamples as the 80% column)
CDIR = {lv: cis(indicators("dir|{}", lv), sub, lv, BOOT["dir. var."]) for lv in LEVELS}
# point coverages of every statistic at every level (for the Delta table)
COV = {lv: {lab: {m: v.mean() for m, v in indicators(pat, lv).items()} for lab, pat, _ in STATS} for lv in LEVELS}


# ------------------------------------------------------------------------------------------------ #
# LaTeX
# ------------------------------------------------------------------------------------------------ #
f3 = lambda x: f"{x:.3f}".replace("0.", ".", 1)
s3 = lambda x: ("$-" if x < 0 else "$+") + f"{abs(x):.3f}".replace("0.", ".", 1) + "$"
c3 = lambda t: f"{f3(t[0])} {{\\scriptsize[{f3(t[1])},{f3(t[2])}]}}"
m3 = lambda t: f"{s3(t[0])} {{\\scriptsize[{s3(t[1])},{s3(t[2])}]}}"


def f2(x):
    s = f"{abs(x):.2f}"; return (r"\textminus" if x < 0 and s != "0.00" else "") + s


bold = lambda txt, on: rf"\textbf{{{txt.split(' ')[0]}}} " + " ".join(txt.split(" ")[1:]) if on else txt
SRC = f"% Source: per-case PITs in results/{SP}_cv{K}f*_wide_splithalf_k*_arrays.npz (written by eeg_tables.py)"
NS = len(np.unique(sub))
T = []

# tab:eeg_cov_sh
closest = {lab: min(M, key=lambda m: abs(C80[lab][m]["cov"][0] - 0.8)) for lab, _, _ in STATS}
rows = [f"{TEX[m]:18s} & " + " & ".join(bold(c3(C80[lab][m]["cov"]), closest[lab] == m) for lab, _, _ in STATS) + r" \\" for m in M]
T.append("\n".join([
    f"% Split-half 80% coverage, {K}-fold subject-disjoint CV pooled over {NS} subjects.", SRC,
    r"\begin{table}[t]", r"\centering",
    r"\caption{Empirical coverage of the central 80\% predictive interval (split-half, EEG, five subject-disjoint folds, " + f"{NS}" + r" subjects; target $0.80$).",
    r"Brackets: 95\% subject-level cluster-bootstrap intervals. Bold: closest to the target.}",
    r"\label{tab:eeg_cov_sh}", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\resizebox{\linewidth}{!}{%",
    r"\begin{tabular}{lcccccc}", r"\toprule", " & " + HEAD + r" \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}}", r"\end{table}"]))

# tab:eeg_dircov
closest = {lv: min(M, key=lambda m: abs(CDIR[lv][m]["cov"][0] - lv)) for lv in LEVELS}
rows = [f"{TEX[m]:13s} & " + " & ".join(bold(c3(CDIR[lv][m]["cov"]), closest[lv] == m) for lv in LEVELS) + r" \\" for m in M]
T.append("\n".join([
    r"\begin{table}[t]", r"\centering",
    r"\caption{Directional-variance coverage (split-half, EEG, five subject-disjoint folds, " + f"{NS}" + r" subjects), averaged over the 8 channel variances",
    r"and the 3 leading principal directions of the training mean covariance. Brackets: 95\% subject-level cluster-bootstrap intervals.}",
    r"\label{tab:eeg_dircov}", r"\small", r"\begin{tabular}{lccc}", r"\toprule", r" & 50\% & 80\% & 95\% \\", r"\midrule",
    *rows, r"\bottomrule", r"\end{tabular}", r"\end{table}"]))

# tab:eeg_dircov_margin
rows = [f"{TEX[m]:12s} & " + " & ".join(m3(CDIR[lv][m]["abs_err_scsi_minus"]) for lv in LEVELS) + r" \\" for m in BL]
T.append("\n".join([
    r"\begin{table}[t]", r"\centering",
    r"\caption{Paired coverage margin $|\mathrm{cov}_{\text{SC-SI}}-\alpha|-|\mathrm{cov}_{\text{baseline}}-\alpha|$ for directional variances",
    r"(split-half, EEG, five subject-disjoint folds, " + f"{NS}" + r" subjects; negative: SC-SI closer to the nominal level $\alpha$).",
    r"Brackets: 95\% subject-level cluster-bootstrap intervals.}",
    r"\label{tab:eeg_dircov_margin}", r"\small", r"\begin{tabular}{lccc}", r"\toprule", r"SC-SI vs. & 50\% & 80\% & 95\% \\", r"\midrule",
    *rows, r"\bottomrule", r"\end{tabular}", r"\end{table}"]))

# tab:eeg_cov_delta
rows = [f"{TEX[b]:11s} & " + " & ".join("/".join(f2(abs(COV[lv][lab][b] - lv) - abs(COV[lv][lab][O] - lv)) for lv in LEVELS)
                                         for lab, _, _ in STATS) + r" \\" for b in BL]
rows += [r"\midrule", r"\textit{SC-SI cov.} & " + " & ".join("/".join(f2(COV[lv][lab][O]) for lv in LEVELS) for lab, _, _ in STATS) + r" \\"]
T.append("\n".join([
    f"% Delta = |cov_b - s| - |cov_SC-SI - s|, s = 0.50 / 0.80 / 0.95; split-half, {K}-fold CV pooled over {NS} subjects ({len(sub)} cases).", SRC,
    r"\begin{table}[t]", r"\centering",
    r"\caption{Coverage advantage of SC-SI, $\Delta=|\mathrm{cov}_b-s|-|\mathrm{cov}_{\text{SC-SI}}-s|$, for central predictive intervals of nominal level",
    r"$s=0.50\,/\,0.80\,/\,0.95$ (split-half, EEG, five subject-disjoint folds, " + f"{NS}" + r" subjects). Positive: SC-SI is closer to the nominal level than baseline $b$.}",
    r"\label{tab:eeg_cov_delta}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\linewidth}{!}{%",
    r"\begin{tabular}{lcccccc}", r"\toprule", "baseline $b$ & " + HEAD_S + r" \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}}", r"\end{table}"]))


# ------------------------------------------------------------------------------------------------ #
# log-score gains (panel (a) of fig_eeg)
# ------------------------------------------------------------------------------------------------ #
nw = json.load(open(f"results/{RP}_cv{K}_nextwindow.json")); sh = json.load(open(f"results/{RP}_cv{K}_splithalf.json"))
s2 = lambda x: ("$-" if x < 0 else "$+") + f"{abs(x):.2f}$"
g2 = lambda m, lo, hi, on: (rf"$\mathbf{{{s2(m)[1:-1]}}}$" if on else s2(m)) + rf" {{\scriptsize[{s2(lo)},{s2(hi)}]}}"
GN = {m: (nw["methods"][m]["gain_vs_scm"], *nw["methods"][m]["gain_ci"]) for m in M}
GS = {m: tuple(sh["logscore"][m]["gain"]) for m in M}
bn, bs = max(BL + [O], key=lambda m: GN[m][0]), max(BL + [O], key=lambda m: GS[m][0])
rows = [f"{TEX[m]:13s} & " + (r"$0$ & $0$" if m == "Sample cov." else f"{g2(*GN[m], m == bn)} & {g2(*GS[m], m == bs)}") + r" \\" for m in M]
T.append("\n".join([
    f"% Log-score gain vs sample covariance (nats per window), {K}-fold CV pooled over {nw['n_test_subjects']} subjects "
    f"({nw['n_test_cases']} next-window cases, {sh['n_cases']} split-half cases).",
    f"% Source: results/{RP}_cv{K}_nextwindow.json, results/{RP}_cv{K}_splithalf.json (eeg_cv_pool_calib.py); same numbers as panel (a) of fig_eeg",
    r"\begin{table}[t]", r"\centering",
    r"\caption{Wishart log-score gain over the sample covariance, in nats per window (EEG, five subject-disjoint folds, " + f"{NS}" + r" subjects).",
    r"Brackets: 95\% subject-level cluster-bootstrap intervals. Bold: largest gain.}",
    r"\label{tab:eeg_logscore}", r"\small", r"\begin{tabular}{lcc}", r"\toprule", r" & next window & split-half \\", r"\midrule",
    *rows, r"\bottomrule", r"\end{tabular}", r"\end{table}"]))


# ------------------------------------------------------------------------------------------------ #
# classification (panel (c) of fig_eeg)
# ------------------------------------------------------------------------------------------------ #
cl = json.load(open(f"results/{RP}_cv{K}_wide_classification.json")); P, D = cl["pooled"], cl["methods"]
CT = {"sample cov.": "Sample cov.", "OAS": "OAS", "LW-NLS": "LW-NLS", "BBP-RIE": "BBP-RIE",
      "IW-ML (SCM-trained LR)": "IW-ML, SCM-trained LR", "IW-ML": "IW-ML", "SC-SI (SCM-trained LR)": r"SC-SI, SCM-trained LR", "SC-SI": "SC-SI (ours)"}
CM = [m for m in CT if m in P]
best = {k: (max if k.startswith("acc") else min)(CM, key=lambda m: P[m][k]) for k in ("acc", "acc80", "acc50", "nll", "ece")}
cell = lambda m, k: (rf"\textbf{{{f3(P[m][k])}}}" if best[k] == m else f3(P[m][k]))


def diff(m):
    if m not in D: return "-- & -- & --"
    d = D[m]; a, n = d["acc_diff"], d["nll_diff"]
    return f"{m3(a)} & {m3(n)} & {d['wilcoxon_p']:.2g}"


rows = [f"{CT[m]:22s} & " + " & ".join(cell(m, k) for k in ("acc", "acc80", "acc50", "nll", "ece")) + f" & {diff(m)}" + r" \\" for m in CM]
T.append("\n".join([
    f"% Eyes open vs closed, logistic regression on tangent features; {K}-fold CV pooled over {cl['n_subjects']} subjects ({cl['n_windows']} windows).",
    f"% Source: results/{RP}_cv{K}_wide_classification.json (eeg_cv_classif.py); panel (c) of fig_eeg plots the same numbers, without the IW-ML rows",
    r"\begin{table}[t]", r"\centering",
    r"\caption{Eyes-open vs eyes-closed classification (EEG, five subject-disjoint folds, " + f"{cl['n_subjects']}" + r" subjects). Accuracy on all windows and on the 80\% and 50\%",
    r"most confident; negative log-likelihood and expected calibration error. Right: SC-SI minus baseline, 95\% subject-level cluster-bootstrap intervals,",
    r"and Wilcoxon signed-rank $p$-value over subjects. Bold: best.}",
    r"\label{tab:eeg_classif}", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\resizebox{\linewidth}{!}{%",
    r"\begin{tabular}{lccccc|ccc}", r"\toprule",
    r" & acc. & \makecell{acc.\\80\% kept} & \makecell{acc.\\50\% kept} & NLL & ECE & $\Delta$acc. & $\Delta$NLL & $p$ \\", r"\midrule",
    *rows, r"\bottomrule", r"\end{tabular}}", r"\end{table}"]))

os.makedirs("figs", exist_ok=True)
open("figs/eeg_paper_tables.txt", "w").write("% Generated by eeg_tables.py; needs \\usepackage{booktabs,multirow,makecell,graphicx}\n\n" + "\n\n".join(T) + "\n")
print("wrote figs/eeg_paper_tables.txt")
