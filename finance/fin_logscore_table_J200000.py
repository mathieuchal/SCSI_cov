"""Log-score table of the finance test set at J = 2e5 posterior draws -> figs/fin_logscore_table_J200000.txt (LaTeX).

Same columns as the log-score part of fin_paper_tables.py table (a): gains over the sample covariance of the tempered
(N_forward) matrix score (nats / 21-day window), Gaussian and Student-t daily-return scores (nats / day), mean over the
3016 test cases with a month-block bootstrap 95% CI (covutils.bootstrap_ci, paired by case), plus the absolute scores.
SC-SI and IW-ML use J = 2e5 draws per case (the paper's table: J = 256); SC-SI at the checkpoint with the best
validation Student-t score at J = 2e5 (10/4/4). The point estimators do not depend on J (OAS/LW-NLS/BBP: n tuned).

Inputs: results_test_J200000/*_fold{0,1,2}_test_J200000.npz (fin_val_scores.py --split test --point --iwml),
results/{RUN}_arrays.npz (case order check only).

    python fin_logscore_table_J200000.py
"""
import glob, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "log-space", "toys"))
from covutils import bootstrap_ci

RUN = "fin_d12_nw63_s0_mlp_w1024_d4_neff03_nfe6_o30_selT"
OUT = os.path.join(HERE, "figs", "fin_logscore_table_J200000.txt")
ci = lambda lo, hi, dg: rf"{{\scriptsize$[{lo:.{dg}f},\,{hi:.{dg}f}]$}}"
bf = lambda s, b: rf"$\mathbf{{{s}}}$" if b else f"${s}$"

B = [np.load(f) for f in sorted(glob.glob(os.path.join(HERE, "results_test_J200000", "*_fold[0-9]_test_J200000.npz")))]
meta = np.concatenate([b["meta"] for b in B])
assert np.array_equal(meta, np.load(os.path.join(HERE, "results", f"{RUN}_arrays.npz"))["meta"]), "case order differs from the paper"
end = meta[:, 1]
ks = [[k[:-2] for k in b.files if k.startswith("scsi_k") and k.endswith("_t")][0] for b in B]
key = {"SCM": "SCM", "OAS_shrinkage": "OAS_shrinkage", "LW_nonlinear_shrinkage": "LW_nonlinear_shrinkage", "BBP": "BBP", "IW": "iw_ml"}
S = {m: {s: np.concatenate([b[(key.get(m) or ks[i]) + "_" + s] for i, b in enumerate(B)]) for s in "wgt"}
     for m in ["SCM", "OAS_shrinkage", "LW_nonlinear_shrinkage", "BBP", "IW", "SC-SI"]}
rows = [("Sample cov.", "SCM"), ("OAS", "OAS_shrinkage"), ("LW-NLS", "LW_nonlinear_shrinkage"), ("RIE (BBP)", "BBP"),
        ("IW-ML", "IW"), (r"\scsi{}", "SC-SI")]
gains = {k: [bootstrap_ci(S[k][s] - S["SCM"][s], end) for s in "wgt"] for _, k in rows if k != "SCM"}
bg = [max(gains, key=lambda k: round(gains[k][j][0], 2 if j else 1)) for j in range(3)]
out = [f"% {len(end)} test cases; SC-SI and IW-ML with J = 2e5 posterior draws per case; SC-SI checkpoints "
       f"{'/'.join(k[6:] for k in ks)}; month-block bootstrap 95% CI (paired by case)",
       r"\begin{tabular}{@{}lcccccc@{}}", r"    \toprule",
       r"     & \multicolumn{3}{c}{log-score gain vs.\ sample cov.\ $\uparrow$} & \multicolumn{3}{c}{log-score $\uparrow$} \\",
       r"    \cmidrule(lr){2-4}\cmidrule(lr){5-7}",
       r"    Method & tempered & Gaussian & Student-$t$ & tempered & Gaussian & Student-$t$ \\", r"    \midrule"]
for lab, k in rows:
    gc = ["$0$"] * 3 if k == "SCM" else [bf(f"{m:+.{1 if j == 0 else 2}f}", k == bg[j]) + " " + ci(lo, hi, 1 if j == 0 else 2)
                                         for j, (m, lo, hi) in enumerate(gains[k])]
    ab = [f"${S[k][s].mean():.{2 if s == 'w' else 3}f}$" for s in "wgt"]
    out.append(f"    {lab} & " + " & ".join(gc + ab) + r" \\")
out += [r"    \bottomrule", r"\end{tabular}"]
os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w").write("\n".join(out) + "\n")
print("\n".join(out)); print("wrote", OUT)
