"""Finance experiment: dynamic selection of meaningful eigendirections from a covariance *posterior*.

Data   : Ken French 48 industry portfolios, daily value-weighted returns 1926-2026 (zero-mean model).
Task   : (63-day window, random basket of d=12 industries fully observed in the window).
Prior  : learned by SC-SI from PAST windows only (non-overlapping, several random baskets per window),
         refitted on three expanding folds; test months 1995-2004 / 2005-2014 / 2015-2026.
Decision: number K of factors of the PCA factor model  C_K = sum_{k<=K} l_k u_k u_k^T + s_K^2 (I - P_K)
          * plug-in rules : Gavish-Donoho hard threshold on the sample spectrum, fixed K in {1,2,3}, K = d (SCM)
          * Bayes rule    : K minimising the *posterior expected Stein loss*  E[L_S(C_K(Ce), C) | Ce]
          Also: posterior-mean / Stein-optimal covariance, IW conjugate baseline, OAS shrinkage.
Scores : out-of-sample (next 21 days) min-variance-portfolio volatility, predictive log-score, calibration.

Per fold (run_fold): the training ensemble, test and validation cases, the Student-t nu, SC-SI trained or loaded
(train_or_load), the checkpoint selected on the validation pairs (select_checkpoint), then the test evaluation
(evaluate_fold); summary() pools the folds into results/{OUT}_results.json and _arrays.npz.
"""
import argparse, json, math, os, sys, time
import numpy as np, pandas as pd
import torch

# shared code: the SC-SI backend (scsi, model, baselines, scores) is the single copy in log-space/toys/backend
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "log-space", "toys"))
from backend.scsi import SCSI, SCSIConfig
from backend.linalg import DT, safe_eigvalsh, empirical_cov
from backend.model import make_drift
from backend.baselines import IWPrior, oas_shrink, nls_shrink, rie_shrink
from backend.scores import (wishart_logscore, posterior_predictive_logscore, directional_pit, daily_logscore,
                            daily_logdensity, coverage_from_pit, bootstrap_ci, worst_case_pit_ks)

NAMES = ["SCM", "OAS shrinkage", "LW nonlinear shrinkage", "PCA K=1", "PCA K=3", "PCA K=GD (plug-in)",
         "PCA K=Bayes (SC-SI)", "PCA K=Bayes (IW)", "IW post. mean", "SC-SI post. mean", "SC-SI Stein-opt.",
         "BBP"]                                                    # the estimators, in the order of var_{i}
SCORED = ["SCM", "OAS shrinkage", "LW nonlinear shrinkage", "IW", "SC-SI", "BBP"]   # log-scores (ll_, dl_, dt_)
PIT = ["OAS shrinkage", "LW nonlinear shrinkage", "IW", "SC-SI", "SCM", "BBP"]      # coverage (pit_)
PLUGINS = ["OAS shrinkage", "LW nonlinear shrinkage", "BBP"]
FACTORS = ["pm_post", "pm_plug", "nm_mean", "nm_sd"]               # posterior of the number of meaningful factors
NU_GRID = [2.5, 3, 3.5, 4, 4.5, 5, 5.2, 6, 7, 8, 10, 15, 30, 100]
NU_DEFAULT = 7.0
SHRINK_NS = [14, 19, 25, 30, 38, 50, 63, 80, 100, 126, 200, 400]  # grid of n for the point estimators (--shrink_n tuned)
SHRINKERS = {"OAS shrinkage": oas_shrink, "LW nonlinear shrinkage": nls_shrink, "BBP": rie_shrink}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=12)
    ap.add_argument("--nw", type=int, default=63, help="Window size (i.e. number of observations) for learning prior")
    ap.add_argument("--nf", type=int, default=21, help="Size of the forward window for evaluation")
    ap.add_argument("--paths", type=int, default=8)
    ap.add_argument("--subsets_per_window", type=int, default=16)
    ap.add_argument("--n_outer", type=int, default=15)
    ap.add_argument("--steps_first", type=int, default=4000)
    ap.add_argument("--steps_outer", type=int, default=800)
    ap.add_argument("--neff_scale", type=float, default=None, help="if None, calibrated on validation fold with the IW baseline")
    ap.add_argument("--neff_scale_fwd", type=float, default=None, help="separate N_eff scale for the forward channel "
                    "(N_forward = round(nf * neff_scale_fwd)); None = same scale as the calibration channel")
    ap.add_argument("--nfe_min", type=int, default=None, help="floor on the forward-channel dof N_forward = round(nf * scale); "
                    "default d (full-rank predictive Wishart). Below d the predictive Ce is rank-deficient "
                    "(worst_case_pit_ks then drops logdet/logcond) -- e.g. 3 reproduces the original code")
    ap.add_argument("--shrink_n", default="tuned", choices=["tuned", "N"],
                    help="sample size n given to the point estimators OAS, LW-NLS and RIE (BBP): 'tuned' = chosen per fold and per "
                         "estimator on the fold's validation pairs (minimum mean log realised min-variance-portfolio variance over "
                         "SHRINK_NS), 'N' = the model's effective sample size N")
    ap.add_argument("--J", type=int, default=200000,
                    help="posterior draws per test case for the SC-SI and IW-ML log-scores, drawn in blocks of --block")
    ap.add_argument("--J_draws", type=int, default=256,
                    help="the first J_draws of the J draws are kept for coverage, posterior means and the Bayes K")
    ap.add_argument("--block", type=int, default=1024, help="posterior draws per case per block")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--folds", default="1995,2005,2015")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--activation", default="silu", choices=["silu", "relu", "gelu", "tanh"])
    ap.add_argument("--n_sde_steps", type=int, default=64)
    ap.add_argument("--val_years", type=float, default=3.0,
                    help="years immediately before each fold's training cutoff held out (excluded from the training "
                         "ensemble) for in-fold checkpoint-selection validation pairs")
    ap.add_argument("--ck", default="0,2,4,6,8,10,12,15,20,25,30",
                    help="comma-separated outer iterations at which to checkpoint and validate")
    ap.add_argument("--force_ks", default=None,
                    help="comma-separated outer iteration to evaluate per fold (e.g. 6,2,6), from ALREADY-SAVED checkpoints; "
                         "refuses to train, so it can never overwrite an existing run. Results get a _ks<...> suffix.")
    ap.add_argument("--diag_ks", action="store_true",
                    help="diagnostic only (needs the saved checkpoints of the run with the same --tag): worst-case PIT-KS "
                         "functionals on the in-fold validation pairs for the IW posterior, OAS/LW/SCM plug-ins and every "
                         "saved SC-SI checkpoint; writes results/<TAG>_diag_ks.json and exits (no training, no test eval)")
    ap.add_argument("--select", default="ks", choices=["ks", "logscore", "tscore"],
                    help="checkpoint-selection criterion on the in-fold validation pairs: worst-case PIT-KS (ks), "
                         "tempered Wishart posterior-predictive log-score (logscore), or the Student-t log-score of the "
                         "forward DAILY RETURNS (tscore; proper score, no N_forward; nu fitted per fold on the same "
                         "validation returns with the OAS plug-in; 256 posterior draws per pair, seed 1)")
    ap.add_argument("--no_select", action="store_true",
                    help="skip worst-case-PIT-KS checkpoint selection; always use the last outer iteration "
                         "(n_outer), i.e. train blindly the way the original code did")
    a = ap.parse_args()
    assert a.J >= a.J_draws
    return a


# ------------------------------------------------------------------------------------------------ #
# data: returns, training windows, test and validation cases
# ------------------------------------------------------------------------------------------------ #
class Market:
    """the daily returns R (T, 48 industries, in %) and the tasks built from them: windows of NW days on baskets of d
    industries, each followed by a forward window of NF days"""

    def __init__(self, args, device):
        df = pd.read_pickle("data/ff48_vw_daily.pkl")
        self.R, self.dates = df.values.astype(np.float64), df.index
        self.year = self.dates.year.values
        self.T = self.R.shape[0]
        self.d, self.NW, self.NF, self.dev = args.d, args.nw, args.nf, device
        self.n_paths, self.subsets = args.paths, args.subsets_per_window

    def first_idx(self, y):
        """first row of calendar year y"""
        return int(np.searchsorted(self.year, y))

    def window_ok(self, e, assets):
        """Check the window is valid, i.e. there is no NaN values in the time window."""
        return not np.isnan(self.R[e - self.NW + 1: e + 1 + self.NF, assets]).any()

    def scm(self, e, assets, lo=None, hi=None):
        X = self.R[e - self.NW + 1: e + 1, assets] if lo is None else self.R[lo:hi, assets]
        return empirical_cov(torch.from_numpy(X.T)).numpy()

    def train_tasks(self, train_end_idx, rng):
        """non-overlapping windows ending before train_end_idx; several random baskets per window"""
        out = []
        for e in range(self.NW - 1, train_end_idx - 1, self.NW):
            avail = np.where(~np.isnan(self.R[e - self.NW + 1: e + 1]).any(0))[0]
            if len(avail) < self.d:
                continue
            for _ in range(self.subsets):
                out.append(self.scm(e, np.sort(rng.choice(avail, self.d, replace=False))))
        return torch.tensor(np.stack(out), dtype=DT, device=self.dev)

    def test_paths(self, train_end_idx, test_end_idx, rng):
        """B fixed baskets ('paths') drawn from assets with data over the whole fold; monthly forecasts."""
        cols = np.where(~np.isnan(self.R[train_end_idx - 2 * 252:test_end_idx]).any(0))[0]
        baskets = [np.sort(rng.choice(cols, self.d, replace=False)) for _ in range(self.n_paths)]
        return baskets, list(range(train_end_idx, test_end_idx - self.NF, 21))

    def make_cases(self, baskets, ends):
        """(calibration window, forward window) covariances of every (basket, end) with complete data, and their
        (basket, end) indices"""
        cal, fwd, meta = [], [], []
        for b, a in enumerate(baskets):
            for e in ends:
                if not self.window_ok(e, a):
                    continue
                cal.append(self.scm(e, a)); fwd.append(self.scm(e, a, e + 1, e + 1 + self.NF)); meta.append((b, e))
        as_t = lambda x: torch.tensor(np.stack(x), dtype=DT, device=self.dev)
        return as_t(cal), as_t(fwd), np.array(meta)

    def forward_returns(self, meta, baskets):
        """the NF forward daily return vectors of each case (M, NF, d)"""
        return torch.tensor(np.stack([self.R[e + 1: e + 1 + self.NF][:, baskets[b]] for b, e in meta]), dtype=DT,
                            device=self.dev)

    def fold_val_pairs(self, val_start, val_end, rng, n_baskets=8):
        """(calibration window, next-21-day window) pairs from a slice of time held out from training, used only for
        in-fold checkpoint selection (a held-out time slice: finance has no subject axis). Returns Nones if the slice
        has too little data."""
        cols = np.where(~np.isnan(self.R[max(val_start - 2 * 252, 0):val_end]).any(0))[0]
        if len(cols) < self.d:
            return None, None, None, None
        baskets = [np.sort(rng.choice(cols, self.d, replace=False)) for _ in range(n_baskets)]
        ends = list(range(val_start + self.NW - 1, val_end - self.NF, 21))
        if not ends:
            return None, None, None, None
        return (*self.make_cases(baskets, ends), baskets)


# ------------------------------------------------------------------------------------------------ #
# factor-count rules and losses
# ------------------------------------------------------------------------------------------------ #
def gd_K(l, N):
    """Gavish-Donoho (2014) optimal hard threshold, unknown noise level.  l: (...,d) ascending eigenvalues."""
    beta = l.shape[-1] / N
    omega = 0.56 * beta ** 3 - 0.95 * beta ** 2 + 1.82 * beta + 1.43
    return (l > (omega ** 2 * l.median(-1).values)[..., None]).sum(-1)


def pca_factor_family(Ce):
    """all rank-K factor covariances C_K (K=0..d) built from Ce.  Returns (...,d+1,d,d)."""
    d = Ce.shape[-1]
    l, U = torch.linalg.eigh(Ce)                       # ascending
    l = l.flip(-1); U = U.flip(-1)                     # descending
    out = []
    for K in range(d + 1):
        if K == d:
            lam = l
        else:
            s2 = l[..., K:].mean(-1, keepdim=True)
            lam = torch.cat([l[..., :K], s2.expand(*s2.shape[:-1], d - K)], -1)
        out.append((U * lam.unsqueeze(-2)) @ U.transpose(-1, -2))
    return torch.stack(out, -3)


def stein_loss(Ahat, C):
    """L_S(Ahat, C) = tr(Ahat^-1 C) - log det(Ahat^-1 C) - d ; broadcasts."""
    M = torch.linalg.solve(Ahat, C)
    return torch.einsum("...ii->...", M) - torch.linalg.slogdet(M)[1] - C.shape[-1]


def posterior_K(Cal, draws):
    """Bayes rule: argmin_K E[L_S(C_K(Ce), C) | Ce] using posterior draws (M,J,d,d)."""
    fam = pca_factor_family(Cal)                                   # (M,d+1,d,d)
    risk = torch.stack([stein_loss(fam[:, K:K + 1], draws).mean(1) for K in range(Cal.shape[-1] + 1)], 1)   # (M,d+1)
    return risk.argmin(1), risk


def mv_weights(C):
    x = torch.linalg.solve(C, torch.ones(C.shape[-1], 1, dtype=C.dtype, device=C.device).expand(*C.shape[:-2], -1, -1))
    return (x / x.sum((-1, -2), keepdim=True)).squeeze(-1)


def mv_variance(C_hat, Fwd):
    """realised forward variance of the min-variance portfolio of C_hat (M,)"""
    w = mv_weights(C_hat)
    return torch.einsum("mi,mij,mj->m", w, Fwd, w)


def meaningful(ev):
    """eigenvalues (..., d) in descending order -> which are meaningful: above 3 x their median (the bulk)"""
    return (ev / ev.median(-1, keepdim=True).values) > 3


# ------------------------------------------------------------------------------------------------ #
# effective sample size, posterior scores, checkpoints
# ------------------------------------------------------------------------------------------------ #
def calibrate_neff(mk, rng):
    """N_eff scale minimising the coverage error of the IW proxy, on a validation fold (train < 1985, val 1985-1994)
    that precedes all test folds"""
    d, NW, NF, dev = mk.d, mk.NW, mk.NF, mk.dev
    tr_end, va_end = mk.first_idx(1985), mk.first_idx(1995)
    Ce_tr = mk.train_tasks(tr_end, rng)
    Cal, Fwd, _ = mk.make_cases(*mk.test_paths(tr_end, va_end, rng))
    best, table = None, {}
    for sc in (0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0):
        N = max(int(round(NW * sc)), d + 2); Nf = max(int(round(NF * sc)), 3)
        Cs = IWPrior(Ce_tr, N, iters=300).sample_posterior(Cal, 128, gen=torch.Generator(device=dev).manual_seed(1))
        pit, _, _ = directional_pit(Fwd, Nf, Cs, torch.eye(d, dtype=DT, device=dev), gen=torch.Generator(device=dev).manual_seed(2))
        cov = coverage_from_pit(pit)
        score = float(posterior_predictive_logscore(Fwd, Nf, Cs).mean())
        err = sum(abs(cov[k] - k) for k in cov)
        table[sc] = dict(cov=cov, calib_err=err, logscore=score, N=N)
        print(f"  neff_scale={sc}: N={N} coverage={cov}  calib_err={err:.3f} logscore={score:.3f}", flush=True)
        if best is None or err < table[best]["calib_err"]:
            best = sc
    return best, table


@torch.no_grad()
def posterior_scores(draw, Rf, Fwd, nu, NfE, J, keep, block, device, seed=1):
    """J posterior draws per case from draw(b, gen) -> (M,b,d,d), in blocks (generator seeded once): per-case log-scores
    (tempered Wishart of the forward window, Gaussian daily, Student-t daily; log of the mean over the J draws) and the
    first `keep` draws"""
    gen = torch.Generator(device=device).manual_seed(seed)
    A, kept, done = None, [], 0
    while done < J:
        b = min(block, J - done)
        #Posterior sample
        Cs = draw(b, gen)
        if done < keep:
            kept.append(Cs[:, :keep - done])
        per_draw = (wishart_logscore(Fwd, NfE, Cs), daily_logdensity(Rf, Cs), daily_logdensity(Rf, Cs, nu))
        a = tuple(torch.logsumexp(x, 1) for x in per_draw)
        A = a if A is None else tuple(torch.logaddexp(x, y) for x, y in zip(A, a))
        done += b
    lJ = math.log(J)
    return (A[0] - lJ, (A[1] - lJ).mean(-1), (A[2] - lJ).mean(-1)), torch.cat(kept, 1)


def save_ckpt(net, path, args):
    torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "mu": net.mu.cpu().clone(),
                "sd": net.sd.cpu().clone(), "hidden": args.hidden, "depth": args.depth, "activation": args.activation}, path)


def load_drift(path, p, args, device):
    """the EMA drift net of a checkpoint, rebuilt from its own normalisation (mu, sd: out_scale follows from sd)"""
    z = torch.load(path, map_location="cpu")
    net = make_drift("mlp", p, z["mu"], z["sd"], hidden=z.get("hidden", args.hidden), depth=z.get("depth", args.depth),
                     activation=z.get("activation", args.activation)).to(device)
    net.load_state_dict(z["state"])
    return net.eval()


# ------------------------------------------------------------------------------------------------ #
# one fold
# ------------------------------------------------------------------------------------------------ #
def train_or_load(model, Ce_tr, val, NfE, CK, ck_dir, val_json, args, fi, device):
    """SC-SI trained with a checkpoint (and the validation log-score and worst PIT-KS) at every outer iteration of CK,
    or its validation curves loaded with its checkpoints on disk -> (val_curve, val_wc)"""
    Cal_val, Fwd_val = val
    if all(os.path.exists(f"{ck_dir}/k{k}.pt") for k in CK) and os.path.exists(val_json):
        dd = json.load(open(val_json))
        print("    loaded cached checkpoints")
        return {int(k): v for k, v in dd["logscore"].items()}, {int(k): v for k, v in dd["worst_ks"].items()}
    if args.force_ks is not None or args.diag_ks:
        raise SystemExit(f"--force_ks / --diag_ks need the saved checkpoints of fold {fi} (same --ck/--n_outer/--tag "
                         "as the original run). Not training.")
    val_curve, val_wc = {}, {}

    def cb(m, k):
        if k in CK:
            save_ckpt(m.ema_net, f"{ck_dir}/k{k}.pt", args)
            if Cal_val is not None:
                Cs = m.sample_posterior(Cal_val, 64).to(device)          # sample_posterior returns CPU draws
                val_curve[k] = float(posterior_predictive_logscore(Fwd_val, NfE, Cs).mean())
                wc, ks = worst_case_pit_ks(Fwd_val, NfE, Cs, Cal_val)
                val_wc[k] = wc
                print(f"    [val] outer {k}: predictive log-score = {val_curve[k]:.3f}  worst_ks = {wc:.3f}  ("
                      + ", ".join(f"{n}={v:.3f}" for n, v in ks.items()) + ")", flush=True)
    model.fit(Ce_tr, callback=cb)
    json.dump({"logscore": val_curve, "worst_ks": val_wc}, open(val_json, "w"))
    return val_curve, val_wc

def diag_ks(model, Ce_tr, val, N, NfE, CK, ck_dir, args, device):
    """worst-case PIT-KS on the validation pairs of the IW posterior, the plug-ins and every SC-SI checkpoint"""
    Cal_val, Fwd_val = val
    JD = 64                                                     # same number of draws as the training-time validation
    gd = lambda s_: torch.Generator(device=device).manual_seed(s_)
    rows = {}
    iwv = IWPrior(Ce_tr, N, iters=600)
    rows["IW posterior"] = worst_case_pit_ks(Fwd_val, NfE, iwv.sample_posterior(Cal_val, JD, gen=gd(1)), Cal_val, gen=gd(2))
    for nm, Ch in (("OAS plug-in", oas_shrink(Cal_val, N)), ("LW plug-in", nls_shrink(Cal_val, N)), ("SCM plug-in", Cal_val)):
        rows[nm] = worst_case_pit_ks(Fwd_val, NfE, Ch.unsqueeze(1).expand(-1, JD, -1, -1).contiguous(), Cal_val, gen=gd(2))
    for k in CK:
        model.ema_net = load_drift(f"{ck_dir}/k{k}.pt", model.S.p, args, device)
        rows[f"SC-SI k={k}"] = worst_case_pit_ks(Fwd_val, NfE, model.sample_posterior(Cal_val, JD, gen=gd(1)).to(device),
                                                 Cal_val, gen=gd(2))
    print(f"    diag_ks ({len(Cal_val)} val pairs, N={N}, N_forward={NfE}):", flush=True)
    for nm, (wc, ks) in rows.items():
        print(f"      {nm:<14s} worst={wc:.3f}  " + "  ".join(f"{n}={v:.3f}" for n, v in ks.items()), flush=True)
    return {nm: {"worst": wc, **ks} for nm, (wc, ks) in rows.items()}


def tscore_curve(model, Cal_val, Rf_val, nu, CK, ck_dir, val_json, args, device):
    """validation Student-t daily log-score of every checkpoint (256 draws per pair, seed 1), cached in val_json"""
    dd = json.load(open(val_json))
    key = f"tscore_nu{nu:g}"
    if key not in dd:
        tsc = {}
        for k in CK:
            model.ema_net = load_drift(f"{ck_dir}/k{k}.pt", model.S.p, args, device)
            Cs = model.sample_posterior(Cal_val, 256, gen=torch.Generator(device=device).manual_seed(1)).to(device)
            tsc[k] = float(daily_logscore(Rf_val, Cs, nu).mean())
        dd[key] = tsc
        json.dump(dd, open(val_json, "w"))
    curve = {int(k): v for k, v in dd[key].items()}
    print("    validation Student-t daily log-score by k: " + " ".join(f"{k}:{v:.4f}" for k, v in sorted(curve.items())), flush=True)
    return curve


def select_checkpoint(fi, val_curve, val_wc, tsel, CK, args):
    """the outer iteration evaluated: --force_ks, --no_select (the last), or the best on the validation pairs by
    --select (worst PIT-KS, log-score or Student-t daily log-score; the last checkpoint without validation pairs)"""
    if args.force_ks is not None:
        k, rule = [int(x) for x in args.force_ks.split(",")][fi], "--force_ks"
    elif args.no_select:
        k, rule = args.n_outer, "--no_select (last outer iteration)"
    elif args.select == "tscore" and tsel:
        k, rule = max(tsel, key=tsel.get), f"validation Student-t daily log-score {max(tsel.values()):.4f}"
    elif args.select == "logscore" and val_curve:
        k, rule = max(val_curve, key=val_curve.get), f"validation log-score {max(val_curve.values()):.3f}"
    elif args.select == "ks" and val_wc:
        k, rule = min(val_wc, key=val_wc.get), f"worst-case PIT-KS {min(val_wc.values()):.3f}"
    else:
        k, rule = max(CK), "no validation data: last checkpoint"
    other = f"worst-case PIT-KS would pick {min(val_wc, key=val_wc.get)}, log-score {max(val_curve, key=val_curve.get)}" \
        if val_wc and val_curve else ""
    print(f"    selected outer iteration {k} by {rule}" + (f" ({other})" if other else ""), flush=True)
    return k


def evaluate_fold(mk, model, iw, Cal, Fwd, meta, baskets, val, N, NfE, nu, args):
    """the test evaluation of a fold: every estimator's min-variance variance and forward Stein loss, the factor
    counts, the log-scores, the coverage of the directional variances, the posterior of the number of meaningful
    factors and the time series of the first path -> per-fold record"""
    d, dev, J_DRAWS = mk.d, mk.dev, args.J_draws
    Cal_val, Fwd_val = val
    rec = {}
    # posterior draws in blocks: the log-scores use all J of them, the rest of the evaluation the first J_draws
    Rf = mk.forward_returns(meta, baskets)
    S_si, D_si = posterior_scores(lambda b, gen: model.sample_posterior(Cal, b, gen=gen).to(dev), Rf, Fwd, nu, NfE,
                                  args.J, J_DRAWS, args.block, dev)
    S_iw, D_iw = posterior_scores(lambda b, gen: iw.sample_posterior(Cal, b, gen=gen), Rf, Fwd, nu, NfE,
                                  args.J, J_DRAWS, args.block, dev)

    # ---- estimators ---- #
    fam = pca_factor_family(Cal)
    K_gd = gd_K(torch.linalg.eigvalsh(Cal), N)
    K_si, risk_si = posterior_K(Cal, D_si)
    K_iw, _ = posterior_K(Cal, D_iw)
    idx = torch.arange(len(Cal), device=dev)
    # sample size n of the point estimators: tuned on the fold's validation pairs (min-variance portfolio) or N
    n_sh = {}
    for nm, f in SHRINKERS.items():
        if args.shrink_n == "N" or Cal_val is None:
            n_sh[nm] = N
        else:
            vv = {n: float(torch.log(mv_variance(f(Cal_val, n), Fwd_val)).mean()) for n in SHRINK_NS}
            n_sh[nm] = min(vv, key=vv.get)
    rec["shrink_n"] = n_sh
    print("    point-estimator sample size n (" + args.shrink_n + "): " + ", ".join(f"{k} {v}" for k, v in n_sh.items()), flush=True)
    est = {
        "SCM": Cal,
        "OAS shrinkage": oas_shrink(Cal, n_sh["OAS shrinkage"]),
        "LW nonlinear shrinkage": nls_shrink(Cal, n_sh["LW nonlinear shrinkage"]),
        "PCA K=1": fam[:, 1], "PCA K=3": fam[:, 3],
        "PCA K=GD (plug-in)": fam[idx, K_gd.clamp(0, d)],
        "PCA K=Bayes (SC-SI)": fam[idx, K_si],
        "PCA K=Bayes (IW)": fam[idx, K_iw],
        "IW post. mean": D_iw.mean(1),
        "SC-SI post. mean": D_si.mean(1),
        "SC-SI Stein-opt.": torch.linalg.inv(torch.linalg.inv(D_si).mean(1)),
        "BBP": rie_shrink(Cal, n_sh["BBP"]),           # BBP: Bun-Bouchaud-Potters rotationally invariant estimator (RIE)
    }
    rec["var"] = {n: mv_variance(C, Fwd).cpu().numpy() for n, C in est.items()}
    rec["stein_fwd"] = {n: stein_loss(C, Fwd).cpu().numpy() for n, C in est.items()}
    rec["K"] = {"GD": K_gd.cpu().numpy(), "post": K_si.cpu().numpy(), "postIW": K_iw.cpu().numpy()}
    rec["meta"], rec["risk"] = meta, risk_si.cpu().numpy()

    # ---- log-scores: the forward window (tempered Wishart, ll), its daily returns (Gaussian dl, Student-t dt) ---- #
    plug = {"SCM": Cal, **{nm: est[nm] for nm in PLUGINS}}
    rec["ll"] = {nm: wishart_logscore(Fwd, NfE, C).cpu().numpy() for nm, C in plug.items()}
    rec["dl"] = {nm: daily_logscore(Rf, C[:, None]).cpu().numpy() for nm, C in plug.items()}
    rec["dt"] = {nm: daily_logscore(Rf, C[:, None], nu).cpu().numpy() for nm, C in plug.items()}
    for nm, (l_w, l_g, l_t) in (("SC-SI", S_si), ("IW", S_iw)):
        rec["ll"][nm], rec["dl"][nm], rec["dt"][nm] = l_w.cpu().numpy(), l_g.cpu().numpy(), l_t.cpu().numpy()

    # ---- calibration of forward directional variances (asset axes + equal weight) ---- #
    dirs = torch.cat([torch.eye(d, dtype=DT, device=dev), torch.ones(1, d, dtype=DT, device=dev) / math.sqrt(d)], 0)
    draws = {"SC-SI": D_si, "IW": D_iw, **{nm: C[:, None].expand(-1, J_DRAWS, -1, -1) for nm, C in plug.items()}}
    rec["pit"] = {nm: directional_pit(Fwd, NfE, Cs, dirs, gen=torch.Generator(device=dev).manual_seed(9))[0].cpu().numpy()
                  for nm, Cs in draws.items()}

    # ---- posterior of the number of meaningful factors: P(factor k meaningful), mean / sd of their number ---- #
    m_post = meaningful(safe_eigvalsh(D_si).flip(-1))
    n_draw = m_post.sum(-1).to(DT)
    rec["fac"] = {"pm_post": m_post.to(DT).mean(1)[:, :6].cpu().numpy(),
                  "pm_plug": meaningful(torch.linalg.eigvalsh(Cal).flip(-1)).to(DT)[:, :6].cpu().numpy(),
                  "nm_mean": n_draw.mean(1).cpu().numpy(), "nm_sd": n_draw.std(1).cpu().numpy()}
    del m_post

    # ---- time series of the first path (figure): posterior of the eigenvalue shares and P(meaningful) ---- #
    m0 = torch.tensor(meta[:, 0] == 0, device=dev)
    ev = safe_eigvalsh(D_si[m0]).flip(-1)                             # (m,J,d) descending
    share = ev / ev.sum(-1, keepdim=True)
    l_plug = torch.linalg.eigvalsh(Cal[m0]).flip(-1)
    rec["path"] = dict(
        end=meta[m0.cpu().numpy(), 1], share_mean=share.mean(1)[:, :4].cpu().numpy(),
        share_lo=torch.quantile(share, 0.1, 1)[:, :4].cpu().numpy(), share_hi=torch.quantile(share, 0.9, 1)[:, :4].cpu().numpy(),
        p_meaningful=meaningful(ev).to(DT).mean(1)[:, :5].cpu().numpy(), plug_meaningful=meaningful(l_plug).to(DT)[:, :5].cpu().numpy(),
        K_gd=K_gd[m0].cpu().numpy(), K_post=K_si[m0].cpu().numpy(),
        plug_share=(l_plug / l_plug.sum(-1, keepdim=True))[:, :4].cpu().numpy())
    return rec


def run_fold(fi, y0, y1, mk, N, NfE, TAG, args):
    """one fold (train < y0, test y0..y1-1) -> (the record of evaluate_fold, or with --diag_ks its rows; the selected
    checkpoint; the fold's Student-t nu)"""
    dev = mk.dev
    t0 = time.time()
    tr_end, te_end = mk.first_idx(y0), min(mk.first_idx(y1), mk.T)
    frng = np.random.default_rng(args.seed + 10 * fi)
    val_start = max(tr_end - int(round(args.val_years * 252)), mk.NW)
    Ce_tr = mk.train_tasks(val_start, frng)
    print(f"\n=== fold {fi}: train < {y0}, test {y0}-{y1-1}:  M={len(Ce_tr)} training covariances "
          f"(last {args.val_years:.0f}y before cutoff held out for validation)", flush=True)
    baskets, ends = mk.test_paths(tr_end, te_end, frng)
    Cal, Fwd, meta = mk.make_cases(baskets, ends)
    print(f"    test cases: {len(Cal)}", flush=True)
    Cal_val, Fwd_val, meta_val, b_val = mk.fold_val_pairs(val_start, tr_end, np.random.default_rng(args.seed + 10 * fi + 5))
    val = (Cal_val, Fwd_val)

    # Student-t degrees of freedom: maximise the validation daily t log-score of the OAS plug-in (n = N)
    nu, Rf_val = NU_DEFAULT, None
    if Cal_val is not None:
        Rf_val = mk.forward_returns(meta_val, b_val)
        oas_val = oas_shrink(Cal_val, N)[:, None]
        nu_curve = {v: float(daily_logscore(Rf_val, oas_val, v).mean()) for v in NU_GRID}
        nu = max(NU_GRID, key=nu_curve.get)
    print(f"    Student-t nu for this fold (validation, OAS plug-in): {nu}", flush=True)
    print(f"    in-fold validation cases (held out from training): {0 if Cal_val is None else len(Cal_val)}", flush=True)

    cfg = SCSIConfig.from_flat(
        N=N, d=mk.d, seed=args.seed + fi, threads=args.threads, device=str(dev),
        hidden=args.hidden, depth=args.depth, activation=args.activation,                                  # model
        n_steps=args.n_sde_steps,                                                                          # sampler
        n_outer=args.n_outer, steps_first=args.steps_first, steps_outer=args.steps_outer, n_recon=6,       # training
        init="deconv", log_prior_inflate=1.5)
    model = SCSI(cfg)
    ck_dir, val_json = f"results/{TAG}_fold{fi}_ckpt", f"results/{TAG}_fold{fi}_val.json"
    os.makedirs(ck_dir, exist_ok=True)
    CK = [k for k in (int(x) for x in args.ck.split(',')) if k <= args.n_outer]
    val_curve, val_wc = train_or_load(model, Ce_tr, val, NfE, CK, ck_dir, val_json, args, fi, dev)
    if args.diag_ks:
        return (None if Cal_val is None else diag_ks(model, Ce_tr, val, N, NfE, CK, ck_dir, args, dev)), None, nu

    tsel = {}
    if args.select == "tscore" and args.force_ks is None and not args.no_select and Cal_val is not None:
        tsel = tscore_curve(model, Cal_val, Rf_val, nu, CK, ck_dir, val_json, args, dev)
    kbest = select_checkpoint(fi, val_curve, val_wc, tsel, CK, args)
    model.ema_net = load_drift(f"{ck_dir}/k{kbest}.pt", model.S.p, args, dev)
    iw = IWPrior(Ce_tr, N, iters=600)
    rec = evaluate_fold(mk, model, iw, Cal, Fwd, meta, baskets, val, N, NfE, nu, args)
    print(f"    fold done in {time.time()-t0:.0f}s", flush=True)
    return rec, int(kbest), nu


# ------------------------------------------------------------------------------------------------ #
# pooled results
# ------------------------------------------------------------------------------------------------ #
def flips(K, meta, fold, n_paths, n_folds):
    """stability: mean month-to-month change of K along each path"""
    ch = []
    for b in range(n_paths):
        for fi in range(n_folds):
            m = (meta[:, 0] == b) & (fold == fi)
            k = K[m][np.argsort(meta[m, 1])]
            ch.append(np.abs(np.diff(k)).mean() if len(k) > 1 else 0)
    return float(np.mean(ch))


def daily_gains(scores, month_id):
    """per method: the mean daily log-score and its gain vs SCM (block bootstrap over months); printed"""
    out = {}
    for k, v in scores.items():
        m, lo, hi = bootstrap_ci(v - scores["SCM"], month_id)
        out[k] = dict(gain_vs_SCM=[m, lo, hi], mean=float(v.mean()))
        print(f"{k:24s} mean={v.mean():+.4f}  gain vs SCM = {m:+.4f} [{lo:+.4f},{hi:+.4f}]")
    return out


def summary(recs, KSEL, NU_HAT, header, mk, OUT, args):
    """pools the per-fold records: results/{OUT}_results.json (tables) and _arrays.npz (per-case arrays)"""
    cat = lambda f: np.concatenate([f(r) for r in recs])
    meta_all = cat(lambda r: r["meta"])
    fold_all = np.concatenate([np.full(len(r["meta"]), fi) for fi, r in enumerate(recs)])
    month_id = meta_all[:, 1]                                 # cases in the same month are dependent -> block bootstrap
    results = {"posterior_draws": {"J_logscore": args.J, "J_draws": args.J_draws, "SC-SI_checkpoints": KSEL}, **header,
               "n_cases": int(len(meta_all)),
               "shrink_n": {"rule": args.shrink_n, "grid": SHRINK_NS, **{k: [r["shrink_n"][k] for r in recs] for k in SHRINKERS}}}
    var = {n: cat(lambda r: r["var"][n]) for n in NAMES}
    stf = {n: cat(lambda r: r["stein_fwd"][n]) for n in NAMES}

    print("\n=== out-of-sample min-variance portfolio (unconstrained), 21-day realised variance ===")
    results["mv"] = {}
    for n in NAMES:
        vol = math.sqrt(252 * var[n].mean())
        m, lo, hi = bootstrap_ci(np.log(var[n] / var["OAS shrinkage"]), month_id)    # negative = better than OAS
        results["mv"][n] = dict(ann_vol=vol, log_var_ratio_vs_OAS=[m, lo, hi], stein_fwd=float(np.median(stf[n])))
        print(f"{n:24s} ann.vol={vol:6.3f}   mean log(var/var_OAS)={m:+.4f} [{lo:+.4f},{hi:+.4f}]   median fwd Stein={np.median(stf[n]):.3f}")
    Kg, Kp, Kiw = (cat(lambda r: r["K"][k]) for k in ("GD", "post", "postIW"))
    results["K"] = {"GD_mean": float(Kg.mean()), "post_mean": float(Kp.mean()), "postIW_mean": float(Kiw.mean()),
                    "GD_hist": np.bincount(Kg, minlength=mk.d + 1).tolist(), "post_hist": np.bincount(Kp, minlength=mk.d + 1).tolist(),
                    "GD_mean_abs_change": flips(Kg, meta_all, fold_all, args.paths, len(recs)),
                    "post_mean_abs_change": flips(Kp, meta_all, fold_all, args.paths, len(recs))}
    print(f"\nK selected: GD mean={Kg.mean():.2f} (|dK|/month={results['K']['GD_mean_abs_change']:.2f}) ; "
          f"Bayes(SC-SI) mean={Kp.mean():.2f} (|dK|/month={results['K']['post_mean_abs_change']:.2f}) ; Bayes(IW) mean={Kiw.mean():.2f}")

    ls, dls, dts = ({k: cat(lambda r: r[s][k]) for k in SCORED} for s in ("ll", "dl", "dt"))
    print("\n=== predictive log-score of the forward 21-day covariance (vs SCM plug-in) ===")
    results["logscore"] = {}
    for k in ls:
        m, lo, hi = bootstrap_ci(ls[k] - ls["SCM"], month_id)
        results["logscore"][k] = [m, lo, hi]
        print(f"{k:16s} gain vs SCM = {m:+.3f} [{lo:+.3f},{hi:+.3f}]")
    print("\n=== per-day predictive log-score of the forward daily returns (nats/day; gain vs SCM plug-in) ===")
    results["daily_logscore"] = daily_gains(dls, month_id)
    print("\n=== Student-t daily log-score of the forward returns (nats/day), nu per fold " + "/".join(f"{v:g}" for v in NU_HAT) + " ===")
    results["student_t_logscore"] = {"nu_per_fold": NU_HAT, **daily_gains(dts, month_id)}
    print("\n=== calibration of forward directional variances (asset axes + equal weight) ===")
    pit = {k: cat(lambda r: r["pit"][k]) for k in PIT}
    results["coverage"] = {}
    for k, p in pit.items():
        results["coverage"][k] = coverage_from_pit(torch.tensor(p))
        print(f"{k:16s} coverage 50/80/95 = " + "/".join(f"{x:.3f}" for x in results['coverage'][k].values()))
    json.dump(results, open(f"results/{OUT}_results.json", "w"), indent=1, default=float)
    np.savez(f"results/{OUT}_arrays.npz", meta=meta_all, fold=fold_all, Kg=Kg, Kp=Kp, Kiw=Kiw, risk=cat(lambda r: r["risk"]),
             dates=mk.dates.values.astype("datetime64[D]").astype(np.int64),
             **{f"var_{i}": var[n] for i, n in enumerate(NAMES)}, names=np.array(NAMES),
             **{f"path{fi}_{k}": v for fi, r in enumerate(recs) for k, v in r["path"].items()},
             **{"pit_" + k.replace(" ", "_"): v for k, v in pit.items()},          # (n_cases, d+1): asset axes + equal weight
             **{"ll_" + k.replace(" ", "_"): v for k, v in ls.items()},            # per-case forward predictive log-score
             **{"dl_" + k.replace(" ", "_"): v for k, v in dls.items()},           # per-case per-day return log-score
             **{"dt_" + k.replace(" ", "_"): v for k, v in dts.items()},           # same, Student-t predictive
             nu_hat=np.array(NU_HAT),
             **{k: cat(lambda r: r["fac"][k]) for k in FACTORS})


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    dev = torch.device(args.device)
    d, NW, NF = args.d, args.nw, args.nf
    TAG = f"fin_d{d}_nw{NW}_s{args.seed}{args.tag}"                  # checkpoints and validation curves
    OUT = TAG + ("" if args.force_ks is None else "_ks" + "-".join(args.force_ks.split(","))) \
        + {"ks": "", "logscore": "_selLS", "tscore": "_selT"}[args.select]       # result files
    os.makedirs("results", exist_ok=True)
    print(f"device={dev}", flush=True)
    mk = Market(args, dev)

    if args.neff_scale is None:
        print("calibrating N_eff scale on validation fold (train <1985, val 1985-1994) with the IW proxy ...")
        scale, calib_table = calibrate_neff(mk, np.random.default_rng(args.seed + 100))
    else:
        scale, calib_table = args.neff_scale, {}
    N = max(int(round(NW * scale)), d + 2)
    scale_f = scale if args.neff_scale_fwd is None else args.neff_scale_fwd
    NfE = max(int(round(NF * scale_f)), d if args.nfe_min is None else args.nfe_min)
    print(f"N_eff scale = {scale}  ->  N = {N} (window {NW}), N_forward = {NfE};  N/d = {N/d:.1f}")

    years = [int(y) for y in args.folds.split(",")]
    recs, KSEL, NU_HAT = [], [], []
    for fi, y0 in enumerate(years):
        rec, k, nu = run_fold(fi, y0, years[fi + 1] if fi + 1 < len(years) else 2027, mk, N, NfE, TAG, args)
        recs.append(rec); KSEL.append(k); NU_HAT.append(nu)
    if args.diag_ks:
        json.dump({fi: r for fi, r in enumerate(recs) if r is not None}, open(f"results/{TAG}_diag_ks.json", "w"), indent=1)
        print(f"saved results/{TAG}_diag_ks.json")
        return
    header = {"N": N, "scale": scale, "scale_fwd": scale_f, "N_forward": NfE,
              "calib_table": {str(k): v for k, v in calib_table.items()}}
    summary(recs, KSEL, NU_HAT, header, mk, OUT, args)


if __name__ == "__main__":
    main()
