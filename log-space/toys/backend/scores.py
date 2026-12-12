"""Scores of a predictive law given posterior draws, from observed data only (no latent C):
  log-scores: wishart_logscore (one C), posterior_predictive_logscore (a posterior mixture, the toys and finance),
      posterior_predictive_logscore_mc (the same with extra draws made in batches, EEG), daily_logscore (finance: Gaussian or Student-t daily returns)
  calibration: directional_pit and functional_pit (PIT of a quadratic form or a functional through the Wishart
      channel), worst_case_pit_ks (the worst PIT-KS over a set of functionals), coverage_from_pit
  bootstrap_ci: group-level bootstrap confidence interval
"""
import math
import numpy as np
import torch

from .linalg import DT, wishart_channel, safe_eigvalsh


# ----------------------------------------------------------------------------------------------- #
# log-scores
# ----------------------------------------------------------------------------------------------- #
def wishart_logscore(Cval, N, C):
    """log p(Cval | C) up to terms not depending on C:  -N/2 [ tr(C^-1 Cval) + log det C ].
    Cval: (M,d,d); C: (M,d,d) or (M,J,d,d) -> (M,) or (M,J)."""
    if C.dim() == 3:
        return -N / 2 * (torch.einsum("mij,mji->m", torch.linalg.inv(C), Cval) + torch.linalg.slogdet(C)[1])
    Ci = torch.linalg.inv(C)
    return -N / 2 * (torch.einsum("mjab,mba->mj", Ci, Cval) + torch.linalg.slogdet(C)[1])


def posterior_predictive_logscore(Cval, N, Cs, chunk=None, with_ess=False):
    """log (1/J) sum_j p(Cval | C_j) for posterior draws Cs (M,J,d,d) -> (M,). chunk: draws scored per block (each
    block moved to Cval's device), for large J. with_ess: also the importance ESS of the weights p(Cval | C_j)."""
    J = Cs.shape[1]
    if chunk is None:
        s = wishart_logscore(Cval, N, Cs)
    else:
        s=[]
        for j in range(0, J, chunk):
            s.append(wishart_logscore(Cval, N, Cs[:, j:j+chunk].to(Cval.device, DT)))
        s=torch.cat(s, dim=1)
    lse = torch.logsumexp(s, dim=1)
    if with_ess:
        return lse - math.log(J), torch.exp(2 * lse - torch.logsumexp(2 * s, dim=1))
    return lse - math.log(J)


def posterior_predictive_logscore_mc(Cval, N, Cs, sampler, Ccal, J_total, batch=1024, gen=None):
    """log (1/J_total) sum_j p(Cval | C_j) where the first draws are Cs (M,J0,d,d) and the J_total - J0 others come from
    sampler(Ccal, b, gen=gen) in batches of `batch` (accumulated with logsumexp, so the draws are never all in memory).
    The Monte-Carlo log of a mean is biased downward at small J; this lets the log-score use many more draws than the
    other statistics, which keep using Cs."""
    lse = torch.logsumexp(wishart_logscore(Cval, N, Cs), dim=1); done = Cs.shape[1]
    while done < J_total:
        b = min(batch, J_total - done)
        lse = torch.logaddexp(lse, torch.logsumexp(wishart_logscore(Cval, N, sampler(Ccal, b, gen=gen)), dim=1)); done += b
    return lse - math.log(J_total)


def daily_logscore(Rf, Cs, nu=None, chunk=64):
    """Per-day posterior-predictive log-score of the forward daily return vectors -- a Lebesgue log-density of
    observed data, with no effective-dof knob and no Wishart channel:
        (1/T) sum_t log (1/J) sum_j f(r_t ; C_j),
    f the Gaussian N(0, C_j) (nu None) or the multivariate Student-t with COVARIANCE C_j (scale (nu-2)/nu C_j, nu > 2).
    Each day is scored under the full predictive mixture, so drift of C within the window is absorbed by the
    posterior spread. Rf: (M,T,d) returns; Cs: (M,J,d,d) posterior draws (a plug-in is J=1). Returns (M,) nats per day."""
    M, J, d, _ = Cs.shape
    if nu is not None:
        sc = (nu - 2.0) / nu
        const = math.lgamma((nu + d) / 2) - math.lgamma(nu / 2) - 0.5 * d * math.log(nu * math.pi) - 0.5 * d * math.log(sc)
    out = []
    for i in range(0, M, chunk):
        C, r = Cs[i:i + chunk], Rf[i:i + chunk]
        L = torch.linalg.cholesky(C)                                            # (m,J,d,d)
        z = torch.linalg.solve_triangular(L, r.unsqueeze(1).expand(-1, J, -1, -1).transpose(-1, -2), upper=False)
        logdet = 2 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)     # log det C, (m,J)
        if nu is None:
            maha = (z ** 2).sum(-2)                                             # r^T C^-1 r, (m,J,T)
            lp = -0.5 * (maha + logdet.unsqueeze(-1) + d * math.log(2 * math.pi))
        else:
            maha = (z ** 2).sum(-2) / sc                                        # r^T Sigma^-1 r, Sigma = sc C
            lp = const - 0.5 * logdet.unsqueeze(-1) - 0.5 * (nu + d) * torch.log1p(maha / nu)
        out.append((torch.logsumexp(lp, 1) - math.log(J)).mean(-1))
    return torch.cat(out)


# ----------------------------------------------------------------------------------------------- #
# calibration
# ----------------------------------------------------------------------------------------------- #
def directional_pit(Cval, N, C_draws, dirs, gen=None):
    """PIT of observed v^T Cval v under the predictive law (draw C, then Wishart(N) noise).
    Cval: (M, d, d). A batch of empirical covariance matrices
    C_draws: (M,J,d,d) Posterior draws or single-sample estimator. (a plug-in estimate is J=1 repeated). 
    dirs: (K,d) fixed directions or (M,K,d).
    Returns pit (M,K), predictive samples of v^T Ce v as (M,K,J)."""
    #Get shape of draws
    M, J, d, _ = C_draws.shape
    #Corrupt C_draw posterior observation matrix
    Ce_pred = wishart_channel(C_draws.reshape(M * J, d, d), N, gen).reshape(M, J, d, d)
    #Batchify first axis
    if dirs.dim() == 2:
        dirs = dirs.unsqueeze(0).expand(M, -1, -1)
    # observed v^T Cval v
    obs = torch.einsum("mkd,mde,mke->mk", dirs, Cval, dirs)
    # predictive v^T Ce v, Ce ~ Wishart(N, C_j)
    pred = torch.einsum("mkd,mjde,mke->mkj", dirs, Ce_pred, dirs)

    pit = (pred < obs.unsqueeze(-1)).to(DT).mean(-1) + 0.5 * (pred == obs.unsqueeze(-1)).to(DT).mean(-1)
    return pit, pred, obs


def functional_pit(Cval, N, C_draws, stat_fn, gen=None):
    """PIT of an observed scalar functional stat_fn(Cval) under the posterior predictive law (draw C from the
    posterior, then push through the known Wishart(N) channel) -- the eigenvalue-functional analogue of
    directional_pit (which is for a fixed direction's quadratic form).  Ground-truth free: uses only Cval, N,
    and posterior draws, exactly like directional_pit / posterior_predictive_logscore.

    C_draws: (M,J,d,d) posterior draws conditioned on a companion observation (e.g. Ce_cal) sharing Cval's
    latent covariance.  stat_fn: (...,d,d) -> (...), a functional of a covariance's own eigenvalues/entries
    (e.g. logdet, log condition number, top-eigenvalue share, corr01) -- must NOT depend on an external
    reference direction (use directional_pit for that).  Returns pit (M,), obs (M,), pred (M,J)."""
    M, J, d, _ = C_draws.shape
    Ce_pred = wishart_channel(C_draws.reshape(M * J, d, d), N, gen).reshape(M, J, d, d)
    obs = stat_fn(Cval)
    pred = stat_fn(Ce_pred.reshape(M * J, d, d)).reshape(M, J)
    pit = (pred < obs.unsqueeze(-1)).to(DT).mean(-1) + 0.5 * (pred == obs.unsqueeze(-1)).to(DT).mean(-1)
    return pit, obs, pred


def ks_unif(u):
    """Two-sided KS statistic of a sample against Uniform(0,1)."""
    u = np.sort(np.asarray(u).ravel())
    n = len(u)
    return float(np.max(np.maximum(np.abs(u - np.arange(1, n + 1) / n), np.abs(u - np.arange(0, n) / n))))


def _f_logdet(Ce):
    return torch.linalg.slogdet(Ce)[1]


def _f_logcond(Ce):
    w = safe_eigvalsh(Ce)
    return torch.log(w[..., -1] / w[..., 0].clamp_min(1e-300))


def _f_top_share(Ce):
    w = safe_eigvalsh(Ce)
    return w[..., -1] / w.sum(-1)


def _f_corr01(Ce):
    return Ce[..., 0, 1] / torch.sqrt(Ce[..., 0, 0] * Ce[..., 1, 1])

_WC_FUNCS = {"logdet": _f_logdet, "logcond": _f_logcond, "top_share": _f_top_share, "corr01": _f_corr01}


def worst_case_pit_ks(Ce_val, N, Cs, Ce_cal, gen=None):
    """Ground-truth-free model-selection score: worst (max) PIT-KS-vs-uniform over a small set of
    scalar/directional functionals (logdet, log condition number, top-eigenvalue share, corr01, and
    directional variance along Ce_cal's own top/bottom eigenvectors), each checked via a posterior predictive
    check against the real held-out Ce_val (push posterior draws Cs, conditioned on the companion observation
    Ce_cal, through the known Wishart(N) channel). Uses only (Ce_cal, Ce_val, N) -- no latent C, no exact
    reference posterior -- so it transfers directly to real data, unlike the toys' exact/HMC evaluation.

    Motivation: the aggregate posterior-predictive log-score (posterior_predictive_logscore) can keep
    improving well past the point where individual statistics like log condition number or top-eigenvalue
    share start degrading, trading them off against others (e.g. directional variance along the bottom
    eigenvector) that dominate the aggregate density fit (seen in checkpoint sweeps of larger-d IW toys). Selecting on
    the worst tracked functional instead avoids being blind to that trade-off.

    Cs: (M,J,d,d) posterior draws conditioned on Ce_cal. Returns (worst_ks, {name: ks}). Lower is better.

    N < d (the forward channel is under the ambient dimension, e.g. finance's deflated N_eff) makes every
    Wishart(N,.) draw almost surely rank-deficient, so logdet/logcond are -inf/+inf for every simulated draw
    regardless of the model -- their PIT collapses to a constant (KS=1 identically), which would make the
    worst-case criterion uninformative rather than actually reflecting calibration. Both are dropped from the
    functional set in that regime; top_share/corr01/ldv_top/ldv_bot don't need full rank and stay."""
    d = Ce_val.shape[-1]
    funcs = _WC_FUNCS if N >= d else {k: v for k, v in _WC_FUNCS.items() if k not in ("logdet", "logcond")}
    ks = {name: ks_unif(functional_pit(Ce_val, N, Cs, fn, gen=gen)[0].cpu().numpy()) for name, fn in funcs.items()}
    _, V_cal = torch.linalg.eigh(Ce_cal)
    v_top, v_bot = V_cal[..., -1].unsqueeze(1), V_cal[..., 0].unsqueeze(1)
    ks["ldv_top"] = ks_unif(directional_pit(Ce_val, N, Cs, v_top, gen=gen)[0].squeeze(-1).cpu().numpy())
    ks["ldv_bot"] = ks_unif(directional_pit(Ce_val, N, Cs, v_bot, gen=gen)[0].squeeze(-1).cpu().numpy())
    return max(ks.values()), ks


def coverage_from_pit(pit, levels=(0.5, 0.8, 0.95)):
    """
    Args:
        pit (Tensor). PIT values
        levels (tuple). Coverage levels 
    """
    out = {}
    for lv in levels:
        lo, hi = (1 - lv) / 2, 1 - (1 - lv) / 2
        out[lv] = float(((pit > lo) & (pit < hi)).to(DT).mean())
    return out


def bootstrap_ci(x, groups, n_boot=1000, seed=0, agg=np.mean):
    """Group-level bootstrap (resample groups = subjects) of a per-case statistic x."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x); groups = np.asarray(groups)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    stats_ = []
    for _ in range(n_boot):
        gs = rng.choice(ug, len(ug), replace=True)
        stats_.append(agg(np.concatenate([x[idx[g]] for g in gs])))
    return float(agg(x)), float(np.percentile(stats_, 2.5)), float(np.percentile(stats_, 97.5))
