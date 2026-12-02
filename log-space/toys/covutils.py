"""Baselines and metrics shared by the real-data experiments (EEG, finance).

Everything works from (Ce, N) only: the empirical covariance and its (effective) degrees of freedom.
"""
import math
import numpy as np
import torch

from scsi import DT, wishart_channel, safe_eigh, safe_eigvalsh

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
    eigenvector) that dominate the aggregate density fit -- see the iw_ri_d20 checkpoint sweeps. Selecting on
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


# ----------------------------------------------------------------------------------------------- #
# Inverse-Wishart machinery (Bartlett sampler, conjugate posterior, marginal likelihood)
# ----------------------------------------------------------------------------------------------- #
def sample_iw(nu, Psi, size, gen=None):
    """C ~ IW_d(nu, Psi); Psi may be (d,d) or (size,d,d).
    Runs on Psi's device. Randomness is drawn where `gen` lives (same rule as scsi.randn_on): directly on
    Psi's device if gen is on that device type (e.g. a CUDA generator, as fin_exp.py passes), otherwise on
    the CPU and then moved (a CPU generator with a CUDA Psi, as the toys pass -- identical draws as before)."""
    Psi = Psi.to(DT)
    device = Psi.device
    d = Psi.shape[-1]
    rdev = device if (gen is None or gen.device.type == device.type) else torch.device("cpu")
    LB = torch.linalg.cholesky(Psi)
    T = torch.zeros(size, d, d, dtype=DT, device=device)
    for i in range(d):
        T[:, i, i] = torch.sqrt(torch._standard_gamma(torch.full((size,), (nu - i) / 2.0, dtype=DT, device=rdev), generator=gen).to(device) * 2.0)
        for j in range(i):
            T[:, i, j] = torch.randn(size, dtype=DT, device=rdev, generator=gen).to(device)
    LBt = LB.transpose(-1, -2)
    if LBt.dim() == 2:
        LBt = LBt.expand(size, d, d)
    D = torch.linalg.solve_triangular(T, LBt, upper=False)
    return D.transpose(-1, -2) @ D


def log_mvgamma(a, d):
    return d * (d - 1) / 4 * math.log(math.pi) + sum(torch.special.gammaln(torch.as_tensor(a + (1 - i) / 2, dtype=DT))
                                                     for i in range(1, d + 1))


def iw_marginal_logpdf(Ce, N, nu0, Psi0):
    """log p(S=N*Ce) under IW(nu0,Psi0) prior x Wishart channel (matrix-variate beta type II), up to the
    parameter-free Jacobian.  Ce: (M,d,d)."""
    d = Ce.shape[-1]
    S = N * Ce
    ld = lambda A: torch.linalg.slogdet(A)[1]
    return ((N - d - 1) / 2 * ld(S) + nu0 / 2 * ld(Psi0) - (N + nu0) / 2 * ld(Psi0 + S)
            + log_mvgamma((nu0 + N) / 2, d) - log_mvgamma(nu0 / 2, d) - log_mvgamma(N / 2, d))


class IWPrior:
    """Conjugate inverse-Wishart prior fitted to a noisy ensemble by maximising the observed marginal
    likelihood.  Uses only (Ce_1..M, N)."""

    def __init__(self, Ce, N, iters=600, seed=0):
        d = Ce.shape[-1]
        self.N, self.d = N, d
        Ce = Ce.to(DT)
        device = Ce.device                                             # fit (and later sample) on Ce's own device
        m = Ce.mean(0)
        L0 = torch.linalg.cholesky(m * 10.0)
        raw = torch.tensor(L0.cpu().numpy()[np.tril_indices(d)], dtype=DT, device=device).clone().requires_grad_(True)
        a = torch.tensor(math.log(10.0), dtype=DT, device=device, requires_grad=True)   # nu0 = d+1+exp(a) (kappa0)
        tri = torch.tril_indices(d, d, device=device)

        def build(raw, a):
            L = torch.zeros(d, d, dtype=DT, device=device)
            L[tri[0], tri[1]] = raw
            L = L - torch.diag(torch.diag(L)) + torch.diag(torch.exp(torch.log(torch.diag(L).abs() + 1e-12)))
            return L @ L.T + 1e-9 * torch.eye(d, dtype=DT, device=device), d + 1 + torch.exp(a)

        opt = torch.optim.Adam([raw, a], lr=0.05)
        for _ in range(iters):
            Psi0, nu0 = build(raw, a)
            loss = -iw_marginal_logpdf(Ce, N, nu0, Psi0).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            self.Psi0, self.nu0 = build(raw, a)
        self.nu0 = float(self.nu0)
        self.loglik = -float(loss)

    def posterior_params(self, Ce):
        """Posterior parameters"""
        return self.nu0 + self.N, self.Psi0 + self.N * Ce.to(self.Psi0.device)

    def sample_posterior(self, Ce, n_draws, gen=None):
        """Ce: (M,d,d) -> (M,n_draws,d,d)."""
        M = Ce.shape[0]
        n, B = self.posterior_params(Ce.to(DT))
        Bre = B.repeat_interleave(n_draws, dim=0)
        return sample_iw(n, Bre, M * n_draws, gen).reshape(M, n_draws, self.d, self.d)


# ----------------------------------------------------------------------------------------------- #
# point estimators from (Ce, N) only
# ----------------------------------------------------------------------------------------------- #
def oas_shrink(Ce, N):
    """Oracle-approximating shrinkage (Chen et al. 2010): linear shrinkage of Ce toward mu*I using only
    (Ce, N) -- the Gaussian-model analogue of Ledoit-Wolf linear shrinkage.  Ce: (...,d,d)."""
    d = Ce.shape[-1]
    tr = torch.diagonal(Ce, dim1=-2, dim2=-1).sum(-1)
    tr2 = (Ce * Ce).sum((-1, -2))
    num = (1 - 2.0 / d) * tr2 + tr ** 2
    den = (N + 1 - 2.0 / d) * (tr2 - tr ** 2 / d)
    rho = (num / den).clamp(0, 1)
    mu = tr / d
    I = torch.eye(d, dtype=Ce.dtype, device=Ce.device)
    return (1 - rho)[..., None, None] * Ce + (rho * mu)[..., None, None] * I


def nls_shrink(Ce, N):
    """Ledoit-Wolf analytical nonlinear shrinkage (Ledoit & Wolf, Ann. Statist. 48(5), 2020), p < N case.

    Rotation-equivariant: keeps the eigenvectors of Ce and replaces each sample eigenvalue l_i by
        d_i = l_i / [ (pi c l_i f(l_i))^2 + (1 - c - pi c l_i Hf(l_i))^2 ],     c = d / N,
    where f is an Epanechnikov-kernel estimate of the sample spectral density (local bandwidth h*l_j,
    h = N^(-1/3)) and Hf its Hilbert transform (convention H g(x) = (1/pi) PV int g(t)/(t-x) dt).
    Uses only (Ce, N), like OAS; N is the (effective) Wishart degrees of freedom.  Ce: (...,d,d)."""
    d = Ce.shape[-1]
    c = d / float(N)
    if c >= 1.0:
        raise ValueError("analytical NLS implemented for N > d")
    lam, U = torch.linalg.eigh(Ce)                               # ascending
    lam = lam.clamp_min(1e-12 * lam[..., -1:])
    h = float(N) ** (-1.0 / 3.0)
    hj = h * lam.unsqueeze(-2)                                   # (...,1,d): bandwidth of eigenvalue j
    x = (lam.unsqueeze(-1) - lam.unsqueeze(-2)) / hj             # (...,d,d): [i,j] = (l_i - l_j) / (h l_j)
    s5 = math.sqrt(5.0)
    f = ((3.0 / (4.0 * s5)) * (1.0 - x ** 2 / 5.0).clamp_min(0.0) / hj).mean(-1)
    num, den = s5 - x, s5 + x
    logterm = torch.where((num.abs() > 0) & (den.abs() > 0), torch.log((num / den).abs()), torch.zeros_like(x))
    Hk = -3.0 * x / (10.0 * math.pi) + (3.0 / (4.0 * s5 * math.pi)) * (1.0 - x ** 2 / 5.0) * logterm
    Hf = (Hk / hj).mean(-1)
    dt = lam / ((math.pi * c * lam * f) ** 2 + (1.0 - c - math.pi * c * lam * Hf) ** 2)
    return (U * dt.unsqueeze(-2)) @ U.transpose(-1, -2)


def rie_shrink(Ce, N, fallback="null"):
    """Rotationally invariant estimator (RIE) of Bun, Bouchaud & Potters, "Cleaning large correlation matrices: tools
    from random matrix theory", Physics Reports 666 (2017), Algorithm 1 (Sec. 8.1.2): the empirical optimal RIE (6.26)
    with the inverse-Wishart regularization of the small eigenvalues and trace preservation.

    Applied to the sample correlation matrix E of Ce (q = d / N), keeping its eigenvectors; for each eigenvalue l_i,
        z_i = l_i - i / sqrt(d),   g_i = sum_{j != i} 1 / (z_i - l_j) / (d - 1)    (the pole at l_i itself is left out),
        xi_i = l_i / |1 - q + q z_i g_i|^2;
    if l_i < 1, xi_i is multiplied by Gamma_i = (1 + alpha (l_i - 1)) / rie(z_i, q, g_iw(z_i)) when Gamma_i > 1, where
    g_iw is the Stieltjes transform of the sample spectrum of an inverse-Wishart population (kappa calibrated so that its
    lower edge is the smallest sample eigenvalue, alpha = 1 / (1 + 2 q kappa)); the xi are then rescaled to the trace of
    E. The cleaned correlation is mapped back to a covariance with the sample variances of Ce. Uses only (Ce, N), like
    OAS and nls_shrink; N is the (effective) Wishart degrees of freedom. Ce: (...,d,d).
    fallback: when that eigenvalue is not below the Marchenko-Pastur lower edge (1 - sqrt q)^2, kappa <= 0 and Algorithm 1
    does not apply. "null" (default) uses the kappa -> infinity limit, the null (Marchenko-Pastur) correction; "none"
    applies no correction there. "null" is better when N is the true sample size; "none" is better when N understates
    it (e.g. 63 daily returns given N = 19..38), where an eigenvalue above the edge signals N rather than a null case.
    g_iw is Eq. (3.41) of the paper: the square root of its discriminant is kappa sqrt(z - l_+) sqrt(z - l_-); the
    factor kappa is missing from the printed Algorithm 1 (checked numerically against a simulated spectrum).
    (pyRMT's optimalShrinkage differs: its Stieltjes transform omits the matrix inverse and keeps the j = i pole.)"""
    d = Ce.shape[-1]
    q = d / float(N)
    if q >= 1.0:
        raise ValueError("RIE implemented for N > d")
    sd = torch.sqrt(torch.diagonal(Ce, dim1=-2, dim2=-1))
    E = Ce / (sd.unsqueeze(-1) * sd.unsqueeze(-2))                          # sample correlation
    lam, U = torch.linalg.eigh(E)                                            # ascending
    lam = lam.clamp_min(1e-12 * lam[..., -1:])
    c = torch.complex128
    z = lam.to(c) - 1j / math.sqrt(d)                                        # (...,d)
    inv = 1.0 / (z.unsqueeze(-1) - lam.unsqueeze(-2).to(c))                  # [i,j] = 1 / (z_i - l_j)
    inv = inv * (1 - torch.eye(d, dtype=lam.dtype, device=lam.device)).to(c) # j != i
    rie = lambda g: lam / (1 - q + q * z * g).abs() ** 2                     # Re z_i = l_i
    xi = rie(inv.sum(-1) / (d - 1))
    # inverse-Wishart regularization of the small eigenvalues
    l_min = lam[..., :1]
    den = (1 - q - l_min) ** 2 - 4 * q * l_min
    ok = den > 0                                     # l_min below the Marchenko-Pastur lower edge; else (not covered by
    kappa = torch.where(ok, 2 * l_min / den.where(ok, torch.ones_like(den)),        # Algorithm 1) the kappa -> inf limit,
                        torch.full_like(den, 1e8))                                  # i.e. the null (Marchenko-Pastur) case
    alpha = 1 / (1 + 2 * q * kappa)
    root = torch.sqrt((2 * kappa + 1) * (2 * q * kappa + 1))
    l_p, l_m = ((1 + q) * kappa + 1 + root) / kappa, ((1 + q) * kappa + 1 - root) / kappa
    g_iw = (z * (1 + kappa) - kappa * (1 - q) - kappa * torch.sqrt(z - l_p) * torch.sqrt(z - l_m)) / (z * (z + 2 * q * kappa))
    gamma = (1 + alpha * (lam - 1)) / rie(g_iw)
    corr = (gamma > 1) & (lam < 1) if fallback == "null" else ok & (gamma > 1) & (lam < 1)
    xi = torch.where(corr, gamma * xi, xi)
    xi = xi * lam.sum(-1, keepdim=True) / xi.sum(-1, keepdim=True)           # preserve the trace
    C = (U * xi.unsqueeze(-2)) @ U.transpose(-1, -2)
    return C * (sd.unsqueeze(-1) * sd.unsqueeze(-2))

# ----------------------------------------------------------------------------------------------- #
# predictive scoring
# ----------------------------------------------------------------------------------------------- #
def wishart_logscore(Cval, N, C):
    """log p(Cval | C) up to terms not depending on C:  -N/2 [ tr(C^-1 Cval) + log det C ].
    Cval: (M,d,d); C: (M,d,d) or (M,J,d,d) -> (M,) or (M,J)."""
    if C.dim() == 3:
        return -N / 2 * (torch.einsum("mij,mji->m", torch.linalg.inv(C), Cval) + torch.linalg.slogdet(C)[1])
    Ci = torch.linalg.inv(C)
    return -N / 2 * (torch.einsum("mjab,mba->mj", Ci, Cval) + torch.linalg.slogdet(C)[1])


def posterior_predictive_logscore(Cval, N, Cs):
    """log (1/J) sum_j p(Cval | C_j)  for posterior draws Cs (M,J,d,d)."""
    s = wishart_logscore(Cval, N, Cs)
    return torch.logsumexp(s, dim=1) - math.log(s.shape[1])


def daily_return_logscore(Rf, Cs, chunk=64):
    """Per-day posterior-predictive log-score of the forward daily return vectors -- a genuine Lebesgue log-density
    of observed data, with no effective-dof knob and no Wishart channel:
        (1/T) sum_t log (1/J) sum_j N(r_t ; 0, C_j)
    (each day scored under the full predictive mixture, so drift of C within the window is absorbed by the
    posterior spread; days are not treated as jointly iid given one C).
    Rf: (M,T,d) returns; Cs: (M,J,d,d) posterior draws (a plug-in is J=1).  Returns (M,) nats per day."""
    M, J, d, _ = Cs.shape
    out = []
    for i in range(0, M, chunk):
        C, r = Cs[i:i + chunk], Rf[i:i + chunk]
        L = torch.linalg.cholesky(C)                                            # (m,J,d,d)
        z = torch.linalg.solve_triangular(L, r.unsqueeze(1).expand(-1, J, -1, -1).transpose(-1, -2), upper=False)
        maha = (z ** 2).sum(-2)                                                 # (m,J,T)
        logdet = 2 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)     # (m,J)
        lp = -0.5 * (maha + logdet.unsqueeze(-1) + d * math.log(2 * math.pi))
        out.append((torch.logsumexp(lp, 1) - math.log(J)).mean(-1))
    return torch.cat(out)


def daily_t_logscore(Rf, Cs, nu, chunk=64):
    """Per-day posterior-predictive log-score of the forward daily returns under a multivariate Student-t whose
    COVARIANCE is C_j (scale Sigma_j = (nu-2)/nu * C_j, nu > 2): the heavy-tailed counterpart of daily_return_logscore,
        (1/T) sum_t log (1/J) sum_j t_nu(r_t ; 0, Sigma_j).
    Rf: (M,T,d) returns; Cs: (M,J,d,d) draws (a plug-in is J=1); nu: float.  Returns (M,) nats per day."""
    M, J, d, _ = Cs.shape
    sc = (nu - 2.0) / nu
    const = math.lgamma((nu + d) / 2) - math.lgamma(nu / 2) - 0.5 * d * math.log(nu * math.pi) - 0.5 * d * math.log(sc)
    out = []
    for i in range(0, M, chunk):
        C, r = Cs[i:i + chunk], Rf[i:i + chunk]
        L = torch.linalg.cholesky(C)                                            # Sigma = sc * C: handled through const and maha / sc
        z = torch.linalg.solve_triangular(L, r.unsqueeze(1).expand(-1, J, -1, -1).transpose(-1, -2), upper=False)
        maha = (z ** 2).sum(-2) / sc                                            # r^T Sigma^-1 r, (m,J,T)
        logdet = 2 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)     # log det C, (m,J)
        lp = const - 0.5 * logdet.unsqueeze(-1) - 0.5 * (nu + d) * torch.log1p(maha / nu)
        out.append((torch.logsumexp(lp, 1) - math.log(J)).mean(-1))
    return torch.cat(out)


def directional_pit(Cval, N, C_draws, dirs, gen=None):
    """PIT of observed v^T Cval v under the predictive law (draw C, then Wishart(N) noise).
    Cval: (M, d, d). A batch of empirical covariance matrices
    C_draws: (M,J,d,d) Posterior draws or single-sample estimator. (a plug-in estimate is J=1 repeated). 
    dirs: (K,d) fixed directions or (M,K,d).
    Returns pit (M,K), predictive samples of v^T Ce v as (M,K,J)."""
    #Get shape of draws
    M, J, d, _ = C_draws.shape
    #Corrupt matrix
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

# ----------------------------------------------------------------------------------------------- #
# Riemannian geometry
# ----------------------------------------------------------------------------------------------- #
def airm_distance(A, B):
    """Affine-invariant Riemannian distance sqrt(sum log^2 eig(A^-1 B)); batched."""
    L = torch.linalg.cholesky(A)
    Li = torch.linalg.inv(L)
    M = Li @ B @ Li.transpose(-1, -2)
    w = torch.linalg.eigvalsh((M + M.transpose(-1, -2)) / 2)
    return torch.sqrt((torch.log(w.clamp_min(1e-300)) ** 2).sum(-1))


def tangent_features(C, Cref_isqrt, svec):
    """Tangent-space (log-Euclidean at Cref) features svec(log(Cref^-1/2 C Cref^-1/2))."""
    from scsi import Sym
    M = Cref_isqrt @ C @ Cref_isqrt
    M = (M + M.transpose(-1, -2)) / 2
    return svec.svec(Sym.logm(M))


def inv_sqrt(C):
    """Inverse square-root of C"""
    w, V = torch.linalg.eigh(C)
    return (V * (w ** -0.5).unsqueeze(-2)) @ V.transpose(-1, -2)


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
