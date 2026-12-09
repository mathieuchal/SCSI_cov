"""Baselines of SC-SI, from (Ce, N) only (the empirical covariance and its degrees of freedom):
  the inverse-Wishart prior: sample_iw (Bartlett sampler), its marginal likelihood (iw_marginal_logpdf) and IWPrior,
      the conjugate prior fitted by maximum likelihood on an ensemble of Ce (IW-ML), with its exact posterior
  point estimators: oas_shrink (linear shrinkage), nls_shrink (Ledoit-Wolf analytical nonlinear shrinkage),
      rie_shrink (Bun-Bouchaud-Potters rotationally invariant estimator)
"""
import math
import numpy as np
import torch

from .linalg import DT


# ----------------------------------------------------------------------------------------------- #
# inverse-Wishart prior (Bartlett sampler, marginal likelihood, conjugate posterior)
# ----------------------------------------------------------------------------------------------- #
def sample_iw(nu, Psi, size, gen=None):
    """C ~ IW_d(nu, Psi); Psi may be (d,d) or (size,d,d).
    Runs on Psi's device; the randomness is drawn where gen lives, then moved (as linalg.draw_on)."""
    Psi = Psi.to(DT)
    device = Psi.device
    d = Psi.shape[-1]
    rdev = gen.device if gen is not None else device                    # draw where gen lives (as draw_on)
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
