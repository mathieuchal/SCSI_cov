"""Self-consistent stochastic interpolants for covariance posterior learning.

Implements Algorithm 1 of "Self-Consistent Stochastic Interpolants for Covariance
Prior and Posterior Learning":

  * Wishart channel simulator           C'_e = (1/N) C^{1/2} Z Z^T C^{1/2}          (eq. 2)
  * coordinates (SCSIConfig.encoding, a "chart" class):
      log       Sym   Y = svec(log C)                                    (Sec. 3.1, default)
      chol      Chol  Y = lower-triangular Cholesky factor of C          (Ye: svec of Ce's lower triangle)
      spectral  Spec  Y = log-eigenvalues of C, for rotationally invariant priors only (the eigenvectors of a
                      draw are sampled at the end, given Ce, by an MCMC on the orthogonal group)
  * interpolant and sampler (SCSIConfig.sampler, class Sampler):
      sde   conditional Brownian interpolant  I_t = (1-t) Y'_e + t Y + sigma (1-t) W_t     (eq. 5)
                                              R_t = Y - Y'_e - sigma W_t
            Follmer sampler                   dY = [(1+t) b(Y,t,Ye) - Y + Ye] dt
                                                   + sigma sqrt(1-t^2) dB                  (eq. 7, default)
      ode   straight line from an independent base ~ N(0, ref_sd^2 I): I_t = (1-t) base + t Y, R = Y - base,
            integrated by dY = b(Y,t,Ye) dt from Y(0) = base (Euler or Ralston)
  * self-consistent EM loop             reconstruct -> re-corrupt -> refit           (Alg. 1)

Everything is batched torch; the interpolant lives in raw chart coordinates, the network
only sees standardised copies of them (model.py: residual or standardized head).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from .model import Drift, make_drift

torch.set_default_dtype(torch.float32)
DT = torch.float64  # dtype for matrix functions / simulation

def safe_eigh(C: torch.Tensor, chunk: int = 8192):
    """torch.linalg.eigh, chunked over the batch.

    cuSOLVER's batched symmetric eigensolver has an internal batch-size ceiling well below what plain
    CPU LAPACK (called in a loop under the hood) tolerates -- e.g. a batch of 200,000 8x8 matrices
    (SCSIConfig.pool_init) raises CUSOLVER_STATUS_INVALID_VALUE from cusolverDnXsyevBatched on an A100,
    while 8192 succeeds. Chunking is applied on every device (harmless on CPU) so the code path is the
    same regardless of where it runs. Handles arbitrary leading batch dims, as torch.linalg.eigh does."""
    lead = C.shape[:-2]
    n = int(torch.tensor(lead).prod()) if lead else 1
    if n <= chunk:
        return torch.linalg.eigh(C)
    flat = C.reshape(n, *C.shape[-2:])
    ws, Vs = [], []
    for s in range(0, n, chunk):
        w, V = torch.linalg.eigh(flat[s:s + chunk])
        ws.append(w); Vs.append(V)
    d = C.shape[-1]
    return torch.cat(ws).reshape(*lead, d), torch.cat(Vs).reshape(*lead, d, d)


def safe_eigvalsh(C: torch.Tensor, chunk: int = 8192):
    """torch.linalg.eigvalsh, chunked the same way as safe_eigh (eigenvalues only, cheaper when the
    eigenvectors aren't needed -- e.g. scoring a (M,J,d,d) block of posterior draws)."""
    lead = C.shape[:-2]
    n = int(torch.tensor(lead).prod()) if lead else 1
    if n <= chunk:
        return torch.linalg.eigvalsh(C)
    flat = C.reshape(n, *C.shape[-2:])
    ws = [torch.linalg.eigvalsh(flat[s:s + chunk]) for s in range(0, n, chunk)]
    return torch.cat(ws).reshape(*lead, C.shape[-1])


# --------------------------------------------------------------------------- #
# matrix utilities
# --------------------------------------------------------------------------- #
class Sym:
    """svec / logm helpers for a fixed dimension d."""

    def __init__(self, d: int, device=None):
        #Data dimension
        self.d = d
        #
        self.p = d * (d + 1) // 2
        device = torch.device(device) if device is not None else torch.device("cpu")
        self.device = device
        iu = torch.triu_indices(d, d, device=device)
        self.i0, self.i1 = iu[0], iu[1]
        self.scale = torch.where(self.i0 == self.i1, 1.0, math.sqrt(2.0)).to(DT).to(device)

    def svec(self, A: torch.Tensor) -> torch.Tensor:
        return A[..., self.i0, self.i1] * self.scale.to(A.dtype)

    def svec_inv(self, y: torch.Tensor) -> torch.Tensor:
        y = y / self.scale.to(y.dtype)
        A = torch.zeros(*y.shape[:-1], self.d, self.d, dtype=y.dtype, device=y.device)
        A[..., self.i0, self.i1] = y
        A[..., self.i1, self.i0] = y
        return A

    @staticmethod
    def logm(C: torch.Tensor) -> torch.Tensor:
        """Matrix logarithm"""
        w, V = torch.linalg.eigh(C)
        return (V * torch.log(w.clamp_min(1e-300)).unsqueeze(-2)) @ V.transpose(-1, -2)

    @staticmethod
    def expm(S: torch.Tensor) -> torch.Tensor:
        """Matrix exponential"""
        w, V = torch.linalg.eigh(S)
        return (V * torch.exp(w).unsqueeze(-2)) @ V.transpose(-1, -2)

    def encode(self, C: torch.Tensor, eps0: float = 0.0) -> torch.Tensor:
        """Phi(C) = svec(log(C + eps0 I)); eps0 > 0 only needed when N < d."""
        C = C.to(DT)
        if eps0 > 0:
            C = C + eps0 * torch.eye(self.d, dtype=DT, device=C.device)
        return self.svec(self.logm(C))

    def decode(self, Y: torch.Tensor) -> torch.Tensor:
        return self.expm(self.svec_inv(Y.to(DT)))

    # ---- common chart interface (Sym, Chol, Spec), used by SCSI ---- #
    def condition(self, Ce: torch.Tensor, eps0: float = 0.0) -> torch.Tensor:
        """observation Ce -> the network's conditioning input Ye"""
        return self.encode(Ce, eps0)

    def corrupt(self, C: torch.Tensor, N: int, gen=None) -> torch.Tensor:
        """clean state (here C) -> observation through the Wishart channel"""
        return wishart_channel(C, N, gen)

    def pool(self, Y: torch.Tensor):
        """draws Y of the initial prior -> training targets (Y, clean state)"""
        return Y, self.decode(Y)

    def bank(self, Y: torch.Tensor):
        """posterior draws Y -> training targets (Y, clean state); Y re-encoded from its matrix"""
        C = self.decode(Y)
        return self.encode(C), C

    def to_matrix(self, Y: torch.Tensor, Ce=None, n_draws=1, gen=None) -> torch.Tensor:
        """posterior draws Y -> matrices C"""
        return self.decode(Y)


def _safe_cholesky(C: torch.Tensor) -> torch.Tensor:
    """Cholesky with a numerical safety net: C is mathematically guaranteed PD here (it always comes from
    Sym.expm, a sum of positive eigenvalue outer products), but the SDE sampler's unclamped Brownian steps
    can occasionally push a reconstructed coordinate to an extreme value; expm's eigh-based reconstruction
    then suffers floating-point cancellation across widely-spread eigenvalues, and the result can come out
    numerically (not mathematically) non-PD. Symmetrizing first (cheap) fixes the common roundoff case;
    the eigh-based floor-and-rebuild fallback (expensive, only hit on actual Cholesky failure) handles the
    rare case where that isn't enough -- it doesn't change the model, it just repairs a construction that
    was always supposed to be exactly PD."""
    C = 0.5 * (C + C.transpose(-1, -2))
    try:
        return torch.linalg.cholesky(C)
    except torch._C._LinAlgError:
        w, V = torch.linalg.eigh(C)
        w = w.clamp_min(1e-9 * w.abs().amax(-1, keepdim=True).clamp_min(1e-9))
        C = (V * w.unsqueeze(-2)) @ V.transpose(-1, -2)
        C = 0.5 * (C + C.transpose(-1, -2))
        return torch.linalg.cholesky(C)


def randn_on(shape, gen: torch.Generator | None, device, dtype=DT) -> torch.Tensor:
    """Gaussian draw on `device`. If `gen` lives on that same device type the draw happens there directly (no host
    RNG, no host->device copy -- the hot path inside SCSI's loops, which use the device generator self.dgen);
    otherwise (a CPU generator with a CUDA target, e.g. toy_train's data stream) draw on the CPU and move."""
    device = torch.device(device)
    if gen is None or gen.device.type == device.type:
        return torch.randn(*shape, dtype=dtype, generator=gen, device=device)
    return torch.randn(*shape, dtype=dtype, generator=gen).to(device)


def rand_on(shape, gen: torch.Generator | None, device, dtype=DT) -> torch.Tensor:
    """Uniform draw on `device`, as randn_on."""
    device = torch.device(device)
    if gen is None or gen.device.type == device.type:
        return torch.rand(*shape, dtype=dtype, generator=gen, device=device)
    return torch.rand(*shape, dtype=dtype, generator=gen).to(device)


def empirical_cov(X: torch.Tensor) -> torch.Tensor:
    """X: (..., d, N) raw samples -> (1/N) X X^T (zero-mean convention of eq. 1)."""
    X = X.to(DT)
    return X @ X.transpose(-1, -2) / X.shape[-1]


def wishart_channel(C: torch.Tensor, N: int, gen: torch.Generator | None = None) -> torch.Tensor:
    """Ce = (1/N) L Z Z^T L^T with C = L L^T  ~  K_N(. | C)."""
    d = C.shape[-1]
    C = C.to(DT)
    L = _safe_cholesky(C)
    Z = randn_on((*C.shape[:-2], d, N), gen, C.device)
    return empirical_cov(L @ Z)


class Chol:
    """Cholesky chart for a fixed dimension d: Y = lower-triangular factor Sigma of C (C = Sigma Sigma^T), flattened.
    The observation is never decomposed: the network's conditioning input Ye is svec of Ce's lower triangle. The
    clean state is the factor itself, so the channel needs no further Cholesky (Ce = (1/N) Sigma Z Z^T Sigma^T).
    Sigma is defined up to column sign flips; canonicalize() makes its diagonal positive."""

    def __init__(self, d: int, device=None):
        self.d = d
        self.p = d * (d + 1) // 2
        device = torch.device(device) if device is not None else torch.device("cpu")
        self.device = device
        il = torch.tril_indices(d, d, device=device)
        self.i0, self.i1 = il[0], il[1]
        self.scale = torch.where(self.i0 == self.i1, 1.0, math.sqrt(2.0)).to(DT).to(device)

    def flatten(self, Sigma: torch.Tensor) -> torch.Tensor:
        return Sigma[..., self.i0, self.i1]

    def unflatten(self, y: torch.Tensor) -> torch.Tensor:
        Sigma = torch.zeros(*y.shape[:-1], self.d, self.d, dtype=y.dtype, device=y.device)
        Sigma[..., self.i0, self.i1] = y
        return Sigma

    @staticmethod
    def canonicalize(Sigma: torch.Tensor) -> torch.Tensor:
        """flip the columns of Sigma with a negative diagonal entry (C unchanged)"""
        sign = torch.where(torch.diagonal(Sigma, dim1=-2, dim2=-1) < 0, -1.0, 1.0).to(Sigma.dtype)
        return Sigma * sign.unsqueeze(-2)

    def encode(self, C: torch.Tensor, eps0: float = 0.0) -> torch.Tensor:
        C = C.to(DT)
        if eps0 > 0:
            C = C + eps0 * torch.eye(self.d, dtype=DT, device=C.device)
        return self.flatten(torch.linalg.cholesky(C))

    def decode(self, Y: torch.Tensor) -> torch.Tensor:
        Sigma = self.unflatten(Y.to(DT))
        return Sigma @ Sigma.transpose(-1, -2)

    def condition(self, Ce: torch.Tensor, eps0: float = 0.0) -> torch.Tensor:
        Ce = Ce.to(DT)
        if eps0 > 0:
            Ce = Ce + eps0 * torch.eye(self.d, dtype=DT, device=Ce.device)
        return Ce[..., self.i0, self.i1] * self.scale

    def corrupt(self, Sigma: torch.Tensor, N: int, gen=None) -> torch.Tensor:
        Sigma = Sigma.to(DT)
        Z = randn_on((*Sigma.shape[:-2], self.d, N), gen, Sigma.device)
        return empirical_cov(Sigma @ Z)

    def pool(self, Y: torch.Tensor):
        Sigma = self.canonicalize(self.unflatten(Y.to(DT)))
        return self.flatten(Sigma), Sigma

    bank = pool

    def to_matrix(self, Y: torch.Tensor, Ce=None, n_draws=1, gen=None) -> torch.Tensor:
        return self.decode(Y)


class Spec:
    """Spectral chart for a fixed dimension d, valid only for a rotationally invariant prior (law(C) = law(R C R^T)
    for every orthogonal R): Y = log-eigenvalues of C (p = d), Ye = log-eigenvalues of Ce. The eigenvalues of Ce
    given C depend only on the eigenvalues of C, so the EM loop never needs a matrix: the clean state is the
    eigenvalue vector lam, corrupted by simulating Ce from diag(lam). A matrix is built only for the final draws
    (to_matrix): C = V_Ce R diag(lam) R^T V_Ce^T, with the relative orientation R drawn, given (lam, eigenvalues of
    Ce), by a Metropolis-Hastings chain on O(d) (sample_orientation)."""

    def __init__(self, d: int, N: int, orient_steps: int = 30000, orient_step_size: float = 0.2, device=None):
        self.d = d
        self.p = d
        self.N, self.orient_steps, self.orient_step_size = N, orient_steps, orient_step_size
        self.device = torch.device(device) if device is not None else torch.device("cpu")

    def encode(self, C: torch.Tensor, eps0: float = 0.0) -> torch.Tensor:
        C = C.to(DT)
        if eps0 > 0:
            C = C + eps0 * torch.eye(self.d, dtype=DT, device=C.device)
        return torch.log(torch.linalg.eigvalsh(C).clamp_min(1e-10))

    def condition(self, obs: torch.Tensor, eps0: float = 0.0) -> torch.Tensor:
        """obs: a matrix Ce (..., d, d) or its eigenvalues (..., d)"""
        if obs.dim() >= 2 and obs.shape[-2:] == (self.d, self.d):
            return self.encode(obs, eps0)
        return torch.log((obs.to(DT) + eps0).clamp_min(1e-10))

    def corrupt(self, lam: torch.Tensor, N: int, gen=None) -> torch.Tensor:
        """eigenvalues lam (..., d) -> eigenvalues of Ce = (1/N) X X^T, X with iid N(0, diag(lam)) columns"""
        lam = lam.to(DT).clamp_min(1e-10)
        X = randn_on((*lam.shape[:-1], self.d, N), gen, lam.device) * lam.sqrt().unsqueeze(-1)
        return torch.linalg.eigvalsh(empirical_cov(X))

    def pool(self, Y: torch.Tensor):
        lam = torch.exp(Y.to(DT)).clamp_min(1e-10)
        return torch.log(lam), lam

    bank = pool

    def to_matrix(self, Y: torch.Tensor, Ce: torch.Tensor, n_draws: int = 1, gen=None) -> torch.Tensor:
        """Y (M*n_draws, d) log-eigenvalue draws, Ce (M, d, d) their observations -> (M*n_draws, d, d)"""
        lam = torch.exp(Y.to(DT))
        lam_e, V = torch.linalg.eigh(Ce.to(DT).to(Y.device))                # ascending, as Y's coordinates
        lam_e, V = lam_e.repeat_interleave(n_draws, 0), V.repeat_interleave(n_draws, 0)
        R = sample_orientation(lam, lam_e, self.N, self.orient_steps, self.orient_step_size, gen)
        Vc = V @ R
        return (Vc * lam.unsqueeze(-2)) @ Vc.transpose(-1, -2)


def sample_orientation(lam: torch.Tensor, lam_e: torch.Tensor, N: int, n_steps: int, step_size: float, gen=None):
    """Relative orientation R in O(d) between the eigenbases of C and Ce, given their eigenvalues lam and lam_e
    (B, d): Metropolis-Hastings with Givens-rotation proposals (Haar-symmetric), from R = I, targeting
    p(R) ~ exp(-E(R)), E(R) = N/2 tr(diag(1/lam) R^T diag(lam_e) R) = N/2 sum_i lam_e_i sum_k R_ik^2 / lam_k (the
    Wishart likelihood tr(C^-1 Ce) term; the prior is rotationally invariant). A proposal rotates rows i and j of R
    by an angle theta ~ N(0, step_size^2) (the pair (i, j) is the same for the whole batch at a given step), so only
    the terms of rows i and j enter the energy difference. Returns the last state of each chain, (B, d, d)."""
    B, d = lam.shape
    dev = lam.device
    w, lam_e = 0.5 * N / lam.to(DT), lam_e.to(DT)                        # E(R) = sum_i lam_e_i sum_k R_ik^2 w_k
    R = torch.eye(d, dtype=DT, device=dev).unsqueeze(1).expand(d, B, d).clone()   # (d, B, d): row i of R is R[i]
    pi = torch.randint(0, d, (n_steps,), generator=gen, device=gen.device if gen is not None else dev)
    pj = torch.randint(0, d - 1, (n_steps,), generator=gen, device=pi.device)
    pairs = torch.stack([pi, pj + (pj >= pi)], 1).tolist()              # uniform ordered pairs i != j
    blk = 128                                                            # angles and uniforms drawn per block of steps
    for b0 in range(0, n_steps, blk):
        nb = min(blk, n_steps - b0)
        theta = step_size * randn_on((nb, B, 1), gen, dev)
        cos, sin, logu = torch.cos(theta), torch.sin(theta), torch.log(rand_on((nb, B), gen, dev))
        for st, (i, j) in enumerate(pairs[b0:b0 + nb]):
            c, s = cos[st], sin[st]
            Ri, Rj = R[i], R[j]
            Ni, Nj = c * Ri - s * Rj, s * Ri + c * Rj
            dE = lam_e[:, i] * ((Ni * Ni - Ri * Ri) * w).sum(-1) + lam_e[:, j] * ((Nj * Nj - Rj * Rj) * w).sum(-1)
            accept = (logu[st] < (-dE).clamp(max=0.0)).unsqueeze(-1)
            R[i], R[j] = torch.where(accept, Ni, Ri), torch.where(accept, Nj, Rj)
    return R.transpose(0, 1).contiguous()


CHARTS = {"log": Sym, "chol": Chol, "spectral": Spec}


class Sampler:
    """Stochastic interpolant used for training and its sampler, kind 'sde' (Follmer bridge anchored at Ye,
    eqs. 5 and 7) or 'ode' (straight line from an independent base ~ N(0, ref_sd^2 I), Euler or Ralston),
    integrated with n_steps steps on t in [0, 1]."""

    def __init__(self, kind: str = "sde", n_steps: int = 64, sigma: float = 1.0, method: str = "euler",
                 ref_sd: float = 1.0):
        if kind not in ("sde", "ode") or method not in ("euler", "ralston"):
            raise ValueError("Sampler: kind must be 'sde' or 'ode', method 'euler' or 'ralston'")
        self.kind, self.n_steps, self.sigma, self.method, self.ref_sd = kind, n_steps, sigma, method, ref_sd

    def interpolate(self, Y: torch.Tensor, Ye: torch.Tensor, gen):
        """training pairs: clean targets Y and their conditioning Ye (B, p) -> time t (B, 1), state I_t and
        regression target R (B, p)"""
        B, p = Y.shape
        t = torch.rand(B, 1, dtype=DT, generator=gen, device=Y.device)
        z = torch.randn(B, p, dtype=DT, generator=gen, device=Y.device)
        if self.kind == "sde":
            W = torch.sqrt(t) * z
            I = (1 - t) * Ye + t * Y + self.sigma * (1 - t) * W
            R = Y - Ye - self.sigma * W
        else:
            base = self.ref_sd * z
            I = (1 - t) * base + t * Y
            R = Y - base
        return t, I, R

    @torch.no_grad()
    def integrate(self, net, ye: torch.Tensor, gen, n_steps: int | None = None) -> torch.Tensor:
        """one draw Y_1 per row of the conditioning ye (B, p)"""
        J = n_steps or self.n_steps
        dt = 1.0 / J
        dev = ye.device
        if self.kind == "sde":
            y = ye.clone()
            for j in range(J):
                t = j * dt
                tt = torch.full((y.shape[0], 1), t, device=dev)
                b = net(tt, y.float(), ye.float()).to(DT)
                drift = (1 + t) * b - y + ye
                g = self.sigma * math.sqrt(max(1 - t * t, 0.0))
                y = y + drift * dt + g * math.sqrt(dt) * randn_on(y.shape, gen, dev)
            return y
        y = self.ref_sd * randn_on(ye.shape, gen, dev)
        for j in range(J):
            t = j * dt
            tt = torch.full((y.shape[0], 1), t, device=dev)
            v = net(tt, y.float(), ye.float()).to(DT)
            if self.method == "ralston":                                    # two-stage, second order
                t2 = torch.full((y.shape[0], 1), t + 2.0 * dt / 3.0, device=dev)
                v2 = net(t2, (y + (2.0 * dt / 3.0) * v).float(), ye.float()).to(DT)
                v = 0.25 * v + 0.75 * v2
            y = y + dt * v
        return y


# --------------------------------------------------------------------------- #
# main learner
# --------------------------------------------------------------------------- #
@dataclass
class SCSIConfig:
    N: int
    d: int
    kappa: float = 1.0          # sigma = kappa * sqrt(2 / N)
    hidden: int = 256
    depth: int = 4
    activation: str = "silu"    # hidden-layer nonlinearity of the 'mlp' Drift (silu | relu | gelu | tanh)
    arch: str = "mlp"           # 'mlp' (Drift, default) | 'transformer' (TransformerDrift) | 'structured' (StructuredFactorDrift)
    nhead: int = 8               # attention heads, only used by arch in {'transformer', 'structured'}
    n_outer: int = 6            # self-consistent iterations (K)
    steps_first: int = 4000     # gradient steps for the initial fit
    steps_outer: int = 2000     # gradient steps per subsequent refit
    batch: int = 1024
    lr: float = 1e-3
    lr_end: float = 1e-4
    n_recon: int = 8            # reconstructions per recorded observation per outer iteration
    encoding: str = "log"       # chart of the coordinates: 'log' (Sym) | 'chol' (Chol) | 'spectral' (Spec, RI priors only)
    sampler: str = "sde"        # 'sde' (Follmer) | 'ode' (straight line from an independent base), see Sampler
    n_steps: int = 64           # integration steps of the sampler
    ode_method: str = "euler"   # 'ode' only: 'euler' | 'ralston'
    sigma: float | None = None  # 'sde' only: noise scale of the bridge; None -> kappa * sqrt(2 / N)
    ref_sd: float | None = None  # 'ode' (and the standardized head's calibration): sd of the base; None -> 1.1 / sqrt(d)
    head: str = "residual"      # drift output head (model.py): 'residual' (sde only) | 'standardized'
    refresh_every: int = 0      # 'standardized' only: recalibrate the head every refresh_every outer iterations (0: never)
    orient_steps: int = 30000   # 'spectral' only: MCMC steps of the eigenvector orientation of each final draw
    orient_step_size: float = 0.2
    eps0: float = 0.0           # >0 iff N < d
    seed: int = 0
    weight_decay: float = 0.0
    ema: float = 0.999
    log_prior_inflate: float = 1.0  # scale on covariance of the log-Gaussian initial prior
    pool_init: int = 200_000    # size of the pool drawn from the initial prior / supervised prior
    threads: int = 4
    init: str = "raw"          # 'raw' | 'deconv'
    lr_outer_floor_ratio: float = 0.02  # fresh run: k=n_outer's lr ceiling, as a fraction of k=1's (lr*0.5)
    resume_lr: float = 5e-5     # resumed run: constant lr ceiling over the remaining outer iterations
    verbose: bool = True
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")


class SCSI:
    """Learn P(C | Ce) from an ensemble of empirical covariances only."""

    def __init__(self, cfg: SCSIConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        if cfg.encoding not in CHARTS or cfg.head not in ("residual", "standardized"):
            raise ValueError("cfg.encoding must be 'log', 'chol' or 'spectral', cfg.head 'residual' or 'standardized'")
        if cfg.sampler == "ode" and cfg.head == "residual":
            raise ValueError("the residual head's exact limit is the Follmer drift's: sampler='ode' needs head='standardized'")
        self.S = (Spec(cfg.d, cfg.N, cfg.orient_steps, cfg.orient_step_size, device=self.device) if cfg.encoding == "spectral"
                  else CHARTS[cfg.encoding](cfg.d, device=self.device))
        self.sigma = cfg.sigma if cfg.sigma is not None else cfg.kappa * math.sqrt(2.0 / cfg.N)
        self.ref_sd = cfg.ref_sd if cfg.ref_sd is not None else 1.10 / math.sqrt(cfg.d)
        self.sampler = Sampler(cfg.sampler, cfg.n_steps, self.sigma, cfg.ode_method, self.ref_sd)
        self.gen = torch.Generator().manual_seed(cfg.seed)  # CPU generator: one-off draws (init prior, its pool)
        # device generator for the hot loops (channel noise, t/z in _fit, bank indices, SDE noise): drawing these on
        # the CPU and copying them to the GPU at every step was ~75% of the wall time
        self.dgen = torch.Generator(device=self.device).manual_seed(cfg.seed + 1)
        torch.manual_seed(cfg.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(cfg.seed)
        torch.set_num_threads(cfg.threads)
        self.net: Drift | None = None
        self.ema_net: Drift | None = None
        self.hist: list[dict] = []
        # outer lr-ceiling schedule of this fit() call, set in fit() -- see _outer_lr0; saved in the checkpoints.
        self.lr_outer: dict | None = None

    def _outer_lr0(self, k: int) -> float:
        """Ceiling lr of outer iteration k's own (inner) CosineAnnealingLR refit, from self.lr_outer:
          resumed run: {"schedule": "const", "k_start": start_k+1, "k_end": n_outer, "lr": resume_lr} (warm restart);
          fresh run:   {"schedule": "cosine", "k_start": 1, "k_end": n_outer, "lr_max": lr*0.5,
                        "lr_min": lr*0.5*lr_outer_floor_ratio}, a cosine from lr_max (k=k_start) to lr_min (k=k_end)."""
        o = self.lr_outer
        if o["schedule"] == "const":
            return o["lr"]
        start_k, end_k, lr_max, lr_min = o["k_start"], o["k_end"], o["lr_max"], o["lr_min"]
        if end_k <= start_k:
            return lr_min
        frac = min(max((k - start_k) / (end_k - start_k), 0.0), 1.0)
        return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * frac))

    # ---- initial sampleable prior: Gaussian in chart coordinates, fitted to the observed Ye ---- #
    def _fit_init_prior(self, Ye: torch.Tensor):
        """Sampleable pi_0: Gaussian in chart coordinates (deconv: log chart only).

        init='raw'    : mean/cov of the observed Ye (over-dispersed by the sampling noise).
        init='deconv' : moment-matching deconvolution using only the known forward channel: the mean is
                        corrected for the bias of log(Ce) and the covariance has the simulated channel-noise
                        covariance (at a typical C) subtracted, then inflated by `log_prior_inflate` and floored.
        Neither uses clean covariances; both are declared, data-informed initialisations."""
        cfg, S = self.cfg, self.S
        m = Ye.mean(0)
        Xc = Ye - m
        cov = Xc.T @ Xc / max(len(Ye) - 1, 1)
        if cfg.init == "deconv":
            if cfg.encoding != "log":
                raise ValueError("init='deconv' needs encoding='log'")
            for _ in range(3):
                Cty = S.decode(m).expand(20000, cfg.d, cfg.d)
                Yn = S.encode(wishart_channel(Cty, cfg.N, self.gen), cfg.eps0)
                m = Ye.mean(0) - (Yn.mean(0) - m)
            Yn = Yn - Yn.mean(0)
            noise_cov = Yn.T @ Yn / (len(Yn) - 1)
            w, V = torch.linalg.eigh(cov - noise_cov)
            w_floor = 0.05 * torch.linalg.eigvalsh(cov)[-1] * 0 + 0.05 * w.abs().max()
            cov = (V * w.clamp_min(w_floor)) @ V.T
        cov = cov * cfg.log_prior_inflate + 1e-6 * torch.eye(Ye.shape[1], dtype=DT, device=Ye.device) * cov.diag().mean()
        self._init_m, self._init_L = m, torch.linalg.cholesky(cov, upper=True).transpose(-1, -2)

    def _sample_init_prior(self, n: int) -> torch.Tensor:
        z = torch.randn(n, self.S.p, dtype=DT, generator=self.gen).to(self.device)
        return self._init_m + z @ self._init_L.T

    def _pool_sampler(self, pool):
        Yp, Cp = pool
        n = Yp.shape[0]

        def f(B):
            idx = torch.randint(0, n, (B,), generator=self.dgen, device=self.device).to(Yp.device)
            return Yp[idx], Cp[idx]
        return f

    # ---- one supervised regression fit on pairs generated on the fly from a target bank ---- #
    def _fit(self, target_sampler, steps: int, lr0: float, lr1: float):
        cfg, S = self.cfg, self.S
        net = self.net
        net.train()                                                          # training mode (dropout on, e.g. TransformerDrift)
        opt = torch.optim.AdamW(net.parameters(), lr=lr0, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr1)
        ema = self.ema_net
        ema.eval()                                                           # EMA copy is only ever used for inference
        t0 = time.time()
        run = 0.0
        n_skip = 0
        for it in range(steps):
            Y, X = target_sampler(cfg.batch)                                 # clean targets (B,p) and states (log: C)
            Yp = S.condition(S.corrupt(X, cfg.N, self.dgen), cfg.eps0)       # Y'_e
            t, I, R = self.sampler.interpolate(Y, Yp, self.dgen)
            pred = net(t.float(), I.float(), Yp.float())
            loss = ((pred - R.float()) ** 2).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            if not (torch.isfinite(loss) and torch.isfinite(gnorm)):     # rare non-finite batch: skip it instead of
                n_skip += 1                                              # letting one NaN poison the weights for good
                opt.zero_grad(set_to_none=True)
                sched.step()
                continue
            opt.step()
            sched.step()
            #Update EMA net
            with torch.no_grad():
                for pe, pn in zip(ema.parameters(), net.parameters()):
                    pe.mul_(cfg.ema).add_(pn.detach(), alpha=1 - cfg.ema)
            run = 0.98 * run + 0.02 * loss.item() if it else loss.item()
        if n_skip:
            print(f"  [SCSI] warning: skipped {n_skip}/{steps} non-finite steps", flush=True)
        return run, time.time() - t0

    # ---- posterior draws (Sampler) ---- #
    @torch.no_grad()
    def _draw(self, Ce: torch.Tensor, n_draws: int = 1, net: Drift | None = None, n_steps: int | None = None,
              chunk: int = 20000, gen=None) -> torch.Tensor:
        """Ce: (M,d,d) observations -> chart coordinates of the draws (M*n_draws,p), on the device."""
        cfg, S = self.cfg, self.S
        net = net or self.ema_net
        net.eval()                                                           # inference: no dropout in the drift
        gen = gen or self.dgen
        Ye = S.condition(Ce.to(self.device), cfg.eps0)                       # (M,p)
        Ye_rep = Ye.repeat_interleave(n_draws, dim=0)                        # (M*n,p)
        return torch.cat([self.sampler.integrate(net, Ye_rep[s:s + chunk], gen, n_steps)
                          for s in range(0, Ye_rep.shape[0], chunk)])

    @torch.no_grad()
    def sample_posterior(self, Ce: torch.Tensor, n_draws: int = 1, net: Drift | None = None,
                         n_steps: int | None = None, chunk: int = 20000, gen=None) -> torch.Tensor:
        """Ce: (M,d,d) observations -> C draws (M,n_draws,d,d)."""
        gen = gen or self.dgen
        Y1 = self._draw(Ce, n_draws, net, n_steps, chunk, gen)
        C = self.S.to_matrix(Y1, Ce, n_draws, gen)
        return C.reshape(Ce.shape[0], n_draws, self.cfg.d, self.cfg.d).cpu()

    # ---- Algorithm 1 ---- #
    def fit(self, Ce_obs, callback=None, infinite_batch: int | None = None, resume: dict | None = None):
        """Ce_obs: either
             - a (M,d,d) tensor of recorded empirical covariances (finite-data mode, as before): the SAME
               ensemble is reconditioned on at every outer iteration, or
             - a callable B -> (B,d,d) tensor (infinite-data mode): a brand-new (C, Ce) ensemble of size
               `infinite_batch` is drawn fresh at the E-step of *every* outer iteration (including the very
               first, used to fit the initial prior), instead of reusing one fixed observed set.
           `infinite_batch` is required (and only used) when Ce_obs is a callable.

           resume: optional dict to continue a previous run instead of starting from the sampleable-prior
           init -- {"net_state", "ema_state", "norm" (the head's statistics; or "mu", "sd" for the residual head), "gen_state" (optional, this SCSI's own self.gen,
           CPU ByteTensor), "dgen_state" (optional), "start_k"} as saved by toy_train.py's checkpoint callback (the callback argument). The outer lr ceiling
           is then held at cfg.resume_lr. Skips _fit_init_prior
           and the step-1 fit entirely; the outer loop resumes at start_k+1. Network architecture (hidden/
           depth) must already match cfg (the caller is responsible for constructing SCSI(cfg) accordingly)."""
        cfg, S = self.cfg, self.S
        infinite = callable(Ce_obs)
        if resume is not None:
            if not infinite:
                Ce_cur = Ce_obs.to(DT).to(self.device)                       # finite-data mode: still need this for the loop below
            #Normalizations statistics
            norm = resume.get("norm") or {"mu": resume["mu"], "sd": resume["sd"]}
            norm = {k: v.to(self.device) for k, v in norm.items()}
            #Load module
            self.net = self._make_drift(norm)
            self.net.load_state_dict(resume["net_state"])
            self.ema_net = self._make_drift(norm)
            self.ema_net.load_state_dict(resume["ema_state"])
            self.ema_net.eval()
            #Stop-grad operator
            for q in self.ema_net.parameters():
                q.requires_grad_(False)
            if resume.get("gen_state") is not None:
                self.gen.set_state(resume["gen_state"])                      # CPU ByteTensor; self.gen is always CPU
            if resume.get("dgen_state") is not None:
                self.dgen.set_state(resume["dgen_state"].cpu())             # device generator (absent in pre-fix checkpoints)
            start_k = resume["start_k"]
            self.lr_outer = {"schedule": "const", "k_start": start_k + 1, "k_end": cfg.n_outer, "lr": cfg.resume_lr}
        else:
            self.lr_outer = {"schedule": "cosine", "k_start": 1, "k_end": cfg.n_outer,
                             "lr_max": cfg.lr * 0.5, "lr_min": cfg.lr * 0.5 * cfg.lr_outer_floor_ratio}
            if infinite:
                assert infinite_batch is not None, "infinite_batch must be given when Ce_obs is a sampler (infinite-data mode)"
                Ce_cur = Ce_obs(infinite_batch).to(DT).to(self.device)
            else:
                Ce_cur = Ce_obs.to(DT).to(self.device)
            #Encode observation matrices
            Ye = S.condition(Ce_cur, cfg.eps0)
            #Fit an initial prior and draw its pool of training targets (Y, clean state)
            self._fit_init_prior(Ye)
            pool0 = S.pool(self._sample_init_prior(cfg.pool_init))
            # normalisation stats for the network (residual head: fixed for the whole run)
            #Define neural network
            norm = self._norm_stats(Ye, pool0[0])
            self.net = self._make_drift(norm)
            self.net.train()
            self.ema_net = self._make_drift(norm)
            self.ema_net.load_state_dict(self.net.state_dict())
            self.ema_net.eval()
            for q in self.ema_net.parameters():
                q.requires_grad_(False)

            # step 1: initialise with the sampleable prior pi_0
            loss, dt = self._fit(self._pool_sampler(pool0), cfg.steps_first, cfg.lr, cfg.lr_end)
            self._log(0, loss, dt, note="init prior")
            if callback:
                callback(self, 0)
            start_k = 0

        # steps 2-3: reconstruct at recorded observations, re-corrupt, refit
        for k in range(start_k + 1, cfg.n_outer + 1):
            t0 = time.time()
            
            #Renew the observed matrices
            if infinite:
                Ce_cur = Ce_obs(infinite_batch).to(DT).to(self.device)       # brand-new (C, Ce) ensemble this E-step
            #Sample clean posterior draws
            bank = S.bank(self._draw(Ce_cur, cfg.n_recon))                   # clean targets (Y, state), (M*R,...)
            if cfg.head == "standardized" and cfg.refresh_every and k % cfg.refresh_every == 0:
                norm = self._norm_stats(S.condition(Ce_cur, cfg.eps0), bank[0])
                self.net.refresh_norm(norm); self.ema_net.refresh_norm(norm)
            t_rec = time.time() - t0
            lr0_k = self._outer_lr0(k)
            lr1_k = lr0_k * (cfg.lr_end / cfg.lr)          # keep the same inner ceiling:floor ratio as cfg.lr/cfg.lr_end
            loss, dt = self._fit(self._pool_sampler(bank), cfg.steps_outer, lr0_k, lr1_k)

            #Log data
            self._log(k, loss, dt + t_rec, note=f"bank={bank[0].shape[0]} lr0={lr0_k:.1e}" + (" [fresh]" if infinite else ""))
            if callback:
                callback(self, k)
        return self

    def _make_drift(self, norm: dict):
        cfg = self.cfg
        return make_drift(cfg.arch, self.S.p, hidden=cfg.hidden, depth=cfg.depth, d=self.S.d, nhead=cfg.nhead, N=cfg.N,
                          activation=cfg.activation, norm=norm).to(self.device)

    def _norm_stats(self, Ye: torch.Tensor, Y: torch.Tensor) -> dict:
        """normalisation statistics of the drift's head (model.py), from the conditioning Ye and clean targets Y.
        standardized: the velocity is calibrated on R = Y - base, base ~ N(0, ref_sd^2 I) (the ode interpolant)."""
        if self.cfg.head == "residual":
            return {"mu": Ye.mean(0), "sd": Ye.std(0).clamp_min(1e-3)}
        R = Y - self.ref_sd * torch.randn(Y.shape, dtype=DT, generator=self.gen).to(self.device)
        return {"mu_y": Y.mean(0), "sd_y": Y.std(0).clamp_min(1e-3), "mu_ce": Ye.mean(0), "sd_ce": Ye.std(0).clamp_min(1e-3),
                "velocity_loc": R.mean(0), "velocity_scale": R.std(0).clamp_min(0.08)}

    def _log(self, k, loss, dt, note=""):
        """Log training metrics"""
        self.hist.append(dict(k=k, loss=loss, sec=dt))
        if self.cfg.verbose:
            print(f"  [SCSI] outer {k}: loss={loss:.4f}  ({dt:.0f}s)  {note}", flush=True)
