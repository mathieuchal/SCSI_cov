"""Coordinate charts of SC-SI: how a covariance matrix C is turned into the vector Y the interpolant and the network
work with, and back. Every chart derives from the abstract class Chart (see its docstring for the interface used by
scsi.SCSI):

  log       Sym   Y = svec(log C), the network conditions on Ye = svec(log Ce)              (Sec. 3.1, default)
  chol      Chol  Y = lower-triangular Cholesky factor of C; Ye = svec of Ce's lower triangle
  spectral  Spec  Y = log-eigenvalues of C, for rotationally invariant priors only; the eigenvectors of each final
                  draw are sampled given Ce by an MCMC on the orthogonal group (sample_orientation)
"""
import math
from abc import ABC, abstractmethod

import torch

from .linalg import DT, draw_on, empirical_cov, wishart_channel, _safe_cholesky


class Chart(ABC):
    """A chart for a fixed dimension d, with p = dim Y. Its "state" is what the Wishart channel is applied to
    during training: the matrix C (Sym), its Cholesky factor (Chol) or its eigenvalues (Spec).
      encode(C)      matrix -> Y
      condition(Ce)  observation -> the network's conditioning input Ye
      corrupt(X, N)  clean state -> observation (the Wishart channel)
      pool(Y)        draws of the initial prior -> training targets (Y, state)
      bank(Y)        posterior draws -> training targets (Y, state)   (default: pool)
      to_matrix(Y)   final posterior draws -> matrices C"""
    d: int
    p: int

    @abstractmethod
    def encode(self, C: torch.Tensor, eps0: float = 0.0) -> torch.Tensor: ...

    @abstractmethod
    def condition(self, Ce: torch.Tensor, eps0: float = 0.0) -> torch.Tensor: ...

    @abstractmethod
    def corrupt(self, X: torch.Tensor, N: int, gen=None) -> torch.Tensor: ...

    @abstractmethod
    def pool(self, Y: torch.Tensor): ...

    def bank(self, Y: torch.Tensor):
        return self.pool(Y)

    @abstractmethod
    def to_matrix(self, Y: torch.Tensor, Ce=None, n_draws=1, gen=None) -> torch.Tensor: ...


class Sym(Chart):
    """svec / logm helpers for a fixed dimension d."""

    def __init__(self, d: int, device=None):
        self.d = d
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
        w, V = torch.linalg.eigh(C)
        return (V * torch.log(w.clamp_min(1e-300)).unsqueeze(-2)) @ V.transpose(-1, -2)

    @staticmethod
    def expm(S: torch.Tensor) -> torch.Tensor:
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


class Chol(Chart):
    """Cholesky chart for a fixed dimension d: Y = lower-triangular factor Sigma of C (C = Sigma Sigma^T), flattened.
    The clean state is the factor itself, so the channel never forms C (Ce = (1/N) Sigma Z Z^T Sigma^T). The network's
    conditioning input Ye is the Cholesky factor of the observation, chol(Ce), in the same coordinates as Y: the bridge
    goes from chol(Ce) to chol(C), as the log chart's from log Ce to log C (conditioning on the entries of Ce instead,
    a different scale, gave a 2x worse W1 on the factor toy). Sigma is defined up to column sign flips; canonicalize()
    makes its diagonal positive."""

    def __init__(self, d: int, device=None):
        self.d = d
        self.p = d * (d + 1) // 2
        device = torch.device(device) if device is not None else torch.device("cpu")
        self.device = device
        il = torch.tril_indices(d, d, device=device)
        self.i0, self.i1 = il[0], il[1]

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
        L, info = torch.linalg.cholesky_ex(C)
        bad = info != 0
        if bad.any():                                    # a numerically singular C (an empirical Ce of a nearly
            L[bad] = _safe_cholesky(C[bad])              # singular C, e.g. AR(1)): eigenvalue floor, those only
        return self.flatten(L)

    def decode(self, Y: torch.Tensor) -> torch.Tensor:
        Sigma = self.unflatten(Y.to(DT))
        return Sigma @ Sigma.transpose(-1, -2)

    def condition(self, Ce: torch.Tensor, eps0: float = 0.0) -> torch.Tensor:
        return self.encode(Ce, eps0)

    def corrupt(self, Sigma: torch.Tensor, N: int, gen=None) -> torch.Tensor:
        Sigma = Sigma.to(DT)
        Z = draw_on((*Sigma.shape[:-2], self.d, N), gen, Sigma.device)
        return empirical_cov(Sigma @ Z)

    def pool(self, Y: torch.Tensor):
        Sigma = self.canonicalize(self.unflatten(Y.to(DT)))
        return self.flatten(Sigma), Sigma

    def to_matrix(self, Y: torch.Tensor, Ce=None, n_draws=1, gen=None) -> torch.Tensor:
        return self.decode(Y)


class Spec(Chart):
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
        X = draw_on((*lam.shape[:-1], self.d, N), gen, lam.device) * lam.sqrt().unsqueeze(-1)
        return torch.linalg.eigvalsh(empirical_cov(X))

    def pool(self, Y: torch.Tensor):
        lam = torch.exp(Y.to(DT)).clamp_min(1e-10)
        return torch.log(lam), lam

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
        theta = step_size * draw_on((nb, B, 1), gen, dev)
        cos, sin, logu = torch.cos(theta), torch.sin(theta), torch.log(draw_on((nb, B), gen, dev, torch.rand))
        for st, (i, j) in enumerate(pairs[b0:b0 + nb]):
            c, s = cos[st], sin[st]
            Ri, Rj = R[i], R[j]
            Ni, Nj = c * Ri - s * Rj, s * Ri + c * Rj
            dE = lam_e[:, i] * ((Ni * Ni - Ri * Ri) * w).sum(-1) + lam_e[:, j] * ((Nj * Nj - Rj * Rj) * w).sum(-1)
            accept = (logu[st] < (-dE).clamp(max=0.0)).unsqueeze(-1)
            R[i], R[j] = torch.where(accept, Ni, Ri), torch.where(accept, Nj, Rj)
    return R.transpose(0, 1).contiguous()


CHARTS = {"log": Sym, "chol": Chol, "spectral": Spec}
