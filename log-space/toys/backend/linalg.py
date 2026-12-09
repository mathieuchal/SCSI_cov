"""Linear algebra and random helpers of the backend: the float64 working dtype DT, batched eigenvalues and Cholesky
that survive the GPU solvers' limits, Gaussian/uniform draws on a device from a generator anywhere (draw_on), the sample
covariance and the Wishart channel Ce = (1/N) L Z Z^T L^T (C = L L^T, eq. 2)."""
from __future__ import annotations

import torch

torch.set_default_dtype(torch.float32)
DT = torch.float64  # dtype for matrix functions / simulation


def safe_eigvalsh(C: torch.Tensor, chunk: int = 8192):
    """torch.linalg.eigvalsh, chunked over the batch: cuSOLVER's batched symmetric eigensolver has a batch-size
    ceiling well below what CPU LAPACK tolerates (200,000 8x8 matrices raise CUSOLVER_STATUS_INVALID_VALUE on an A100,
    8192 succeed). Handles arbitrary leading batch dims."""
    lead = C.shape[:-2]
    n = int(torch.tensor(lead).prod()) if lead else 1
    if n <= chunk:
        return torch.linalg.eigvalsh(C)
    flat = C.reshape(n, *C.shape[-2:])
    ws = [torch.linalg.eigvalsh(flat[s:s + chunk]) for s in range(0, n, chunk)]
    return torch.cat(ws).reshape(*lead, C.shape[-1])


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


def draw_on(shape, gen: torch.Generator | None, device, dist=torch.randn, dtype=DT) -> torch.Tensor:
    """A draw of dist (torch.randn or torch.rand) made where the generator gen lives (on device if gen is None), then
    moved to device. So a CPU generator can feed a GPU computation (e.g. SCSI.gen in the initial prior), and a GPU
    generator draws in place, with no host RNG nor copy (SCSI.dgen in the training and sampling loops)."""
    src = gen.device if gen is not None else device
    return dist(*shape, dtype=dtype, generator=gen, device=src).to(device)


def empirical_cov(X: torch.Tensor) -> torch.Tensor:
    """X: (..., d, N) raw samples -> (1/N) X X^T (zero-mean convention of eq. 1)."""
    X = X.to(DT)
    return X @ X.transpose(-1, -2) / X.shape[-1]


def wishart_channel(C: torch.Tensor, N: int, gen: torch.Generator | None = None) -> torch.Tensor:
    """Ce = (1/N) L Z Z^T L^T with C = L L^T  ~  K_N(. | C)."""
    d = C.shape[-1]
    C = C.to(DT)
    L = _safe_cholesky(C)
    Z = draw_on((*C.shape[:-2], d, N), gen, C.device)
    return empirical_cov(L @ Z)
