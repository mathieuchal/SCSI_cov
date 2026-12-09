"""The stochastic interpolant of SC-SI, for training, and its sampler (scsi.SCSI):
  sde   conditional Brownian interpolant  I_t = (1-t) Y'_e + t Y + sigma (1-t) W_t     (eq. 5)
                                          R_t = Y - Y'_e - sigma W_t
        Follmer sampler                   dY = [(1+t) b(Y,t,Ye) - Y + Ye] dt + sigma sqrt(1-t^2) dB      (eq. 7)
  ode   straight line from an independent base ~ N(0, ref_sd^2 I): I_t = (1-t) base + t Y, R = Y - base,
        integrated by dY = b(Y,t,Ye) dt from Y(0) = base (Euler or Ralston)
"""
from __future__ import annotations

import math

import torch

from .linalg import DT, randn_on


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
