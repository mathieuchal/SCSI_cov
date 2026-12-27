"""Drift networks of scsi.py: b(t, I, Ye) -> velocity, for the state I of the interpolant and the observation Ye (both
(B, p) chart coordinates) at time t (B, 1).

Every network derives from the abstract class DriftNet, which holds what they share:
  - the head, chosen by the normalisation statistics `norm` given at construction:
      residual      norm = {mu, sd}: one normalisation pair, shared by I and Ye (same chart); output
                    t (I - Ye) + out_scale * raw, whose t -> 1 limit is exact for the Follmer sampler (SDE)
      standardized  norm = {mu_y, sd_y, mu_ce, sd_ce, velocity_loc, velocity_scale}: separate pairs for I and Ye
                    and a standardised output velocity_loc + velocity_scale * raw (needed by the ODE sampler, whose
                    state starts from an independent base rather than at Ye); refresh_norm() recalibrates them
  - the time features [t, sin(2^j pi t), cos(2^j pi t)], j < nfreq;
  - forward: normalise (I, Ye), body(t, zi, ze) -> raw (B, p), then the head.
A network only defines its layers and body(). The last layer of each body is zero-initialised, so that an untrained
network returns the head's baseline: t (I - Ye) (residual) or velocity_loc (standardized).

  mlp          Drift                  plain MLP on [zi, ze, time features]
  resnet       ResNetDrift            the same with residual blocks
  transformer  TransformerDrift       one token per row of the matrices (d(d+1)/2 charts only)
  structured   StructuredFactorDrift  one token per matrix entry (d(d+1)/2 charts only)
"""
import math
from abc import ABC, abstractmethod
import torch
import torch.nn as nn

ACTIVATIONS = {"silu": nn.SiLU, "relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}
NORM_KEYS = {"residual": ("mu", "sd"),
             "standardized": ("mu_y", "sd_y", "mu_ce", "sd_ce", "velocity_loc", "velocity_scale")}


class DriftNet(nn.Module, ABC):
    """Base class of the drift networks (see the module docstring). Subclasses call super().__init__(p, norm, nfreq),
    then build their layers and implement body()."""

    def __init__(self, p: int, norm: dict, nfreq: int = 8):
        super().__init__()
        self.p = p
        self.head = next((h for h, keys in NORM_KEYS.items() if set(keys) == set(norm)), None)
        if self.head is None:
            raise ValueError(f"norm must hold the keys of one head: {NORM_KEYS}")
        for k in NORM_KEYS[self.head]:
            self.register_buffer(k, norm[k].float())
        if self.head == "residual":
            self.out_scale = float(norm["sd"].mean())
        self.register_buffer("freq", (2.0 ** torch.arange(nfreq)) * math.pi)

    @abstractmethod
    def body(self, t: torch.Tensor, zi: torch.Tensor, ze: torch.Tensor) -> torch.Tensor:
        """normalised state zi and observation ze (B, p), time t (B, 1) -> raw output (B, p)"""

    def forward(self, t: torch.Tensor, I: torch.Tensor, Ye: torch.Tensor) -> torch.Tensor:
        zi, ze = self.normalize(I, Ye)
        return self.output(t, I, Ye, self.body(t, zi, ze))

    def time_features(self, t: torch.Tensor) -> torch.Tensor:
        tf = t * self.freq
        return torch.cat([t, torch.sin(tf), torch.cos(tf)], dim=-1)          # (B, 1 + 2 nfreq)

    def normalize(self, I: torch.Tensor, Ye: torch.Tensor):
        if self.head == "residual":
            return (I - self.mu) / self.sd, (Ye - self.mu) / self.sd
        return (I - self.mu_y) / self.sd_y, (Ye - self.mu_ce) / self.sd_ce

    def output(self, t: torch.Tensor, I: torch.Tensor, Ye: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
        if self.head == "residual":
            return t * (I - Ye) + raw * self.out_scale          # exact limit b_1(y, Ye) = y - Ye
        return self.velocity_loc + self.velocity_scale * raw

    def norm_state(self) -> dict:
        """the normalisation statistics, as passed to the constructor (saved in the checkpoints)"""
        return {k: getattr(self, k).detach().clone() for k in NORM_KEYS[self.head]}

    @torch.no_grad()
    def refresh_norm(self, norm: dict):
        for k in NORM_KEYS[self.head]:
            getattr(self, k).copy_(norm[k].float())


class Drift(DriftNet):
    """Plain MLP on [zi, ze, time features]."""

    def __init__(self, p: int, norm: dict, hidden=256, depth=4, nfreq=8, activation="silu", **_):
        super().__init__(p, norm, nfreq)
        act = ACTIVATIONS[activation]                    # parameter-free, so checkpoints load whatever the activation
        layers = [nn.Linear(2 * p + 2 * nfreq + 1, hidden), act()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), act()]
        layers += [nn.Linear(hidden, p)]
        self.net = nn.Sequential(*layers)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def body(self, t, zi, ze):
        return self.net(torch.cat([zi, ze, self.time_features(t)], dim=-1))


class ResBlock(nn.Module):
    """Pre-norm residual MLP block."""

    def __init__(self, hidden: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, hidden)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class ResNetDrift(DriftNet):
    """The MLP with residual blocks: in_proj -> depth x ResBlock -> out_norm -> out_proj; residual connections keep
    gradients healthy as hidden/depth grow, where a plain deep Sequential (Drift) starts to struggle."""

    def __init__(self, p: int, norm: dict, hidden=256, depth=4, nfreq=8, **_):
        super().__init__(p, norm, nfreq)
        self.in_proj = nn.Linear(2 * p + 2 * nfreq + 1, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, p)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def body(self, t, zi, ze):
        x = self.in_proj(torch.cat([zi, ze, self.time_features(t)], dim=-1))
        for blk in self.blocks:
            x = blk(x)
        return self.out_proj(self.out_norm(x))


class TransformerDrift(DriftNet):
    """Row-tokenized self-attention: d tokens, token i = [row i of I, row i of Ye, time features], plus a learned
    per-index position embedding (zero-init). Without it, attention is equivariant under permuting the tokens, which
    is only correct for an exchangeable prior (the "ri" toys); a "nonri" prior needs to tell variable i from j.
    Needs a d(d+1)/2-dim chart (log or chol encoding)."""

    def __init__(self, p: int, norm: dict, hidden=256, depth=4, nfreq=8, d: int = None, nhead: int = 8, **_):
        assert d is not None and p == d * (d + 1) // 2, "TransformerDrift needs d, with p = d(d+1)/2"
        super().__init__(p, norm, nfreq)
        self.d = d
        il = torch.tril_indices(d, d)
        self.register_buffer("i0", il[0])
        self.register_buffer("i1", il[1])
        self.tok_embed = nn.Linear(2 * d + 2 * nfreq + 1, hidden)
        self.pos_embed = nn.Parameter(torch.zeros(d, hidden))
        layer = nn.TransformerEncoderLayer(hidden, nhead, dim_feedforward=4 * hidden, activation="gelu",
                                            batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth)
        self.out_proj = nn.Linear(hidden, d)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _unflatten(self, y: torch.Tensor, sym: bool) -> torch.Tensor:
        M = torch.zeros(y.shape[0], self.d, self.d, dtype=y.dtype, device=y.device)
        M[:, self.i0, self.i1] = y
        if sym:
            M[:, self.i1, self.i0] = y
        return M

    def body(self, t, zi, ze):
        tfeat = self.time_features(t).unsqueeze(1).expand(t.shape[0], self.d, -1)
        tokens = torch.cat([self._unflatten(zi, sym=False), self._unflatten(ze, sym=True), tfeat], dim=-1)
        out = self.out_proj(self.encoder(self.tok_embed(tokens) + self.pos_embed))
        return out[:, self.i0, self.i1]


class EntryRowNetwork(nn.Module):
    def __init__(self, width=48, heads=4, layers=2, n_features=12):
        super().__init__()
        self.entry = nn.Sequential(nn.Linear(n_features, width), nn.SiLU(), nn.Linear(width, width))
        self.query = nn.Parameter(torch.randn(width)/math.sqrt(width))
        layer = nn.TransformerEncoderLayer(width, heads, 2*width, dropout=0.,
                    activation="gelu", batch_first=True, norm_first=False)
        self.global_attention = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.decoder = nn.Sequential(nn.Linear(3*width, width), nn.SiLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, features):
        entries = self.entry(features)
        weights = torch.softmax((entries*self.query).sum(-1)/math.sqrt(entries.shape[-1]), dim=2)
        rows = (weights[..., None]*entries).sum(2)
        rows = self.global_attention(rows)
        b,d,_,q = entries.shape
        decoded = self.decoder(torch.cat([entries, rows[:,:,None,:].expand(b,d,d,q),
                                                   rows[:,None,:,:].expand(b,d,d,q)], -1)).squeeze(-1)
        return torch.tril(decoded)


class StructuredFactorDrift(DriftNet):
    """Entry-level drift (d^2 tokens, one per matrix entry) via EntryRowNetwork: column pooling then row
    self-attention, both row summaries fed back into each entry's decoding, plus hand-made per-entry features (row/col
    index and gap, N, diag_i, diag_j, diag/tril masks). hidden/depth/nhead map onto EntryRowNetwork's width/layers/
    heads. Needs a d(d+1)/2-dim chart (log or chol encoding)."""

    def __init__(self, p: int, norm: dict, hidden=48, depth=2, d: int = None, nhead: int = 4, N: int = 1,
                 nfreq: int = 8, **_):
        assert d is not None and p == d * (d + 1) // 2, "StructuredFactorDrift needs d, with p = d(d+1)/2"
        super().__init__(p, norm, nfreq)
        self.d, self.N, self.nfreq = d, N, nfreq
        il = torch.tril_indices(d, d)
        self.register_buffer("i0", il[0])
        self.register_buffer("i1", il[1])
        self.net = EntryRowNetwork(hidden, nhead, depth, n_features=12 + 2 * nfreq)  # zero-inits its own decoder

    def body(self, t, zi, ze):
        b, d = zi.shape[0], self.d
        i, j = self.i0, self.i1
        state = torch.zeros(b, d, d, device=zi.device, dtype=zi.dtype)
        state[:, i, j] = zi
        lower = torch.zeros_like(state)
        lower[:, i, j] = ze
        cond = lower + lower.transpose(1, 2) - torch.diag_embed(lower.diagonal(dim1=1, dim2=2))
        diag = cond.diagonal(dim1=1, dim2=2)
        pos = torch.arange(d, device=zi.device, dtype=zi.dtype) / max(d - 1, 1)
        ri = pos[:, None].expand(d, d); cj = pos[None, :].expand(d, d)
        def expand(x): return x.expand(b, d, d)
        scalar_features = torch.stack([state, cond, diag[:, :, None].expand(b, d, d), diag[:, None, :].expand(b, d, d),
            expand(t[:, :, None]), torch.full_like(state, self.N ** -.5),
            expand(torch.eye(d, device=state.device)), expand(torch.tril(torch.ones(d, d, device=state.device))),
            expand(ri), expand(cj), expand(ri - cj), torch.full_like(state, math.log(d) / 5)], -1)
        tf = t * self.freq                                                  # (b, nfreq)
        time_embed = torch.cat([torch.sin(tf), torch.cos(tf)], dim=-1)      # (b, 2*nfreq)
        time_embed = time_embed[:, None, None, :].expand(b, d, d, 2 * self.nfreq)
        return self.net(torch.cat([scalar_features, time_embed], dim=-1))[:, i, j]


ARCHS = {"mlp": Drift, "resnet": ResNetDrift, "transformer": TransformerDrift, "structured": StructuredFactorDrift}


def make_drift(arch: str, p: int, mu=None, sd=None, hidden=256, depth=4, d=None, nhead=8, N=1, activation="silu",
               norm: dict | None = None, out_norm: bool = True):
    """The drift network `arch` (mlp | resnet | transformer | structured). Its head follows from the normalisation
    statistics: `norm` (a dict, see the module docstring), or (mu, sd) for the residual head. activation: hidden-layer
    nonlinearity of the plain MLP Drift only (the other architectures keep theirs). out_norm False: the residual
    head's output scale is 1 instead of mean(sd)."""
    norm = norm if norm is not None else {"mu": mu, "sd": sd}
    net = ARCHS[arch](p, norm, hidden=hidden, depth=depth, d=d, nhead=nhead, N=N, activation=activation)
    if not out_norm and net.head == "residual":
        net.out_scale = 1.0
    return net
