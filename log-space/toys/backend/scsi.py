"""Self-consistent stochastic interpolants for covariance posterior learning.

Implements Algorithm 1 of "Self-Consistent Stochastic Interpolants for Covariance
Prior and Posterior Learning":

  * the self-consistent EM loop: reconstruct -> re-corrupt -> refit (Alg. 1), class SCSI, configured by SCSIConfig
  * its parts, in the other modules of the backend:
      linalg.py   the Wishart channel C'_e = (1/N) C^{1/2} Z Z^T C^{1/2} (eq. 2) and the linear algebra helpers
      charts.py   the coordinates Y of C (SCSIConfig.encoding): log (default), chol, spectral
      sampler.py  the interpolant and its sampler (SCSIConfig.sampler): Follmer SDE (eqs. 5, 7, default) or ODE
      model.py    the drift networks (SCSIConfig.arch, head)

Everything is batched torch; the interpolant lives in raw chart coordinates, the network
only sees standardised copies of them (model.py: residual or standardized head).
"""

import math
import time
from dataclasses import dataclass, field, fields

import torch
import torch.nn as nn

from .charts import CHARTS, Spec
from .linalg import DT, wishart_channel
from .model import Drift, make_drift
from .sampler import Sampler


@dataclass
class ModelConfig:
    """The drift network (model.py)."""
    arch: str = "mlp"           # 'mlp' | 'resnet' | 'transformer' | 'structured'
    hidden: int = 256
    depth: int = 4
    activation: str = "silu"    # 'mlp' only: silu | relu | gelu | tanh
    nhead: int = 8              # 'transformer' and 'structured' only: attention heads
    head: str = "residual"      # 'residual' (sde sampler only) | 'standardized'


@dataclass
class ChartConfig:
    """The coordinates of a covariance matrix (charts.py)."""
    encoding: str = "log"       # 'log' (Sym) | 'chol' (Chol) | 'spectral' (Spec, rotationally invariant priors only)
    eps0: float = 0.0           # C + eps0 I before encoding; > 0 only when N < d
    orient_steps: int = 30000   # 'spectral' only: MCMC steps of the eigenvector orientation of each final draw
    orient_step_size: float = 0.2


@dataclass
class SamplerConfig:
    """The interpolant and its sampler (sampler.py)."""
    kind: str = "sde"           # 'sde' (Follmer) | 'ode' (straight line from an independent base)
    n_steps: int = 64           # integration steps
    sigma: float | None = None  # 'sde': noise scale of the bridge; None -> kappa * sqrt(2 / N)
    kappa: float = 1.0
    ode_method: str = "euler"   # 'ode': 'euler' | 'ralston'
    ref_sd: float | None = None  # 'ode' and the standardized head: sd of the base; None -> 1.1 / sqrt(d)


@dataclass
class TrainConfig:
    """The self-consistent EM loop and its regression fits."""
    n_outer: int = 6            # outer (EM) iterations K
    steps_first: int = 4000     # gradient steps of the initial fit (k = 0)
    steps_outer: int = 2000     # gradient steps of each later refit
    batch: int = 1024
    lr: float = 1e-3            # initial fit: cosine lr -> lr_end; outer refit k: from lr0_k (SCSI._outer_lr0)
    lr_end: float = 1e-4
    lr_outer_floor_ratio: float = 0.02  # fresh run: lr0_k decays from lr*0.5 (k=1) to lr*0.5*ratio (k=n_outer)
    resume_lr: float = 5e-5     # resumed run: constant lr0_k
    ema: float = 0.999          # EMA of the network weights, used for sampling
    n_recon: int = 8            # posterior draws per observation per outer iteration (the bank)
    init: str = "raw"           # initial prior, a Gaussian in chart coordinates: 'raw' | 'deconv' (log chart only)
    log_prior_inflate: float = 1.0  # scale of its covariance
    pool_init: int = 200_000    # draws of the initial prior for the initial fit
    refresh_every: int = 0      # 'standardized' head: recalibrate it every refresh_every outer iterations (0: never)


GROUPS = {"model": ModelConfig, "chart": ChartConfig, "sampler": SamplerConfig, "train": TrainConfig}


@dataclass
class SCSIConfig:
    """Configuration of SCSI: the problem (N, d), four groups of options and the run settings. SCSIConfig.from_flat
    builds it from flat keyword arguments (each option name belongs to one group; 'sampler' is SamplerConfig.kind)."""
    N: int
    d: int
    model: ModelConfig = field(default_factory=ModelConfig)
    chart: ChartConfig = field(default_factory=ChartConfig)
    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    seed: int = 0
    threads: int = 4
    verbose: bool = True
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")

    @classmethod
    def from_flat(cls, N: int, d: int, **options) -> "SCSIConfig":
        """SCSIConfig(N, d) with each option set in its group, e.g.
        from_flat(N=40, d=8, hidden=512, encoding="spectral", sampler="sde", n_outer=700, seed=0)"""
        options = dict(options)
        if "sampler" in options:
            options["kind"] = options.pop("sampler")
        top = {k: options.pop(k) for k in ("seed", "threads", "verbose", "device") if k in options}
        groups = {}
        for name, group in GROUPS.items():
            names = {f.name for f in fields(group)}
            groups[name] = group(**{k: options.pop(k) for k in list(options) if k in names})
        if options:
            raise TypeError(f"SCSIConfig.from_flat: unknown options {sorted(options)}")
        return cls(N=N, d=d, **groups, **top)


class SCSI:
    """Learn P(C | Ce) from an ensemble of empirical covariances only."""

    def __init__(self, cfg: SCSIConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        ch, sp, head = cfg.chart, cfg.sampler, cfg.model.head
        if ch.encoding not in CHARTS or head not in ("residual", "standardized"):
            raise ValueError("chart.encoding: 'log', 'chol' or 'spectral'; model.head: 'residual' or 'standardized'")
        if sp.kind == "ode" and head == "residual":
            raise ValueError("the residual head is exact for the Follmer drift only: use 'standardized' with ode")
        if ch.encoding == "spectral":
            self.S = Spec(cfg.d, cfg.N, ch.orient_steps, ch.orient_step_size, device=self.device)
        else:
            self.S = CHARTS[ch.encoding](cfg.d, device=self.device)
        self.sigma = sp.sigma if sp.sigma is not None else sp.kappa * math.sqrt(2.0 / cfg.N)
        self.ref_sd = sp.ref_sd if sp.ref_sd is not None else 1.10 / math.sqrt(cfg.d)
        self.sampler = Sampler(sp.kind, sp.n_steps, self.sigma, sp.ode_method, self.ref_sd)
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
        if cfg.train.init == "deconv":
            if cfg.chart.encoding != "log":
                raise ValueError("init='deconv' needs encoding='log'")
            for _ in range(3):
                Cty = S.decode(m).expand(20000, cfg.d, cfg.d)
                Yn = S.encode(wishart_channel(Cty, cfg.N, self.gen), cfg.chart.eps0)
                m = Ye.mean(0) - (Yn.mean(0) - m)
            Yn = Yn - Yn.mean(0)
            noise_cov = Yn.T @ Yn / (len(Yn) - 1)
            w, V = torch.linalg.eigh(cov - noise_cov)
            w_floor = 0.05 * torch.linalg.eigvalsh(cov)[-1] * 0 + 0.05 * w.abs().max()
            cov = (V * w.clamp_min(w_floor)) @ V.T
        eye = torch.eye(Ye.shape[1], dtype=DT, device=Ye.device)
        cov = cov * cfg.train.log_prior_inflate + 1e-6 * eye * cov.diag().mean()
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
        net.train()                                          # training mode (dropout on, e.g. TransformerDrift)
        opt = torch.optim.AdamW(net.parameters(), lr=lr0, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr1)
        ema = self.ema_net
        ema.eval()                                                           # EMA copy is only ever used for inference
        t0 = time.time()
        run = 0.0
        n_skip = 0
        for it in range(steps):
            Y, X = target_sampler(cfg.train.batch)                           # clean targets (B,p), states (log: C)
            Yp = S.condition(S.corrupt(X, cfg.N, self.dgen), cfg.chart.eps0)       # Y'_e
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
                    pe.mul_(cfg.train.ema).add_(pn.detach(), alpha=1 - cfg.train.ema)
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
        Ye = S.condition(Ce.to(self.device), cfg.chart.eps0)                       # (M,p)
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
           init -- {"net_state", "ema_state", "norm" (the head's statistics; or "mu", "sd" for the residual head),
           "gen_state" (optional, this SCSI's own self.gen, CPU ByteTensor), "dgen_state" (optional), "start_k"}, as
           saved by toy_train.py's checkpoint callback. The outer lr ceiling is then held at train.resume_lr. Skips
           _fit_init_prior and the step-1 fit entirely; the outer loop resumes at start_k+1. The network architecture
           must already match cfg (the caller constructs SCSI(cfg) accordingly)."""
        cfg, S, tr = self.cfg, self.S, self.cfg.train
        infinite = callable(Ce_obs)
        if resume is not None:
            if not infinite:
                Ce_cur = Ce_obs.to(DT).to(self.device)                       # finite data: needed by the loop below
            #Normalizations statistics
            norm = resume.get("norm") or {"mu": resume["mu"], "sd": resume["sd"]}
            norm = {k: v.to(self.device) for k, v in norm.items()}
            #Load module
            self.net = self.make_net(norm)
            self.net.load_state_dict(resume["net_state"])
            self.ema_net = self.make_net(norm)
            self.ema_net.load_state_dict(resume["ema_state"])
            self.ema_net.eval()
            #Stop-grad operator
            for q in self.ema_net.parameters():
                q.requires_grad_(False)
            if resume.get("gen_state") is not None:
                self.gen.set_state(resume["gen_state"])                      # CPU ByteTensor; self.gen is always CPU
            if resume.get("dgen_state") is not None:
                self.dgen.set_state(resume["dgen_state"].cpu())     # device generator (absent in old checkpoints)
            start_k = resume["start_k"]
            self.lr_outer = {"schedule": "const", "k_start": start_k + 1, "k_end": tr.n_outer, "lr": tr.resume_lr}
        else:
            self.lr_outer = {"schedule": "cosine", "k_start": 1, "k_end": tr.n_outer,
                             "lr_max": tr.lr * 0.5, "lr_min": tr.lr * 0.5 * tr.lr_outer_floor_ratio}
            if infinite:
                assert infinite_batch is not None, "infinite_batch is needed when Ce_obs is a sampler"
                Ce_cur = Ce_obs(infinite_batch).to(DT).to(self.device)
            else:
                Ce_cur = Ce_obs.to(DT).to(self.device)
            #Encode observation matrices
            Ye = S.condition(Ce_cur, cfg.chart.eps0)
            #Fit an initial prior and draw its pool of training targets (Y, clean state)
            self._fit_init_prior(Ye)
            pool0 = S.pool(self._sample_init_prior(cfg.train.pool_init))
            # normalisation stats for the network (residual head: fixed for the whole run)
            #Define neural network
            norm = self._norm_stats(Ye, pool0[0])
            self.net = self.make_net(norm)
            self.net.train()
            self.ema_net = self.make_net(norm)
            self.ema_net.load_state_dict(self.net.state_dict())
            self.ema_net.eval()
            for q in self.ema_net.parameters():
                q.requires_grad_(False)

            # step 1: initialise with the sampleable prior pi_0
            loss, dt = self._fit(self._pool_sampler(pool0), cfg.train.steps_first, cfg.train.lr, cfg.train.lr_end)
            self._log(0, loss, dt, note="init prior")
            if callback:
                callback(self, 0)
            start_k = 0

        # steps 2-3: reconstruct at recorded observations, re-corrupt, refit
        for k in range(start_k + 1, cfg.train.n_outer + 1):
            t0 = time.time()
            
            #Renew the observed matrices
            if infinite:
                Ce_cur = Ce_obs(infinite_batch).to(DT).to(self.device)       # brand-new (C, Ce) ensemble this E-step
            #Sample clean posterior draws
            bank = S.bank(self._draw(Ce_cur, cfg.train.n_recon))                   # clean targets (Y, state), (M*R,...)
            if cfg.model.head == "standardized" and cfg.train.refresh_every and k % cfg.train.refresh_every == 0:
                norm = self._norm_stats(S.condition(Ce_cur, cfg.chart.eps0), bank[0])
                self.net.refresh_norm(norm); self.ema_net.refresh_norm(norm)
            t_rec = time.time() - t0
            lr0_k = self._outer_lr0(k)
            lr1_k = lr0_k * (tr.lr_end / tr.lr)          # the inner ceiling:floor ratio of the initial fit
            loss, dt = self._fit(self._pool_sampler(bank), cfg.train.steps_outer, lr0_k, lr1_k)

            #Log data
            note = f"bank={bank[0].shape[0]} lr0={lr0_k:.1e}" + (" [fresh]" if infinite else "")
            self._log(k, loss, dt + t_rec, note=note)
            if callback:
                callback(self, k)
        return self

    def make_net(self, norm: dict):
        """the drift network of cfg.model, with the head's normalisation statistics norm, on the device"""
        cfg = self.cfg
        m = cfg.model
        return make_drift(m.arch, self.S.p, hidden=m.hidden, depth=m.depth, d=self.S.d, nhead=m.nhead, N=cfg.N,
                          activation=m.activation, norm=norm).to(self.device)

    def _norm_stats(self, Ye: torch.Tensor, Y: torch.Tensor) -> dict:
        """normalisation statistics of the drift's head (model.py), from the conditioning Ye and clean targets Y.
        standardized: the velocity is calibrated on R = Y - base, base ~ N(0, ref_sd^2 I) (the ode interpolant)."""
        if self.cfg.model.head == "residual":
            return {"mu": Ye.mean(0), "sd": Ye.std(0).clamp_min(1e-3)}
        R = Y - self.ref_sd * torch.randn(Y.shape, dtype=DT, generator=self.gen).to(self.device)
        return {"mu_y": Y.mean(0), "sd_y": Y.std(0).clamp_min(1e-3),
                "mu_ce": Ye.mean(0), "sd_ce": Ye.std(0).clamp_min(1e-3),
                "velocity_loc": R.mean(0), "velocity_scale": R.std(0).clamp_min(0.08)}

    def _log(self, k, loss, dt, note=""):
        """Log training metrics"""
        self.hist.append(dict(k=k, loss=loss, sec=dt))
        if self.cfg.verbose:
            print(f"  [SCSI] outer {k}: loss={loss:.4f}  ({dt:.0f}s)  {note}", flush=True)
