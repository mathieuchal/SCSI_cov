"""Train SC-SI on a toy ensemble (noisy Ce only) and save its checkpoints (the CK grid) and the model of best_k, the last
checkpoint. No clean covariance is given to the learner. With finite data, evaluate.py logscore then sets best_k to the
argmax of the log-score trajectory. (Up to tag pre-callback-removal, a callback also scored 300 validation pairs at each
checkpoint; its draws were part of the training random stream, so the runs trained before are reproducible from that tag.)

Defaults = the d=8 production runs (MLP-4 w512, seed 0, m_inf 5000, 26 threads), in one training stage:
    python toy_train.py --toy TOY --tag mlp_w512_d4                        # cosine outer lr 5e-4 -> 1e-5, k=0..700
Exceptions: iso_diag uses --hidden 1024 (tag mlp_w1024_d4); ar1 uses --arch resnet --hidden 1024 (tag resnet_w1024_d4).
(The versioned M=inf runs were trained up to tag pre-callback-removal, in stages continued by a --resume option since
removed: k=0..700, then k=700..1000 at a constant outer lr 5e-5, and k=1000..2000 for ar1.)

Warm start: --init_from CKPT.pt loads the networks of a checkpoint (architecture, chart and sampler options from it) and
runs the outer iterations k+1..--n_outer, the outer lr cosine restarting over them (set its start with --lr):
    python toy_train.py --toy TOY --tag TAG --init_from results/log-space/toys_M=-1/TOY_TAG_k700.pt --n_outer 1000
With the same --tag the run is extended in place (checkpoints k > 700, then _model.pt and _train.json). Its random
streams are drawn from the new seed --seed + 10000 k (recorded in _train.json, "warm_start"), so that the M=inf
ensembles and the training noise are not those of the original run again; with finite data the training ensemble stays
the same (Generator(1000 + --seed)).

Coordinates and sampler (scsi.py; defaults = the production runs: --encoding log --sampler sde, residual head):
    --encoding log | chol | spectral (rotationally invariant priors only), --sampler sde | ode, --n_steps,
    --head residual | standardized (default: residual for sde, standardized for ode), --init deconv | raw
    (default: deconv for the log encoding, raw otherwise). They are saved in the checkpoints ("scsi") and read
    back by runs.load_scsi and --init_from.

Outer lr schedule (SCSI._outer_lr0): the k-th outer refit runs its own inner cosine from a ceiling lr0_k down to
lr0_k*lr_end/lr; lr0_k decays by a cosine from lr*0.5 (k=1) to lr*0.5*lr_outer_floor_ratio (k=n_outer)."""
import argparse, json, os, time
import torch
from backend.scsi import SCSI, SCSIConfig
from backend.model import NORM_KEYS
from backend.toys import make_toy
import paths


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument("--toy", required=True)
    ap.add_argument("--n_outer", type=int, default=700)
    ap.add_argument("--steps_first", type=int, default=4000)
    ap.add_argument("--steps_outer", type=int, default=800)
    ap.add_argument("--threads", type=int, default=26)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--m_inf", type=int, default=5000, help="ensemble size redrawn at every E-step when toy.M == -1 (infinite-data mode)")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--arch", default="mlp", choices=["mlp", "resnet", "transformer", "structured"], help="SCSIConfig.arch -- drift network architecture")
    ap.add_argument("--nhead", type=int, default=8, help="SCSIConfig.nhead -- attention heads, only used by --arch transformer/structured")
    ap.add_argument("--encoding", default="log", choices=["log", "chol", "spectral"], help="SCSIConfig.encoding -- chart "
                     "of the coordinates; 'spectral' is valid only for a rotationally invariant prior")
    ap.add_argument("--sampler", default="sde", choices=["sde", "ode"], help="SCSIConfig.sampler -- Follmer SDE or "
                     "straight-line ODE from an independent base")
    ap.add_argument("--n_steps", type=int, default=64, help="SCSIConfig.n_steps -- integration steps of the sampler")
    ap.add_argument("--ode_method", default="euler", choices=["euler", "ralston"], help="SCSIConfig.ode_method (ode only)")
    ap.add_argument("--sigma", type=float, default=None, help="SCSIConfig.sigma -- bridge noise of the sde sampler "
                     "(default kappa * sqrt(2/N), kappa = 1)")
    ap.add_argument("--ref_sd", type=float, default=None, help="SCSIConfig.ref_sd -- sd of the ode base (default 1.1/sqrt(d))")
    ap.add_argument("--head", default=None, choices=["residual", "standardized"], help="SCSIConfig.head -- drift output "
                     "head (default: residual for sde, standardized for ode)")
    ap.add_argument("--refresh_every", type=int, default=0, help="SCSIConfig.refresh_every (standardized head only)")
    ap.add_argument("--no_out_norm", dest="out_norm", action="store_false", help="SCSIConfig.out_norm False: the "
                    "residual head's output is not scaled by mean(sd)")
    ap.add_argument("--init", default=None, choices=["deconv", "raw"], help="SCSIConfig.init -- initial prior "
                     "(default: deconv for the log encoding, raw otherwise)")
    ap.add_argument("--orient_steps", type=int, default=30000, help="SCSIConfig.orient_steps (spectral only)")
    ap.add_argument("--n_recon", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1024, help="SCSIConfig.batch")
    ap.add_argument("--lr", type=float, default=1e-3, help="SCSIConfig.lr -- every outer refit starts its (fresh) "
                                                             "AdamW/cosine schedule at lr*0.5, regardless of k")
    ap.add_argument("--lr_end", type=float, default=1e-4, help="SCSIConfig.lr_end -- cosine floor for both the "
                                                                 "first fit and every outer refit")
    ap.add_argument("--lr_outer_floor_ratio", type=float, default=0.02,
                     help="SCSIConfig.lr_outer_floor_ratio -- fresh run: k=n_outer's outer lr ceiling as a "
                          "fraction of k=1's (lr*0.5)")
    ap.add_argument("--tag", default="", help="suffix for output files, to keep several training variants of one toy")
    ap.add_argument("--init_from", default="", help="warm start from this checkpoint: its networks, then outer "
                    "iterations k+1..n_outer (see the module docstring)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="SCSIConfig.device")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    toy = make_toy(a.toy)
    stem = toy.name + (f"_{a.tag}" if a.tag else "")
    d, N = toy.d, toy.N
    infinite = (toy.M == -1)
    print(f"infinite is set to {infinite}")
    ck0=None
    if a.init_from and os.path.exists(a.init_from):
        ck0 = torch.load(a.init_from, map_location="cpu") if a.init_from else None
    if ck0 is not None:                                      # the architecture and options come from the checkpoint
        a.hidden, a.depth, a.arch, a.nhead = ck0["hidden"], ck0["depth"], ck0["arch"], ck0.get("nhead", a.nhead)
        for k, v in ck0.get("scsi", {}).items():
            setattr(a, k, v)
        print(f"warm start from {a.init_from}: k={ck0['k']}  hidden={a.hidden}  depth={a.depth}", flush=True)
    # results/{space}/toys_M=..., the space from the chart (paths.space_of): factor-space for chol, log-space otherwise
    a.out_dir = paths.res_dir(toy.name, paths.space_of(a.encoding))
    # never overwrite a run: a fresh run refuses an existing stem; a warm start only adds its checkpoints k > k0
    existing = [f for f in os.listdir(a.out_dir) if f.startswith(f"{stem}_k") or f == f"{stem}_train.json"] \
        if os.path.isdir(a.out_dir) else []
    if existing and ck0 is None:
        raise SystemExit(f"{a.out_dir}/{stem}: a run already exists ({len(existing)} files); choose another --tag")
    if ck0 is not None and any(os.path.exists(f"{a.out_dir}/{stem}_k{k}.pt") for k in range(ck0["k"] + 1, a.n_outer + 1)):
        raise SystemExit(f"{a.out_dir}/{stem}: checkpoints beyond k={ck0['k']} already exist; choose another --tag")
    # seed of the training random streams (the M=inf ensembles, SC-SI's generators): --seed, and on a warm start from
    # checkpoint k the new seed --seed + 10000 k, so that the extension does not replay the streams of the original run
    stream_seed = a.seed if ck0 is None else a.seed + 10_000 * ck0["k"]

    # the ONLY training data, noisy Ce (Toy.training_ensemble): M=inf a fresh ensemble at every E-step, from the stream
    # seed; finite data one fixed ensemble of M Ce from --seed, the same on a warm start
    Ce_tr = toy.training_ensemble(stream_seed if infinite else a.seed)
    a.head = a.head or ("residual" if a.sampler == "sde" else "standardized")
    a.init = a.init or ("deconv" if a.encoding == "log" else "raw")
    SCSI_OPTS = ("encoding", "sampler", "n_steps", "ode_method", "sigma", "ref_sd", "head", "out_norm", "refresh_every",
                 "orient_steps")
    cfg = SCSIConfig.from_flat(
        N=N, d=d, seed=stream_seed, threads=a.threads, device=a.device,
        arch=a.arch, hidden=a.hidden, depth=a.depth, nhead=a.nhead, head=a.head, out_norm=a.out_norm,      # model
        encoding=a.encoding, orient_steps=a.orient_steps,                                                  # chart
        sampler=a.sampler, n_steps=a.n_steps, sigma=a.sigma, ode_method=a.ode_method, ref_sd=a.ref_sd,     # sampler
        n_outer=a.n_outer, steps_first=a.steps_first, steps_outer=a.steps_outer, batch=a.batch, lr=a.lr,   # training
        lr_end=a.lr_end, lr_outer_floor_ratio=a.lr_outer_floor_ratio, n_recon=a.n_recon,
        init=a.init, log_prior_inflate=1.5, refresh_every=a.refresh_every)
    model = SCSI(cfg)
    CK = [k for k in (0, 2, 4, 6, 8, 10, 12, 16, 20, 24, 30, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300,
                       320, 340, 360, 380, 400, 420, 440, 460, 480, 500, 520, 540, 560, 580, 600, 620, 640, 660, 680, 700,
                       720, 740, 760, 780, 800, 820, 840, 860, 880, 900, 920, 940, 960, 980, 1000, 1020, 1040, 1060, 1080,
                       1100, 1120, 1140, 1160, 1180, 1200, 1220, 1240, 1260, 1280, 1300,
                       1320, 1340, 1360, 1380, 1400, 1420, 1440, 1460, 1480, 1500, 1520, 1540, 1560, 1580, 1600, *range(1620, 5001, 20)) if k <= a.n_outer]
    os.makedirs(a.out_dir, exist_ok=True)
    last = [None]                                                    # the last checkpoint saved = best_k

    def cb(m, k):
        if k in CK:
            e0 = m.ema_net                                           # the EMA net, its head stats, the trained net
            torch.save({"state": e0.state_dict(), "net_state": m.net.state_dict(), **e0.norm_state(),
                        "k": k, "N": N, "d": d, "hidden": a.hidden, "depth": a.depth, "arch": a.arch, "nhead": a.nhead,
                        "scsi": {o: getattr(a, o) for o in SCSI_OPTS}},
                       f"{a.out_dir}/{stem}_k{k}.pt")
            last[0] = k

    t0 = time.time()
    init = None if ck0 is None else {"net_state": ck0.get("net_state", ck0["state"]), "ema_state": ck0["state"],
                                     "norm": {k: ck0[k] for k in NORM_KEYS[cfg.model.head]}, "k": ck0["k"]}
    last[0] = None if ck0 is None else ck0["k"]
    model.fit(Ce_tr, callback=cb, infinite_batch=a.m_inf if infinite else None, init=init)
    # _model.pt: the EMA net of best_k, the last checkpoint
    best_k = last[0]
    zb = torch.load(f"{a.out_dir}/{stem}_k{best_k}.pt", map_location="cpu")
    torch.save({"state": zb["state"], **{k: zb[k] for k in NORM_KEYS[cfg.model.head]}, "k": zb["k"], "N": zb["N"], "d": zb["d"],
                "hidden": zb["hidden"], "depth": zb["depth"], "arch": zb["arch"], "nhead": zb["nhead"], "scsi": zb.get("scsi", {})},
               f"{a.out_dir}/{stem}_model.pt")
    # best_k, training time, M, N, d and the seed, which the evaluation reads to rebuild the training ensemble (IW-ML)
    tr = {"best_k": best_k, "fit_sec": time.time() - t0, "M": toy.M, "N": N, "d": d, "seed": a.seed}
    if ck0 is not None:
        tr["warm_start"] = {"from": a.init_from, "k": ck0["k"], "stream_seed": stream_seed}
    json.dump(tr, open(f"{a.out_dir}/{stem}_train.json", "w"), indent=1)
    print(f"{stem}: best_k = {best_k} (the last checkpoint)  fit {time.time()-t0:.0f}s")
