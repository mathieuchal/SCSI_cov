"""Validation log-scores of every saved SC-SI checkpoint of the paper run, with many posterior draws.

fin_exp.py selects the checkpoint of each fold by the Student-t daily log-score of the fold's 264 validation pairs,
computed with only J = 256 posterior draws per pair. This script recomputes, on exactly the same validation pairs
(same data set-up, replayed from fin_exp.py) and for every checkpoint of every fold, with J draws per pair (default
2e5, in blocks, the log-sum-exp being accumulated across blocks):
  tscore    Student-t daily log-score (nats / day), nu of the fold as in fin_exp.py   <- the selection criterion
  gscore    Gaussian daily log-score (nats / day)
  tempered  Wishart (N_forward) matrix log-score of the forward window (nats / window)
and the checkpoint each score selects among those computed. With --J 256 --block 256 the first block reproduces fin_exp.py's draws (seed 1),
hence its stored tscore exactly.

Writes results_validation_J{J}/{TAG}_fold{i}_val_J{J}.json (resumable per checkpoint) and a summary.

    python fin_val_scores.py                 # J = 2e5
    python fin_val_scores.py --J 4096 --folds 0 --ks 10
    python fin_val_scores.py --ks "0:8,10,12;1:2,4,6;2:4,6,8"     # the selected checkpoint and its two closest rivals
"""
import argparse, json, math, os, sys, time
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--J", type=int, default=200000, help="posterior draws per validation pair")
ap.add_argument("--block", type=int, default=2048, help="draws per pair per block")
ap.add_argument("--folds", default="0,1,2")
ap.add_argument("--split", default="validation", choices=["validation", "test"],
                help="score the fold's 264 validation pairs, or its test cases (per-case values saved in a .npz)")
ap.add_argument("--point", action="store_true", help="also score the point estimators (sample covariance, OAS, LW-NLS, "
                "RIE (BBP)), OAS/LW-NLS/BBP at the n of fin_exp.py's --shrink_n tuned, stored as 'point'")
ap.add_argument("--iwml", action="store_true", help="also score the IW-ML baseline (fitted on the fold's training windows "
                "as in fin_exp.py), stored as 'iw_ml'")
ap.add_argument("--ks", default="all", help="'all' (every saved checkpoint), a comma list, or per fold '0:8,10,12;1:2,4,6'")
my, rest = ap.parse_known_args()
PAPER_FLAGS = "--hidden 1024 --depth 4 --neff_scale 0.3 --nfe_min 3 --n_outer 30 --tag _mlp_w1024_d4_neff03_nfe6_o30"
sys.argv = ["fin_exp.py"] + PAPER_FLAGS.split() + rest
src = open("fin_exp.py").read()
g = {"__name__": "fin_val_scores", "__file__": os.path.join(HERE, "fin_exp.py")}
exec(compile(src[:src.index("rng = np.random.default_rng(args.seed)")], "fin_exp.py", "exec"), g)
args, R, d, NW, NF, T, dev, TAG, S_ = (g[k] for k in ("args", "R", "d", "NW", "NF", "T", "dev", "TAG", "S_"))
first_idx, fold_val_pairs, DT, train_tasks, IWPrior = g["first_idx"], g["fold_val_pairs"], g["DT"], g["train_tasks"], g["IWPrior"]
test_paths, make_cases = g["test_paths"], g["make_cases"]
SCSI, SCSIConfig, make_drift, oas_shrink, daily_t_logscore = (g[k] for k in ("SCSI", "SCSIConfig", "make_drift", "oas_shrink",
                                                                               "daily_t_logscore"))
nls_shrink, rie_shrink, mv_weights = g["nls_shrink"], g["rie_shrink"], g["mv_weights"]
SHRINK_NS = [14, 19, 25, 30, 38, 50, 63, 80, 100, 126, 200, 400]                   # as fin_exp.py (--shrink_n tuned)
N = max(int(round(NW * args.neff_scale)), d + 2)
NfE = max(int(round(NF * args.neff_scale)), d if args.nfe_min is None else args.nfe_min)
NU_GRID = [2.5, 3, 3.5, 4, 4.5, 5, 5.2, 6, 7, 8, 10, 15, 30, 100]                 # as fin_exp.py
OUT = os.path.join(HERE, f"results_{my.split}_J{my.J}")
os.makedirs(OUT, exist_ok=True)


def block_scores(Cs, Rf, Fwd, nu):
    """per pair and per day, log-densities of one block of draws Cs (M,B,d,d): Student-t and Gaussian daily (M,B,T),
    and the Wishart (N_forward) log-score of the forward window (M,B) up to C-free terms"""
    L = torch.linalg.cholesky(Cs)
    Bk = Cs.shape[1]
    z = torch.linalg.solve_triangular(L, Rf.unsqueeze(1).expand(-1, Bk, -1, -1).transpose(-1, -2), upper=False)
    maha = (z ** 2).sum(-2)                                                       # (M,B,T)
    logdet = 2 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)           # (M,B)
    sc = (nu - 2.0) / nu
    const_t = math.lgamma((nu + d) / 2) - math.lgamma(nu / 2) - 0.5 * d * math.log(nu * math.pi) - 0.5 * d * math.log(sc)
    lt = const_t - 0.5 * logdet.unsqueeze(-1) - 0.5 * (nu + d) * torch.log1p(maha / sc / nu)
    lg = -0.5 * (maha + logdet.unsqueeze(-1) + d * math.log(2 * math.pi))
    Ci = torch.cholesky_inverse(L)
    lw = -NfE / 2 * (torch.einsum("mbij,mji->mb", Ci, Fwd) + logdet)
    return lt, lg, lw


def score(draw, Cal_val, Rf_val, Fwd_val, nu):
    """the three log-scores (mean and between-pair se) of a sampler draw(b, gen) -> (M,b,d,d), J draws per pair in blocks
    (seed 1), the log-sum-exp being accumulated across blocks"""
    gen = torch.Generator(device=dev).manual_seed(1)
    At = Ag = Aw = None
    done = 0
    with torch.no_grad():
        while done < my.J:
            b = min(my.block, my.J - done)
            lt, lg, lw = block_scores(draw(b, gen), Rf_val, Fwd_val, nu)
            lt, lg, lw = torch.logsumexp(lt, 1), torch.logsumexp(lg, 1), torch.logsumexp(lw, 1)
            At = lt if At is None else torch.logaddexp(At, lt)
            Ag = lg if Ag is None else torch.logaddexp(Ag, lg)
            Aw = lw if Aw is None else torch.logaddexp(Aw, lw)
            done += b
    lJ = math.log(my.J)
    t_pp, g_pp, w_pp = ((At - lJ).mean(-1), (Ag - lJ).mean(-1), Aw - lJ)           # per pair
    return summarise(t_pp, g_pp, w_pp)


def summarise(t_pp, g_pp, w_pp):
    """means and between-pair se of the per-pair scores; the per-pair values are kept under '_pp' (saved in the .npz)"""
    se = lambda x: float(x.std() / math.sqrt(len(x)))
    return {"tscore": float(t_pp.mean()), "tscore_se": se(t_pp), "gscore": float(g_pp.mean()), "gscore_se": se(g_pp),
            "tempered": float(w_pp.mean()), "tempered_se": se(w_pp),
            "_pp": {"t": t_pp.cpu().numpy(), "g": g_pp.cpu().numpy(), "w": w_pp.cpu().numpy()}}


def save(res, path, arrays):
    """JSON without the per-pair values; per-pair values of every method into the .npz (test split)"""
    items = list(res.get("scores", {}).items()) + ([("iw_ml", res["iw_ml"])] if "iw_ml" in res else []) + list(res.get("point", {}).items())
    for nm, e in items:
        if "_pp" in e:
            for sc, v in e.pop("_pp").items():
                arrays[f"{'scsi_k' + nm if nm.isdigit() else nm.replace(' ', '_')}_{sc}"] = v
    json.dump(res, open(path, "w"), indent=1)
    if my.split == "test":
        np.savez(path.replace(".json", ".npz"), **arrays)


fy = [int(y) for y in args.folds.split(",")]
bounds = [(fy[i], fy[i + 1] if i + 1 < len(fy) else 2027) for i in range(len(fy))]
SUMMARY = os.path.join(OUT, "selected_checkpoints.json")
summary = json.load(open(SUMMARY)) if os.path.exists(SUMMARY) else {}
for fi in [int(f) for f in my.folds.split(",")]:
    y0, y1 = bounds[fi]
    tr_end = first_idx(y0)
    val_start = max(tr_end - int(round(args.val_years * 252)), NW)
    Cal_val, Fwd_val, meta_val, b_val = fold_val_pairs(val_start, tr_end, np.random.default_rng(args.seed + 10 * fi + 5))
    Rf_val = torch.tensor(np.stack([R[e + 1: e + 1 + NF][:, b_val[b]] for b, e in meta_val]), dtype=DT, device=dev)
    oas_val = oas_shrink(Cal_val, N)[:, None]
    nu = max(NU_GRID, key=lambda v: float(daily_t_logscore(Rf_val, oas_val, v).mean()))
    # evaluation set: the validation pairs, or the fold's test cases (RNG consumed exactly as fin_exp.py)
    frng = np.random.default_rng(args.seed + 10 * fi)
    Ce_tr = train_tasks(val_start, frng)                                            # the fold's training windows
    if my.split == "test":
        te_end = min(first_idx(y1), T)
        baskets, ends = test_paths(tr_end, te_end, frng)
        E_cal, E_fwd, E_meta = make_cases(baskets, ends)
        E_rf = torch.tensor(np.stack([R[e + 1: e + 1 + NF][:, baskets[b]] for b, e in E_meta]), dtype=DT, device=dev)
    else:
        E_cal, E_fwd, E_meta, E_rf = Cal_val, Fwd_val, meta_val, Rf_val
    ck_dir = f"results/{TAG}_fold{fi}_ckpt"
    ks = sorted(int(f[1:-3]) for f in os.listdir(ck_dir) if f.endswith(".pt"))
    want = dict(x.split(":") for x in my.ks.split(";")).get(str(fi), "") if ":" in my.ks else my.ks
    ks = ks if want == "all" else [k for k in ks if str(k) in want.split(",")]
    path = os.path.join(OUT, f"{TAG}_fold{fi}_{'val' if my.split == 'validation' else 'test'}_J{my.J}.json")
    res = json.load(open(path)) if os.path.exists(path) else {"fold": fi, "split": my.split, "J": my.J, "nu": nu,
                                                             "n_pairs": len(E_cal), "N": N, "N_forward": NfE, "scores": {}}
    npz = path.replace(".json", ".npz")
    arrays = dict(np.load(npz)) if os.path.exists(npz) else {"meta": np.asarray(E_meta)}
    stored = json.load(open(f"results/{TAG}_fold{fi}_val.json")).get(f"tscore_nu{nu:g}", {})
    print(f"=== fold {fi}: {len(E_cal)} {my.split} pairs, nu = {nu}, checkpoints {ks}, J = {my.J}", flush=True)
    cfg = SCSIConfig(N=N, d=d, kappa=1.0, n_outer=args.n_outer, steps_first=args.steps_first, steps_outer=args.steps_outer,
                     seed=args.seed + fi, init="deconv", log_prior_inflate=1.5, threads=args.threads, n_recon=6,
                     device=str(dev), hidden=args.hidden, depth=args.depth, activation=args.activation,
                     n_sde_steps=args.n_sde_steps)
    model = SCSI(cfg)
    for k in ks:
        if str(k) in res["scores"]:
            continue
        t0 = time.time()
        zk = torch.load(f"{ck_dir}/k{k}.pt", map_location="cpu")
        model.ema_net = make_drift("mlp", S_.p, zk["mu"], zk["sd"], hidden=zk.get("hidden", args.hidden),
                                   depth=zk.get("depth", args.depth), activation=zk.get("activation", args.activation)).to(dev)
        model.ema_net.load_state_dict(zk["state"]); model.ema_net.eval()
        res["scores"][str(k)] = score(lambda b, gen: model.sample_posterior(E_cal, b, gen=gen).to(dev),
                                      E_cal, E_rf, E_fwd, nu) | {"sec": time.time() - t0}
        if my.split == "validation":
            res["scores"][str(k)]["tscore_J256_stored"] = stored.get(str(k))
        save(res, path, arrays)
        e = res["scores"][str(k)]
        print(f"  k={k:2d}  tscore {e['tscore']:.4f} (J=256 stored, validation {stored.get(str(k), float('nan')):.4f})  gscore "
              f"{e['gscore']:.4f}  tempered {e['tempered']:.3f}  ({e['sec']:.0f}s)", flush=True)
    if my.iwml and "iw_ml" not in res:
        t0 = time.time()
        iw = IWPrior(Ce_tr, N, iters=600)
        res["iw_ml"] = score(lambda b, gen: iw.sample_posterior(E_cal, b, gen=gen), E_cal, E_rf, E_fwd, nu) | {"sec": time.time() - t0}
        save(res, path, arrays)
        e = res["iw_ml"]
        print(f"  IW-ML  tscore {e['tscore']:.4f}  gscore {e['gscore']:.4f}  tempered {e['tempered']:.3f}  ({e['sec']:.0f}s)", flush=True)
    if my.point and "point" not in res:
        res["point"] = {}
        for nm, f in (("SCM", None), ("OAS shrinkage", oas_shrink), ("LW nonlinear shrinkage", nls_shrink), ("BBP", rie_shrink)):
            if f is None:
                C, n = E_cal, None
            else:                                   # n as fin_exp.py --shrink_n tuned: min mean log min-variance variance
                vv = {m: float(torch.log(torch.einsum("mi,mij,mj->m", mv_weights(f(Cal_val, m)), Fwd_val,
                                                      mv_weights(f(Cal_val, m)))).mean()) for m in SHRINK_NS}
                n = min(vv, key=vv.get); C = f(E_cal, n)                         # n tuned on validation, applied to E
            with torch.no_grad():                   # a point estimate: one matrix, the score does not depend on J
                lt, lg, lw = block_scores(C[:, None], E_rf, E_fwd, nu)
            res["point"][nm] = {"n": n} | summarise(lt[:, 0].mean(-1), lg[:, 0].mean(-1), lw[:, 0])
            e = res["point"][nm]
            print(f"  {nm:24s} n={n}  tscore {e['tscore']:.4f}  gscore {e['gscore']:.4f}  tempered {e['tempered']:.3f}", flush=True)
        save(res, path, arrays)
    if not ks or my.split == "test":
        continue
    sc = {int(k): v for k, v in res["scores"].items()}
    sel = {m: max(sc, key=lambda k: sc[k][m]) for m in ("tscore", "gscore", "tempered")}
    sel["tscore_J256_stored"] = max(stored, key=stored.get) if stored else None
    res["selected"] = {m: (int(v) if v is not None else None) for m, v in sel.items()}
    save(res, path, arrays)
    summary[str(fi)] = res["selected"]
    print(f"  fold {fi} selected k: {res['selected']}", flush=True)
if summary:
    json.dump(summary, open(SUMMARY, "w"), indent=1)
    print("summary:", summary)
