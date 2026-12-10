"""Evaluation of the toy runs: the log-score and the W1 of SC-SI next to the references (the oracle posterior and the
IW-ML baseline), on the protocol of evaluation/protocol.py.

    python evaluate.py logscore [--data inf|M5000] [--toys a,b] [--tag TAG] [--ks grid|all|best|k1,k2] [--J ...]
    python evaluate.py w1       [the same options]

For each toy (default: the runs of --data on disk), it computes what the results files do not hold yet:
  1. the references: oracle and IW-ML. log-score: on the report pairs ({toy}_logscore.json), and on the selection
     pairs when they differ ("val_ref" of the run's _train.json); W1: the oracle sampling floor and IW-ML
     ({toy}_W1.json; the oracle reference draws are built once and cached in {toy}_ref.pt)
  2. the trajectory of the run: SC-SI at every checkpoint of --ks, into its _train.json (val_curve, w1_curve_*)
  3. best_k: with finite data, the argmax of the log-score trajectory (run `logscore` before `w1`); M=inf, the run's
     own (the last checkpoint)
  4. SC-SI at best_k, next to the references: entry "scsi" (production run) or "scsi_{tag}" (--tag, another run)
Every results file records its protocol and refuses another one; the validation pairs' seed is read from the file
(evaluation/results.py). Nothing is recomputed: rerunning a finished evaluation changes no file.

--ks: grid (paths.GRID, the M=inf default), all (every checkpoint on disk: finite data and spectral runs), best (no
trajectory), or a comma list; best_k is always scored. Examples:
    python evaluate.py logscore                                       # the M=inf runs
    python evaluate.py w1
    python evaluate.py logscore --data M5000 --J 200000 --no_report   # trajectory and best_k at a reduced budget,
    python evaluate.py logscore --data M5000 --ks best                # then the value at best_k at J=2e6
    python evaluate.py w1 --data M5000
    python evaluate.py logscore --toys iw_ri_d8_inf --tag spectral_follmer
"""
import argparse, gc, time
import torch
from backend.toys import make_toy
from evaluation.protocol import LogScoreProtocol, W1Protocol
from evaluation.results import Results
from evaluation.runs import checkpoints, select_toys
from evaluation.toy_data import val_pairs, iwml_logscore_fit, make_testset, iwml_w1
from evaluation.logscore import log_score_oracle, log_score_iwml, log_score_scsi
from evaluation.w1 import AGGS, get_reference, stats_np, w1_oracle_floor, w1_iwml, w1_scsi
import paths


# ----------------------------------------------------------------------------------------------------------------- #
# log-score
# ----------------------------------------------------------------------------------------------------------------- #
def logscore_references(res, ref, seed, iw_seed, toy, a, device):
    """oracle and IW-ML on the pairs of seed, into the dict ref of the results file res (what is missing); with M=inf,
    IW-ML is fitted on the Ce drawn after the report pairs, Generator(iw_seed) (toy_data.iwml_logscore_fit)"""
    Ce_cal, Ce_val = val_pairs(toy, a.n_val, seed, device)
    if "oracle" not in ref:
        ref |= log_score_oracle(toy, Ce_cal, Ce_val, a.J, device, a.hmc_chains, a.warmup); res.save()
        o = ref["oracle"]
        print(f"  oracle {o['mean']:.3f} +- {o['se']:.3f}  (ESS min {min(o['ess']):.0f}, {o['sec']:.0f}s)"
              + (f"  exact {ref['oracle_exact']['mean']:.3f}" if "oracle_exact" in ref else ""), flush=True)
    if "iw_ml" not in ref and not a.no_iw:
        iw = iwml_logscore_fit(toy, a.n_val, iw_seed, device)
        ref["iw_ml"] = log_score_iwml(iw, Ce_cal, Ce_val, a.J, device); res.save()
        print(f"  iw_ml {ref['iw_ml']['mean']:.3f}  ({ref['iw_ml']['sec']:.0f}s)", flush=True)
    res.save()


def evaluate_logscore(toy, a, device):
    name, R = toy.name, paths.res_dir(toy.name)
    tag = a.tag or paths.tag(name); stem = f"{name}_{tag}"
    ekey = "scsi" if tag == paths.tag(name) else f"scsi_{tag}"             # entry of the value at best_k
    finite = toy.M != -1                                                   # best_k = argmax of the trajectory
    run = Results(f"{R}/{stem}_train.json")
    report = Results(f"{R}/{name}_logscore.json", header={"toy": name, "N": toy.N, "d": toy.d})
    seed_sel, seed_rep = run.pair_seed("val_curve_", a.select_seed), report.pair_seed("", a.report_seed)
    shared = seed_sel == seed_rep
    ks = checkpoints(R, stem, a.ks or ("all" if finite or tag == paths.SPECTRAL_TAG else "grid"))
    if not finite and a.ks != "best":
        ks = sorted({*ks, run.data["best_k"]})                            # M=inf: best_k is known, on the trajectory too
    t_toy = time.time()

    # 1. references on the report pairs
    if not a.no_report:
        report.check("", J=a.J, n_val=a.n_val, val_seed=seed_rep)
        print(f"--- {name}, report pairs (val_seed {seed_rep}), J={a.J}", flush=True)
        logscore_references(report, report.data, seed_rep, seed_rep, toy, a, device)

    # 2. trajectory on the selection pairs (and their references when they differ from the report pairs)
    entries = {}                                                           # SC-SI scored now on the selection pairs
    if ks:
        run.check("val_curve_", J=a.J, n_val=a.n_val, val_seed=seed_sel)
        if not shared:
            print(f"--- {name}, selection pairs (val_seed {seed_sel}), J={a.J}", flush=True)
            logscore_references(run, run.data.setdefault("val_ref", {}), seed_sel, seed_rep, toy, a, device)
        vc = {int(k): v for k, v in run.data.get("val_curve", {}).items()}
        pt = {int(k): v for k, v in run.data.get("val_curve_per_task", {}).items()}
        todo = [k for k in ks if k not in vc]
        print(f"--- {stem}: trajectory, {len(ks)} checkpoints ({len(todo)} to score), selection pairs "
              f"(val_seed {seed_sel}), J={a.J}", flush=True)
        if todo:
            Ce_cal, Ce_val = val_pairs(toy, a.n_val, seed_sel, device)
        for k in todo:
            e = entries[k] = log_score_scsi(toy, f"{R}/{stem}_k{k}.pt", Ce_cal, Ce_val, a.J, device, a.threads, a.chunk)
            vc[k], pt[k] = e["mean"], e["per_task"]
            run.data["val_curve"] = {str(x): vc[x] for x in sorted(vc)}
            run.data["val_curve_per_task"] = {str(x): pt[x] for x in sorted(pt)}
            run.save()
            ref = run.data.get("val_ref", {}).get("oracle")
            print(f"  k={k:5d}  scsi {vc[k]:.3f}" + (f"  (- oracle {vc[k] - ref['mean']:+.3f})" if ref else "")
                  + f"  {e['sec']:.0f}s", flush=True)

    # 3. best_k
    if finite:
        vc = {int(k): v for k, v in run.data["val_curve"].items()}
        run.data["best_k"] = max(vc, key=vc.get)
        run.save()
    best_k = run.data["best_k"]
    print(f"  {stem}: best_k = {best_k}" + (" (argmax of val_curve)" if finite else " (the run's own)"), flush=True)

    # 4. SC-SI at best_k on the report pairs
    if a.no_report:
        return
    doc = report.data
    if (doc.get(ekey, {}).get("tag"), doc.get(ekey, {}).get("k")) != (tag, best_k):
        if shared and best_k in entries:
            e = entries[best_k]
        else:
            Ce_cal, Ce_val = val_pairs(toy, a.n_val, seed_rep, device)
            e = log_score_scsi(toy, f"{R}/{stem}_k{best_k}.pt", Ce_cal, Ce_val, a.J, device, a.threads, a.chunk)
        doc[ekey] = {"tag": tag, "k": best_k} | e
        print(f"  report: scsi k={best_k} {e['mean']:.3f}" + (f"  (- oracle {e['mean'] - doc['oracle']['mean']:+.3f})"
              if "oracle" in doc else ""), flush=True)
    report.save()
    print(f"  done {stem} in {time.time() - t_toy:.0f}s", flush=True)


# ----------------------------------------------------------------------------------------------------------------- #
# W1
# ----------------------------------------------------------------------------------------------------------------- #
def w1_reference(toy, a, device="cpu"):
    """(Ce, reference statistics) of the test tasks"""
    _, Ce = make_testset(toy, a.n_test)
    Ce = Ce.to(device)
    ref_C, diag = get_reference(toy, Ce, a.n_ref, f"{paths.res_dir(toy.name)}/{toy.name}_ref.pt")
    if "rhat" in diag:
        print("  reference R-hat (max over tasks):", {k: round(v["max"], 3) for k, v in diag["rhat"].items()}, flush=True)
    return Ce, stats_np(ref_C, Ce)


def evaluate_w1(toy, a, device):
    name, R = toy.name, paths.res_dir(toy.name)
    tag = a.tag or paths.tag(name); stem = f"{name}_{tag}"
    ekey = "scsi" if tag == paths.tag(name) else f"scsi_{tag}"
    print(f"--- {name}", flush=True)
    if a.ref_only:
        w1_reference(toy, a); return
    t_toy = time.time()
    protocol = {"n_test": a.n_test, "n_ref": a.n_ref, "J": a.J}
    W = Results(f"{R}/{name}_W1.json", header={"toy": name, **protocol, "N": toy.N, "d": toy.d})
    W.check("", **protocol)
    for agg in AGGS:
        W.data.setdefault(agg, {})

    # 1. references: the oracle sampling floor and IW-ML
    todo = [m for m in ("oracle", "iw_ml") if not all(m in W.data[agg] for agg in AGGS)]
    if todo:
        Ce, ref_stats = w1_reference(toy, a)
        for m in todo:
            s = w1_oracle_floor(ref_stats) if m == "oracle" else w1_iwml(iwml_w1(toy), Ce, a.J, ref_stats)
            for agg in AGGS:
                W.data[agg][m] = s[agg]
            W.save()
            print(f"  {m}: mean {s['mean']['value']:.4f}  median {s['median']['value']:.4f}", flush=True)

    # 2-4. trajectory of the run, then SC-SI at best_k (set by the log-score with finite data)
    run = Results(f"{R}/{stem}_train.json")
    best_k = run.data["best_k"]
    if run.data.get("w1_curve_J") is not None:
        run.check("w1_curve_", **protocol)
    curves = {agg: {int(k): v for k, v in run.data.get(f"w1_curve_{agg}", {}).items()} for agg in AGGS}
    need_best = any((W.data[agg].get(ekey, {}).get("tag"), W.data[agg].get(ekey, {}).get("k")) != (tag, best_k) for agg in AGGS)
    ks = sorted({*checkpoints(R, stem, a.ks or ("all" if toy.M != -1 or tag == paths.SPECTRAL_TAG else "grid")), best_k})
    todo = [k for k in ks if not all(k in curves[agg] for agg in AGGS) or (k == best_k and need_best)]
    print(f"--- {stem}: {len(ks)} checkpoints ({len(todo)} to score), best_k = {best_k}", flush=True)
    if todo:
        Ce, ref_stats = w1_reference(toy, a, device)
    for k in todo:
        t0 = time.time()
        s = w1_scsi(toy, f"{R}/{stem}_k{k}.pt", Ce, a.J, ref_stats, a.threads, a.chunk)
        for agg in AGGS:
            curves[agg][k] = s[agg]["value"]
            run.data[f"w1_curve_{agg}"] = {str(x): curves[agg][x] for x in sorted(curves[agg])}
        run.data.update({f"w1_curve_{x}": v for x, v in protocol.items()})
        run.save()
        if k == best_k:
            for agg in AGGS:
                W.data[agg][ekey] = {"tag": tag, "k": k, **s[agg]}
            W.save()
        print(f"  k={k:5d}  mean {s['mean']['value']:.4f}  median {s['median']['value']:.4f}  ({time.time() - t0:.0f}s)"
              + ("  -> _W1.json" if k == best_k else ""), flush=True)
        gc.collect(); torch.cuda.empty_cache()
    print(f"  done {stem} in {time.time() - t_toy:.0f}s", flush=True)


# ----------------------------------------------------------------------------------------------------------------- #
if __name__ == "__main__":
    LS, W1 = LogScoreProtocol(), W1Protocol()
    ap = argparse.ArgumentParser(description="log-score or W1 of the toy runs (see the module docstring)")
    ap.add_argument("metric", choices=["logscore", "w1"])
    ap.add_argument("--toys", default=None, help="comma-separated toy names (default: the runs of --data on disk)")
    paths.add_data_arg(ap)
    ap.add_argument("--tag", default=None, help="run to evaluate, {toy}_{tag} (default: the production run, paths.tag); "
                    "another run's value at best_k goes to the entry 'scsi_{tag}' instead of 'scsi'")
    ap.add_argument("--ks", default=None, help="'grid' | 'all' | 'best' | comma list (default: grid for M=inf, all else)")
    ap.add_argument("--J", type=int, default=None, help=f"posterior draws per pair / task, for every method "
                    f"(default: log-score {LS.J}, W1 {W1.J})")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads (default: log-score 4, W1 26)")
    ap.add_argument("--chunk", type=int, default=131072, help="SC-SI sampler batch (draws per forward pass)")
    g = ap.add_argument_group("log-score")
    g.add_argument("--n_val", type=int, default=LS.n_val, help="validation pairs")
    g.add_argument("--select_seed", type=int, default=LS.select_seed, help="seed of the selection pairs of a new file "
                   "(an existing file keeps the seed it records)")
    g.add_argument("--report_seed", type=int, default=LS.report_seed, help="seed of the report pairs of a new file")
    g.add_argument("--no_report", action="store_true", help="trajectory and best_k only (no {toy}_logscore.json)")
    g.add_argument("--no_iw", action="store_true", help="skip the IW-ML baseline")
    g.add_argument("--hmc_chains", type=int, default=LS.hmc_chains, help="HMC chains per pair for the non-conjugate oracles")
    g.add_argument("--warmup", type=int, default=LS.hmc_warmup)
    g = ap.add_argument_group("W1")
    g.add_argument("--n_test", type=int, default=W1.n_test, help="test tasks")
    g.add_argument("--n_ref", type=int, default=W1.n_ref, help="reference draws per task (the cache ignores it)")
    g.add_argument("--ref_only", action="store_true", help="only build the reference caches {toy}_ref.pt")
    a = ap.parse_args()
    logscore = a.metric == "logscore"
    a.J = a.J or (LS.J if logscore else W1.J)
    a.threads = a.threads or (4 if logscore else 26)
    torch.set_num_threads(a.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if logscore:                                                            # log-score: TF32 matmuls throughout
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    for name in select_toys(a.toys, a.data):
        (evaluate_logscore if logscore else evaluate_w1)(make_toy(name), a, device)
