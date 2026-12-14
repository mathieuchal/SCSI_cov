"""Evaluation of the toy runs: the log-score and the W1 of SC-SI next to the references (the oracle posterior and the
IW-ML baseline), on the protocol of evaluation/protocol.py.

    python evaluate.py logscore [--data inf|M5000] [--toys a,b] [--tag TAG] [--ks grid|all|best|k1,k2] [--J ...]
    python evaluate.py w1       [the same options]

For each toy (default: the runs of --data on disk), it computes what the results files do not hold yet:
  log-score, two steps on two sets of validation pairs (the same set for the versioned M=inf files):
    selection (logscore_select)  the trajectory: SC-SI at every checkpoint of --ks on the selection pairs, J_select
                                 draws, into the run's _train.json; then best_k: with finite data the argmax of the
                                 trajectory, with M=inf the run's own (the last checkpoint)
    report (logscore_report)     on the report pairs, J draws, into {toy}_logscore.json (read by the paper table): the
                                 references, oracle and IW-ML, and SC-SI at best_k
  W1, two steps on the same test tasks (the oracle reference draws are cached in {toy}_ref.pt):
    trajectory (w1_trajectory)   SC-SI at the checkpoints of --ks and at best_k, into the run's _train.json (best_k:
                                 with finite data set by the log-score, so run `logscore` first)
    report (w1_report)           into {toy}_W1.json: the references, the oracle sampling floor and IW-ML, and SC-SI
                                 at best_k
SC-SI at best_k goes to the entry "scsi" (the production run) or "scsi_{tag}" (--tag, another run of the toy).
Every results file records its protocol and refuses another one; the validation pairs' seed is read from the file
(evaluation/results.py). Nothing is recomputed: rerunning a finished evaluation changes no file.

--ks: grid (paths.GRID, the M=inf default), all (every checkpoint on disk, the finite-data default), best (no
trajectory), or a comma list (evaluation/runs.trajectory_checkpoints); the trajectory also holds best_k when it is known (M=inf,
and W1), and the report always scores best_k. Examples:
    python evaluate.py logscore                                       # the M=inf runs
    python evaluate.py w1
    python evaluate.py logscore --data M5000 --J_select 200000        # trajectory at J=2e5, value at best_k at 2e6
    python evaluate.py w1 --data M5000
    python evaluate.py logscore --toys iw_ri_d8_inf --tag spectral_follmer --ks all --J_select 200000
"""
import argparse, gc, json, os, time
import torch
from backend.toys import make_toy
from evaluation.protocol import LogScoreProtocol, W1Protocol
from evaluation.results import Results
from evaluation.runs import trajectory_checkpoints, select_toys
from evaluation.toy_data import val_pairs, iwml_logscore_fit, make_testset, iwml_w1
from evaluation.logscore import log_score_oracle, log_score_iwml, log_score_scsi
from evaluation.w1 import AGGS, get_reference, stats_np, w1_oracle_floor, w1_iwml, w1_scsi, iwml_draws, scsi_draws
from evaluation.energy import log_features, energy_summary, energy_oracle_floor
import paths


# ------------------------------------------------------------------------------------------------ #
# the run evaluated
# ------------------------------------------------------------------------------------------------ #
def run_of(toy, a):
    """(results folder, tag, stem = {toy}_{tag}, entry of the value at best_k): the production run (paths.tag), or
    another run of the toy with --tag, whose value at best_k goes to "scsi_{tag}" instead of "scsi"."""
    tag = a.tag or paths.tag(toy.name)
    return paths.res_dir(toy.name, a.space), tag, f"{toy.name}_{tag}", "scsi" if tag == paths.tag(toy.name) else f"scsi_{tag}"


REFERENCES = ("oracle", "oracle_exact", "iw_ml")


def copy_references(toy, a, kind):
    """a run of another space (--space factor-space): its results file {toy}_{kind}.json starts from the log-space one,
    which holds the references (the oracle and IW-ML do not depend on the chart of SC-SI): its header and protocol and
    the reference entries, not the SC-SI ones. Then only SC-SI is computed, on the same pairs / tasks. The caches of
    the reference draws and of the IW-ML fit are read from log-space too (paths.res_dir(toy.name))."""
    src, dst = f"{paths.res_dir(toy.name)}/{toy.name}_{kind}.json", f"{paths.res_dir(toy.name, a.space)}/{toy.name}_{kind}.json"
    if a.space == "log-space" or os.path.exists(dst) or not os.path.exists(src):
        return
    d = json.load(open(src))
    if kind == "logscore":
        out = {k: v for k, v in d.items() if not k.startswith("scsi")}
    else:                                                                   # {agg: {method: entry}} (W1, energy)
        out = {k: ({m: e for m, e in v.items() if m in REFERENCES} if k in AGGS else v) for k, v in d.items()}
    json.dump(out, open(dst, "w"), indent=1)


def scored_at(entry, tag, k):
    """whether the results entry (a dict, empty if missing) is SC-SI of run tag at checkpoint k"""
    return entry.get("tag") == tag and entry.get("k") == k


# ------------------------------------------------------------------------------------------------ #
# log-score
# ------------------------------------------------------------------------------------------------ #
def logscore_select(toy, a, device):
    """Selection: the SC-SI log-score of the checkpoints of --ks on the selection pairs (J_select draws), into the
    run's _train.json ("val_curve", "val_curve_per_task"), then best_k: with finite data the argmax of this
    trajectory, with M=inf the run's own (the last checkpoint). -> best_k"""
    R, tag, stem, _ = run_of(toy, a)
    finite = toy.M != -1
    train_file = Results(f"{R}/{stem}_train.json")
    seed = train_file.pair_seed("val_curve_", a.select_seed)
    ks = trajectory_checkpoints(R, stem, a.ks, finite, None if finite else train_file.data["best_k"])   # finite: best_k is to come
    if ks:
        train_file.check("val_curve_", J=a.J_select, n_val=a.n_val, val_seed=seed)
        vc, pt = train_file.get_val_curve(), train_file.get_val_curve_per_task()

        todo = [k for k in ks if k not in vc]
        print(f"--- {stem}: trajectory, {len(ks)} checkpoints ({len(todo)} to score), selection pairs "
              f"(val_seed {seed}), J={a.J_select}", flush=True)
        if todo:
            Ce_cal, Ce_val = val_pairs(toy, a.n_val, seed, device)
        for k in todo:
            e = log_score_scsi(toy, f"{R}/{stem}_k{k}.pt", Ce_cal, Ce_val, a.J_select, device, a.threads, a.chunk)
            vc[k], pt[k] = e["mean"], e["per_task"]
            train_file.data["val_curve"] = {str(x): vc[x] for x in sorted(vc)}
            train_file.data["val_curve_per_task"] = {str(x): pt[x] for x in sorted(pt)}
            train_file.save()
            print(f"  k={k:5d}  scsi {vc[k]:.3f}  {e['sec']:.0f}s", flush=True)
    if finite:
        vc = train_file.get_val_curve()
        train_file.data["best_k"] = max(vc, key=vc.get)
        train_file.save()
    best_k = train_file.data["best_k"]
    print(f"  {stem}: best_k = {best_k}" + (" (argmax of val_curve)" if finite else " (the run's own)"), flush=True)
    return best_k


def logscore_report(toy, best_k, a, device):
    """Report: the references (oracle, IW-ML) and SC-SI at best_k on the report pairs (J draws), into
    {toy}_logscore.json, the file read by the paper table. With M=inf, IW-ML is fitted on the Ce drawn after these
    pairs (toy_data.iwml_logscore_fit)."""
    R, tag, stem, ekey = run_of(toy, a)
    logscore_file = Results(f"{R}/{toy.name}_logscore.json", header={"toy": toy.name, "N": toy.N, "d": toy.d})
    seed = logscore_file.pair_seed("", a.report_seed)
    logscore_file.check("", J=a.J, n_val=a.n_val, val_seed=seed)
    doc = logscore_file.data
    print(f"--- {toy.name}: report pairs (val_seed {seed}), J={a.J}", flush=True)

    Ce_cal, Ce_val = val_pairs(toy, a.n_val, seed, device)
    if "oracle" not in doc:
        doc |= log_score_oracle(toy, Ce_cal, Ce_val, a.J, device, a.hmc_chains, a.warmup)
        o = doc["oracle"]
        print(f"  oracle {o['mean']:.3f} +- {o['se']:.3f}  (ESS min {min(o['ess']):.0f}, {o['sec']:.0f}s)"
              + (f"  exact {doc['oracle_exact']['mean']:.3f}" if "oracle_exact" in doc else ""), flush=True)

    if "iw_ml" not in doc and not a.no_iw:
        iw = iwml_logscore_fit(toy, a.n_val, seed, device)
        doc["iw_ml"] = log_score_iwml(iw, Ce_cal, Ce_val, a.J, device)
        print(f"  iw_ml {doc['iw_ml']['mean']:.3f}  ({doc['iw_ml']['sec']:.0f}s)", flush=True)

    if not scored_at(doc.get(ekey, {}), tag, best_k):
        e = log_score_scsi(toy, f"{R}/{stem}_k{best_k}.pt", Ce_cal, Ce_val, a.J, device, a.threads, a.chunk)
        doc[ekey] = {"tag": tag, "k": best_k} | e
        print(f"  scsi k={best_k} {e['mean']:.3f}" + (f"  (- oracle {e['mean'] - doc['oracle']['mean']:+.3f})"
              if "oracle" in doc else ""), flush=True)
    logscore_file.save()


def evaluate_logscore(toy, a, device):
    t0 = time.time()
    best_k = logscore_select(toy, a, device)
    logscore_report(toy, best_k, a, device)
    print(f"  done {toy.name} in {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------ #
# W1
# ------------------------------------------------------------------------------------------------ #
def w1_reference(toy, a, device="cpu"):
    """(Ce, reference statistics) of the test tasks"""
    _, Ce = make_testset(toy, a.n_test)
    Ce = Ce.to(device)
    ref_C, diag = get_reference(toy, Ce, a.n_ref, f"{paths.res_dir(toy.name)}/{toy.name}_ref.pt")
    if "rhat" in diag:
        print("  reference R-hat (max over tasks):", {k: round(v["max"], 3) for k, v in diag["rhat"].items()}, flush=True)
    return Ce, stats_np(ref_C, Ce)


def w1_protocol(a):
    return {"n_test": a.n_test, "n_ref": a.n_ref, "J": a.J}


def w1_trajectory(toy, a, device):
    """Trajectory: the W1 of SC-SI at the checkpoints of --ks and at best_k (none with --ks best), on the test tasks, into the run's
    _train.json ("w1_curve_mean", "w1_curve_median"). best_k is the run's (with finite data, set by the log-score:
    run `logscore` first). -> best_k"""
    R, tag, stem, _ = run_of(toy, a)
    train_file = Results(f"{R}/{stem}_train.json")
    best_k = train_file.data["best_k"]
    ks = trajectory_checkpoints(R, stem, a.ks, toy.M != -1, best_k)
    curves = {agg: {int(k): v for k, v in train_file.data.get(f"w1_curve_{agg}", {}).items()} for agg in AGGS}
    todo = [k for k in ks if not all(k in curves[agg] for agg in AGGS)]
    print(f"--- {stem}: trajectory, {len(ks)} checkpoints ({len(todo)} to score), best_k = {best_k}", flush=True)
    if todo:
        train_file.check("w1_curve_", **w1_protocol(a))
        Ce, ref_stats = w1_reference(toy, a, device)
    for k in todo:
        t0 = time.time()
        s = w1_scsi(toy, f"{R}/{stem}_k{k}.pt", Ce, a.J, ref_stats, a.threads, a.chunk)
        for agg in AGGS:
            curves[agg][k] = s[agg]["value"]
            train_file.data[f"w1_curve_{agg}"] = {str(x): curves[agg][x] for x in sorted(curves[agg])}
        train_file.save()
        print(f"  k={k:5d}  mean {s['mean']['value']:.4f}  median {s['median']['value']:.4f}  ({time.time() - t0:.0f}s)",
              flush=True)
    return best_k


def has_w1(w1_file, method):
    """whether {toy}_W1.json holds method, under both aggregations over the test tasks (AGGS: mean and median)"""
    return all(method in w1_file.data.get(agg, {}) for agg in AGGS)


def put_w1(w1_file, method, w1, **info):
    """store the summary of method, w1 = {agg: {"value", ...}} (w1.w1_summary, energy.energy_summary), in {toy}_W1.json
    or {toy}_energy.json, whose layout is {agg: {method: entry}}; info (tag, k) goes first in the entry"""
    for agg in AGGS:
        if agg not in w1_file.data:
            w1_file.data[agg] = {}
        w1_file.data[agg][method] = {**info, **w1[agg]}
    w1_file.save()
    print(f"  {method}: mean {w1['mean']['value']:.4f}  median {w1['median']['value']:.4f}", flush=True)


def w1_report(toy, best_k, a, device):
    """Report: the W1 of the references and of SC-SI at best_k on the test tasks, into {toy}_W1.json (read by the
    paper tables). Each method is computed only if the file does not hold it yet."""
    R, tag, stem, ekey = run_of(toy, a)
    w1_file = Results(f"{R}/{toy.name}_W1.json", header={"toy": toy.name, **w1_protocol(a), "N": toy.N, "d": toy.d})
    w1_file.check("", **w1_protocol(a))

    # 1. the references, on the CPU: Ce of the test tasks and the statistics of their oracle reference draws
    if not (has_w1(w1_file, "oracle") and has_w1(w1_file, "iw_ml")):
        Ce, ref_stats = w1_reference(toy, a)
        if not has_w1(w1_file, "oracle"):                 # sampling floor: W1 between two halves of the oracle draws
            put_w1(w1_file, "oracle", w1_oracle_floor(ref_stats))
        if not has_w1(w1_file, "iw_ml"):                  # posterior of the inverse-Wishart prior fitted by ML
            put_w1(w1_file, "iw_ml", w1_iwml(iwml_w1(toy), Ce, a.J, ref_stats))

    # 2. SC-SI at best_k (recomputed when the entry holds another checkpoint or another run)
    if not all(scored_at(w1_file.data.get(agg, {}).get(ekey, {}), tag, best_k) for agg in AGGS):
        Ce, ref_stats = w1_reference(toy, a, device)
        put_w1(w1_file, ekey, w1_scsi(toy, f"{R}/{stem}_k{best_k}.pt", Ce, a.J, ref_stats, a.threads, a.chunk),
               tag=tag, k=best_k)


# ------------------------------------------------------------------------------------------------ #
# energy distance (the whole matrix, log-Euclidean coordinates): references and SC-SI at best_k
# ------------------------------------------------------------------------------------------------ #
def evaluate_energy(toy, a, device):
    """into {toy}_energy.json, on the test tasks and with the draws of the W1: the oracle sampling floor, IW-ML and
    SC-SI at best_k (energy.py); each computed only if the file does not hold it yet"""
    R, tag, stem, ekey = run_of(toy, a)
    best_k = Results(f"{R}/{stem}_train.json").data["best_k"]
    e_file = Results(f"{R}/{toy.name}_energy.json", header={"toy": toy.name, **w1_protocol(a), "N": toy.N, "d": toy.d})
    e_file.check("", **w1_protocol(a))
    todo = [m for m in ("oracle", "iw_ml") if not has_w1(e_file, m)]
    scsi_todo = not all(scored_at(e_file.data.get(agg, {}).get(ekey, {}), tag, best_k) for agg in AGGS)
    print(f"--- {toy.name}: energy distance, {', '.join(todo + ([ekey] if scsi_todo else [])) or 'nothing'} to compute", flush=True)
    if not (todo or scsi_todo):
        return
    _, Ce = make_testset(toy, a.n_test)
    ref_C, _ = get_reference(toy, Ce, a.n_ref, f"{paths.res_dir(toy.name)}/{toy.name}_ref.pt")
    ref_x = log_features(ref_C)
    if "oracle" in todo:
        put_w1(e_file, "oracle", energy_oracle_floor(ref_x))
    if "iw_ml" in todo:
        put_w1(e_file, "iw_ml", energy_summary(log_features(iwml_draws(iwml_w1(toy), Ce, a.J)), ref_x))
    if scsi_todo:
        Cs = scsi_draws(toy, f"{R}/{stem}_k{best_k}.pt", Ce.to(device), a.J, a.threads, a.chunk)
        put_w1(e_file, ekey, energy_summary(log_features(Cs), ref_x), tag=tag, k=best_k)


def evaluate_w1(toy, a, device):
    print(f"--- {toy.name}", flush=True)
    if a.ref_only:
        return w1_reference(toy, a)
    t0 = time.time()
    best_k = w1_trajectory(toy, a, device)
    w1_report(toy, best_k, a, device)
    print(f"  done {toy.name} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    LS, W1 = LogScoreProtocol(), W1Protocol()
    ap = argparse.ArgumentParser(description="log-score or W1 of the toy runs (see the module docstring)")
    ap.add_argument("metric", choices=["logscore", "w1", "energy"])
    ap.add_argument("--toys", default=None, help="comma-separated toy names (default: the runs of --data on disk)")
    paths.add_data_arg(ap)
    ap.add_argument("--space", default="log-space", choices=paths.SPACES, help="results space of the runs (paths.py); "
                    "another space than log-space reads its references from log-space (copy_references)")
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
    g.add_argument("--J_select", type=int, default=None, help="posterior draws per selection pair, for the trajectory "
                   "(default: --J; the versioned M=5000 and spectral trajectories use 200000)")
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
    a.J_select = a.J_select or a.J
    a.threads = a.threads or (4 if logscore else 26)
    torch.set_num_threads(a.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if logscore:                                                            # log-score: TF32 matmuls throughout
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    for name in select_toys(a.toys, a.data, a.space):
        copy_references(make_toy(name), a, {"logscore": "logscore", "w1": "W1", "energy": "energy"}[a.metric])
        {"logscore": evaluate_logscore, "w1": evaluate_w1, "energy": evaluate_energy}[a.metric](make_toy(name), a, device)
