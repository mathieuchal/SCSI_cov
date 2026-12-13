"""EEG split-half calibration test (common-C protocol).

Calibration half A and validation half B are made of interleaved 1-s chunks of the SAME 8-s epoch, so both are
independent-ish Wishart(N) draws around the same local covariance (no between-window drift).  We test the
posterior predictive law of B given A for directional variances and for nonlinear functionals of C.
Uses the SC-SI checkpoint / IW baseline / subject split from eeg_exp.py (test subjects were never seen).

main(): the log-score and directional coverage (logscore_and_directions), the PIT of nonlinear functionals
(functionals) and of the open-vs-closed distance (distance) -> results/{TAG}_splithalf[_k{k}].json and _arrays.npz.
"""
import argparse, json, os, sys
import numpy as np, torch

# shared code: the SC-SI backend (scsi, model, baselines, scores) is the single copy in log-space/toys/backend
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "log-space", "toys"))
from backend.linalg import DT, wishart_channel, safe_eigvalsh
from backend.baselines import IWPrior, oas_shrink, nls_shrink, rie_shrink
from backend.scores import (wishart_logscore, directional_pit, coverage_from_pit, bootstrap_ci,
                            posterior_predictive_logscore_mc)
from eeg_common import effective_N, subject_split, scsi_from_ckpt, sampler
from geometry import airm_distance

J = 256                               # posterior draws for coverage / PIT / functionals
J_SCORE, SCORE_BATCH = 10000, 1024    # posterior draws for the log-score (the first J are D_si / D_iw), drawn in batches
IW_NAME, SCSI_NAME = "IW conjugate (ML-fitted)", "SC-SI (ours)"
OZ = 6                                # index of the Oz channel


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag", nargs="?", default="eeg_w4_s0_k1.0_e1.0")
    ap.add_argument("kbest", nargs="?", type=int, default=16)
    ap.add_argument("neff_scale", nargs="?", type=float, default=1.0)
    ap.add_argument("seed", nargs="?", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cv_folds", type=int, default=0, help="if > 0: same subject-disjoint K-fold split as eeg_exp.py --cv_folds (rotating validation)")
    ap.add_argument("--cv_fold", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def predictive_pit(pred, obs):
    """PIT of obs (n,) in the predictive draws pred (n, J), ties counted half"""
    return (pred < obs[:, None]).to(DT).mean(1) + 0.5 * (pred == obs[:, None]).to(DT).mean(1)


def f_logdet(C):
    return torch.linalg.slogdet(C)[1]


def f_logoz(C):
    return torch.log(C[..., OZ, OZ])


def f_top_share(C):
    w = safe_eigvalsh(C); return w[..., -1] / w.sum(-1)     # C is (n_cases,J,d,d): can exceed cuSOLVER's batch limit


def f_cond(C):
    w = safe_eigvalsh(C); return torch.log(w[..., -1] / w[..., 0])


FUN = {"log det C": f_logdet, "log C[Oz,Oz]": f_logoz, "top-eigenvalue share": f_top_share, "log cond. number": f_cond}


def logscore_and_directions(Cal, Val, subj, allm, plug, samplers, dirs, G, N, res, PIT_SAVE, dev):
    """log-score of the validation half and coverage of its directional variances, per method -> per-case log-scores"""
    gen_score = torch.Generator(device=dev).manual_seed(8765)   # own generator for the extra log-score draws
    res["logscore"], res["dir_cov"], res["dir_cov_by_dir"] = {}, {}, {}
    sc = {}
    for name, Cs in allm.items():
        sc[name] = (wishart_logscore(Val, N, plug[name]) if name in plug else
                    posterior_predictive_logscore_mc(Val, N, Cs, samplers[name], Cal, J_SCORE, SCORE_BATCH, gen_score)).cpu().numpy()
        pit, _, _ = directional_pit(Val, N, Cs, dirs, gen=G(name))
        PIT_SAVE[f"dir|{name}"] = pit.cpu().numpy()                                  # (cases, directions)
        res["dir_cov"][name] = coverage_from_pit(pit)
        p = pit.cpu().numpy()
        res["dir_cov_by_dir"][name] = {str(i): float(((p[:, i] > .1) & (p[:, i] < .9)).mean()) for i in range(p.shape[1])}
    for name in sc:
        res["logscore"][name] = dict(mean=bootstrap_ci(sc[name], subj), gain=bootstrap_ci(sc[name] - sc["Sample cov."], subj))
        g = res["logscore"][name]["gain"]
        print(f"{name:28s} logscore={res['logscore'][name]['mean'][0]:.2f} gain={g[0]:+.2f} [{g[1]:+.2f},{g[2]:+.2f}]  "
              "dir-cov(50/80/95)=" + "/".join(f"{v:.3f}" for v in res["dir_cov"][name].values()))
    res["logscore_paired"] = {}
    for a_, b_ in ((SCSI_NAME, "Nonlinear shrinkage (LW)"), (SCSI_NAME, IW_NAME), ("Nonlinear shrinkage (LW)", "Sample cov.")):
        r = res["logscore_paired"][f"{a_} - {b_}"] = bootstrap_ci(sc[a_] - sc[b_], subj)
        print(f"paired log-score  {a_} - {b_}: {r[0]:+.2f} [{r[1]:+.2f},{r[2]:+.2f}]")
    return sc


def functionals(Val, subj, allm, post, G, N, res, PIT_SAVE):
    """posterior-predictive PIT of nonlinear functionals of C, and the error of their point value"""
    d = Val.shape[-1]
    res["functional"] = {}
    for fn, f in FUN.items():
        obs = f(Val)
        res["functional"][fn] = {}
        for name, Cs in allm.items():
            Ce_pred = wishart_channel(Cs.reshape(-1, d, d), N, G(name)).reshape(Cs.shape)
            pit = predictive_pit(f(Ce_pred), obs).cpu().numpy()
            PIT_SAVE[f"fun|{fn}|{name}"] = pit                                         # (cases,)
            # estimation of the functional itself: posterior/plug-in point value vs held-out half's noisy value
            pt = f(Cs).median(1).values if name in post else f(Cs[:, 0])
            res["functional"][fn][name] = dict(cov=coverage_from_pit(torch.tensor(pit)),
                                               ks=float(np.max(np.abs(np.sort(pit) - (np.arange(len(pit)) + .5) / len(pit)))),
                                               abs_err_to_val_half=bootstrap_ci((pt - obs).abs().cpu().numpy(), subj))
        print(f"\n{fn}: coverage 50/80/95 by method")
        for name in allm:
            r = res["functional"][fn][name]
            print(f"   {name:28s} " + "/".join(f"{v:.3f}" for v in r["cov"].values()) + f"   KS={r['ks']:.3f}")


def distance(scm_il, te, allm, post, draws_for, G, N, res, PIT_SAVE):
    """posterior-predictive PIT of the open-vs-closed Riemannian distance of the held-out half (the same epoch/half
    index of the two runs) -> subject of each row"""
    d = scm_il.shape[-1]
    rows = [(int(s), e, h) for s in te for e in range(7) for h in range(2)]
    Ao = torch.stack([scm_il[s, 0, e, h] for s, e, h in rows]); Ac = torch.stack([scm_il[s, 1, e, h] for s, e, h in rows])
    Bo = torch.stack([scm_il[s, 0, e, 1 - h] for s, e, h in rows]); Bc = torch.stack([scm_il[s, 1, e, 1 - h] for s, e, h in rows])
    sub_r = np.array([r[0] for r in rows])
    obs = airm_distance(Bo, Bc)
    res["distance"] = {}
    print("\nopen-vs-closed Riemannian distance: posterior predictive of the held-out half")
    for name in allm:
        Co, Cc = draws_for(Ao, name), draws_for(Ac, name)
        po = wishart_channel(Co.reshape(-1, d, d), N, G(name)).reshape(Co.shape); pc = wishart_channel(Cc.reshape(-1, d, d), N, G(name)).reshape(Cc.shape)
        pit = predictive_pit(airm_distance(po, pc), obs)
        PIT_SAVE[f"dist|{name}"] = pit.cpu().numpy()                                  # (rows,) one per (subject, epoch, half)
        cov = coverage_from_pit(pit)
        dist_pt = airm_distance(Co, Cc).median(1).values if name in post else airm_distance(Co[:, 0], Cc[:, 0])
        res["distance"][name] = dict(cov=cov, abs_err=bootstrap_ci((dist_pt - obs).abs().cpu().numpy(), sub_r),
                                     bias_to_val=bootstrap_ci((dist_pt - obs).cpu().numpy(), sub_r))
        print(f"   {name:28s} cov 50/80/95 = " + "/".join(f"{v:.3f}" for v in cov.values()) +
              f"   plug-in distance bias vs held-out half = {res['distance'][name]['bias_to_val'][0]:+.3f}")
    return sub_r


def main():
    a = parse_args()
    TAG, KBEST = a.tag, a.kbest
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    z = np.load("data/eeg_scm_4s.npz")
    scm_win = torch.tensor(z["scm_win"], dtype=DT, device=dev); scm_il = torch.tensor(z["scm_il"], dtype=DT, device=dev)   # (S,2,7,2,d,d)
    Sn, _, W, d, _ = scm_win.shape
    N = effective_N(z, a.neff_scale)
    tr, va, te = subject_split(Sn, a.seed, a.cv_folds, a.cv_fold)      # the split of eeg_exp.py
    Ce_train = scm_win[tr].reshape(-1, d, d)
    model, hid = scsi_from_ckpt(f"results/{TAG}_ckpt/k{KBEST}.pt", N, d, a.threads, dev)
    scsi_draws = sampler(model, dev)
    iw = IWPrior(Ce_train, N, iters=800)
    print(f"device={dev}  N={N} d={d}; test subjects={len(te)}; SC-SI checkpoint k={KBEST}")

    gen = torch.Generator(device=dev).manual_seed(4321)
    # cases: (subject, cond, epoch, direction) with cal = half h, val = half 1-h
    cal, val, meta = [], [], []
    for s in te:
        for c in range(2):
            for e in range(7):
                for h in range(2):
                    cal.append(scm_il[s, c, e, h]); val.append(scm_il[s, c, e, 1 - h]); meta.append((int(s), c, e, h))
    Cal, Val, meta = torch.stack(cal), torch.stack(val), np.array(meta)
    subj = meta[:, 0]
    D_si = scsi_draws(Cal, J, gen=gen)
    D_iw = iw.sample_posterior(Cal, J, gen=gen)
    shrinkers = {"Linear shrinkage (OAS)": oas_shrink, "Nonlinear shrinkage (LW)": nls_shrink, "RIE (BBP)": rie_shrink}
    plug = {"Sample cov.": Cal, **{k: f(Cal, N) for k, f in shrinkers.items()}}
    # the RIE (added later) gets its own generator: the other methods keep exactly the random streams they had before
    gen_rie = torch.Generator(device=dev).manual_seed(2424)
    G = lambda name: gen_rie if name == "RIE (BBP)" else gen
    post = {IW_NAME: D_iw, SCSI_NAME: D_si}
    samplers = {IW_NAME: iw.sample_posterior, SCSI_NAME: scsi_draws}
    allm = {**{k: v[:, None].expand(-1, J, -1, -1) for k, v in plug.items()}, **post}

    def draws_for(A, kind):
        """the draws of method kind given the covariances A: J copies of a plug-in, or J posterior draws"""
        if kind == "Sample cov.":
            return A[:, None].expand(-1, J, -1, -1)
        if kind in shrinkers:
            return shrinkers[kind](A, N)[:, None].expand(-1, J, -1, -1)
        return iw.sample_posterior(A, J, gen=gen) if kind == IW_NAME else scsi_draws(A, J, gen=gen)

    res = {"N": N, "n_cases": int(len(Cal)), "n_test_subjects": int(len(te))}
    PIT_SAVE = {}                                                                    # per-case PIT values, in the _arrays.npz
    ev, evec = torch.linalg.eigh(Ce_train.mean(0))
    dirs = torch.cat([torch.eye(d, dtype=DT, device=dev), evec[:, -3:].T], 0)       # channel axes + top-3 pooled PCs
    sc = logscore_and_directions(Cal, Val, subj, allm, plug, samplers, dirs, G, N, res, PIT_SAVE, dev)
    functionals(Val, subj, allm, post, G, N, res, PIT_SAVE)
    sub_r = distance(scm_il, te, allm, post, draws_for, G, N, res, PIT_SAVE)

    stem = f"results/{TAG}_splithalf_k{KBEST}" if hid != 256 else f"results/{TAG}_splithalf"
    json.dump(res, open(f"{stem}.json", "w"), indent=1, default=float)
    np.savez(f"{stem}_arrays.npz", meta=meta, score_names=np.array(list(sc)), scores=np.stack([sc[k] for k in sc]),
             dist_sub=sub_r, pit_keys=np.array(list(PIT_SAVE)), **{f"pit_{i}": v for i, v in enumerate(PIT_SAVE.values())})
    print("saved")


if __name__ == "__main__":
    main()
