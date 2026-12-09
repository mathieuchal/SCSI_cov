"""The data of the evaluation scripts, drawn from seeded generators -- the single place where they are defined, so that
the log-score scripts (toy_logscore_oracle.py, toy_logscore_scsi.py) and the W1 scripts (toy_W1_oracle.py, toy_W1_scsi.py)
all score the same pairs or test tasks and fit the same IW-ML baseline.

Test tasks of W1: make_testset, 128 (C, Ce) from Generator(777).

Validation pairs (Ce_cal, Ce_val) of the log-score: val_pairs(toy, n_val, seed), n_val latent C from the prior and
two noisy observations each, from Generator(seed). Two roles: "select" (the trajectory along training and, with finite
data, the choice of best_k) and "report" (the value at best_k in {toy}_logscore.json, read by the tables). The seed of
each role is recorded in its results file ("val_curve_val_seed" in the run's _train.json, "val_seed" in
{toy}_logscore.json) and read back from it, so that every method of a file is scored on the same pairs; a new file
takes the scripts' --select_seed / --report_seed (default 2000 / 2001: independent sets, the reported value carries
no selection bias). The versioned M=inf files use 1000 for both roles (one set; best_k is the last checkpoint).

IW-ML fit ensemble:
  W1 (toy_W1_oracle.py)         : Generator(1000 + the run's seed, run_seed), M noisy Ce (finite: exactly toy_train.py's training ensemble),
                                  or m_inf=5000 for M=inf; fit cached in {toy}_iwfit_ref.pt
  log-score, finite             : the same (same cache)
  log-score, M=inf              : the m_inf Ce that follow the report pairs in Generator(report seed), fitted afresh
                                  on the GPU -- kept as computed for the paper (it differs from the W1 fit ensemble)
"""
import json, os
import torch
from backend.linalg import wishart_channel
from backend.baselines import IWPrior
import paths

M_INF = 5000                                       # IW-ML fit ensemble size for M=inf (toy_train's E-step batch)


def make_testset(toy, n=128, seed=777):
    """(C, Ce) of the n test tasks of the W1 evaluation"""
    g = torch.Generator().manual_seed(seed)
    C = toy.sample_prior(n, g)
    return C, wishart_channel(C, toy.N, g)


def _pairs(toy, n_val, gen, device):
    C = toy.sample_prior(n_val, gen)
    return wishart_channel(C, toy.N, gen).to(device), wishart_channel(C, toy.N, gen).to(device)


def val_pairs(toy, n_val, seed, device="cpu"):
    """(Ce_cal, Ce_val): n_val validation pairs from Generator(seed) (see the module docstring)"""
    return _pairs(toy, n_val, torch.Generator().manual_seed(seed), device)


def fit_iw_cached(Ce_tr, N, cache, iters=800):
    """IW-ML baseline fit, cached per toy: its training ensemble is seeded and identical for every checkpoint of a
    toy, so refitting it at every evaluation (~30 s, 800 Adam steps on the CPU) is pure waste."""
    if os.path.exists(cache):
        z = torch.load(cache, map_location="cpu")
        if z["M"] == Ce_tr.shape[0] and z["iters"] == iters:
            iw = IWPrior.__new__(IWPrior)
            iw.N, iw.d, iw.Psi0, iw.nu0, iw.loglik = N, Ce_tr.shape[-1], z["Psi0"], z["nu0"], z["loglik"]
            return iw
    iw = IWPrior(Ce_tr, N, iters=iters)
    torch.save({"M": Ce_tr.shape[0], "iters": iters, "Psi0": iw.Psi0, "nu0": iw.nu0, "loglik": iw.loglik}, cache)
    return iw


def run_seed(toy):
    """training seed of the toy's production run (recorded by toy_train.py in its _train.json)"""
    return json.load(open(f"{paths.res_dir(toy.name)}/{toy.name}_{paths.tag(toy.name)}_train.json"))["seed"]


def iwml_w1(toy, m_inf=M_INF):
    """IW-ML of the W1 evaluation (and of the finite-data log-score): fitted on Generator(1000 + the run's seed), M (or
    m_inf) Ce -- with finite data, exactly the training ensemble of SC-SI"""
    g = torch.Generator().manual_seed(1000 + run_seed(toy))
    Ce_tr = wishart_channel(toy.sample_prior(toy.M if toy.M > 0 else m_inf, g), toy.N, g)
    return fit_iw_cached(Ce_tr, toy.N, f"{paths.res_dir(toy.name)}/{toy.name}_iwfit_ref.pt")


def iwml_logscore_fit(toy, n_val, pair_seed, device="cpu", m_inf=M_INF):
    """IW-ML of the log-score (see the module docstring): finite data, that of W1; M=inf, fitted on the m_inf Ce drawn
    after the n_val report pairs from Generator(pair_seed)"""
    if toy.M != -1:
        return iwml_w1(toy)
    g = torch.Generator().manual_seed(pair_seed)
    _pairs(toy, n_val, g, device)                                        # the pairs come first in the stream
    return IWPrior(wishart_channel(toy.sample_prior(m_inf, g), toy.N, g).to(device), toy.N, iters=800)
