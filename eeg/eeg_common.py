"""What eeg_exp.py and eeg_exp2.py share: the effective sample size, the subject split, the SC-SI checkpoints."""
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "log-space", "toys"))
from backend.scsi import SCSI, SCSIConfig


def effective_N(z, neff_scale):
    """effective sample size of a window: the median N_eff / n ratio of eeg_data.py x the samples per window x scale"""
    return int(round(float(np.median(z["neff_ratio"])) * int(z["n_win"]) * neff_scale))


def subject_split(n_subjects, seed, cv_folds=0, cv_fold=0):
    """(train, validation, test) subjects. cv_folds = 0: 65% / 10% / 25% of a permutation. cv_folds = K > 0: K-fold
    CV over all subjects, fold cv_fold tested; the validation subjects are the first 10% of the other folds taken in
    rotation from cv_fold + 1 (so each fold selects its checkpoint on different subjects), the rest train."""
    perm = np.random.default_rng(seed).permutation(n_subjects)
    n_tr, n_va = int(0.65 * n_subjects), int(0.10 * n_subjects)
    if cv_folds == 0:
        return perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]
    folds = np.array_split(perm, cv_folds)
    rest = np.concatenate([folds[(cv_fold + i) % cv_folds] for i in range(1, cv_folds)])
    return rest[n_va:], rest[:n_va], folds[cv_fold]


def save_ckpt(net, path, hidden, depth, arch):
    """the EMA drift net, on the CPU, with its architecture"""
    torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "hidden": hidden, "depth": depth, "arch": arch}, path)


def load_drift(model, path):
    """the EMA drift net of a checkpoint, for model (its normalisation mu, sd, hence out_scale, comes with it)"""
    z = torch.load(path, map_location="cpu")
    state = z["state"] if "state" in z else z                       # older checkpoints are a bare state_dict
    net = model.make_net({"mu": state["mu"], "sd": state["sd"]})
    net.load_state_dict(state)
    return net


def scsi_from_ckpt(path, N, d, threads, device):
    """SC-SI (the eeg_exp.py configuration) with the EMA drift net and architecture of a checkpoint"""
    z = torch.load(path, map_location="cpu")
    hidden, depth = (z["hidden"], z["depth"]) if "state" in z else (256, 4)    # older checkpoints: the default net
    arch = z.get("arch", "mlp") if "state" in z else "mlp"
    model = SCSI(SCSIConfig.from_flat(N=N, d=d, kappa=1.0, init="deconv", log_prior_inflate=1.5, threads=threads,
                                      device=str(device), hidden=hidden, depth=depth, arch=arch))
    model.ema_net = load_drift(model, path)
    return model, hidden


def sampler(model, device):
    """SC-SI posterior draws (M, n_draws, d, d) on device (SCSI.sample_posterior returns them on the CPU)"""
    return lambda Ce, n_draws, gen=None: model.sample_posterior(Ce, n_draws, gen=gen).to(device)
