"""Energy distance of posterior samplers to the oracle posterior, on the whole matrix: a complement to the W1 of six
scalar statistics (w1.py), sensitive to any difference of law, the joint structure included.

Per test task: the draws are mapped to log-Euclidean coordinates x = svec(log C) (p = d(d+1)/2), and
    D = (2 E|X - Y| - E|X - X'| - E|Y - Y'|) / E|Y - Y'|,
X the method's draws, Y the oracle reference draws, |.| the Euclidean norm (within-sample means over distinct pairs).
2 E|X-Y| - E|X-X'| - E|Y-Y'| is the energy distance (an MMD with the distance kernel: zero iff the laws are equal, no
bandwidth to choose); dividing by the reference spread E|Y-Y'| makes it scale-free, as the W1 is divided by the
reference sd. Aggregated over the tasks by the mean and by the median (energy_summary). Same test tasks, reference
draws and method draws as the W1 (evaluate.py energy).
  energy_oracle_floor : the sampling floor, between the two halves of the reference draws
"""
import numpy as np
import torch
from backend.charts import Sym
from .w1 import AGGS


def log_features(C):
    """C (M, J, d, d) -> svec(log C) (M, J, d(d+1)/2), one task at a time (a batched eigh of every draw at once can
    exceed cuSOLVER's batch limit)"""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    S = Sym(C.shape[-1], device=dev)
    return torch.stack([S.encode(C[m].to(dev)) for m in range(C.shape[0])])


def _mean_dist(a, b=None):
    """mean Euclidean distance between the rows of a and b; b None: between distinct rows of a"""
    if b is not None:
        return torch.cdist(a, b).mean()
    n = a.shape[0]
    return torch.cdist(a, a).sum() / (n * (n - 1))


def energy_norm(x, y):
    """per task normalised energy distance, x (M, n, p) method draws, y (M, m, p) reference draws -> (M,) numpy"""
    out = []
    for m in range(x.shape[0]):
        exy, exx, eyy = _mean_dist(x[m], y[m]), _mean_dist(x[m]), _mean_dist(y[m])
        out.append(float((2 * exy - exx - eyy) / eyy))
    return np.array(out)


def energy_summary(x, y):
    """{agg: {"value", "std"}}: the per-task energy distance aggregated over the tasks by the mean and the median"""
    v = energy_norm(x, y)
    return {agg: {"value": float(np.mean(v) if agg == "mean" else np.median(v)), "std": float(v.std())} for agg in AGGS}


def energy_oracle_floor(ref_x):
    R = ref_x.shape[1] // 2
    return energy_summary(ref_x[:, :R], ref_x[:, R:2 * R])
