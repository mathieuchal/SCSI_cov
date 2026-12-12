"""Riemannian geometry of covariance matrices, for the EEG experiment (eeg_exp.py, eeg_exp2.py): the affine-invariant
distance (open vs closed distance, point estimates) and the tangent-space features (eyes open / closed classifier)."""
import torch

from backend.charts import Sym
from backend.linalg import safe_eigvalsh


def airm_distance(A, B):
    """Affine-invariant Riemannian distance sqrt(sum log^2 eig(A^-1 B)); batched."""
    L = torch.linalg.cholesky(A)
    Li = torch.linalg.inv(L)
    M = Li @ B @ Li.transpose(-1, -2)
    w = safe_eigvalsh((M + M.transpose(-1, -2)) / 2)   # A,B can carry a large (M,J,...) batch of posterior draws
    return torch.sqrt((torch.log(w.clamp_min(1e-300)) ** 2).sum(-1))


def tangent_features(C, Cref_isqrt, S, chunk=8192):
    """Tangent-space (log-Euclidean at Cref) features svec(log(Cref^-1/2 C Cref^-1/2)) of C (n, d, d), with the svec of
    the chart S; the matrix logarithm is taken by blocks of chunk matrices (cuSOLVER's batched eigh fails on more)."""
    M = Cref_isqrt @ C @ Cref_isqrt
    return torch.cat([S.svec(Sym.logm(M[i:i + chunk])) for i in range(0, M.shape[0], chunk)])


def inv_sqrt(C):
    """C^-1/2 of a covariance matrix C"""
    w, V = torch.linalg.eigh(C)
    return (V * (w ** -0.5).unsqueeze(-2)) @ V.transpose(-1, -2)
