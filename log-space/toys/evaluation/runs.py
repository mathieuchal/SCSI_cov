"""SC-SI runs on disk: the checkpoints of a run and how to load one. Shared by the log-score and W1 scripts."""
import os, re
import torch
import paths
from backend.scsi import SCSI, SCSIConfig
from backend.model import NORM_KEYS


def checkpoints(R, stem, ks):
    """checkpoints {R}/{stem}_k{k}.pt on disk among ks: 'grid' (paths.GRID), 'all', 'best' (none: only best_k, which the
    callers add), or a comma list"""
    if ks == "best":
        return []
    on_disk = set()
    for f in os.listdir(R):
        m = re.fullmatch(rf"{re.escape(stem)}_k(\d+)\.pt", f)
        if m:
            on_disk.add(int(m.group(1)))
    if ks == "grid":
        wanted = set(paths.GRID)
    elif ks == "all":
        return sorted(on_disk)
    else:
        wanted = {int(k) for k in ks.split(",")}
    return sorted(wanted & on_disk)


def trajectory_checkpoints(R, stem, ks, finite, best_k=None):
    """checkpoints of a trajectory: those of --ks on disk (default: 'all' with finite data, 'grid' with M=inf), and
    best_k when it is known before the trajectory (M=inf for the log-score, always for W1); --ks best: none"""
    found = checkpoints(R, stem, ks or ("all" if finite else "grid"))
    return sorted({*found, best_k}) if best_k is not None and ks != "best" else found


def select_toys(toys, regime, space="log-space"):
    """the comma list toys, or (None) the toys of the data regime with a production run on disk"""
    if toys:
        return toys.split(",")
    R = paths.res_dir(regime, space)
    toys_selected = []
    for t, g in paths.tags(regime).items():
        if os.path.exists(f"{R}/{t}_{g}_train.json"):
            toys_selected.append(t)
    return toys_selected


def load_scsi(toy, path, threads=2):
    """SC-SI model of the checkpoint at path, for toy (EMA drift net; architecture, chart and sampler options from the
    checkpoint) -> (model, k)"""
    z = torch.load(path, map_location="cpu")
    cfg = SCSIConfig.from_flat(N=toy.N, d=toy.d, threads=threads, hidden=z.get("hidden", 256), depth=z.get("depth", 4),
                               arch=z.get("arch", "mlp"), nhead=z.get("nhead", 8), **z.get("scsi", {}))
    m = SCSI(cfg)
    m.ema_net = m.make_net({k: z[k] for k in NORM_KEYS[cfg.model.head]})
    m.ema_net.load_state_dict(z["state"])
    m.ema_net.eval()
    return m, z["k"]
