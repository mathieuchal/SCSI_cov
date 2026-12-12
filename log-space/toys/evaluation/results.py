"""The JSON results files of the evaluation, with the protocol they were computed with.

  {toy}_logscore.json   log-score at best_k on the report pairs: J, n_val, val_seed, oracle[, oracle_exact], iw_ml,
                        scsi (and scsi_{tag} for another run of the toy)
  {toy}_W1.json         W1 at best_k: n_test, n_ref, J, then mean / median: oracle (the sampling floor), iw_ml, scsi
  {run}_train.json      the run (toy_train.py: best_k, seed, ...) and its trajectories: val_curve and
                        val_curve_per_task (log-score on the selection pairs; val_curve_J, _n_val, _val_seed) and
                        w1_curve_mean / _median (w1_curve_n_test, _n_ref, _J)

A file records its protocol and refuses entries computed with another one (check), so that everything it holds is
comparable; the seed of its validation pairs is read from it (pair_seed), so that every method is scored on them.
"""
import json, os


class Results:
    """A results file: its content (dict) and path. header: the first keys of a new file."""

    def __init__(self, path, header=None):
        self.path = path
        self.data = json.load(open(path)) if os.path.exists(path) else {}
        if not self.data and header:
            self.data.update(header)

    def pair_seed(self, prefix, default):
        """seed of the validation pairs this file records (prefix + "val_seed"), else default (a new protocol)"""
        return self.data.get(prefix + "val_seed", default)

    def get_val_curve(self):
        """the log-score trajectory {k: mean}, with integer checkpoints (JSON keys are strings)"""
        return {int(k): v for k, v in self.data.get("val_curve", {}).items()}

    def get_val_curve_per_task(self):
        """the log-score trajectory {k: per-pair values}, with integer checkpoints"""
        return {int(k): v for k, v in self.data.get("val_curve_per_task", {}).items()}

    def check(self, prefix, **protocol):
        """the protocol values under prefix + name: if the file already holds some, they must be equal; then set"""
        names = {prefix + k: v for k, v in protocol.items()}
        held = {k: self.data[k] for k in names if k in self.data}
        if held and any(held.get(k) != v for k, v in names.items()):
            raise ValueError(f"{self.path} holds {held}, not {names}")
        self.data.update(names)

    def save(self):
        json.dump(self.data, open(self.path, "w"), indent=1)
