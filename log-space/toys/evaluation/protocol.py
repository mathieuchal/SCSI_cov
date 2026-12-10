"""The evaluation protocol of the toy runs, in one place: budgets (overridable on evaluate.py's command line) and seeds.

Log-score: every method is scored on the SAME validation pairs (Ce_cal, Ce_val) with the SAME number J of posterior
draws, so that the gap to the oracle is paired pair by pair (the log-mean-exp of J draws is biased low).
W1: every method is compared to the same oracle reference draws on the same test tasks.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class LogScoreProtocol:
    J: int = 2_000_000          # posterior draws per validation pair, for every method
    n_val: int = 10             # validation pairs
    select_seed: int = 2000     # seed of the selection pairs of a new results file (the trajectory, best_k)
    report_seed: int = 2001     # seed of the report pairs of a new results file (the value at best_k)
    hmc_chains: int = 2000      # non-conjugate oracles: HMC chains per pair ...
    hmc_warmup: int = 1500      # ... and their warm-up steps


@dataclass(frozen=True)
class W1Protocol:
    n_test: int = 128           # test tasks
    n_ref: int = 2048           # oracle reference draws per task (cached in {toy}_ref.pt)
    J: int = 1024               # posterior draws per task, for every method


# seeds of the random draws of each method (fixed: they are those of every result file)
SEEDS = {
    "oracle": 4321,             # log-score: oracle posterior draws
    "iw_ml": 4322,              # log-score: IW-ML posterior draws
    "scsi": 777,                # log-score: SC-SI posterior draws
    "test_tasks": 777,          # W1: the test tasks (C, Ce)
    "reference": 4242,          # W1: oracle reference draws
    "w1_draws": 99,             # W1: IW-ML and SC-SI posterior draws
}
M_INF = 5000                    # M=inf: size of the IW-ML fit ensemble (toy_train.py's E-step ensemble)
