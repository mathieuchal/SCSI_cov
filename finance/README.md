# Finance experiment: covariance posterior of industry returns

This experiment uses Ken French's 48 industry portfolios (daily value-weighted returns, 1926–2026). Each task is a
63-day window and a random basket of d=12 industries. The SC-SI prior is learned from past windows only and refitted
on three expanding folds; the test months are 1995–2004, 2005–2014 and 2015–2026. The methods are scored over the
next 21 days, on:
- the realised variance of the min-variance portfolio;
- the coverage of the predictive intervals;
- the predictive log-scores.

The model, sampler and scores are in `../log-space/toys/backend` (`scsi.py`, `charts.py`, `linalg.py`, `model.py`, `baselines.py`, `scores.py`, `plotstyle.py`),
which the scripts import. Setup: see `../log-space/toys/README.md` (venv in `../log-space/.venv`; a CUDA GPU is
needed for step 1, not for the others). All commands are run from `finance/`, and logs go to `../log-space/logs/`.

## Plotting the paper results without retraining

The result files of the paper run are in `results/` (see step 1). With the data of step 0, the figure and the tables
are rebuilt from them alone, without a GPU:

```bash
python fin_paper_fig.py        # figs/fig_finance.png
python fin_paper_tables.py     # figs/fin_paper_tables.txt
```

The trained checkpoints (`results/*_ckpt/`) are not needed for this; step 1 regenerates them.

## The paper run

`fin_d12_nw63_s0_mlp_w1024_d4_neff03_nfe6_o30_selT` (`RUN` below; `TAG` is the same name without `_selT`):
- an MLP-4 w1024 network, with 30 EM iterations per fold;
- N=19 and N_forward=6, from the coverage calibration (N_eff scale 0.3);
- the checkpoint of each fold maximises the Student-t daily log-score of the fold's validation pairs, which gives
  k = 10 / 4 / 6.

The versioned `_selT` files were produced before the block sampling: their coverage and min-variance results use 256
draws (checkpoints 10/4/6), their SC-SI and IW-ML log-scores J = 2e5 draws (checkpoints 10/4/4, fold 2 being a near
tie at validation). Rerunning step 1 gives slightly different values for the former.

The whole chain takes about 5 h on one A100 GPU, almost all of it the J = 2e5 posterior draws of the test evaluation
(training: about 9 minutes; without them, `--J 256`: about 10 minutes).

## 0. Data: `prepare_finance.py`

```bash
python prepare_finance.py      # ff48.zip -> 48_Industry_Portfolios_Daily.csv -> data/ff48_vw_daily.pkl
```

The script parses `ff48.zip`, French's file `48_Industry_Portfolios_daily_CSV.zip`, and downloads it from French's
data library only when it is missing. The paper uses the file downloaded on 2026-11-04: 26317 days, 1926-07-01 to
2026-08-31. French's library is refreshed periodically and past values can be revised, so a fresh download can
differ from this snapshot, and so can every number derived from it.

## 1. Training and evaluation: `fin_exp.py`

```bash
F="--hidden 1024 --depth 4 --neff_scale 0.3 --nfe_min 3 --n_outer 30 --tag _mlp_w1024_d4_neff03_nfe6_o30"
python -u fin_exp.py $F > ../log-space/logs/fin_mlp_w1024_d4_neff03_nfe6_o30.log 2>&1                        # trains the 3 folds
python -u fin_exp.py $F --select tscore > ../log-space/logs/fin_mlp_w1024_d4_neff03_nfe6_o30_selT.log 2>&1   # selection + test evaluation
```

The first command trains the three folds. It saves the checkpoints in `results/{TAG}_fold{i}_ckpt/` and the
validation curves in `results/{TAG}_fold{i}_val.json`. It also writes an evaluation at the PIT-KS-selected
checkpoints (`results/{TAG}_results.json`, `_arrays.npz`), which the paper does not use (not versioned). If the checkpoints of a fold
are already on disk, it loads them instead of training.

In the code, `run_fold` runs one fold: the training ensemble and the test and validation cases (class `Market`), the
Student-t nu, SC-SI trained or loaded (`train_or_load`), the checkpoint selected on the validation pairs
(`select_checkpoint`) and the test evaluation (`evaluate_fold`); `summary` pools the three folds into the result files.

The second command reuses these checkpoints without retraining. For each fold, it scores every checkpoint by the
Student-t daily log-score of the validation pairs (nu is fitted per fold on the same pairs), selects the best one and
evaluates it on the test months. It adds this validation curve to `{TAG}_fold{i}_val.json` (`tscore_nu7`).

On the test cases, SC-SI and IW-ML are sampled in blocks of 1024 draws per case (`--block`), J = 2e5 in all (`--J`).
The log-scores use all J draws: a log-score is the log of a Monte-Carlo average over the draws, biased downwards when
the draws are few. Coverage, posterior means, the Stein-optimal estimator and the Bayes K use the first 256 draws
(`--J_draws`): they are plain averages over the draws. The point estimators do not depend on J. The command writes:

| file | content |
|---|---|
| `results/{RUN}_results.json` | summary: posterior draws and SC-SI checkpoints (`posterior_draws`), N, N_forward, number of test cases, min-variance table (`mv`), log-scores, coverage |
| `results/{RUN}_arrays.npz` | per-test-case arrays: realised variances `var_*`, PITs `pit_*`, log-scores `ll_*` (tempered), `dl_*` (Gaussian daily), `dt_*` (Student-t daily), `nu_hat`, dates and folds |

## 2. Figure and tables

```bash
python fin_paper_fig.py        # figs/fig_finance.png
python fin_paper_tables.py     # figs/fin_paper_tables.txt (LaTeX: estimators, (a), (b))
```

Both scripts only read the files of step 1 (and, for the tables, the data of step 0); nothing is recomputed except
bootstrap intervals with a fixed seed.

The baselines are the sample covariance, OAS, LW-NLS (Ledoit–Wolf analytical nonlinear shrinkage), RIE (BBP), the rotationally invariant
estimator of Bun, Bouchaud and Potters (`baselines.rie_shrink`, Algorithm 1 of Physics Reports 666
(2017) with the inverse-Wishart regularisation; when the smallest eigenvalue is above the Marchenko–Pastur edge, a case
the algorithm does not cover, the null correction is applied, `fallback="null"`) and the IW-ML conjugate posterior.

**Sample size n of the point estimators.** OAS, LW-NLS and RIE (BBP) take the number of observations n behind the
sample covariance. `fin_exp.py` (`--shrink_n tuned`, the default) chooses it per fold and per estimator on the fold's
validation pairs: for each n of the grid 14, 19, 25, 30, 38, 50, 63, 80, 100, 126, 200, 400, it builds the
min-variance portfolio from the estimate at n and keeps the n with the smallest mean log realised variance over the
next 21 days. The run gets n = 38/30/38 (OAS), 38/38/38 (LW-NLS) and 38/30/30 (RIE (BBP)), and this n is used in every
panel and table. SC-SI and IW-ML use the model's N = 19 (coverage calibration). `--shrink_n N` gives the point
estimators n = N instead.

**The figure** has four panels:
- (a) min-variance portfolio, relative to OAS;
- (b) 12-month rolling coverage of the 50/80/95% intervals;
- (c) tempered log-score gain;
- (d) daily log-score gains, Gaussian and Student-t.

**The tables:**
- the estimator table and table (b) use OAS as the reference; RIE (BBP) is in all three tables;
- table (a) reports coverage overall and by tercile of market volatility, and the three log-score gains over the
  sample covariance.

**Coverage and log-scores of the point estimators.** The sample covariance, OAS, LW-NLS and RIE (BBP) give a single
matrix, with no uncertainty on C. For them, intervals and log-scores come from the plug-in predictive (the Wishart
forecast channel at the estimate), which ignores estimation uncertainty; their under-coverage reflects this. SC-SI and
IW-ML average the forecast channel over their posterior draws. Panel (a) compares all methods on what the point
estimators are designed for, the risk of the min-variance portfolio.

## Reproducibility

Every step is seeded. Rerun from scratch on 2026-11-20 (A100, the versions of `../log-space/requirements.txt`), the
chain above reproduces the paper run bit for bit: the 33 checkpoints of the three folds, the validation curves, the
result files of step 1, the figure and the tables. `prepare_finance.py` rebuilds `data/ff48_vw_daily.pkl`
exactly from the 2026-11-04 `ff48.zip`. On another GPU or with other library versions, floating-point reductions may
differ slightly, so the results can differ at the level of rounding errors.
