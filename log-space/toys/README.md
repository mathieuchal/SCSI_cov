# d=8 toy experiments: train, evaluate, plot

Setup (Python 3.11; a CUDA GPU is needed for training and evaluation, not for plotting), once:

```bash
cd log-space
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

All commands below are run from `log-space/toys` inside this venv (`source ../.venv/bin/activate`). Logs go to `../logs/`.

## Plotting the paper results without retraining

The result files of the production runs are versioned: `{STEM}_train.json` (log-score and W1 trajectories along training), `{toy}_logscore.json` (log-scores at `best_k`) and `{toy}_W1.json` (W1 at `best_k`), with `STEM={toy}_{tag}`. The figure and the tables are built from these files alone, so they can be reproduced right after cloning, without training a model and without a GPU:

```bash
python toy_logscore_w1_curve.py     # figure: figs/log-space/toys_M=-1/logscore_w1_vs_k_d8.png (also --mean, --no_hetero)
python toy_paper_table.py           # paper table: figs/log-space/toys_M=-1/toy_paper_table.txt
python toy_w1_tables.py             # W1 tables: figs/log-space/toys_M=-1/toy_w1_table_{mean,median}.{md,tex}
```

The trained models, checkpoints, reference posteriors and IW-ML fits (`*.pt`) are not versioned. Steps 1–3 below regenerate everything from scratch: training, then evaluation. The reference posteriors `{toy}_ref.pt` and the IW-ML fits `{toy}_iwfit_ref.pt` are rebuilt automatically when missing.

## Code layout

Each setting is defined in one place:

The library modules are in two packages, `backend/` (the model and the toys) and `evaluation/` (the evaluation data and scoring); the scripts, run from `toys/`, are at the top level.

| file | defines |
|---|---|
| `paths.py` | the production runs: data regimes (`inf`, `M5000`), their folders, the architecture (`tag`) of each toy (`ARCH`), the evaluation grid `GRID` |
| `backend/toys.py` | the toy priors (`TOYS`) and their oracle samplers (direct or HMC) |
| `backend/scsi.py`, `charts.py`, `sampler.py`, `model.py`, `linalg.py` | SC-SI: the EM loop (`SCSI`, `SCSIConfig`); the coordinates (`Sym` log, `Chol` Cholesky, `Spec` spectral); the sampler (`Sampler`: Föllmer SDE or ODE); the drift networks (`DriftNet`); the Wishart channel and linear algebra |
| `toy_train.py`, `train_inf.sh`, `train_M5000.sh`, `train_spectral.sh` | training (SC-SI, self-consistent EM) |
| `backend/baselines.py`, `backend/scores.py`, `backend/plotstyle.py` | the baselines (IW-ML, OAS, LW-NLS, RIE), the scores and calibration; the figure style (also used by `finance/`) |
| `evaluation/protocol.py` | the evaluation protocol: budgets (J, `n_val`, `n_test`, `n_ref`) and the seeds of every method |
| `evaluation/toy_data.py` | the evaluation data: validation pairs of the log-score, the 128 test tasks of W1, the IW-ML fit ensemble |
| `evaluation/logscore.py`, `evaluation/w1.py` | the scoring of each method (oracle, IW-ML, SC-SI) |
| `evaluation/results.py` | the JSON results files and their protocol check |
| `evaluation/runs.py` | loading a checkpoint, listing the checkpoints of a run |
| `evaluate.py` | the evaluation script (steps 2 and 3) |
| `toy_logscore_w1_curve.py`, `toy_logscore_w1_curve_spectral.py`, `toy_paper_table.py`, `toy_w1_tables.py` | the figures and the tables (step 4) |

**Data regimes.** A toy name ends with its regime: `{base}_d8_inf` for infinite data (a fresh training ensemble at every E-step, `toy.M == -1`), `{base}_d8_M5000` for one fixed training ensemble of M=5000 noisy Ce. Results go to `results/{space}/toys_M=-1/` or `results/{space}/toys_M=5000/`, figures and tables to `figs/{space}/toys_M=-1/` or `figs/{space}/toys_M=5000/`. **Spaces:** `log-space` holds the runs transporting log C (the production runs), `factor-space` those transporting the Cholesky factor of C (`--encoding chol`, `train_factor.sh`), `spectra-space` the spectral runs (`--encoding spectral`, `train_spectral.sh`); the references of every space are those of log-space; `toy_train.py` picks the space from the chart (`paths.space_of`) and refuses to overwrite an existing run. The scripts that handle one toy derive the folder from its name. The evaluation and table scripts take `--data inf|M5000` (default `inf`) and `--space log-space|factor-space` (default `log-space`). By default the evaluation scripts process every run of that regime present on disk; `--toys a,b` restricts them.

## The seven production runs (M=inf)

| toy | tag | training |
|---|---|---|
| `iw_ri_d8_inf`, `iw_nonri_d8_inf`, `factor_d8_inf`, `diag_d8_inf`, `hetero_d8_inf` | `mlp_w512_d4` | 2 stages, k = 0..1000 |
| `iso_diag_d8_inf` | `mlp_w1024_d4` | 2 stages, `--hidden 1024` |
| `ar1_d8_inf` | `resnet_w1024_d4` | 3 stages, k = 0..2000, `--arch resnet --hidden 1024` |

## 1. Train: `toy_train.py`

```bash
bash train_inf.sh       # the seven M=inf runs, one at a time (DRY=1: print the commands only)
```

Each run is a single training stage with the cosine outer lr (`SCSI._outer_lr0`). For one toy:

```bash
T=factor_d8_inf; TAG=mlp_w512_d4
python toy_train.py --toy $T --tag $TAG --n_outer 1000 > ../logs/${T}_${TAG}_train.log 2>&1
```

Add `--hidden 1024` for `iso_diag_d8_inf`, and `--arch resnet --hidden 1024 --n_outer 2000` for `ar1_d8_inf`. To train a run further, `--init_from {STEM}_k{k}.pt --n_outer K` starts from that checkpoint's networks and runs the outer iterations k+1..K, with the outer lr cosine restarting over them (its start set by `--lr`). Its random streams come from the seed `--seed + 10000 k`, so that the M=inf ensembles and the training noise of the original run are not replayed; with finite data the training ensemble stays the same. The M=5000 runs are trained by `bash train_M5000.sh` (k=0..700, see below).

The run is fully seeded: a rerun with the same command reproduces its checkpoints bit for bit on the same hardware and software versions (`requirements.txt`); on another GPU or with other library versions, floating-point reductions may differ slightly. The versioned M=inf runs were trained with an earlier version of `toy_train.py` (a validation callback that drew from the training stream, and stages continued by a `--resume` option: k=0..700, then k=700..1000, and k=1000..2000 for ar1, at a constant outer lr 5e-5); they are retrained bit for bit only from the git tag `pre-callback-removal`. Their evaluation does not depend on it.

| file | content |
|---|---|
| `{STEM}_k{k}.pt` | checkpoint at outer iteration k (about every 20 iterations) |
| `{STEM}_model.pt` | the `best_k` checkpoint |
| `{STEM}_train.json` | `best_k`, `fit_sec`, `M`, `N`, `d` |

`best_k` is the checkpoint the run reports. `toy_train.py` sets it to the last checkpoint (k=1000, k=2000 for AR(1)), the reported one with infinite data (no overfitting). With finite data, it is chosen at evaluation by the log-score (step 2).

The versioned runs were trained up to the git tag `pre-callback-removal`, when `toy_train.py` also scored 300 validation pairs (J=64) at each checkpoint. Those draws were part of the training random stream, so these runs are reproduced bit for bit from that tag, not from the current code.

## 2. Log-score: `evaluate.py logscore`

```bash
python evaluate.py logscore > ../logs/logscore.log 2>&1   # selection (trajectory, best_k), then report (references, SC-SI at best_k)
```

For the M=5000 runs, see below. For each toy, `evaluate.py` computes what the results files do not hold yet, in two steps: the **selection** (`logscore_select`: the SC-SI trajectory on the selection pairs, then `best_k`) and the **report** (`logscore_report`: the references, oracle and IW-ML, and SC-SI at `best_k` on the report pairs). Rerunning a finished evaluation recomputes and changes nothing.

The predictive log-score of a method is `log (1/J) Σ_j p(Ce_val | C_j)`, with `C_j` drawn from its posterior given `Ce_cal`, averaged over 10 validation pairs (`Ce_cal`, `Ce_val`) that share a latent C. Every method is scored on the same pairs with the same J = 2·10⁶ draws, so the gap to the oracle is paired pair by pair. The pairs are defined in `toy_data.py`:
- each pair set is drawn from `Generator(seed)`, and its seed is recorded in the results file and read back from it, so that every method written to a file is scored on the same pairs (a new file takes `--select_seed` / `--report_seed`, default 2000 / 2001);
- M=inf: the versioned files use seed 1000 for both roles, one set (`best_k` is the last checkpoint: no selection);
- finite data: independent pairs, seed 2000 to select `best_k` and 2001 to report it, so the reported value carries no selection bias.

The selection scores SC-SI on the checkpoints of `--ks` (`grid`: the default for M=inf, the checkpoints of `paths.GRID`; `all`: the default for finite data; `best`: none; or a list), with `--J_select` draws (default `--J`), then sets `best_k`: the run's own with M=inf, the argmax of this trajectory with finite data. The report scores, on the report pairs with `--J` draws, the references, the oracle (Monte Carlo, by direct draws or HMC, plus the closed form `oracle_exact` for the IW toys) and IW-ML (an inverse-Wishart prior fitted by maximum likelihood), and SC-SI at `best_k`.

| file | content |
|---|---|
| `{toy}_logscore.json` | `toy`, `n_val`, `J`, `N`, `d`, `val_seed` (seed of the pairs), `oracle` (and `oracle_exact`), `iw_ml`, `scsi` = {`tag`, `k`=best_k, `mean`, `se`, `per_task`, `ess`, `sec`} |
| `{STEM}_train.json` | adds `val_curve` = {k: SC-SI log-score}, `val_curve_per_task`, `val_curve_J`, `val_curve_n_val`, `val_curve_val_seed` |

A point of the trajectory costs about one GPU minute.

## 3. W1: `evaluate.py w1`

```bash
python evaluate.py w1 > ../logs/W1.log 2>&1   # trajectory, then report (oracle floor, IW-ML, SC-SI at best_k); builds {toy}_ref.pt if missing
```

W1 is computed on 128 test tasks (`toy_data.make_testset`, `Generator(777)`), against the oracle reference posterior (direct draws or HMC, 2048 draws per task, cached in `{toy}_ref.pt`). For each task and each of six statistics of C (`logdet`, `logcond`, `top_share`, `ldv_top`, `ldv_bot`, `corr01`), W1(method, oracle) is divided by the reference sd. The per-task values are aggregated by the mean or the median over the tasks, and the value is the average over the statistics. A task where a statistic is degenerate is left out (`corr01` on the diagonal toy).

Two steps, on the same test tasks. The **trajectory** (`w1_trajectory`) scores SC-SI on the checkpoints of `--ks` (same choices as in step 2) and at `best_k`, into `_train.json`; it reads `best_k` from there, so with finite data run step 2 first. The **report** (`w1_report`) writes to `{toy}_W1.json` the references, the oracle sampling floor (W1 between the two halves of the reference draws) and IW-ML, and SC-SI at `best_k` with its per-statistic detail.

| file | content |
|---|---|
| `{toy}_W1.json` | `toy`, `n_test`, `n_ref`, `J`, `N`, `d`, then `mean` and `median`, each with `oracle`, `iw_ml` and `scsi` {`tag`, `k`=best_k}; each entry holds `value` and `detail` = {stat: {`w1`, `std`}} |
| `{STEM}_train.json` | adds `w1_curve_mean`, `w1_curve_median` = {k: value}, `w1_curve_n_test`, `w1_curve_n_ref`, `w1_curve_J` |

## 3b. Energy distance: `evaluate.py energy`

```bash
python evaluate.py energy [--data M5000] [--toys a,b] [--tag TAG]
```

A complement to the W1 on the whole matrix (`evaluation/energy.py`): per test task, the draws are mapped to log-Euclidean coordinates svec(log C) and D = (2 E|X − Y| − E|X − X′| − E|Y − Y′|) / E|Y − Y′| (X the method's draws, Y the oracle reference draws; zero iff the laws are equal, no bandwidth), aggregated by the mean and the median over the tasks. Same test tasks, reference draws and method draws as the W1. It writes `{toy}_energy.json` (same layout as `{toy}_W1.json`): the oracle floor (two halves of the reference draws; ≈ 0, the estimator being unbiased), IW-ML and SC-SI at `best_k`.

## 4. Figure and tables

```bash
python toy_logscore_w1_curve.py               # figs/log-space/toys_M=-1/logscore_w1_vs_k_d8.png          (W1 median)
python toy_logscore_w1_curve.py --mean        # figs/log-space/toys_M=-1/logscore_w1_vs_k_d8_meanW1.png   (W1 mean)
python toy_logscore_w1_curve.py --no_hetero   # figs/log-space/toys_M=-1/logscore_w1_vs_k_d8_nohetero.png
python toy_logscore_w1_curve_spectral.py      # figs/spectra-space/toys_M=-1/logscore_w1_vs_k_d8_spectral.png   (with the spectral runs)
python toy_paper_table.py                     # figs/log-space/toys_M=-1/toy_paper_table.txt   (paper table, LaTeX rows)
python toy_w1_tables.py                       # figs/log-space/toys_M=-1/toy_w1_table_{mean,median}.{md,tex}   (W1 only)
```

With `--data M5000`, the tables go to `figs/log-space/toys_M=5000/`. The figure is drawn for M=inf only.

**The figure** (M=inf) has one column per toy:
- top row: the SC-SI log-score minus the oracle along k (`val_curve`);
- bottom row: the SC-SI W1 along k (`w1_curve_*`);
- dashed line: IW-ML, from `{toy}_logscore.json` and `{toy}_W1.json`.

**The paper table** reads `{toy}_logscore.json` and `{toy}_W1.json`, so it reports SC-SI at `best_k`. Its columns are the log-score gap, oracle − method, paired over the 10 pairs, then the six W1 statistics and their average. It writes two tables, W1 median and W1 mean. For the IW toys, the IW-ML gap is the closed-form expected gap `IW_EXACT_EXPECTED` (−0.001), defined in `evaluation/logscore.py`.

**The spectral figure** (`toy_logscore_w1_curve_spectral.py`) is the `--no_hetero` figure with, in green, the spectral runs (below) in the IW-RI and iso-diagonal columns; their log-score trajectory is at J=2·10⁵ (the blue curves: J=2·10⁶). It also writes `figs/log-space/toys_M=-1/toy_spectral_table.txt`: at `best_k`, the log-score gap to the oracle (paired, J=2·10⁶) and the W1 of the spectral and production runs, IW-ML and the oracle floor.

Nothing is recomputed in step 4: steps 1–3 produce every number.

## The spectral runs (M=inf)

For a rotationally invariant prior, the posterior of the eigenvalues of C given Ce depends only on the eigenvalues of Ce. The spectral runs (`SCSIConfig.encoding="spectral"`, `charts.Spec`) learn this d-dimensional conditional law; the eigenvectors of each final draw are then sampled given Ce by a Metropolis–Hastings chain on the orthogonal group (`charts.sample_orientation`, 30000 Givens steps). Two toys have such a prior, `iw_ri_d8_inf` and `iso_diag_d8_inf`. Their runs (tag `spectral_follmer`) keep the hyperparameters of the former `spectra-space` experiment (`train_spectral.sh`: Föllmer SDE with σ=1 and 50 steps, standardized head, MLP-4 w256, initial prior `raw`), trained in one stage (k=0..120 and k=0..240). `best_k` is the last checkpoint, as for every M=inf run.

```bash
bash train_spectral.sh      # training, log-score (trajectory at J=2e5, best_k at J=2e6), W1 and energy, about 3 h on one GPU
```

The runs and their results are in `results/spectra-space/toys_M=-1/`, the spectral figure and table in `figs/spectra-space/toys_M=-1/`. The references are those of log-space (same pairs and test tasks, copied by `evaluate.py`). The evaluation takes `--tag spectral_follmer --space spectra-space`; the value at `best_k` is the entry `scsi_spectral_follmer` of `{toy}_logscore.json`, `{toy}_W1.json` and `{toy}_energy.json`. In the iso-diagonal training, a few gradient steps had a non-finite loss (k=97 and 163, 23 and 21 of 800) and were skipped.

## Finite data: the M=5000 runs

`backend/toys.py` also defines `{toy}_d8_M5000`, the finite-data counterparts of the production toys: same prior, N=40 and architecture, but one fixed training ensemble of M=5000 noisy Ce, and one training stage (k=0..700, cosine outer lr). `train_M5000.sh` trains all seven, in about 35 min to 1 h 30 each on one GPU.

They go through steps 1 to 4 with `--data M5000`. Two points differ from M=inf:
- `best_k` is chosen by `evaluate.py logscore` (step 2), as the argmax of the log-score trajectory, so step 2 must run before `evaluate.py w1` (step 3);
- by default, both trajectories cover every checkpoint (`--ks all`), not the grid.

The log-score trajectory of the versioned M=5000 runs was computed at a reduced budget, J=2·10⁵; the report (references and SC-SI at `best_k`) at J=2·10⁶:

```bash
python evaluate.py logscore --data M5000 --J_select 200000
python evaluate.py w1 --data M5000
```

Results and remarks: `M5000_W1_bestk.txt`.
