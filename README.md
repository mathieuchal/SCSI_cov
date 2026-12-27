# SC-SI: self-consistent stochastic interpolants for covariance priors and posteriors

Code of the paper's experiments. SC-SI learns, from **noisy empirical covariances only**, a prior over covariance
matrices C and the posterior P(C | Ce) of a new observation: no clean covariance is ever given to the learner.

## Main ideas

- **Observation model.** An empirical covariance is a draw of the Wishart channel, Ce = (1/N) C^{1/2} Z Zᵀ C^{1/2},
  with N samples. The channel is known; the prior of C is not.
- **Coordinates (charts).** C is encoded in a chart where the transport is learned: log C (`Sym`, the default),
  the Cholesky factor of C (`Chol`: the channel then never forms C) or the spectrum (`Spec`, for rotationally
  invariant priors).
- **Posterior sampler.** A conditional stochastic interpolant: a Föllmer-type Brownian bridge from the observation
  Ye to a posterior draw Y (Y₀ = Ye), whose drift is a neural network b(t, Y_t, Ye), integrated by an SDE
  (or an ODE from an independent Gaussian base).
- **Self-consistent EM.** Start from a simple Gaussian prior in chart coordinates; then repeat: draw posterior
  reconstructions of the observed Ce (E-step), push them again through the Wishart channel, and refit the drift on
  these synthetic (C, Ce) pairs (M-step). With infinite data (M=∞) a fresh ensemble is drawn at every iteration; with
  finite data the same M observations are reused.
- **Evaluation without ground truth.** The predictive log-score of a held-out observation, log p(Ce_val | Ce_cal),
  and the calibration of predictive intervals (PIT, coverage) need no clean C, so they apply to real data. On the
  toys, the learned posterior is also compared to the exact or HMC reference posterior: W1 on six statistics of C, and
  the energy distance on the whole matrix.
- **Baselines.** Sample covariance, linear (OAS) and nonlinear (LW) shrinkage, the rotationally invariant estimator
  of Bun-Bouchaud-Potters (RIE), and the inverse-Wishart conjugate prior fitted by marginal likelihood (IW-ML).

## Repository

```
SCSI_cov/
├── log-space/            the toy experiments, and the SC-SI code shared by all experiments
│   ├── requirements.txt  the Python environment (venv in log-space/.venv)
│   ├── logs/             training and evaluation logs
│   └── toys/
│       ├── backend/      SC-SI: EM loop (scsi.py), charts, sampler, drift networks, Wishart channel,
│       │                 baselines, scores, toy priors and their oracle samplers, figure style
│       ├── evaluation/   evaluation protocol and seeds, validation pairs and test tasks, log-score, W1, energy
│       ├── toy_train.py, evaluate.py, train_*.sh, eval_factor.sh, figure and table scripts
│       ├── results/      one folder per chart: log-space/ (log C), factor-space/ (Cholesky factor),
│       │                 spectra-space/ (spectrum); toys_M=-1 (infinite data) and toys_M=5000 (finite data) in each
│       └── figs/         the figures and tables, in the same folders
├── finance/              industry-portfolio experiment
└── eeg/                  EEG eyes-open / eyes-closed experiment
```

Each experiment has its own README with the exact commands: [`log-space/toys/README.md`](log-space/toys/README.md),
[`finance/README.md`](finance/README.md), [`eeg/README.md`](eeg/README.md).

## Experiments

**Toys (d = 8, N = 40)** — `log-space/toys/`. Seven priors with a known posterior: inverse-Wishart, rotationally
invariant (`iw_ri`) or not (`iw_nonri`), conjugate, with exact posterior draws; factor model (`factor`), isotropic
spikes on a Haar basis (`iso_diag`), AR(1) correlation (`ar1`), diagonal (`diag`) and heteroskedastic factors
(`hetero`), with HMC reference posteriors. Two data regimes: infinite data (a new ensemble of 5000 Ce at every EM
iteration) and a fixed ensemble of M = 5000 Ce. Each run is scored along training and at its selected checkpoint
`best_k` (the last one with M=∞, the argmax of the validation log-score with M=5000) by the log-score gap to the
oracle (J = 2·10⁶ posterior draws, 10 validation pairs), the W1 and the energy distance to the reference posterior
(128 test tasks), next to IW-ML. Runs: log chart (`log-space`, the paper runs), Cholesky chart (`factor-space`,
both regimes), spectral chart (`spectra-space`: `iw_ri`, `iso_diag`, M=∞); the references are shared.

**Finance (d = 12)** — `finance/`. Ken French's 48 industry portfolios, daily returns 1926–2026. A task is a 63-day
window on a random basket of 12 industries; the prior is learned from past windows on three expanding folds (test
months 1995–2026). Scored on the next 21 days: realised variance of the min-variance portfolio, coverage of
predictive intervals, tempered Wishart and Gaussian / Student-t daily-return log-scores; also the number of
meaningful factors (Bayes rule for the rank of a PCA factor model vs the Gavish-Donoho threshold).

**EEG (d = 8)** — `eeg/`. PhysioNet motor movement/imagery baseline runs, 109 subjects, alpha-band covariances of
4-s windows, subject-disjoint 5-fold cross-validation. Scored by the predictive log-score and coverage of the next
window, a split-half calibration test (directional variances, nonlinear functionals, open-vs-closed Riemannian
distance) and eyes-open / eyes-closed classification with posterior averaging.

## Setup and reproduction

```bash
cd log-space && python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

The JSON result files of the paper runs are versioned, so every figure and table is rebuilt from them without a GPU
(see each README); checkpoints and data are not versioned and are regenerated by the training scripts (a CUDA GPU
is needed). Runs are fully seeded. Two local git tags mark earlier code versions: `pre-callback-removal` (the
versioned M=∞ toy runs are retrained bit for bit from it) and `eeg-pre-backend` (the EEG paper run).
