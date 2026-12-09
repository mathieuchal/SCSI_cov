# Log-space

SC-SI in log-covariance space. The d=8 toy experiments of the paper (training, log-score, W1, figure and table) are in [`toys/`](toys/README.md).

The SC-SI backend (`toys/backend/`) also implements two other coordinate charts, Cholesky (`Chol`) and spectral (`Spec`, for rotationally invariant priors), in `charts.py`, and an ODE sampler next to the Föllmer SDE (`Sampler`, `sampler.py`). The spectral runs of the toys (formerly `spectra-space/`) are described in [`toys/README.md`](toys/README.md#the-spectral-runs-minf).
