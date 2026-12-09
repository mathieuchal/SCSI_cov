"""SC-SI backend:
  scsi.py      the self-consistent EM loop (SCSI) and its configuration (SCSIConfig)
  charts.py    the coordinates of a covariance matrix: log (Sym), Cholesky (Chol), spectral (Spec)
  sampler.py   the interpolant and its sampler: Follmer SDE or ODE (Sampler)
  model.py     the drift networks (DriftNet and its architectures)
  linalg.py    the Wishart channel and the linear algebra helpers
  covutils.py  the baselines (IW-ML, OAS, LW-NLS, RIE) and the scores
  toys.py      the toy priors and their oracle samplers
  plotstyle.py the figure style"""
