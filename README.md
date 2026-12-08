# MacroCorpus
Repo for MacroCorpus Paper

## Generator parameterization

The live generators use caller-supplied parameters. See
[GENERATOR_CALIBRATION.md](./GENERATOR_CALIBRATION.md) for paper-based
parameter ranges, source-paper benchmarks, documented adaptations, and a
reproducible procedure for selecting and validating parameters. The guide also
distinguishes the live simulation kernels from the archived fitters and the
separate yield calibration experiment below.

## CalibratingSynthetic: synthetic calibration on FRED-MD yields

The `CalibratingSynthetic/` folder contains a reproducible experiment comparing structural and
simulation-based calibration for forecasting the U.S. 10-year Treasury yield.
The experiment uses the six-series FRED-MD yield block
`GS10`, `GS5`, `GS1`, `TB3MS`, `AAA`, and `BAA`. The official 2026-10 vintage is
stored in `data/fredmd_2026-10-md.csv`; code 2 in the vintage's transformation
row is applied as a first difference to each yield. Forecasts are evaluated in
the original percentage-point yield levels for `GS10`.

### Methods

#### Calibration by causal structure

`macrocal.structural` follows the protocol summarized in Martinoli, Moneta, and
Pallante (2024): estimate a VAR(2), identify its impact matrix with unrestricted
FastICA, compare the real and simulated impact matrices with a signed,
permutation-invariant Hungarian assignment, and use repeated independent runs
to form a 90% max-t model confidence set. The pipeline supports 200 scrambled
Sobol configurations and 200 simulated panels per configuration; the default
run is reduced to 32 x 20 because each simulation requires a VAR/ICA fit.
Jarque-Bera tests are recorded for real and simulated reduced-form residuals.
Bootstrap confidence intervals on aligned impacts produce binary edge matrices
and the validation score `VM = 1 - SHD / K²`.

#### Simulation-based Bayesian calibration

`macrocal.sbi_calibration` uses a parsimonious VAR(2) simulator with
Student-t innovations and optional stochastic volatility. Its five calibrated
parameters control transition strength, innovation scale, Student-t degrees of
freedom, volatility persistence, and volatility-of-volatility.

* **NPE-MAF:** prior simulations condition a masked autoregressive flow on the
  observed summary vector, following the paper's neural posterior estimation
  approach.
* **NRE-MCMC:** an MLP classifier separates joint `(theta, summary)` pairs
  from pairs drawn from the product of their marginals. Its logit estimates the
  likelihood-to-evidence ratio; bounded random-walk Metropolis samples the
  resulting posterior.
* **NPE validation:** held-out prior simulations are used for per-parameter
  90% interval coverage and simulation-based calibration rank checks.
* Summaries cover means, log standard deviations, autocorrelations at lags 1,
  4, and 12, cross-series correlations, residual Jarque–Bera statistics,
  squared-residual autocorrelation, and the MDI against the observed impact
  matrix.

#### Forecast evaluation

Calibration ends in December 2015. The fixed calibrations are compared at 16
subsequent forecast origins and horizons of 1, 3, 6, and 12 months. Results
include random-walk, AR(1), and VAR(2) benchmarks, the uncalibrated prior
predictive, the MDI-MCS survivors, NPE-MAF, and NRE-MCMC. Synthetic forecasts
are posterior-predictive means conditional on the observed history at each
origin. The posterior/MCS draws are not refit after the cutoff.

The sign test compares absolute errors with VAR(2) by horizon. Since origins
and horizons overlap, its p-values are descriptive. A single yield block and
one forecast target cannot support the cross-country significance claims in
Wiese et al. or establish a universally best methodology.

### Run

Python 3.11 or newer is recommended. From the `CalibratingSynthetic/` directory in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m macrocal.experiment
```

The default command is a tractable, reduced-scale experiment (32 Sobol
configurations x 20 simulations, 800 SBI simulations, and 16 forecast origins).
It writes the effective configuration and package versions to
`results/experiment_config.json`. To request the structural search size used in
the Martinoli et al. application and the larger Wiese-style posterior-predictive
forecast budget, use:

```powershell
.\.venv\Scripts\python.exe -m macrocal.experiment `
  --n-configs 200 --runs-per-config 200 --mcs-bootstrap 1000 `
  --n-sbi-simulations 2000 --npe-samples 1000 --npe-epochs 100 `
  --nre-chains 4 --nre-samples-per-chain 250 --nre-burn-in 1000 `
  --forecast-paths 1000 --forecast-parameter-draws 50 `
  --forecast-origins 20 --edge-bootstrap 100
```

Outputs are written to `results/`: forecast-level errors and summaries,
structural configuration/run losses, edge matrices and validation, an RMSE
figure, an experiment configuration, and a concise experiment report. The
paper-scale command is substantially more expensive because it requires 40,000
independent VAR/ICA fits. Pass `--data` and `--output-dir` to use a different
vintage or output location.

#### Generator-order tuning pilot

To compare ARMA orders, VAR lags, BVAR lag/prior scales, DFM factor/lag counts,
Hendry–Hubrich DGPs, and RS-OU settings on the same yield block, run from
`CalibratingSynthetic/`:

```powershell
.\.venv\Scripts\python.exe -m macrocal.tune_generators
```

Configurations are chosen on pre-2016 rolling origins and evaluated on
post-2015 origins. Outputs include per-origin forecasts, per-configuration
scores, a report, and an RMSE plot in `results/`. This pilot uses expanding
windows and evaluates the conditional mean of `GS10`; its RS-OU and HH rankings
are screening evidence, not full-panel distribution calibration. Broader
FRED-MD panels and additional vintages are needed before generalizing the
recommended settings.

### Scope and deviations

This is a method adaptation, not a literal reproduction of either paper. The
Martinoli et al. application uses seven quarterly climate-macro series and a
VAR in levels; here, the FRED-MD transformation codes prescribe first
differences for all six selected yields. The Wiese et al. study calibrates an
agent-based model against macroeconomic growth moments across OECD countries;
here, its NPE/NRE inference machinery is applied to a small, heavy-tailed VAR
generator and an expanded yield-panel summary vector. The experiment uses one
historical FRED-MD vintage, not real-time vintages. ICA still requires
non-Gaussian independent shocks, and the yields are highly interdependent.

### Sources

- FRED-MD data page and vintage archive:
  <https://www.stlouisfed.org/research/economists/mccracken/fred-databases>
- Martinoli, M., Moneta, A., and Pallante, G. (2024), “Calibration and
  validation of macroeconomic simulation models by statistical causal
  search,” *Journal of Economic Behavior & Organization*, 228, 106786.
  <https://doi.org/10.1016/j.jebo.2024.106786>
- Wiese, S. et al. (2024), “Forecasting Macroeconomic Dynamics using a
  Calibrated Data-Driven Agent-based Model.” <https://arxiv.org/abs/2409.18760>
