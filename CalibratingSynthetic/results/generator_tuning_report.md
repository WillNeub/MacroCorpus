# Generator tuning pilot: FRED-MD Treasury yields

## Design

- Data: the existing 2026-10 FRED-MD six-yield block `GS10`, `GS5`, `GS1`, `TB3MS`, `AAA`, `BAA`; the vintage prescribes first differences for all six.
- Configurations were selected using only expanding-window origins through 2015-12; the later test origins start at 2016-01.
- The target is the level of `GS10`. At each origin, models are refit using only the observations then available; forecasts are evaluated at 1, 3, 6, and 12 months. This differs from the original fixed-parameter SBI experiment, but mirrors the information available at each origin.
- Selection score is the mean across horizons of candidate RMSE divided by the random-walk RMSE on the same selection origins. Lower is better.
- ARMA orders cover the paper's `p,q in {0,1,2,3}` support, excluding `(0,0)` as the paper replaces it with AR(1). The grid tests the published order support; it does not assert a universal order.
- BVAR sensitivity uses the archived conjugate Minnesota fitter's single `prior_scale`; it is not the MACROCAST two-tightness prior. DFM sensitivity is a PCA factor-VAR fit using the live DFM equation, not a full Kalman/EM re-estimation. HH uses the paper's fixed DGP matrices with intercepts estimated on each fitting window, and forecasts the first component rather than its aggregate. RS-OU uses quantile-binned regimes and the paper's mean-reversion and transition prior ranges; it is a screening estimator, not a latent-state maximum-likelihood fit.

## Settings selected before the test period

Across selection and test origins, ARMA fits required 1 Nelder–Mead fallback after L-BFGS; 54 optimizer/start warnings were recorded. Non-converged fits are retried, and the run fails if the retry also fails.

| Family | Selected setting | Selection relative RMSE | Test relative RMSE |
|---|---|---:|---:|
| ARMA | ARMA(2,2) | 0.870 | 0.997 |
| VAR | VAR(2) | 0.898 | 0.987 |
| BVAR | BVAR(lags=2, prior_scale=0.40) | 0.896 | 0.981 |
| DFM | DFM(k=3, p=2) | 0.883 | 0.982 |
| HH | HH(DGP3) | 0.953 | 0.993 |
| RSOU | RSOU(K=2, theta=5, diag_alpha=15) | 0.906 | 1.025 |

## Held-out level RMSE

| Family | Setting selected on pre-test data | Horizon | RMSE (percentage points) |
|---|---|---:|---:|
| ARMA | ARMA(2,2) | 1 | 0.1986 |
| ARMA | ARMA(2,2) | 3 | 0.3407 |
| ARMA | ARMA(2,2) | 6 | 0.5823 |
| ARMA | ARMA(2,2) | 12 | 0.9279 |
| VAR | VAR(2) | 1 | 0.1878 |
| VAR | VAR(2) | 3 | 0.3445 |
| VAR | VAR(2) | 6 | 0.5764 |
| VAR | VAR(2) | 12 | 0.9423 |
| BVAR | BVAR(lags=2, prior_scale=0.40) | 1 | 0.1862 |
| BVAR | BVAR(lags=2, prior_scale=0.40) | 3 | 0.3395 |
| BVAR | BVAR(lags=2, prior_scale=0.40) | 6 | 0.5758 |
| BVAR | BVAR(lags=2, prior_scale=0.40) | 12 | 0.9429 |
| DFM | DFM(k=3, p=2) | 1 | 0.1913 |
| DFM | DFM(k=3, p=2) | 3 | 0.3324 |
| DFM | DFM(k=3, p=2) | 6 | 0.5733 |
| DFM | DFM(k=3, p=2) | 12 | 0.9431 |
| HH | HH(DGP3) | 1 | 0.1869 |
| HH | HH(DGP3) | 3 | 0.3646 |
| HH | HH(DGP3) | 6 | 0.5649 |
| HH | HH(DGP3) | 12 | 0.9333 |
| RSOU | RSOU(K=2, theta=5, diag_alpha=15) | 1 | 0.2136 |
| RSOU | RSOU(K=2, theta=5, diag_alpha=15) | 3 | 0.3649 |
| RSOU | RSOU(K=2, theta=5, diag_alpha=15) | 6 | 0.5612 |
| RSOU | RSOU(K=2, theta=5, diag_alpha=15) | 12 | 0.9286 |
| Baseline | Random walk | 1 | 0.1885 |
| Baseline | Random walk | 3 | 0.3549 |
| Baseline | Random walk | 6 | 0.5887 |
| Baseline | Random walk | 12 | 0.9409 |

## Interpretation

Treat the selected settings as candidates for this yield block, not as universal macroeconomic defaults. The single 10-year-yield target, revised 2026-10 vintage, overlapping horizons, and 16 test origins limit statistical power. The selection split prevents choosing a setting from the test results; differences should still be checked across additional vintages and broader FRED-MD series.

This pilot evaluates forecasting utility rather than the full synthetic-panel distribution. RS-OU and HH results are screening evidence only: their shock-scale, regime-duration distribution, aggregate weights, and break behavior need separate panel-level moment validation before the settings are selected for corpus generation.

## Source and reuse

This extends the data loader and rolling forecast design in `macrocal.experiment`. Run with `python -m macrocal.tune_generators`; detailed per-origin values are in `generator_tuning_forecasts.csv` and per-candidate scores are in `generator_tuning_summary.csv`.
