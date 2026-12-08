# Synthetic calibration experiment: FRED-MD Treasury yields

> Historical output: this report predates the forecast-target date-alignment
> correction in `macrocal.experiment`. Regenerate the experiment before relying
> on the forecast scores below.

## Setup

- Dataset file: `fredmd_2026-10-md.csv`; series `GS10`, `GS5`, `GS1`, `TB3MS`, `AAA`, and `BAA`.
- FRED-MD transformation code 2 is applied to all six series: first differences in percentage points. The forecast target is the level of `GS10` (10-year Treasury constant-maturity yield).
- Calibration cutoff: 2015-12. The fixed calibration is evaluated at 16 subsequent rolling forecast origins, with horizons 1, 3, 6, and 12 months. Future observations are used only as realized targets and as observed conditioning history after each origin.
- The empirical reduced form is a constant VAR(2), shared across the real and simulated panels. All series are standardized using the calibration window only.
- Structural calibration: 32 Sobol configurations × 20 independent panels; MCS bootstrap with max-t elimination at 90% confidence.
- SBI: 800 prior simulations. NPE uses a masked autoregressive flow; NRE trains a joint-vs-product neural classifier and samples its ratio target by random-walk Metropolis.
- NPE training cap: 75 epochs. NRE uses 4 chains × 200 retained draws. Posterior predictive forecasts use 300 paths per origin/method and at most 30 distinct parameter draws.
- Impact-edge intervals use 50 block-bootstrap draws.

## Forecast results

| Method | Horizon (months) | RMSE (pp) | Median absolute error (pp) | Origins |
|---|---:|---:|---:|---:|
| AR(1) | 1 | 0.1833 | 0.1158 | 16 |
| VAR(2) | 1 | 0.1863 | 0.0825 | 16 |
| Random walk | 1 | 0.1885 | 0.0800 | 16 |
| NRE-MCMC | 1 | 0.1893 | 0.0740 | 16 |
| NPE-MAF | 1 | 0.1896 | 0.0802 | 16 |
| Prior predictive | 1 | 0.1901 | 0.0782 | 16 |
| MDI-MCS | 1 | 0.1908 | 0.0804 | 16 |
| NRE-MCMC | 3 | 0.3325 | 0.2904 | 16 |
| Prior predictive | 3 | 0.3336 | 0.3002 | 16 |
| MDI-MCS | 3 | 0.3351 | 0.3161 | 16 |
| NPE-MAF | 3 | 0.3360 | 0.3063 | 16 |
| VAR(2) | 3 | 0.3425 | 0.3208 | 16 |
| AR(1) | 3 | 0.3514 | 0.2886 | 16 |
| Random walk | 3 | 0.3549 | 0.3300 | 16 |
| AR(1) | 6 | 0.5732 | 0.3651 | 16 |
| VAR(2) | 6 | 0.5754 | 0.3781 | 16 |
| NPE-MAF | 6 | 0.5771 | 0.4174 | 16 |
| Prior predictive | 6 | 0.5801 | 0.4148 | 16 |
| MDI-MCS | 6 | 0.5801 | 0.3987 | 16 |
| NRE-MCMC | 6 | 0.5829 | 0.4201 | 16 |
| Random walk | 6 | 0.5887 | 0.4400 | 16 |
| AR(1) | 12 | 0.9362 | 0.6647 | 16 |
| VAR(2) | 12 | 0.9392 | 0.6470 | 16 |
| NRE-MCMC | 12 | 0.9394 | 0.6391 | 16 |
| Random walk | 12 | 0.9409 | 0.6550 | 16 |
| NPE-MAF | 12 | 0.9476 | 0.6186 | 16 |
| MDI-MCS | 12 | 0.9481 | 0.6302 | 16 |
| Prior predictive | 12 | 0.9512 | 0.5962 | 16 |

Lowest mean horizon-normalized RMSE: **NRE-MCMC** (mean normalized RMSE 1.013; descriptive ranking over the four tested horizons).

The sign tests below count origins on which absolute error is lower than VAR(2). Origins and overlapping multi-month horizons are not independent, so these p-values are descriptive rather than a confirmatory significance claim.

| Method | Horizon | Wins / non-ties vs VAR(2) | Sign-test p |
|---|---:|---:|---:|
| AR(1) | 1 | 7 / 16 | 0.8036 |
| AR(1) | 3 | 6 / 16 | 0.4545 |
| AR(1) | 6 | 6 / 16 | 0.4545 |
| AR(1) | 12 | 6 / 16 | 0.4545 |
| MDI-MCS | 1 | 6 / 16 | 0.4545 |
| MDI-MCS | 3 | 10 / 16 | 0.4545 |
| MDI-MCS | 6 | 6 / 16 | 0.4545 |
| MDI-MCS | 12 | 8 / 16 | 1.0000 |
| NPE-MAF | 1 | 8 / 16 | 1.0000 |
| NPE-MAF | 3 | 10 / 16 | 0.4545 |
| NPE-MAF | 6 | 6 / 16 | 0.4545 |
| NPE-MAF | 12 | 7 / 16 | 0.8036 |
| NRE-MCMC | 1 | 8 / 16 | 1.0000 |
| NRE-MCMC | 3 | 10 / 16 | 0.4545 |
| NRE-MCMC | 6 | 6 / 16 | 0.4545 |
| NRE-MCMC | 12 | 9 / 16 | 0.8036 |
| Prior predictive | 1 | 7 / 16 | 0.8036 |
| Prior predictive | 3 | 11 / 16 | 0.2101 |
| Prior predictive | 6 | 7 / 16 | 0.8036 |
| Prior predictive | 12 | 10 / 16 | 0.4545 |
| Random walk | 1 | 7 / 16 | 0.8036 |
| Random walk | 3 | 8 / 16 | 1.0000 |
| Random walk | 6 | 4 / 16 | 0.0768 |
| Random walk | 12 | 7 / 16 | 0.8036 |

## Structural calibration and validation

- Real-data residuals rejected Gaussianity by Jarque–Bera at 5% for 6/6 series. This is a prerequisite check, not proof of ICA identification.
- MCS retained 32/32 configurations; 0 were eliminated.
- Held-out NPE simulation-based calibration (SBC) 90% interval coverage by parameter: dynamics_scale=0.87, innovation_scale=0.87, degrees_freedom=0.73, sv_persistence=0.67, sv_vol_of_vol=0.87.
- NPE optimization convergence flag: converged.
- Discrete SBC-rank uniformity KS p-values (diagnostic, small validation sample): dynamics_scale=0.282, innovation_scale=0.076, degrees_freedom=0.118, sv_persistence=0.014, sv_vol_of_vol=0.105.
- NRE joint-vs-product classifier validation accuracy: 0.483; mean MCMC acceptance rate: 0.334. A classifier accuracy near 0.5 indicates weak ratio information at the tested simulation budget.
- Bootstrap edge validation: 16 empirical and 18 generated significant links; VM = 0.333.
- Recorded simulation/ICA failures: 9. Failed runs receive a finite worst-loss penalty and are listed in `structural_failures.csv`.

## Interpretation and caveats

- The Martinoli–Moneta–Pallante procedure is adapted to a six-series FRED-MD yield block: VAR(2) residuals, unrestricted FastICA, signed-permutation-invariant Hungarian MDI, repeated Sobol configurations, an MCS, and bootstrap edge validation.
- This is not a literal replication of their seven-variable quarterly climate–macro application. In particular, we use the FRED-MD prescribed first differences rather than a levels VAR and the MCS loss matrix uses independent stochastic replicates.
- Wiese et al.'s SBI machinery is adapted to a parsimonious heavy-tailed VAR(2) generator. The neural posterior is conditioned on first/second moments, lag/volatility summaries, cross-series correlation, residual non-Gaussianity, and the MDI to the observed impact matrix. This is not their agent-based macro model or its country-level 1,000-run forecasting design.
- This single-country, single-target experiment cannot reproduce the original papers' cross-country inference or establish that a method is generally best. The yield-only block is highly interdependent; ICA's non-Gaussian and independence assumptions remain substantive.
- No calibration information from dates after the cutoff enters the posterior or MCS. The forecast origins are overlapping and historical data use the 2026-10 revised vintage, not real-time vintages.

## Sources

- FRED-MD data page and vintage archive: https://www.stlouisfed.org/research/economists/mccracken/fred-databases
- Martinoli, Moneta, and Pallante (2024), *Calibration and validation of macroeconomic simulation models by statistical causal search*, https://doi.org/10.1016/j.jebo.2024.106786
- Wiese et al. (2024), *Forecasting Macroeconomic Dynamics using a Calibrated Data-Driven Agent-based Model*, https://arxiv.org/abs/2409.18760

Forecast rows written: 448. See `forecast_summary.csv`, `forecast_scores.csv`, `structural_config_losses.csv`, `structural_validation.json`, and `forecast_rmse.png`.
