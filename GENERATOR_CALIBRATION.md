# Generator parameterization and calibration

This guide records where generator parameters come from and how to justify
values that are not prescribed by a paper. It covers the live simulation
kernels in `ARMA/`, `RSOU/`, `HH/`, `DFM/`, and `BVAR/`.

## What is implemented

The live generators accept caller-supplied parameters; they do not choose lag
orders, fit a model to FRED-MD, or run a shared calibration procedure. In
particular:

- `ARMA/` implements ARMA, ARMA-GARCH, and ARMA-SV simulation.
- `RSOU/rs-ou.py` implements the regime-switching OU recursion.
- `HH/hh.py` implements the disaggregate VAR(1) and aggregate.
- `DFM/` and `BVAR/` implement DFM and BVAR simulation, including volatility
  variants. These simulation APIs do not estimate their parameters.
- `archive/DFM/` and `archive/BVAR/` retain older fit-and-simulate code. Their
  fitting specifications are not the MACROCAST specifications below.
- `CalibratingSynthetic/` is a separate yield-panel calibration experiment; it
  does not calibrate the generators in this guide.

The current `main` branch contains all three families described in the
Chicago/Cleveland/Atlanta summary. The parameter dataclasses and simulation
entry points are also present on `generator-format`; older feature branches
contain earlier versions.

## A reproducible calibration protocol

Use the following protocol whenever a value is estimated or selected rather
than copied directly from a paper:

1. **Fix the data vintage and transformations.** Record the FRED-MD vintage,
   transformation codes, series, sample dates, and any standardization. Fit
   using the training period only.
2. **Start with a paper benchmark.** Keep published DGP parameters unchanged
   where applicable. Mark any changes in dimension, scaling, breaks, or
   initialization as an adaptation.
3. **Tune against stated targets.** Compare generated and training data on
   means, standard deviations, quantiles, autocorrelations (including lags
   1, 3, 6, and 12 for monthly data), cross-series correlations, and volatility
   clustering where relevant. Use simulation replications to measure Monte
   Carlo variation.
4. **Select on a chronological validation period.** Use a declared score and
   a small grid or seeded low-discrepancy search. Do not select parameters on
   the final test period. Prefer a simpler setting when its score is
   indistinguishable from a more complex one.
5. **Save the evidence.** Keep the data-vintage identifier, transformations,
   parameter values, source/paper table or selection rule, search bounds,
   random seeds, and validation results with each calibration.

For a moment-matching search, let `s_obs` be the vector of summaries from the
training data and `s_r(theta)` the same summaries from simulation replicate
`r`. A concrete score is
`J(theta) = (mean_r s_r(theta) - s_obs)' W (mean_r s_r(theta) - s_obs)`,
where `W` is fixed in advance (for example, the inverse of a regularized
training-block-bootstrap covariance of `s_obs`). Use the same summaries,
weights, series transformations, and simulation length for every candidate.
For regime models include regime-duration/scale summaries; for volatility
variants include summaries of squared returns or innovations. This supplies a
specific comparison rule while keeping estimation uncertainty visible through
the replicate distribution.

This is a recommended process, not functionality already provided by the
simulation APIs. A generator should not be described as “calibrated” unless its
data, objective, and selected parameters are recorded.

## Empirical screening pilot: six FRED-MD yields

The separate `CalibratingSynthetic` tuning pilot compares 102 configurations
on the 2026-10 vintage's six Treasury-yield series. It selects settings on 12
rolling origins whose forecast horizons end by 2015-12, then evaluates them on
16 later origins. Selection minimizes the mean across 1-, 3-, 6-, and
12-month RMSE ratios to a random-walk forecast of the `GS10` level. The
selected settings and their held-out RMSE ratios were:

| Model family | Selection-window setting | Mean test RMSE ratio vs random walk |
|---|---|---:|
| ARMA | ARMA(2,2) | 0.997 |
| VAR | VAR(2) | 0.987 |
| BVAR | VAR(2), prior scale 0.40 | 0.981 |
| DFM | 3 PCA factors, factor VAR(2) | 0.982 |
| Hendry–Hubrich | DGP3 | 0.993 |
| RS-OU | K=2, theta=5, diagonal concentration 15 | 1.025 |

These are screening results for one target, vintage, and forecast objective,
not universal macroeconomic defaults or a full synthetic-panel
moment-calibration. In particular, the pilot uses an archived single-scale
BVAR fitter, a PCA factor-VAR approximation rather than EM/Kalman DFM
estimation, and quantile-binned RS-OU regimes. Its Hendry–Hubrich forecast is
for the first component of the selected DGP, not the aggregate. Use the
settings as testable starting points only; validate panel moments, additional
series and vintages before choosing generator parameters. The
[pilot report](./CalibratingSynthetic/results/generator_tuning_report.md)
contains the full design, per-horizon errors, and limitations.

## ARMA, ARMA-GARCH, and ARMA-SV

The live code accepts `ar` and `ma` coefficient vectors of lengths `p` and `q`;
it does not prescribe that either order be three. There are two defensible,
distinct use cases:

- **Paper-style synthetic corpus:** Mix, Don't Pick (Appendix B, Table 5)
  samples `p` and `q` independently from `{0, 1, 2, 3}` with probabilities
  `{0.1, 0.3, 0.4, 0.2}`; if both are zero, it sets `p = 1`. Thus `p = 3`
  occurs in 20% of order draws, rather than being a universal fixed order.
  The paper samples `sigma` log-uniformly from `[0.01, 2]`, and samples AR/MA
  coefficients from `U(-0.8, 0.8)` subject to stationarity/invertibility,
  falling back to `U(-0.3, 0.3)` after 100 failed draws. These are source-paper
  sampling rules, not fitting results for a particular macroeconomic series.
  The live `ARMA` simulator implements only the non-seasonal ARMA recursion:
  it does not include the paper's integration or optional seasonal terms, and
  it validates AR stationarity but does not check MA invertibility. Enforce
  invertibility in the parameter sampler if reproducing that part of the
  source design.
- **Calibration to one observed series:** If no paper prescribes the order,
  fit a candidate grid on the training sample and select the minimum-BIC model
  (using the same likelihood and sample for all candidates). For a monthly
  series, `p = 0..12`, `q = 0..12` is a practical search bound, not a source
  value; reduce it when the sample is short and report the bound.
  - Check that standardized residuals have no material remaining
    autocorrelation, and compare rolling-origin forecast error against nearby
    orders such as `p-1` and `p+1`.
  - Keep `p = 3` only if this procedure selects it and the residual and
    validation checks are acceptable. For a corpus sampled from the cited
    paper's prior, use its 20% probability for `p = 3` instead of claiming BIC
    selected that order.

Estimate the intercept and innovation scale with the selected model. In this
implementation, `c` is the ARMA intercept, not the unconditional mean: the
mean is `c / (1 - sum(ar))`. `sigma` is the shock standard deviation.
`burn_in` is a simulation setting, not a fitted model parameter; increase it
until reported moments no longer materially depend on the initialized
long-run-mean state.

For ARMA-GARCH, use the simplest GARCH order that accounts for residual
volatility clustering; the implemented GARCH(1,1) requires
`omega > 0`, `alpha >= 0`, `beta >= 0`, and `alpha + beta < 1`. Estimate its
parameters from training residuals, then check squared-residual
autocorrelation and volatility forecasts. For ARMA-SV, estimate `mu_x`,
`rho`, and `sigma_eta` from the same training residuals; `|rho| < 1` is
required. These constraints ensure valid simulations but do not by themselves
make a parameter set empirically calibrated.

## Chicago: regime-switching OU

`RSOU/rs-ou.py` implements the exact discrete-time OU transition (Mix, Don't
Pick, Eq. 8):

```text
x[t+1] = mu[k] + (x[t] - mu[k]) exp(-theta[k] dt)
          + sigma[k] sqrt((1 - exp(-2 theta[k] dt)) / (2 theta[k])) eta[t]
eta[t] ~ N(0, 1)
```

The regime follows a Markov chain. The source-paper values in the supplied
summary give a defensible prior for generating parameter candidates:

| Parameter | Paper-based starting point | Interpretation / caution |
|---|---|---|
| `K` | `{2, 3, 4}` with probabilities `{0.5, 0.3, 0.2}` | Use this distribution for a paper-style draw; compare `K` values on validation data if selecting a fitted specification. |
| `P` | Draw each row from a Dirichlet distribution; diagonal concentration `a ~ U(15, 50)` | With unit off-diagonal concentrations as an explicit implementation choice, `E[P[k,k]] = a / (a + K - 1)`. Expected duration conditional on `P[k,k]` is `1 / (1 - P[k,k])` steps. |
| `mu[k]` | Base `mu0 ~ U(-3, 3)` plus a signed offset of magnitude `U(1, 4)` | Treat the units as those of the generated series. These ranges can be wide for standardized data. |
| `theta[k]` | `U(0.05, 5)` | With monthly `dt = 1`, persistence is `exp(-theta)`, about `0.951` down to `0.0067`; the paper range spans very different speeds. |
| `sigma[k]` | `U(0.05, 2)` | Within a fixed regime, stationary standard deviation is `sigma / sqrt(2 theta)`. Screen combinations against the target scale rather than drawing each range independently without checks. |
| `dt`, `pi0` | `dt = 1`; uniform initial regime | These are the paper's time step and initial-regime convention. |

For an unemployment application, the Chicago Fed flow model has monthly
convergence speed `s + f`; matching its one-step persistence to the OU
persistence motivates `theta` near `s + f` (the supplied summary reports
roughly `0.3–0.5` per month historically). This is a calibration anchor, not an
identity between the two models: compare generated unemployment-rate
autocorrelation, scale, and regime durations before adopting it. The Fed
forecast-regression coefficients are not parameters of this OU generator.
The relationship between Fed flow shocks and OU shocks, and the initial
unemployment/flow values, are application-specific wiring choices.

An illustrative monthly, standardized-scale anchor—not a fitted or
paper-reported parameter set—is `K=2`, `mu=[-1, 1]`, `theta=[0.4, 0.4]`,
`sigma=[0.5, 0.5]`, `P=[[0.95, 0.05], [0.05, 0.95]]`, `dt=1`,
`pi0=[0.5, 0.5]`, and `x0=0`. The diagonal probability implies an expected
20-month regime duration. Re-estimate or replace this anchor for a different
series scale or vintage.

## Cleveland: Hendry–Hubrich disaggregate VAR

`HH/hh.py` implements the paper's VAR(1) Monte Carlo DGP and aggregate:

```text
(I + G L) y[t] = mu + nu[t],    nu[t] ~ N(0, Sigma)
y[t] = mu - G y[t-1] + nu[t],   y_aggregate[t] = omega' y[t]
```

The parameter passed as `G` has the paper's sign; the actual lag matrix is
`Gamma = -G`. The source-paper benchmarks are:

| DGP | `G` specification | Other source-paper settings |
|---|---|---|
| 1 | Two variables; diagonal entries `0.5`, no cross-effects | `mu = 1`, `Sigma = I`, equal aggregation weights |
| 2 | Two variables; diagonal `[-0.5, -0.3]`, `G[1,2]=0.6`, `G[2,1]=0.4` | `mu = 1`, `Sigma = I`, equal weights; lag-matrix eigenvalues are `0.9` and `-0.1` |
| 3 | Four variables; diagonal entries `-0.5`, no cross-effects | `mu = 1`, `Sigma = I`, equal weights |
| 4 | Four variables; diagonal `[-0.5, -0.3, -0.3, -0.3]`, `G[1,2]=0.6`, `G[2,1]=0.4`, other off-diagonals zero | `mu = 1`, `Sigma = I`, equal weights |

The paper reports `T = 100` and 1,000 replications for its Monte Carlo
experiment; these are experiment settings, not requirements for every corpus
panel. The paper's equal weights are ones (an aggregate sum). Dividing them by
the number of components changes the aggregate scale and is an application
choice. The implementation checks stability of `Gamma` and positive
definiteness of `Sigma`.

Cleveland has three components, whereas the source-paper DGPs use two or four.
For a transparent three-component adaptation, retain the first three rows and
columns of DGP4: diagonal `[-0.5, -0.3, -0.3]`, the same two cross-effects,
`mu = [1, 1, 1]`, `Sigma = I`, and `omega = [1, 1, 1]`. This is a design
choice—not a published three-component DGP. Start without a break; the paper
does not prescribe break magnitudes. Any intercept or variance break should
be labeled as ours and calibrated with an explicit sensitivity analysis.

The optional oil/error-correction channel described in the supplied summary
is not separately implemented in `HH/hh.py`.

The Cleveland Fed nowcast is a distinct target model, not the HH DGP: its
headline inflation equation uses core, food, and gasoline components; core and
food use 12-month moving averages; gasoline is linked to oil through an
error-correction model; and the component coefficients are periodically
re-estimated every 24 months, while its oil relationship is estimated on
60-month windows. These are calibration-window references, not HH parameter
values. If using the HH aggregate as a Cleveland-inspired panel, record how
its three synthetic components map to those series and validate the component
and aggregate behavior. Do not interpret HH's `G` matrix as the Cleveland
Fed's estimated nowcast coefficients.

## Atlanta: DFM and BVAR

The supplied MACROCAST summary specifies monthly generators whose parameter
estimates are obtained from each FRED-MD vintage, with 60 burn-in months and
400 retained months:

| Generator | Paper-based specification | What the live simulator receives |
|---|---|---|
| DFM | Up to 3 factors and factor VAR order 2; GDPNow's one-factor AR(3) is a different Fed specification | Estimated factor loadings `B`, idiosyncratic standard deviations, factor VAR matrices, and factor innovation covariance |
| BVAR | VAR order 2; Minnesota-prior own-first-lag mean 1 for log levels and 0 otherwise; lag decay `d=1`; clustered `lambda1/lambda2 = 0.10/0.50`, full-system `0.05/0.30`; clustered variant starts with 8 groups and splits any group above 16 variables | Estimated VAR coefficients and covariance, plus data means and scales |

Estimate these on the consistently transformed vintage, and store the fitted
parameter bundle with that vintage's identifier. Do not apply quarterly
GDPNow settings such as five quarterly lags or its monthly price BVAR's 12
lags to the MACROCAST monthly generator: they refer to different equations and
frequencies.

GDPNow's one-factor AR(3) is estimated on 124 standardized monthly series; its
source-series equations add own lags (typically 1–12, 6–12 for consumption)
and factor lags (0–3), selected by AIC. Those terms are not part of the live
DFM kernel, which has white-noise idiosyncratic errors. Use the GDPNow
specification as a separately labeled alternative or as a source of
diagnostic targets; do not describe the current DFM as a GDPNow replication.

Important implementation boundary: `DFMParams` and `BVARParams` only simulate.
The archived DFM fitter uses three factors and order two by default, but it is
an older helper rather than a verified MACROCAST replication. The archived
BVAR fitter uses a different, single-scale Minnesota prior (and defaults to
six lags); it does not implement MACROCAST's separate `lambda1` and
`lambda2` settings. Do not cite those archived defaults as MACROCAST
calibration. A faithful fit for the paper's prior settings must be provided
separately before claiming that correspondence.

The DFM-SV, DFM-GARCH, and BVAR-SV variants add volatility parameters not in
the baseline MACROCAST DFM/BVAR specification. Estimate or tune those against
training-period squared-innovation behavior and validate volatility clustering
out of sample; they are extensions, not MACROCAST paper defaults.

## Sources

- Brave, Henken, Karger, and Safi (2026), “The Chicago Fed Labor Market
  Indicators,” Chicago Fed Working Paper 2026-09:
  <https://www.chicagofed.org/publications/working-papers/2026/2026-09>
- Nagpal et al. (2026), “Mix, Don't Pick,” Eq. 8:
  <https://arxiv.org/abs/2606.09912>
- Knotek and Zaman, “Nowcasting U.S. Headline and Core Inflation,” Cleveland
  Fed Working Paper 14-03R:
  <https://www.clevelandfed.org/publications/working-paper/2014/wp-1403r-nowcasting-us-headline-and-core-inflation>
- Hendry and Hubrich (2011), “Combining Disaggregate Forecasts or Combining
  Disaggregate Information to Forecast an Aggregate,” ECB Working Paper 1155:
  <https://www.ecb.europa.eu/pub/pdf/scpwps/ecbwp1155.pdf>
- Banerjee, Dolado, Hendry, and Smith (1986), Monte Carlo oil/error-correction
  DGP (optional channel in the supplied summary; not implemented here).
- Carriero, Pettenuzzo, and Shekhar (2026), MACROCAST, Eqs. 4–6.
- Higgins (2014), “GDPNow: A Model for Nowcasting GDP,” Atlanta Fed Working
  Paper 2014-7.
