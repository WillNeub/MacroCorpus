# Archive: fit-to-data generators

This folder holds the original **BVAR** and **DFM** generators as they were before
the move to the rs-ou generator format (see `RSOU/rs-ou.py`).

## What changed and why

The old code combined two jobs in one class:

1. **Fitting:** estimate parameters from a real data panel (`BVAR.fit(data)`,
   `DFM.fit_dfm(df)`).
2. **Simulating:** generate synthetic panels from those parameters
   (`generate`, `generate_panels` / `generate_pannels`).

The project convention is now that **callers supply parameters** through a frozen
`<Name>Params` dataclass, and each generator only simulates:

```python
params = BVARParams(coefficients=..., covariance=..., mean=..., scale=...)
panel = simulate_bvar(params, n_steps=400, burn_in=60, rng=np.random.default_rng(0))
```

Fitting, batching (`generate_panels`), saving and config will become shared code
later. Until then, the fitting code is kept here unchanged, so the original
behaviour can still be reproduced and compared against.

## Mapping old fitted output to the new params

| Old (after fitting) | New field |
|---|---|
| `BVAR.bundle["coefficients"]` | `BVARParams.coefficients` |
| `BVAR.bundle["covariance"]` | `BVARParams.covariance` |
| `BVAR.mean_`, `BVAR.scale_` | `BVARParams.mean`, `BVARParams.scale` |
| `BVAR_SV(sv_persistence, sv_vol_of_vol)` | `BVARSVParams(bvar, sv_persistence, sv_vol_of_vol)` |
| `DFM.bundle["B"]` | `DFMParams.B` |
| `DFM.bundle["resid_std"]` | `DFMParams.resid_std` |
| `DFM.bundle["var_meta"]["coefs"]` (several factors) | `DFMParams.factor_coefs` |
| `DFM.bundle["var_meta"]["phi"]` (one factor, `ar1d`) | `DFMParams.factor_coefs` with shape `(p, 1, 1)` |
| `DFM.bundle["var_meta"]["cov"]` | `DFMParams.factor_cov` |
| `generate(..., shock_scale, resid_scale)` | `DFMParams.shock_scale`, `DFMParams.resid_scale` |
| `DFM_SV(...)`, `DFM_GARCH(...)` | `DFMSVParams(dfm, ...)`, `DFMGARCHParams(dfm, ...)` |

With the same parameters and the same seed, the new `simulate_*` functions give
bit-for-bit the same output as the old `generate` methods.

## Running the archived code

Run from inside each folder, as before:

```bash
cd archive/BVAR && pytest -q
cd archive/DFM && python test.py      # fits a DFM on current.csv and prints diagnostics
```

## Changes made to the archived files

- `DFM/test.py`: the call `dfm.generate_df(...)` was changed to
  `dfm.generate_pannels(...)`. The method `generate_df` never existed in
  `dfm.py`, so the script crashed before this fix. No other archived file was
  changed.
