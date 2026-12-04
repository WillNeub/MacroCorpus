"""
DFM synthetic panel generator with stochastic-volatility (SV) factor innovations.

Same DFM as dfm.py, but each factor innovation's log-variance follows an AR(1) around
the base variance while the correlation between factors is kept fixed:

    h_t = log(d) + phi (h_{t-1} - log(d)) + sigma_h e_t,   e_t ~ N(0, I)
    u_t = exp(h_t / 2) * (L z_t),                          z_t ~ N(0, I)

d is the diagonal of factor_cov and L L' its correlation matrix.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dfm import DFMParams, check_lengths, dfm_kernel, dfm_measurement, split_covariance

__all__ = ["DFMSVParams", "draw_sv_factor_innovations", "simulate_dfm_sv"]


@dataclass(frozen=True)
class DFMSVParams:
    """Parameters of one DFM-SV panel generator (all supplied by the caller).

    dfm            : DFMParams for the factor dynamics, loadings and noise
    sv_persistence : persistence phi of the log-variance, |phi| < 1
    sv_vol_of_vol  : standard deviation sigma_h of the log-variance shocks, > 0
    """

    dfm: DFMParams
    sv_persistence: float
    sv_vol_of_vol: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "sv_persistence", float(self.sv_persistence))
        object.__setattr__(self, "sv_vol_of_vol", float(self.sv_vol_of_vol))
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.dfm, DFMParams):
            raise ValueError("dfm must be a DFMParams")
        if not np.isfinite([self.sv_persistence, self.sv_vol_of_vol]).all():
            raise ValueError("sv_persistence and sv_vol_of_vol must be finite")
        if abs(self.sv_persistence) >= 1:
            raise ValueError("abs(sv_persistence) must be less than 1.")
        if self.sv_vol_of_vol <= 0:
            raise ValueError("sv_vol_of_vol must be positive.")


def draw_sv_factor_innovations(cov: np.ndarray, persistence: float, vol_of_vol: float,
                               total: int, rng: np.random.Generator) -> np.ndarray:
    """Draw total correlated factor innovations whose log-variances follow an AR(1)."""
    base_var, L = split_covariance(cov)
    k = cov.shape[0]
    mu = np.log(base_var)
    u = np.zeros((total, k))
    h = mu.copy()
    for t in range(total):
        h = mu + persistence * (h - mu) + vol_of_vol * rng.standard_normal(k)
        z = L @ rng.standard_normal(k)
        u[t] = np.exp(h / 2.0) * z
    return u


def simulate_dfm_sv(params: DFMSVParams, n_steps: int, burn_in: int,
                    rng: np.random.Generator) -> np.ndarray:
    """Simulate one (n_steps, N) panel after dropping burn_in factor steps."""
    check_lengths(n_steps, burn_in)
    dfm = params.dfm
    u = draw_sv_factor_innovations(dfm.factor_cov, params.sv_persistence, params.sv_vol_of_vol,
                                   n_steps + burn_in, rng) * dfm.shock_scale
    factors = dfm_kernel(dfm.factor_coefs, u)[burn_in:]
    return dfm_measurement(dfm, factors, rng)
