"""
BVAR synthetic panel generator with stochastic-volatility (SV) innovations.

Same VAR as bvar.py, but each innovation's variance follows a log-AR(1) around the
constant BVAR variance while the correlation between variables is kept fixed:

    h_t = log(d) + phi (h_{t-1} - log(d)) + sigma_h e_t,   e_t ~ N(0, I)
    u_t = exp(h_t / 2) * (L z_t),                          z_t ~ N(0, I)

d is the diagonal of the BVAR covariance and L L' its correlation matrix.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bvar import BVARParams, bvar_kernel, check_lengths

__all__ = ["BVARSVParams", "draw_sv_innovations", "simulate_bvar_sv"]


@dataclass(frozen=True)
class BVARSVParams:
    """Parameters of one BVAR-SV panel generator (all supplied by the caller).

    bvar           : BVARParams for the VAR dynamics and the base covariance
    sv_persistence : persistence phi of the log-variance, |phi| < 1
    sv_vol_of_vol  : standard deviation sigma_h of the log-variance shocks, > 0
    """

    bvar: BVARParams
    sv_persistence: float
    sv_vol_of_vol: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "sv_persistence", float(self.sv_persistence))
        object.__setattr__(self, "sv_vol_of_vol", float(self.sv_vol_of_vol))
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.bvar, BVARParams):
            raise ValueError("bvar must be a BVARParams")
        if not np.isfinite([self.sv_persistence, self.sv_vol_of_vol]).all():
            raise ValueError("sv_persistence and sv_vol_of_vol must be finite")
        if abs(self.sv_persistence) >= 1:
            raise ValueError("abs(sv_persistence) must be less than 1.")
        if self.sv_vol_of_vol <= 0:
            raise ValueError("sv_vol_of_vol must be positive.")


def draw_sv_innovations(covariance: np.ndarray, persistence: float, vol_of_vol: float,
                        total: int, rng: np.random.Generator) -> np.ndarray:
    """Draw total correlated innovations whose log-variances follow an AR(1)."""
    base_variance = np.clip(np.diag(covariance), 1e-12, None)
    standard_deviation = np.sqrt(base_variance)
    correlation = covariance / np.outer(standard_deviation, standard_deviation)
    correlation = (correlation + correlation.T) / 2
    try:
        cholesky = np.linalg.cholesky(correlation)
    except np.linalg.LinAlgError:
        cholesky = np.linalg.cholesky(correlation + np.eye(len(base_variance)) * 1e-8)

    log_variance_mean = np.log(base_variance)
    log_variance = log_variance_mean.copy()
    innovations = np.empty((total, len(base_variance)))
    for t in range(total):
        log_variance = (
            log_variance_mean
            + persistence * (log_variance - log_variance_mean)
            + vol_of_vol * rng.standard_normal(len(base_variance))
        )
        correlated_shock = cholesky @ rng.standard_normal(len(base_variance))
        innovations[t] = np.exp(log_variance / 2) * correlated_shock
    return innovations


def simulate_bvar_sv(params: BVARSVParams, n_steps: int, burn_in: int,
                     rng: np.random.Generator) -> np.ndarray:
    """Simulate one (n_steps, n) panel in data units after dropping burn_in steps."""
    check_lengths(n_steps, burn_in)
    bvar = params.bvar
    innovations = draw_sv_innovations(bvar.covariance, params.sv_persistence,
                                      params.sv_vol_of_vol, n_steps + burn_in, rng)
    path = bvar_kernel(bvar.coefficients, bvar.lags, innovations)
    return path[burn_in:] * bvar.scale + bvar.mean
