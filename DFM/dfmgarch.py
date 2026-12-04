"""
DFM synthetic panel generator with GARCH(1, 1) factor innovations.

Same DFM as dfm.py, but each factor innovation's variance follows a GARCH(1, 1) whose
long-run level is the base variance d, while the correlation between factors is kept fixed:

    v_t = omega + alpha u_{t-1}^2 + beta v_{t-1},   omega = d (1 - alpha - beta)
    u_t = sqrt(v_t) * (L z_t),                      z_t ~ N(0, I)

d is the diagonal of factor_cov and L L' its correlation matrix. v and u_{-1}^2 start at d.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dfm import DFMParams, check_lengths, dfm_kernel, dfm_measurement, split_covariance

__all__ = ["DFMGARCHParams", "draw_garch_factor_innovations", "simulate_dfm_garch"]


@dataclass(frozen=True)
class DFMGARCHParams:
    """Parameters of one DFM-GARCH panel generator (all supplied by the caller).

    dfm         : DFMParams for the factor dynamics, loadings and noise
    garch_alpha : reaction of the variance to last period's squared shock, >= 0
    garch_beta  : persistence of the variance, >= 0; garch_alpha + garch_beta < 1
    """

    dfm: DFMParams
    garch_alpha: float
    garch_beta: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "garch_alpha", float(self.garch_alpha))
        object.__setattr__(self, "garch_beta", float(self.garch_beta))
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.dfm, DFMParams):
            raise ValueError("dfm must be a DFMParams")
        if not np.isfinite([self.garch_alpha, self.garch_beta]).all():
            raise ValueError("garch_alpha and garch_beta must be finite")
        if self.garch_alpha < 0 or self.garch_beta < 0:
            raise ValueError("garch_alpha and garch_beta must be >= 0")
        if self.garch_alpha + self.garch_beta >= 1:
            raise ValueError(
                f"garch_alpha + garch_beta = {self.garch_alpha + self.garch_beta} must be < 1, "
                "otherwise the variance would explode."
            )


def draw_garch_factor_innovations(cov: np.ndarray, alpha: float, beta: float,
                                  total: int, rng: np.random.Generator) -> np.ndarray:
    """Draw total correlated factor innovations with GARCH(1, 1) variances."""
    base_var, L = split_covariance(cov)
    k = cov.shape[0]
    omega = base_var * (1.0 - alpha - beta)
    u = np.zeros((total, k))
    var = base_var.copy()
    prev_shock2 = base_var.copy()
    for t in range(total):
        var = omega + alpha * prev_shock2 + beta * var
        z = L @ rng.standard_normal(k)
        eps = np.sqrt(var) * z
        u[t] = eps
        prev_shock2 = eps ** 2
    return u


def simulate_dfm_garch(params: DFMGARCHParams, n_steps: int, burn_in: int,
                       rng: np.random.Generator) -> np.ndarray:
    """Simulate one (n_steps, N) panel after dropping burn_in factor steps."""
    check_lengths(n_steps, burn_in)
    dfm = params.dfm
    u = draw_garch_factor_innovations(dfm.factor_cov, params.garch_alpha, params.garch_beta,
                                      n_steps + burn_in, rng) * dfm.shock_scale
    factors = dfm_kernel(dfm.factor_coefs, u)[burn_in:]
    return dfm_measurement(dfm, factors, rng)
