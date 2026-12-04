"""
ARMA(p, q) generator with stochastic-volatility (SV) shocks.

    y_t   = c + sum_{i=1}^{p} phi_i y_{t-i} + eps_t + sum_{j=1}^{q} theta_j eps_{t-j}
    eps_t = exp(x_t / 2) z_t,                     z_t   ~ N(0, 1)
    x_t   = mu_x + rho (x_{t-1} - mu_x) + eta_t,  eta_t ~ N(0, sigma_eta^2)

x_t is the log-variance. The first m = max(p, q, 1) steps carry no shock: y sits at
its long-run mean and x at mu_x.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from arma import arma_kernel, check_arma_terms, check_lengths

__all__ = ["ARMASVParams", "sv_innovations", "simulate_arma_sv"]


@dataclass(frozen=True)
class ARMASVParams:
    """Parameters of one ARMA-SV process (all supplied by the caller).

    ar        : (p,) AR coefficients; must be stationary
    ma        : (q,) MA coefficients
    c         : constant term
    mu_x      : long-run mean of the log-variance
    rho       : persistence of the log-variance, |rho| < 1
    sigma_eta : standard deviation of the log-variance shocks, > 0
    """

    ar: np.ndarray
    ma: np.ndarray
    c: float
    mu_x: float
    rho: float
    sigma_eta: float

    def __post_init__(self) -> None:
        for name in ("ar", "ma"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=np.float64))
        for name in ("c", "mu_x", "rho", "sigma_eta"):
            object.__setattr__(self, name, float(getattr(self, name)))
        self.validate()

    def validate(self) -> None:
        check_arma_terms(self.ar, self.ma)
        if not np.isfinite([self.c, self.mu_x, self.rho, self.sigma_eta]).all():
            raise ValueError("c, mu_x, rho and sigma_eta must be finite")
        if abs(self.rho) >= 1:
            raise ValueError(
                f"|rho| = {abs(self.rho)} must be < 1, otherwise the volatility would wander off."
            )
        if self.sigma_eta <= 0:
            raise ValueError("sigma_eta must be positive.")


def sv_innovations(mu_x: float, rho: float, z: np.ndarray, eta: np.ndarray,
                   m: int) -> np.ndarray:
    """SV shocks eps_t = exp(x_t / 2) z_t, with log-variance shocks eta, starting at step m."""
    total = z.shape[0]
    x = np.full(total, mu_x)
    eps = np.zeros(total)
    for t in range(m, total):
        x[t] = mu_x + rho * (x[t - 1] - mu_x) + eta[t]
        eps[t] = np.exp(x[t] / 2) * z[t]
    return eps


def simulate_arma_sv(params: ARMASVParams, n_steps: int, burn_in: int,
                     rng: np.random.Generator) -> np.ndarray:
    """Simulate one ARMA-SV series of length n_steps after dropping burn_in steps."""
    check_lengths(n_steps, burn_in)
    m = max(params.ar.shape[0], params.ma.shape[0], 1)
    total = m + burn_in + n_steps
    z = rng.standard_normal(total)
    eta = params.sigma_eta * rng.standard_normal(total)
    eps = sv_innovations(params.mu_x, params.rho, z, eta, m)
    y = arma_kernel(params.ar, params.ma, params.c, eps, m)
    return y[m + burn_in:]
