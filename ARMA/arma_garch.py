"""
ARMA(p, q) generator with GARCH(1, 1) shocks.

    y_t   = c + sum_{i=1}^{p} phi_i y_{t-i} + eps_t + sum_{j=1}^{q} theta_j eps_{t-j}
    eps_t = sqrt(h_t) z_t,   z_t ~ N(0, 1)
    h_t   = omega + alpha eps_{t-1}^2 + beta h_{t-1}

The first m = max(p, q, 1) steps carry no shock: y sits at its long-run mean and h at
the long-run variance omega / (1 - alpha - beta).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from arma import arma_kernel, check_arma_terms, check_lengths

__all__ = ["ARMAGARCHParams", "garch_innovations", "simulate_arma_garch"]


@dataclass(frozen=True)
class ARMAGARCHParams:
    """Parameters of one ARMA-GARCH(1, 1) process (all supplied by the caller).

    ar    : (p,) AR coefficients; must be stationary
    ma    : (q,) MA coefficients
    c     : constant term
    omega : baseline variance, > 0
    alpha : reaction of the variance to last period's squared shock, >= 0
    beta  : persistence of the variance, >= 0; alpha + beta < 1
    """

    ar: np.ndarray
    ma: np.ndarray
    c: float
    omega: float
    alpha: float
    beta: float

    def __post_init__(self) -> None:
        for name in ("ar", "ma"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=np.float64))
        for name in ("c", "omega", "alpha", "beta"):
            object.__setattr__(self, name, float(getattr(self, name)))
        self.validate()

    @property
    def long_run_variance(self) -> float:
        return self.omega / (1.0 - self.alpha - self.beta)

    def validate(self) -> None:
        check_arma_terms(self.ar, self.ma)
        if not np.isfinite([self.c, self.omega, self.alpha, self.beta]).all():
            raise ValueError("c, omega, alpha and beta must be finite")
        if self.omega <= 0 or self.alpha < 0 or self.beta < 0:
            raise ValueError("Need omega > 0, alpha >= 0 and beta >= 0.")
        if self.alpha + self.beta >= 1:
            raise ValueError(
                f"alpha + beta = {self.alpha + self.beta} must be < 1, "
                "otherwise the variance would explode."
            )


def garch_innovations(omega: float, alpha: float, beta: float,
                      z: np.ndarray, m: int) -> np.ndarray:
    """GARCH(1, 1) shocks eps_t = sqrt(h_t) z_t from standard-normal draws z, starting at step m."""
    total = z.shape[0]
    h = np.full(total, omega / (1.0 - alpha - beta))
    eps = np.zeros(total)
    for t in range(m, total):
        h[t] = omega + alpha * eps[t - 1] ** 2 + beta * h[t - 1]
        eps[t] = np.sqrt(h[t]) * z[t]
    return eps


def simulate_arma_garch(params: ARMAGARCHParams, n_steps: int, burn_in: int,
                        rng: np.random.Generator) -> np.ndarray:
    """Simulate one ARMA-GARCH series of length n_steps after dropping burn_in steps."""
    check_lengths(n_steps, burn_in)
    m = max(params.ar.shape[0], params.ma.shape[0], 1)
    total = m + burn_in + n_steps
    z = rng.standard_normal(total)
    eps = garch_innovations(params.omega, params.alpha, params.beta, z, m)
    y = arma_kernel(params.ar, params.ma, params.c, eps, m)
    return y[m + burn_in:]
