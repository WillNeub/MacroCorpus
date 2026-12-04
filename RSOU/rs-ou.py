"""
Regime-switching Ornstein-Uhlenbeck (RS-OU) generator.

Mix, Don't Pick (Nagpal et al., 2026), Eq. 8 -- https://arxiv.org/pdf/2606.09912

    x_{t+1} = mu_k + (x_t - mu_k) * exp(-theta_k * dt)
              + sigma_k * sqrt((1 - exp(-2 * theta_k * dt)) / (2 * theta_k)) * eta_t,
    eta_t ~ N(0, 1)

k is the active regime, which follows a Markov chain with transition matrix P.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["RSOUParams", "sample_regime_path",
           "rsou_step_coefficients", "rsou_kernel", "simulate_rsou"]


@dataclass(frozen=True)
class RSOUParams:
    """Parameters of one RS-OU process with K regimes (all supplied by the caller).

    mu    : (K,) long-run level per regime
    theta : (K,) mean-reversion rate per regime, > 0
    sigma : (K,) noise scale per regime, >= 0
    P     : (K, K) transition matrix, P[i, j] = Pr(k_{t+1} = j | k_t = i)
    dt    : time step (the paper uses 1)
    pi0   : (K,) initial-regime probabilities
    x0    : starting value of the series
    """

    mu: np.ndarray
    theta: np.ndarray
    sigma: np.ndarray
    P: np.ndarray
    dt: float
    pi0: np.ndarray
    x0: float

    def __post_init__(self) -> None:
        for name in ("mu", "theta", "sigma", "P", "pi0"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=np.float64))
        object.__setattr__(self, "dt", float(self.dt))
        object.__setattr__(self, "x0", float(self.x0))
        self.validate()

    @property
    def K(self) -> int:
        return int(self.mu.shape[0])

    def validate(self) -> None:
        K = self.K
        if not (self.mu.shape == self.theta.shape == self.sigma.shape == self.pi0.shape == (K,)):
            raise ValueError(f"mu, theta, sigma, pi0 must all have shape ({K},)")
        if self.P.shape != (K, K):
            raise ValueError(f"P must have shape ({K}, {K}), got {self.P.shape}")
        if np.any(self.theta <= 0):
            raise ValueError("theta must be > 0 in every regime")
        if np.any(self.sigma < 0):
            raise ValueError("sigma must be >= 0 in every regime")
        if self.dt <= 0:
            raise ValueError("dt must be > 0")
        if np.any(self.P < 0) or not np.allclose(self.P.sum(axis=1), 1.0):
            raise ValueError("P must be non-negative with rows summing to 1")
        if np.any(self.pi0 < 0) or not np.isclose(self.pi0.sum(), 1.0):
            raise ValueError("pi0 must be non-negative and sum to 1")


def sample_regime_path(P: np.ndarray, pi0: np.ndarray, n_steps: int,
                       rng: np.random.Generator) -> np.ndarray:
    """Draw a Markov-chain regime path of length n_steps."""
    K = P.shape[0]
    cdf = np.cumsum(P, axis=1)
    cdf[:, -1] = 1.0
    u = rng.random(n_steps)
    regimes = np.empty(n_steps, dtype=np.int64)
    regimes[0] = rng.choice(K, p=pi0)
    for t in range(1, n_steps):
        regimes[t] = np.searchsorted(cdf[regimes[t - 1]], u[t], side="right")
    return regimes


def rsou_step_coefficients(theta: np.ndarray, sigma: np.ndarray, dt: float
                           ) -> tuple[np.ndarray, np.ndarray]:
    """Per-regime persistence exp(-theta dt) and shock scale of Eq. 8."""
    phi = np.exp(-theta * dt)
    scale = sigma * np.sqrt(-np.expm1(-2.0 * theta * dt) / (2.0 * theta))
    return phi, scale


def rsou_kernel(params: RSOUParams, regimes: np.ndarray, eta: np.ndarray) -> np.ndarray:
    """Eq. 8 recursion given a regime path and standard-normal shocks."""
    n = regimes.shape[0]
    phi, scale = rsou_step_coefficients(params.theta, params.sigma, params.dt)
    x = np.empty(n, dtype=np.float64)
    x[0] = params.x0
    for t in range(1, n):
        k = regimes[t - 1]
        x[t] = params.mu[k] + (x[t - 1] - params.mu[k]) * phi[k] + scale[k] * eta[t - 1]
    return x


def simulate_rsou(params: RSOUParams, n_steps: int, burn_in: int,
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Simulate one RS-OU series of length n_steps after dropping burn_in steps.

    Returns (x, regimes): the series and the regime active at each step. The regime
    path is only for debugging and visualization and can be dropped in production.
    """
    total = n_steps + burn_in
    regimes = sample_regime_path(params.P, params.pi0, total, rng)
    eta = rng.standard_normal(total)
    x = rsou_kernel(params, regimes, eta)
    return x[burn_in:], regimes[burn_in:]