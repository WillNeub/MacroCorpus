"""
Bayesian-VAR (BVAR) synthetic panel generator.

Simulates a VAR(L) on a standardized scale and maps it back to data units:

    s_t = a + A_1 s_{t-1} + ... + A_L s_{t-L} + u_t,   u_t ~ N(0, Sigma)
    y_t = mean + scale * s_t

coefficients stacks [a'; A_1'; ...; A_L'] so that s_t = [1, s_{t-1}', ..., s_{t-L}'] @ coefficients.
The history starts at zero. The parameters are supplied by the caller, for example the
posterior mean of a conjugate Minnesota-prior fit (see archive/BVAR for the old fitting code).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["BVARParams", "check_lengths", "draw_gaussian_innovations", "bvar_kernel",
           "simulate_bvar"]


def check_lengths(n_steps: int, burn_in: int) -> None:
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1")
    if burn_in < 0:
        raise ValueError("burn_in cannot be negative")


@dataclass(frozen=True)
class BVARParams:
    """Parameters of one BVAR panel generator with n variables and L lags (all supplied by the caller).

    coefficients : (1 + L n, n) intercept row followed by one (n, n) block per lag
    covariance   : (n, n) innovation covariance on the standardized scale, symmetric positive definite
    mean         : (n,) per-variable mean added back after simulation
    scale        : (n,) per-variable scale multiplied back after simulation, > 0
    """

    coefficients: np.ndarray
    covariance: np.ndarray
    mean: np.ndarray
    scale: np.ndarray

    def __post_init__(self) -> None:
        for name in ("coefficients", "covariance", "mean", "scale"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=np.float64))
        self.validate()

    @property
    def n_variables(self) -> int:
        return int(self.coefficients.shape[1])

    @property
    def lags(self) -> int:
        return (self.coefficients.shape[0] - 1) // self.n_variables

    def validate(self) -> None:
        if self.coefficients.ndim != 2 or self.coefficients.shape[1] < 1:
            raise ValueError("coefficients must be a 2-D (1 + lags * n, n) array")
        n = self.n_variables
        rows = self.coefficients.shape[0]
        if rows < 1 + n or (rows - 1) % n != 0:
            raise ValueError(f"coefficients must have 1 + lags * {n} rows with lags >= 1, got {rows}")
        if self.covariance.shape != (n, n):
            raise ValueError(f"covariance must have shape ({n}, {n}), got {self.covariance.shape}")
        if not np.allclose(self.covariance, self.covariance.T):
            raise ValueError("covariance must be symmetric")
        try:
            np.linalg.cholesky(self.covariance)
        except np.linalg.LinAlgError as err:
            raise ValueError("covariance must be positive definite") from err
        if self.mean.shape != (n,) or self.scale.shape != (n,):
            raise ValueError(f"mean and scale must have shape ({n},)")
        if np.any(self.scale <= 0):
            raise ValueError("scale must be > 0 for every variable")
        if not all(np.all(np.isfinite(a)) for a in (self.coefficients, self.mean, self.scale)):
            raise ValueError("coefficients, mean and scale must be finite")


def draw_gaussian_innovations(covariance: np.ndarray, total: int,
                              rng: np.random.Generator) -> np.ndarray:
    """Draw total innovation vectors u_t ~ N(0, covariance)."""
    return rng.multivariate_normal(np.zeros(covariance.shape[0]), covariance, size=total)


def bvar_kernel(coefficients: np.ndarray, lags: int, innovations: np.ndarray) -> np.ndarray:
    """VAR recursion on the standardized scale, starting from a zero history."""
    total, n = innovations.shape
    history = np.zeros((lags, n))
    path = np.empty((total, n))
    for t in range(total):
        regressors = np.concatenate([np.ones(1)] + [history[-lag] for lag in range(1, lags + 1)])
        path[t] = regressors @ coefficients + innovations[t]
        history[:-1] = history[1:]
        history[-1] = path[t]
    return path


def simulate_bvar(params: BVARParams, n_steps: int, burn_in: int,
                  rng: np.random.Generator) -> np.ndarray:
    """Simulate one (n_steps, n) panel in data units after dropping burn_in steps."""
    check_lengths(n_steps, burn_in)
    innovations = draw_gaussian_innovations(params.covariance, n_steps + burn_in, rng)
    path = bvar_kernel(params.coefficients, params.lags, innovations)
    return path[burn_in:] * params.scale + params.mean
