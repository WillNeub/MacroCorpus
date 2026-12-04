"""
Disaggregate-VAR generator with an aggregate (Hendry & Hubrich Monte Carlo DGP).

Hendry & Hubrich (2011), ECB WP 1155, Eq. 12 and Section 2.2
https://www.ecb.europa.eu/pub/pdf/scpwps/ecbwp1155.pdf

    (I_n + G L) y_t = mu + nu_t,     nu_t ~ IN(0, Sigma)
    <=>  y_t = mu + Gamma y_{t-1} + nu_t,   Gamma = -G
    y^a_t = omega' y_t

y_t is the n-vector of components, y^a_t the aggregate, L the lag operator.
The paper's breaks shift the intercepts mu and the shock variance at a break date.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["HHParams", "draw_shocks", "hh_kernel", "aggregate", "simulate_hh"]


@dataclass(frozen=True)
class HHParams:
    """Parameters of the disaggregate DGP (all supplied by the caller).

    G           : (n, n) the paper's gamma matrix in (I + G L) y_t = mu + nu_t
    mu          : (n,) intercepts
    Sigma       : (n, n) shock covariance (the paper uses I)
    omega       : (n,) aggregation weights (the paper uses equal weights)
    y0          : (n,) starting values of the components
    break_at    : step (counted after burn-in) where the break starts; None = no break
    mu_after    : (n,) intercepts from break_at on
    Sigma_after : (n, n) shock covariance from break_at on
    """

    G: np.ndarray
    mu: np.ndarray
    Sigma: np.ndarray
    omega: np.ndarray
    y0: np.ndarray
    break_at: int | None = None
    mu_after: np.ndarray | None = None
    Sigma_after: np.ndarray | None = None

    def __post_init__(self) -> None:
        for name in ("G", "mu", "Sigma", "omega", "y0", "mu_after", "Sigma_after"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, np.asarray(value, dtype=np.float64))
        self.validate()

    @property
    def n(self) -> int:
        return int(self.mu.shape[0])

    @property
    def Gamma(self) -> np.ndarray:
        return -self.G

    def validate(self) -> None:
        n = self.n
        if not (self.mu.shape == self.omega.shape == self.y0.shape == (n,)):
            raise ValueError(f"mu, omega, y0 must all have shape ({n},)")
        if self.G.shape != (n, n) or self.Sigma.shape != (n, n):
            raise ValueError(f"G and Sigma must have shape ({n}, {n})")
        if np.max(np.abs(np.linalg.eigvals(self.Gamma))) >= 1.0:
            raise ValueError("VAR is not stationary: an eigenvalue of Gamma = -G has modulus >= 1")
        _check_covariance(self.Sigma, "Sigma")
        has_break = self.break_at is not None
        if has_break != (self.mu_after is not None) or has_break != (self.Sigma_after is not None):
            raise ValueError("break_at, mu_after and Sigma_after must be given together")
        if has_break:
            if self.break_at < 0:
                raise ValueError("break_at must be >= 0")
            if self.mu_after.shape != (n,) or self.Sigma_after.shape != (n, n):
                raise ValueError("mu_after / Sigma_after have the wrong shape")
            _check_covariance(self.Sigma_after, "Sigma_after")


def _check_covariance(S: np.ndarray, name: str) -> None:
    if not np.allclose(S, S.T):
        raise ValueError(f"{name} must be symmetric")
    try:
        np.linalg.cholesky(S)
    except np.linalg.LinAlgError as err:
        raise ValueError(f"{name} must be positive definite") from err


def draw_shocks(Sigma: np.ndarray, n_steps: int, rng: np.random.Generator) -> np.ndarray:
    """Draw n_steps shock vectors nu_t ~ N(0, Sigma)."""
    C = np.linalg.cholesky(Sigma)
    z = rng.standard_normal((n_steps, Sigma.shape[0]))
    return z @ C.T


def hh_kernel(Gamma: np.ndarray, mu_path: np.ndarray, nu: np.ndarray, y0: np.ndarray) -> np.ndarray:
    """VAR(1) recursion y_t = mu_t + Gamma y_{t-1} + nu_t, given intercepts and shocks."""
    T, n = nu.shape
    y = np.empty((T, n), dtype=np.float64)
    y[0] = y0
    for t in range(1, T):
        y[t] = mu_path[t] + Gamma @ y[t - 1] + nu[t]
    return y


def aggregate(y: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Aggregate y^a_t = omega' y_t for every t."""
    return y @ omega


def simulate_hh(params: HHParams, n_steps: int, burn_in: int,
                rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Simulate components and aggregate for n_steps after dropping burn_in steps.

    Returns (y, ya): components (n_steps, n) and aggregate (n_steps,). The components
    are only for debugging and visualization and can be dropped in production.
    """
    total = n_steps + burn_in
    mu_path = np.tile(params.mu, (total, 1))
    nu = draw_shocks(params.Sigma, total, rng)
    if params.break_at is not None:
        if params.break_at >= n_steps:
            raise ValueError("break_at must be < n_steps")
        b = burn_in + params.break_at
        mu_path[b:] = params.mu_after
        nu[b:] = draw_shocks(params.Sigma_after, total - b, rng)
    y = hh_kernel(params.Gamma, mu_path, nu, params.y0)
    ya = aggregate(y, params.omega)
    return y[burn_in:], ya[burn_in:]