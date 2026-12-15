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

__all__ = ["HHParams", "HHPath", "draw_shocks", "hh_kernel", "aggregate", "simulate_hh", "fit_hh"]

MAX_RADIUS = 0.98  # stationarity guard on the fitted Gamma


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


@dataclass
class HHPath:
    """Simulated components y (T, n) and aggregate ya (T,)."""

    y: np.ndarray
    ya: np.ndarray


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
                rng: np.random.Generator) -> HHPath:
    """Simulate components and aggregate for n_steps after dropping burn_in steps."""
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
    return HHPath(y=y[burn_in:], ya=ya[burn_in:])

def fit_hh(Y: np.ndarray, info: dict | None = None) -> HHParams:
    """Point-fit the disaggregate DGP as a VAR(1) by OLS: y_t = mu + Gamma y_{t-1} + nu_t.

    Returns G = -Gamma_hat, mu = mu_hat, Sigma = residual covariance, equal
    weights omega = 1/n, y0 = 0 and no break. If the spectral radius of Gamma_hat
    exceeds 0.98 it is scaled down to 0.98. If `info` is a dict it receives the
    flags `fallback` (always False) and `guard`.
    """
    Y = np.asarray(Y, dtype=np.float64)
    if Y.ndim != 2 or Y.shape[0] <= Y.shape[1] + 2:
        raise ValueError("Y must be a time-by-series panel with more rows than series + 2")
    if not np.isfinite(Y).all():
        raise ValueError("Y must be finite")
    n = Y.shape[1]
    X = np.column_stack([np.ones(len(Y) - 1), Y[:-1]])
    B = np.linalg.lstsq(X, Y[1:], rcond=None)[0]
    mu, Gamma = B[0], B[1:].T
    resid = Y[1:] - X @ B
    Sigma = resid.T @ resid / (len(resid) - X.shape[1]) + np.eye(n) * 1e-10
    radius = float(np.max(np.abs(np.linalg.eigvals(Gamma))))
    guarded = radius > MAX_RADIUS
    if guarded:
        Gamma = Gamma * (MAX_RADIUS / radius)
    if info is not None:
        info.update(fallback=False, guard=guarded)
    return HHParams(G=-Gamma, mu=mu, Sigma=(Sigma + Sigma.T) / 2,
                    omega=np.full(n, 1.0 / n), y0=np.zeros(n))
