"""
ARMA(p, q) generator.

    y_t = c + sum_{i=1}^{p} phi_i y_{t-i} + eps_t + sum_{j=1}^{q} theta_j eps_{t-j},
    eps_t ~ N(0, sigma^2)

The first m = max(p, q) values sit at the long-run mean c / (1 - sum(phi)) and carry
no shock; the recursion runs from there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from utils import is_stationary

__all__ = ["ARMAParams", "check_arma_terms", "check_lengths", "arma_kernel", "simulate_arma"]


def check_arma_terms(ar: np.ndarray, ma: np.ndarray) -> None:
    """Shared ARMA checks: 1-D coefficient vectors and a stationary AR part."""
    if ar.ndim != 1 or ma.ndim != 1:
        raise ValueError("ar and ma must be one-dimensional coefficient lists")
    if not (np.all(np.isfinite(ar)) and np.all(np.isfinite(ma))):
        raise ValueError("ar and ma must be finite")
    if not is_stationary(ar):
        raise ValueError(
            f"AR coefficients {ar.tolist()} are non-stationary: the series would explode. "
            "All roots of z^p - phi_1 z^(p-1) - ... - phi_p must have absolute value < 1."
        )


def check_lengths(n_steps: int, burn_in: int) -> None:
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1")
    if burn_in < 0:
        raise ValueError("burn_in cannot be negative")


@dataclass(frozen=True)
class ARMAParams:
    """Parameters of one ARMA(p, q) process (all supplied by the caller).

    ar    : (p,) AR coefficients phi_1..phi_p; must be stationary
    ma    : (q,) MA coefficients theta_1..theta_q
    c     : constant term
    sigma : shock standard deviation, > 0
    """

    ar: np.ndarray
    ma: np.ndarray
    c: float
    sigma: float

    def __post_init__(self) -> None:
        for name in ("ar", "ma"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=np.float64))
        object.__setattr__(self, "c", float(self.c))
        object.__setattr__(self, "sigma", float(self.sigma))
        self.validate()

    @property
    def p(self) -> int:
        return int(self.ar.shape[0])

    @property
    def q(self) -> int:
        return int(self.ma.shape[0])

    @property
    def mean(self) -> float:
        return self.c / (1.0 - self.ar.sum())

    def validate(self) -> None:
        check_arma_terms(self.ar, self.ma)
        if not np.isfinite([self.c, self.sigma]).all():
            raise ValueError("c and sigma must be finite")
        if self.sigma <= 0:
            raise ValueError("sigma must be positive")


def arma_kernel(ar: np.ndarray, ma: np.ndarray, c: float, eps: np.ndarray, m: int) -> np.ndarray:
    """ARMA recursion given the shock path eps; values before step m stay at the mean."""
    p, q = ar.shape[0], ma.shape[0]
    total = eps.shape[0]
    y = np.full(total, c / (1.0 - ar.sum()))
    for t in range(m, total):
        ar_part = sum(ar[i] * y[t - 1 - i] for i in range(p))
        ma_part = sum(ma[j] * eps[t - 1 - j] for j in range(q))
        y[t] = c + ar_part + eps[t] + ma_part
    return y


def simulate_arma(params: ARMAParams, n_steps: int, burn_in: int,
                  rng: np.random.Generator) -> np.ndarray:
    """Simulate one ARMA series of length n_steps after dropping burn_in steps."""
    check_lengths(n_steps, burn_in)
    m = max(params.p, params.q)
    total = m + burn_in + n_steps
    eps = np.zeros(total)
    eps[m:] = params.sigma * rng.standard_normal(total - m)
    y = arma_kernel(params.ar, params.ma, params.c, eps, m)
    return y[m + burn_in:]
