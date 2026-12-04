"""
Dynamic factor model (DFM) synthetic panel generator.

k latent factors follow a VAR(p); N observed series load on them plus independent noise:

    f_t = A_1 f_{t-1} + ... + A_p f_{t-p} + s u_t,   u_t ~ N(0, Q)
    y_t = B' f_t + r e_t,                            e_t ~ N(0, diag(resid_std^2))

s = shock_scale and r = resid_scale. The factors start from zero. The parameters are
supplied by the caller, for example from a DynamicFactorMQ fit as MacroCast does
(see archive/DFM for the old fitting code).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["DFMParams", "check_lengths", "split_covariance", "draw_factor_innovations",
           "dfm_kernel", "dfm_measurement", "simulate_dfm"]


def check_lengths(n_steps: int, burn_in: int) -> None:
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1")
    if burn_in < 0:
        raise ValueError("burn_in cannot be negative")


@dataclass(frozen=True)
class DFMParams:
    """Parameters of one DFM panel generator with k factors and N series (all supplied by the caller).

    B            : (k, N) loadings; y_t = f_t @ B + noise
    resid_std    : (N,) idiosyncratic noise standard deviation per series, >= 0
    factor_coefs : (p, k, k) factor VAR matrices A_1..A_p (p >= 1)
    factor_cov   : (k, k) factor innovation covariance Q, symmetric
    shock_scale  : multiplier on the factor innovations, >= 0
    resid_scale  : multiplier on the idiosyncratic noise, >= 0
    """

    B: np.ndarray
    resid_std: np.ndarray
    factor_coefs: np.ndarray
    factor_cov: np.ndarray
    shock_scale: float = 1.0
    resid_scale: float = 1.0

    def __post_init__(self) -> None:
        for name in ("B", "resid_std", "factor_coefs", "factor_cov"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=np.float64))
        object.__setattr__(self, "shock_scale", float(self.shock_scale))
        object.__setattr__(self, "resid_scale", float(self.resid_scale))
        self.validate()

    @property
    def k(self) -> int:
        return int(self.B.shape[0])

    @property
    def n_series(self) -> int:
        return int(self.B.shape[1])

    @property
    def p(self) -> int:
        return int(self.factor_coefs.shape[0])

    def validate(self) -> None:
        if self.B.ndim != 2:
            raise ValueError("B must be a 2-D (k, N) array")
        k, N = self.k, self.n_series
        if self.resid_std.shape != (N,):
            raise ValueError(f"resid_std must have shape ({N},)")
        if np.any(self.resid_std < 0):
            raise ValueError("resid_std must be >= 0")
        if self.factor_coefs.ndim != 3 or self.factor_coefs.shape[1:] != (k, k) or self.p < 1:
            raise ValueError(f"factor_coefs must have shape (p, {k}, {k}) with p >= 1")
        if self.factor_cov.shape != (k, k):
            raise ValueError(f"factor_cov must have shape ({k}, {k})")
        if not np.allclose(self.factor_cov, self.factor_cov.T):
            raise ValueError("factor_cov must be symmetric")
        arrays = (self.B, self.resid_std, self.factor_coefs, self.factor_cov)
        if not all(np.all(np.isfinite(a)) for a in arrays):
            raise ValueError("B, resid_std, factor_coefs and factor_cov must be finite")
        if not np.isfinite([self.shock_scale, self.resid_scale]).all():
            raise ValueError("shock_scale and resid_scale must be finite")
        if self.shock_scale < 0 or self.resid_scale < 0:
            raise ValueError("shock_scale and resid_scale must be >= 0")


def split_covariance(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a covariance into base variances and the Cholesky factor of its correlation.

    Falls back to an identity factor (uncorrelated shocks) if the correlation is not
    positive definite.
    """
    k = cov.shape[0]
    base_var = np.clip(np.diag(cov), 1e-12, None)
    d = np.sqrt(base_var)
    corr = np.clip(cov / np.outer(d, d), -1.0, 1.0)
    try:
        L = np.linalg.cholesky(corr)
    except np.linalg.LinAlgError:
        L = np.eye(k)
    return base_var, L


def draw_factor_innovations(cov: np.ndarray, total: int, rng: np.random.Generator) -> np.ndarray:
    """Draw total factor innovations u_t ~ N(0, cov)."""
    return rng.multivariate_normal(np.zeros(cov.shape[0]), cov, size=total)


def dfm_kernel(factor_coefs: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Factor VAR recursion f_t = sum_l A_l f_{t-l} + u_t, starting from zero."""
    total, k = u.shape
    p = factor_coefs.shape[0]
    factors = np.zeros((total, k))
    for t in range(total):
        v = u[t].copy()
        for lag in range(1, p + 1):
            if t - lag >= 0:
                v += factor_coefs[lag - 1] @ factors[t - lag]
        factors[t] = v
    return factors


def dfm_measurement(params: DFMParams, factors: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Map factors (n_steps, k) to series: factors @ B plus scaled idiosyncratic noise."""
    eps = rng.normal(0.0, params.resid_std, size=(factors.shape[0], params.n_series))
    return factors @ params.B + eps * params.resid_scale


def simulate_dfm(params: DFMParams, n_steps: int, burn_in: int,
                 rng: np.random.Generator) -> np.ndarray:
    """Simulate one (n_steps, N) panel after dropping burn_in factor steps."""
    check_lengths(n_steps, burn_in)
    u = draw_factor_innovations(params.factor_cov, n_steps + burn_in, rng) * params.shock_scale
    factors = dfm_kernel(params.factor_coefs, u)[burn_in:]
    return dfm_measurement(params, factors, rng)
