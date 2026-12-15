"""
Regime-switching Ornstein-Uhlenbeck (RS-OU) generator.

Mix, Don't Pick (Nagpal et al., 2026), Eq. 8 -- https://arxiv.org/pdf/2606.09912

    x_{t+1} = mu_k + (x_t - mu_k) * exp(-theta_k * dt)
              + sigma_k * sqrt((1 - exp(-2 * theta_k * dt)) / (2 * theta_k)) * eta_t,
    eta_t ~ N(0, 1)

k is the active regime, which follows a Markov chain with transition matrix P.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

__all__ = ["RSOUParams", "RSOUPath", "sample_regime_path",
           "rsou_step_coefficients", "rsou_kernel", "simulate_rsou", "fit_rsou"]

PHI_MIN, PHI_MAX = 0.01, 0.98      # per-step persistence bounds (0.98 = stationarity guard)
FALLBACK_STAY = 0.95               # diagonal of P for the symmetric fallback
FALLBACK_SIGMA = (0.75, 1.25)      # regime noise multipliers for the symmetric fallback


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


@dataclass
class RSOUPath:
    """Simulated series x and the regime active at each step."""

    x: np.ndarray
    regimes: np.ndarray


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
                  rng: np.random.Generator) -> RSOUPath:
    """Simulate one RS-OU series of length n_steps after dropping burn_in steps."""
    total = n_steps + burn_in
    regimes = sample_regime_path(params.P, params.pi0, total, rng)
    eta = rng.standard_normal(total)
    x = rsou_kernel(params, regimes, eta)
    return RSOUPath(x=x[burn_in:], regimes=regimes[burn_in:])


def _stationary_distribution(P: np.ndarray) -> np.ndarray:
    """pi with pi @ P = pi and sum(pi) = 1."""
    K = P.shape[0]
    system = np.vstack([P.T - np.eye(K), np.ones(K)])
    target = np.concatenate([np.zeros(K), [1.0]])
    pi = np.linalg.lstsq(system, target, rcond=None)[0]
    pi = np.clip(pi, 0.0, None)
    return pi / pi.sum()


def _ou_from_ar(phi: np.ndarray, step_sd: np.ndarray, dt: float = 1.0
                ) -> tuple[np.ndarray, np.ndarray, bool]:
    """Invert Eq. 8: persistence phi and step sd -> (theta, sigma, clipped)."""
    clipped = bool(np.any(phi > PHI_MAX))
    phi = np.clip(phi, PHI_MIN, PHI_MAX)
    theta = -np.log(phi) / dt
    sigma = step_sd / np.sqrt((1.0 - phi**2) / (2.0 * theta))
    return theta, sigma, clipped


def _symmetric_fallback(x: np.ndarray) -> tuple[RSOUParams, bool]:
    """Two regimes sharing an AR(1) fit's mean and persistence, differing in noise."""
    from statsmodels.tsa.arima.model import ARIMA

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = ARIMA(x, order=(1, 0, 0), trend="c").fit()
    params = dict(zip(result.param_names, np.asarray(result.params, dtype=float)))
    phi = np.full(2, params["ar.L1"])
    step_sd = np.sqrt(params["sigma2"]) * np.asarray(FALLBACK_SIGMA)
    theta, sigma, clipped = _ou_from_ar(phi, step_sd)
    stay = FALLBACK_STAY
    P = np.array([[stay, 1.0 - stay], [1.0 - stay, stay]])
    mean = params["const"]
    return RSOUParams(mu=np.full(2, mean), theta=theta, sigma=sigma, P=P, dt=1.0,
                      pi0=np.array([0.5, 0.5]), x0=mean), clipped


def fit_rsou(x: np.ndarray, K: int = 2, info: dict | None = None) -> RSOUParams:
    """Point-fit a K-regime RS-OU by Markov-switching regression (statsmodels).

    Eq. 8 is x_t = c_k + phi_k x_{t-1} + scale_k eta with c_k = mu_k (1 - phi_k),
    so we fit MarkovRegression(x_t on x_{t-1}) with switching intercept, slope and
    variance. (Hamilton's MarkovAutoregression shifts the mean instantly, which
    is a different process.) Per regime: theta = -log(clip(phi, 0.01, 0.98)),
    mu = c / (1 - phi) (the sample mean if phi hits the guard), and
    sigma = step sd / sqrt((1 - phi^2) / (2 theta)), which inverts Eq. 8.
    P is the transpose of statsmodels' regime_transition ([to, from]); pi0 is its
    stationary distribution; dt = 1; x0 = mean(mu). If the fit fails, falls back
    to two symmetric regimes from an AR(1) fit. If `info` is a dict it receives
    the flags `fallback` and `guard`.
    """
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

    x = np.asarray(x, dtype=float)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = MarkovRegression(x[1:], k_regimes=K, exog=x[:-1, None], trend="c",
                                     switching_exog=True, switching_variance=True)
            result = model.fit(search_reps=20)
        params = dict(zip(model.param_names, np.asarray(result.params, dtype=float)))
        const = np.array([params[f"const[{k}]"] for k in range(K)])
        phi = np.array([params[f"x1[{k}]"] for k in range(K)])
        step_sd = np.sqrt([params[f"sigma2[{k}]"] for k in range(K)])
        if not np.isfinite(np.concatenate([const, phi, step_sd])).all():
            raise ValueError("Markov-switching fit returned non-finite parameters")
        mu = np.where(phi < PHI_MAX, const / (1.0 - np.minimum(phi, PHI_MAX)), x.mean())
        P = np.asarray(result.regime_transition, dtype=float)[:, :, 0].T
        P = np.clip(P, 0.0, 1.0)
        P = P / P.sum(axis=1, keepdims=True)
        theta, sigma, clipped = _ou_from_ar(phi, step_sd)
        fitted = RSOUParams(mu=mu, theta=theta, sigma=sigma, P=P, dt=1.0,
                            pi0=_stationary_distribution(P), x0=float(mu.mean()))
        fallback = False
    except (ValueError, RuntimeError, KeyError, np.linalg.LinAlgError):
        fitted, clipped = _symmetric_fallback(x)
        fallback = True
    if info is not None:
        info.update(fallback=fallback, guard=clipped)
    return fitted
