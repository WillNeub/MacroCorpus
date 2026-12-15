import warnings

import numpy as np
from utils import guard_ar, is_stationary

FIT_ERRORS = (ValueError, RuntimeError, np.linalg.LinAlgError)

def generate_arma(ar=(), ma=(), n=400, n_series=1, c=0.0, sigma=1.0,
                  burn_in=100, seed=None):
    """Generates an ARMA series
    
        Args:
            ar: list of floats representing AR coefficients
            ma: list of floats representing MA coefficients
            n (int): Length of each returned series (after burn-in is removed)
            n_series (int): How many independent series to generate differing only in random shocks
            c (float): Constant term
            sigma (float): Standard deviation of the shocks
            burn_in (int): Number of initial steps to simulate and then throw away
            seed(int | None): Random seed
    
        Returns:
            np.ndarray: Shape (n_series, n) array of generated series
    """
    ar = np.asarray(ar, dtype=float)
    ma = np.asarray(ma, dtype=float)
    p, q = ar.size, ma.size
    if n < 1 or n_series < 1:
        raise ValueError("n and n_series must be at least 1.")
    if sigma <= 0:
        raise ValueError("sigma must be positive.")
    if burn_in < 0:
        raise ValueError("burn_in cannot be negative.")
    if not is_stationary(ar):
        raise ValueError(
            f"AR coefficients {ar.tolist()} are non-stationary: the series would explode. All roots of z^p - phi_1 z^(p-1) - ... - phi_p must have absolute value < 1."
        )

    rng = np.random.default_rng(seed)
    m = max(p, q)
    total = m + burn_in + n
    mu = c / (1.0 - ar.sum())
    y = np.full((n_series, total), mu)
    eps = np.zeros((n_series, total))
    eps[:, m:] = sigma * rng.standard_normal((n_series, total - m))

    for t in range(m, total):
        ar_part = sum(ar[i] * y[:, t - 1 - i] for i in range(p))
        ma_part = sum(ma[j] * eps[:, t - 1 - j] for j in range(q))
        y[:, t] = c + ar_part + eps[:, t] + ma_part

    return y[:, m + burn_in:]


def _arima_fit(x, p, q):
    """ARIMA(p, 0, q) with a constant; returns (mean, ar, ma, sigma2)."""
    from statsmodels.tsa.arima.model import ARIMA

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = ARIMA(x, order=(p, 0, q), trend="c").fit()
    params = dict(zip(result.param_names, np.asarray(result.params, dtype=float)))
    sigma2 = params["sigma2"]
    if not np.isfinite(sigma2) or sigma2 <= 0:
        raise ValueError("ARIMA returned a non-positive innovation variance.")
    return params["const"], np.asarray(result.arparams, float), np.asarray(result.maparams, float), sigma2


def fit_arma(x, p=2, q=1, info=None):
    """Point-fit an ARMA(p, q) with a constant; returns the kwargs of generate_arma.

    statsmodels' `const` is the process mean mu, so c = mu * (1 - sum(ar)).
    Falls back to an AR(1) (then white noise) if the fit fails or is not stationary, then applies
    the stationarity guard (companion radius <= 0.98). If `info` is a dict it
    receives the flags `fallback` and `guard`.
    """
    x = np.asarray(x, dtype=float)
    fallback = False
    try:
        mean, ar, ma, sigma2 = _arima_fit(x, p, q)
        if not is_stationary(ar):
            raise ValueError("non-stationary ARMA fit")
    except FIT_ERRORS:
        fallback = True
        try:
            mean, ar, ma, sigma2 = _arima_fit(x, 1, 0)
        except FIT_ERRORS:  # last resort: white noise around the sample mean
            mean, ar, ma, sigma2 = float(np.mean(x)), np.zeros(0), np.zeros(0), float(np.var(x))
    ar, guarded = guard_ar(ar)
    if info is not None:
        info.update(fallback=fallback, guard=guarded)
    return dict(ar=ar, ma=ma, c=float(mean * (1.0 - ar.sum())), sigma=float(np.sqrt(sigma2)))
