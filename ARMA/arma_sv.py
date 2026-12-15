import numpy as np

import warnings

from arma import FIT_ERRORS, fit_arma
from utils import arma_residuals, is_stationary

LOG_CHI2_MEAN = 1.27       # -E[log z^2] for z ~ N(0, 1)
SV_FALLBACK = (0.9, 0.2)   # (rho, sigma_eta) when the SV fit fails
SIGMA_ETA_BOUNDS = (0.05, 1.0)  # an iid heavy-tailed series otherwise pushes sigma_eta to ~2


def generate_arma_sv(ar=(), ma=(), n=400, n_series=1, c=0.0,
                     mu_x=0.0, rho=0.9, sigma_eta=0.3,
                     burn_in=100, seed=None):
    """Generates an ARMA-SV series

        Args:
            ar: list of floats representing AR coefficients
            ma: list of floats representing MA coefficients
            n (int): Length of each returned series (after burn-in is removed)
            n_series (int): How many independent series to generate differing only in random shocks
            c (float): Constant term
            mu_x (float): Long-run mean of the log-variance
            rho (float): Persistence of the log-variance (|rho| < 1)
            sigma_eta (float): Standard deviation of the log-variance shocks (> 0)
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
    if burn_in < 0:
        raise ValueError("burn_in cannot be negative.")
    if not is_stationary(ar):
        raise ValueError(
            f"AR coefficients {ar.tolist()} are non-stationary: the series would explode. All roots of z^p - phi_1 z^(p-1) - ... - phi_p must have absolute value < 1."
        )
    if abs(rho) >= 1:
        raise ValueError(f"|rho| = {abs(rho)} must be < 1, otherwise the volatility would wander off.")
    if sigma_eta <= 0:
        raise ValueError("sigma_eta must be positive.")

    rng = np.random.default_rng(seed)
    m = max(p, q, 1)
    total = m + burn_in + n
    mu = c / (1.0 - ar.sum())

    y = np.full((n_series, total), mu)
    x = np.full((n_series, total), mu_x) 
    eps = np.zeros((n_series, total))
    z = rng.standard_normal((n_series, total))
    eta = sigma_eta * rng.standard_normal((n_series, total))

    for t in range(m, total):
        x[:, t] = mu_x + rho * (x[:, t - 1] - mu_x) + eta[:, t]
        eps[:, t] = np.exp(x[:, t] / 2) * z[:, t]

        ar_part = sum(ar[i] * y[:, t - 1 - i] for i in range(p))
        ma_part = sum(ma[j] * eps[:, t - 1 - j] for j in range(q))
        y[:, t] = c + ar_part + eps[:, t] + ma_part

    return y[:, m + burn_in:]


def fit_arma_sv(x, info=None):
    """Point-fit ARMA(2,1)-SV by quasi-likelihood; returns the kwargs of generate_arma_sv.

    Fits the ARMA part with fit_arma, then an AR(1) plus measurement error on
    z = log(resid^2 + 1e-6). rho is clipped to [0, 0.99], sigma_eta to [0.05, 1]
    and mu_x = mean(z) + 1.27. If the SV fit fails, rho = 0.9 and sigma_eta = 0.2.
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    info = {} if info is None else info
    arma = fit_arma(x, info=info)
    z = np.log(arma_residuals(x, arma["ar"], arma["ma"], arma["c"]) ** 2 + 1e-6)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = SARIMAX(z, order=(1, 0, 0), trend="c", measurement_error=True).fit(disp=False)
        params = dict(zip(result.param_names, np.asarray(result.params, dtype=float)))
        rho, sigma2 = params["ar.L1"], params["sigma2"]
        if not np.isfinite([rho, sigma2]).all():
            raise ValueError("SV fit returned non-finite parameters")
        rho = float(np.clip(rho, 0.0, 0.99))
        sigma_eta = float(np.clip(np.sqrt(max(sigma2, 0.0)), *SIGMA_ETA_BOUNDS))
    except FIT_ERRORS:
        info["fallback"] = True
        rho, sigma_eta = SV_FALLBACK
    mu_x = float(np.mean(z) + LOG_CHI2_MEAN)
    return dict(ar=arma["ar"], ma=arma["ma"], c=arma["c"], mu_x=mu_x, rho=rho, sigma_eta=sigma_eta)
