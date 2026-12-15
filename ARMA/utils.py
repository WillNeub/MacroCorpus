import numpy as np

def is_stationary(ar):
    """Returns true if AR coefficients give a stationary series

    Args:
        ar: List of weights in the AR

    Returns:
        bool: True if weights lead to a stationary series
    """
    ar = np.asarray(ar, dtype=float)
    # roots: [1, -phi_1, -phi_2, ..., -phi_p]
    roots = np.roots(np.concatenate(([1.0], -ar)))
    return np.all(np.abs(roots) < 1)

MAX_RADIUS = 0.98  # stationarity guard used by every point fit


def ar_radius(ar):
    """Spectral radius of the AR companion matrix (0 for an empty AR part)."""
    ar = np.asarray(ar, dtype=float)
    if ar.size == 0:
        return 0.0
    return float(np.max(np.abs(np.roots(np.concatenate(([1.0], -ar))))))


def guard_ar(ar, max_radius=MAX_RADIUS):
    """Shrink lag-l coefficients by (max_radius / rho)^l when rho > max_radius.

    Returns (guarded coefficients, whether the guard fired).
    """
    ar = np.asarray(ar, dtype=float)
    radius = ar_radius(ar)
    if radius <= max_radius:
        return ar, False
    factor = max_radius / radius
    return ar * factor ** np.arange(1, ar.size + 1), True


def arma_residuals(x, ar, ma, c):
    """One-step ARMA residuals e_t = x_t - c - sum(ar x) - sum(ma e), started at zero."""
    x = np.asarray(x, dtype=float)
    ar = np.asarray(ar, dtype=float)
    ma = np.asarray(ma, dtype=float)
    p, q = ar.size, ma.size
    m = max(p, q)
    e = np.zeros_like(x)
    for t in range(m, x.size):
        ar_part = sum(ar[i] * x[t - 1 - i] for i in range(p))
        ma_part = sum(ma[j] * e[t - 1 - j] for j in range(q))
        e[t] = x[t] - c - ar_part - ma_part
    return e[m:]
