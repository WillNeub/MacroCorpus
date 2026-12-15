"""Reduced-form VAR estimation and heavy-tailed synthetic panel simulation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


PARAMETER_NAMES = (
    "dynamics_scale",
    "innovation_scale",
    "degrees_freedom",
    "sv_persistence",
    "sv_vol_of_vol",
)

# Any generator: simulator(theta, n_steps, seed) -> finite (n_steps, n_series) panel.
Simulator = Callable[[np.ndarray, int, int], np.ndarray]


@dataclass(frozen=True)
class ParameterSpace:
    low: np.ndarray
    high: np.ndarray

    @classmethod
    def for_model(cls, model: "VARModel") -> "ParameterSpace":
        safe_scale = min(1.15, 0.96 / max(model.spectral_radius, 1e-8))
        if safe_scale < 0.7:
            raise ValueError(
                "The fitted VAR is too unstable for the configured stationary "
                "generator family."
            )
        return cls(
            low=np.array([0.7, 0.5, 3.0, 0.0, 0.03], dtype=float),
            high=np.array([safe_scale, 1.5, 30.0, 0.98, 0.6], dtype=float),
        )

    def from_unit(self, unit: np.ndarray) -> np.ndarray:
        return self.low + np.asarray(unit, dtype=float) * (self.high - self.low)

    def to_unit(self, theta: np.ndarray) -> np.ndarray:
        return (np.asarray(theta, dtype=float) - self.low) / (self.high - self.low)

    def contains(self, theta: np.ndarray) -> bool:
        return bool(
            np.all(np.asarray(theta) >= self.low)
            and np.all(np.asarray(theta) <= self.high)
        )


@dataclass(frozen=True)
class VARModel:
    intercept: np.ndarray
    coefficients: np.ndarray
    covariance: np.ndarray
    residuals: np.ndarray
    lags: int
    spectral_radius: float
    stability_adjustment: float

    @property
    def n_variables(self) -> int:
        return self.intercept.size


def _spectral_radius(coefficients: np.ndarray) -> float:
    lags, n_variables, _ = coefficients.shape
    companion = np.zeros((lags * n_variables, lags * n_variables))
    companion[:n_variables] = np.concatenate(coefficients, axis=1)
    if lags > 1:
        companion[n_variables:, :-n_variables] = np.eye(
            n_variables * (lags - 1)
        )
    return float(np.max(np.abs(np.linalg.eigvals(companion))))


def fit_var(data: np.ndarray, lags: int = 2) -> VARModel:
    """Fit a constant VAR by least squares and stabilize only if necessary."""
    values = np.asarray(data, dtype=float)
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("data must be a time-by-variable matrix with K >= 2.")
    if lags < 1 or values.shape[0] <= (lags + 1) * values.shape[1]:
        raise ValueError("Insufficient observations for the requested VAR.")
    if not np.isfinite(values).all():
        raise ValueError("data must contain only finite values.")

    targets = values[lags:]
    design = np.ones((len(targets), 1 + lags * values.shape[1]))
    for lag in range(1, lags + 1):
        start = 1 + (lag - 1) * values.shape[1]
        stop = start + values.shape[1]
        design[:, start:stop] = values[lags - lag : len(values) - lag]

    estimate = np.linalg.lstsq(design, targets, rcond=None)[0]
    n_variables = values.shape[1]
    coefficients = np.stack(
        [
            estimate[
                1 + (lag - 1) * n_variables : 1 + lag * n_variables
            ].T
            for lag in range(1, lags + 1)
        ]
    )
    radius = _spectral_radius(coefficients)
    adjustment = min(1.0, 0.96 / max(radius, 1e-12))
    coefficients = coefficients * adjustment
    intercept = estimate[0]

    predicted = np.broadcast_to(intercept, targets.shape).copy()
    for lag in range(1, lags + 1):
        predicted += values[lags - lag : len(values) - lag] @ coefficients[
            lag - 1
        ].T
    residuals = targets - predicted
    covariance = residuals.T @ residuals / max(len(residuals) - 1, 1)
    covariance = (covariance + covariance.T) / 2
    covariance += np.eye(n_variables) * 1e-9
    return VARModel(
        intercept=intercept,
        coefficients=coefficients,
        covariance=covariance,
        residuals=residuals,
        lags=lags,
        spectral_radius=_spectral_radius(coefficients),
        stability_adjustment=adjustment,
    )


def forecast_mean(
    model: VARModel, history: np.ndarray, horizon: int
) -> np.ndarray:
    """Return the deterministic conditional mean forecast in model units."""
    values = np.asarray(history, dtype=float)
    if values.ndim != 2 or values.shape[1] != model.n_variables:
        raise ValueError("history must have the same variable count as the VAR.")
    if len(values) < model.lags or horizon < 1:
        raise ValueError("history must cover the VAR lags and horizon must be >= 1.")
    state = [row.copy() for row in values[-model.lags :]]
    result = np.empty((horizon, model.n_variables))
    for step in range(horizon):
        current = model.intercept.copy()
        for lag in range(1, model.lags + 1):
            current += model.coefficients[lag - 1] @ state[-lag]
        result[step] = current
        state.append(current)
    return result


def _draw_t_innovations(
    model: VARModel,
    parameters: np.ndarray,
    n_steps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    _, innovation_scale, degrees_freedom, persistence, vol_of_vol = parameters
    diagonal = np.sqrt(np.clip(np.diag(model.covariance), 1e-12, None))
    correlation = model.covariance / np.outer(diagonal, diagonal)
    correlation = (correlation + correlation.T) / 2
    cholesky = np.linalg.cholesky(
        correlation + np.eye(model.n_variables) * 1e-10
    )
    normal = rng.standard_normal((n_steps, model.n_variables))
    chi_squared = rng.chisquare(degrees_freedom, size=(n_steps, 1))
    student_t = normal / np.sqrt(chi_squared / degrees_freedom)
    student_t *= np.sqrt((degrees_freedom - 2) / degrees_freedom)

    stationary_log_mean = -0.5 * vol_of_vol**2 / max(
        1 - persistence**2, 1e-8
    )
    log_volatility = np.full(model.n_variables, stationary_log_mean)
    volatility = np.empty((n_steps, model.n_variables))
    for step in range(n_steps):
        log_volatility = (
            stationary_log_mean
            + persistence * (log_volatility - stationary_log_mean)
            + vol_of_vol * rng.standard_normal(model.n_variables)
        )
        volatility[step] = np.exp(log_volatility / 2)

    correlated = student_t @ cholesky.T
    return (
        correlated
        * volatility
        * diagonal[None, :]
        * innovation_scale
    )


def simulate_panel(
    model: VARModel,
    parameters: np.ndarray,
    n_steps: int,
    burn_in: int = 100,
    seed: int | None = None,
) -> np.ndarray:
    """Draw a synthetic panel with Student-t shocks and optional SV."""
    theta = np.asarray(parameters, dtype=float)
    if theta.shape != (len(PARAMETER_NAMES),):
        raise ValueError(f"parameters must have shape ({len(PARAMETER_NAMES)},).")
    if n_steps < 1 or burn_in < 0:
        raise ValueError("n_steps must be positive and burn_in cannot be negative.")
    rng = np.random.default_rng(seed)
    total = n_steps + burn_in
    innovations = _draw_t_innovations(model, theta, total, rng)
    generated = np.zeros((total + model.lags, model.n_variables))
    dynamics_scale = min(theta[0], 0.96 / max(model.spectral_radius, 1e-8))
    for time in range(model.lags, total + model.lags):
        current = model.intercept.copy()
        for lag in range(1, model.lags + 1):
            current += (
                dynamics_scale
                * model.coefficients[lag - 1]
                @ generated[time - lag]
            )
        generated[time] = current + innovations[time - model.lags]
    return generated[model.lags + burn_in :]


def simulate_forecast(
    model: VARModel,
    parameters: np.ndarray,
    history: np.ndarray,
    horizon: int,
    n_paths: int,
    seed: int,
) -> np.ndarray:
    """Generate conditional future paths in standardized model units."""
    observed = np.asarray(history, dtype=float)
    if len(observed) < model.lags:
        raise ValueError("history does not contain enough observations.")
    if horizon < 1 or n_paths < 1:
        raise ValueError("horizon and n_paths must be positive.")
    rng = np.random.default_rng(seed)
    paths = np.empty((n_paths, horizon, model.n_variables))
    dynamics_scale = min(
        float(parameters[0]), 0.96 / max(model.spectral_radius, 1e-8)
    )
    diagonal = np.sqrt(np.clip(np.diag(model.covariance), 1e-12, None))
    correlation = model.covariance / np.outer(diagonal, diagonal)
    correlation = (correlation + correlation.T) / 2
    chol = np.linalg.cholesky(
        correlation + np.eye(model.n_variables) * 1e-10
    )
    _, innovation_scale, degrees_freedom, persistence, vol_of_vol = parameters
    stationary_log_mean = -0.5 * vol_of_vol**2 / max(
        1 - persistence**2, 1e-8
    )
    for path_index in range(n_paths):
        state = [row.copy() for row in observed[-model.lags :]]
        log_volatility = np.full(model.n_variables, stationary_log_mean)
        for step in range(horizon):
            log_volatility = (
                stationary_log_mean
                + persistence * (log_volatility - stationary_log_mean)
                + vol_of_vol * rng.standard_normal(model.n_variables)
            )
            z = rng.standard_normal(model.n_variables)
            chi_squared = rng.chisquare(degrees_freedom)
            shock = z / np.sqrt(chi_squared / degrees_freedom)
            shock *= np.sqrt((degrees_freedom - 2) / degrees_freedom)
            shock = (
                chol
                @ shock
                * np.exp(log_volatility / 2)
                * diagonal
                * innovation_scale
            )
            current = model.intercept.copy()
            for lag in range(1, model.lags + 1):
                current += (
                    dynamics_scale
                    * model.coefficients[lag - 1]
                    @ state[-lag]
                )
            current += shock
            paths[path_index, step] = current
            state.append(current)
    return paths
