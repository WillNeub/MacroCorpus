"""FastICA impact matching, Sobol calibration, MCS, and bootstrap validation."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import jarque_bera, qmc
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning

from .var import (
    ParameterSpace,
    Simulator,
    VARModel,
    fit_var,
    simulate_panel,
)


@dataclass(frozen=True)
class MCSResult:
    survivors: np.ndarray
    eliminated: tuple[dict[str, float | int], ...]


@dataclass(frozen=True)
class StructuralCalibration:
    target_impact: np.ndarray
    parameters: np.ndarray
    losses: np.ndarray
    mcs: MCSResult
    real_jb_pvalues: np.ndarray
    simulated_non_gaussian_fraction: np.ndarray
    failures: tuple[dict[str, int | str], ...]


def _ica_impact(residuals: np.ndarray, seed: int) -> np.ndarray:
    values = np.asarray(residuals, dtype=float)
    if values.ndim != 2 or values.shape[0] <= values.shape[1] + 2:
        raise ValueError("ICA needs more residual observations than variables.")
    if not np.isfinite(values).all():
        raise ValueError("ICA residuals must be finite.")
    model = FastICA(
        n_components=values.shape[1],
        algorithm="parallel",
        whiten="unit-variance",
        max_iter=2000,
        tol=1e-3,
        random_state=seed,
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(values)
    except ConvergenceWarning as error:
        raise ValueError("FastICA did not converge within 2000 iterations.") from error
    impact = np.asarray(model.mixing_, dtype=float)
    if impact.shape[0] != impact.shape[1] or not np.isfinite(impact).all():
        raise ValueError("FastICA did not return a finite square impact matrix.")
    return impact


def estimate_impact(
    panel: np.ndarray, lags: int = 2, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate VAR residuals, their ICA mixing matrix, and JB p-values."""
    reduced_form = fit_var(panel, lags=lags)
    impact = _ica_impact(reduced_form.residuals, seed=seed)
    pvalues = np.array(
        [
            float(jarque_bera(reduced_form.residuals[:, column]).pvalue)
            for column in range(reduced_form.residuals.shape[1])
        ]
    )
    return impact, reduced_form.residuals, pvalues


def align_impact(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """Resolve ICA's sign and ordering ambiguity by signed assignment."""
    target = np.asarray(reference, dtype=float)
    estimate = np.asarray(candidate, dtype=float)
    if target.ndim != 2 or target.shape != estimate.shape:
        raise ValueError("Impact matrices must have the same two-dimensional shape.")
    if target.shape[0] != target.shape[1]:
        raise ValueError("Impact matrices must be square.")

    cost = (
        np.sum(target**2, axis=0)[:, None]
        + np.sum(estimate**2, axis=0)[None, :]
        - 2 * np.abs(target.T @ estimate)
    )
    target_columns, candidate_columns = linear_sum_assignment(
        np.maximum(cost, 0)
    )
    aligned = np.empty_like(estimate)
    for target_column, candidate_column in zip(
        target_columns, candidate_columns, strict=True
    ):
        sign = np.sign(target[:, target_column] @ estimate[:, candidate_column])
        aligned[:, target_column] = estimate[:, candidate_column] * (
            1.0 if sign == 0 else sign
        )
    return aligned


def mdi_score(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Relative Frobenius distance after best signed column permutation."""
    target = np.asarray(reference, dtype=float)
    aligned = align_impact(target, candidate)
    denominator = float(np.linalg.norm(target, ord="fro"))
    if denominator <= 0:
        raise ValueError("Reference impact matrix must have nonzero norm.")
    return float(np.linalg.norm(target - aligned, ord="fro") / denominator)


def model_confidence_set(
    losses: np.ndarray,
    alpha: float = 0.1,
    bootstrap_samples: int = 1000,
    seed: int = 0,
) -> MCSResult:
    """Sequential max-t MCS elimination over independent simulation runs."""
    values = np.asarray(losses, dtype=float)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 2:
        raise ValueError("MCS losses must be configs-by-runs with both >= 2.")
    if not np.isfinite(values).all():
        raise ValueError("MCS losses must be finite; record failed simulations first.")
    if not 0 < alpha < 1 or bootstrap_samples < 1:
        raise ValueError("alpha must be in (0, 1) and bootstrap_samples >= 1.")

    rng = np.random.default_rng(seed)
    active = np.arange(values.shape[0])
    eliminated: list[dict[str, float | int]] = []
    n_runs = values.shape[1]

    while len(active) > 1:
        current = values[active]
        means = current.mean(axis=1)
        standard_errors = current.std(axis=1, ddof=1) / np.sqrt(n_runs)
        standard_errors = np.maximum(standard_errors, 1e-12)
        observed = float(np.max((means - means.mean()) / standard_errors))

        centered = current - means[:, None]
        boot_statistics = np.empty(bootstrap_samples)
        for sample_index in range(bootstrap_samples):
            indices = rng.integers(0, n_runs, size=(len(active), n_runs))
            samples = np.take_along_axis(centered, indices, axis=1)
            boot_means = samples.mean(axis=1)
            boot_se = samples.std(axis=1, ddof=1) / np.sqrt(n_runs)
            boot_se = np.maximum(boot_se, 1e-12)
            boot_statistics[sample_index] = np.max(
                (boot_means - boot_means.mean()) / boot_se
            )
        pvalue = float(
            (1 + np.count_nonzero(boot_statistics >= observed))
            / (bootstrap_samples + 1)
        )
        if pvalue > alpha:
            break
        worst_position = int(np.argmax(means))
        eliminated.append(
            {
                "configuration": int(active[worst_position]),
                "mean_loss": float(means[worst_position]),
                "pvalue": pvalue,
            }
        )
        active = np.delete(active, worst_position)

    return MCSResult(survivors=active, eliminated=tuple(eliminated))


def sobol_parameters(
    space: ParameterSpace, n_configs: int, seed: int
) -> np.ndarray:
    if n_configs < 2:
        raise ValueError("At least two candidate configurations are required.")
    exponent = int(np.ceil(np.log2(n_configs)))
    unit = qmc.Sobol(d=len(space.low), scramble=True, seed=seed).random_base2(
        exponent
    )[:n_configs]
    return space.from_unit(unit)


def calibrate_mdi(
    panel: np.ndarray,
    model: VARModel | None,
    space: ParameterSpace,
    n_configs: int = 200,
    runs_per_config: int = 200,
    mcs_bootstrap_samples: int = 1000,
    seed: int = 2026,
    simulator: Simulator | None = None,
) -> StructuralCalibration:
    """Run Sobol parameter search, repeated simulations, MDI, and MCS.

    By default panels come from the pilot's VAR (`simulate_panel(model, ...)`).
    Pass `simulator(theta, n_steps, seed) -> (n_steps, n_series)` to calibrate
    any other generator; `model` may then be None.
    """
    if simulator is None and model is None:
        raise ValueError("calibrate_mdi needs a VAR model or a simulator.")
    values = np.asarray(panel, dtype=float)
    target, _, real_pvalues = estimate_impact(values, seed=seed)
    parameters = sobol_parameters(space, n_configs, seed)
    losses = np.full((n_configs, runs_per_config), np.nan)
    non_gaussian = np.zeros((n_configs, runs_per_config), dtype=float)
    failures: list[dict[str, int | str]] = []
    rng = np.random.default_rng(seed + 1)

    for config_index, theta in enumerate(parameters):
        for run_index in range(runs_per_config):
            run_seed = int(rng.integers(0, np.iinfo(np.int32).max))
            try:
                if simulator is not None:
                    simulated = np.asarray(
                        simulator(theta, n_steps=len(values), seed=run_seed),
                        dtype=float,
                    )
                else:
                    simulated = simulate_panel(
                        model,
                        theta,
                        n_steps=len(values),
                        burn_in=100,
                        seed=run_seed,
                    )
                impact, _, pvalues = estimate_impact(
                    simulated, seed=run_seed % (2**31 - 1)
                )
                losses[config_index, run_index] = mdi_score(target, impact)
                non_gaussian[config_index, run_index] = float(
                    np.mean(pvalues < 0.05)
                )
            except (ValueError, np.linalg.LinAlgError) as error:
                losses[config_index, run_index] = 10.0
                failures.append(
                    {
                        "configuration": config_index,
                        "run": run_index,
                        "error": str(error),
                    }
                )

    if not np.isfinite(losses).all():
        raise RuntimeError("Structural calibration left unrecorded simulation losses.")
    if np.all(losses == 10.0):
        raise RuntimeError("All simulated ICA runs failed.")
    mcs = model_confidence_set(
        losses,
        alpha=0.1,
        bootstrap_samples=mcs_bootstrap_samples,
        seed=seed + 2,
    )
    return StructuralCalibration(
        target_impact=target,
        parameters=parameters,
        losses=losses,
        mcs=mcs,
        real_jb_pvalues=real_pvalues,
        simulated_non_gaussian_fraction=non_gaussian,
        failures=tuple(failures),
    )


def bootstrap_impact_edges(
    panel: np.ndarray,
    n_bootstrap: int = 100,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Block-bootstrap residual ICA impacts and flag intervals excluding zero."""
    values = np.asarray(panel, dtype=float)
    if n_bootstrap < 2 or not 0 < confidence < 1:
        raise ValueError("n_bootstrap >= 2 and confidence in (0, 1) are required.")
    target, residuals, _ = estimate_impact(values, seed=seed)
    residuals = residuals - residuals.mean(axis=0)
    n_observations, n_variables = residuals.shape
    block_length = max(1, int(round(n_observations ** (1 / 3))))
    rng = np.random.default_rng(seed)
    estimates = np.empty((n_bootstrap, n_variables, n_variables))

    for bootstrap_index in range(n_bootstrap):
        sampled: list[np.ndarray] = []
        while sum(len(block) for block in sampled) < n_observations:
            start = int(rng.integers(0, n_observations))
            indices = (start + np.arange(block_length)) % n_observations
            sampled.append(residuals[indices])
        resampled = np.concatenate(sampled, axis=0)[:n_observations]
        impact = _ica_impact(resampled, seed=seed + bootstrap_index + 1)
        estimates[bootstrap_index] = align_impact(target, impact)

    tail = (1 - confidence) / 2
    lower, upper = np.quantile(estimates, [tail, 1 - tail], axis=0)
    significant = (lower > 0) | (upper < 0)
    return significant.astype(np.uint8), target


def validation_match(real_edges: np.ndarray, model_edges: np.ndarray) -> float:
    """Return one minus normalized structural Hamming distance."""
    real = np.asarray(real_edges, dtype=bool)
    generated = np.asarray(model_edges, dtype=bool)
    if real.shape != generated.shape or real.ndim != 2:
        raise ValueError("Validation edge matrices must have matching shapes.")
    return float(1 - np.count_nonzero(real != generated) / real.size)
