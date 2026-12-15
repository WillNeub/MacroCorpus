"""NPE (MAF) and NRE (classifier plus MCMC) calibration adapters."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.stats import jarque_bera, kstest
from sklearn.neural_network import MLPClassifier

from .structural import estimate_impact, mdi_score
from .var import (
    ParameterSpace,
    Simulator,
    VARModel,
    fit_var,
    simulate_panel,
)


@dataclass(frozen=True)
class SimulationBank:
    parameters: np.ndarray
    summaries: np.ndarray
    observed_summary: np.ndarray
    summary_mean: np.ndarray
    summary_scale: np.ndarray
    failures: tuple[str, ...]


@dataclass(frozen=True)
class NREFit:
    samples: np.ndarray
    acceptance_rates: np.ndarray
    classifier_validation_score: float
    failures: tuple[str, ...]


@dataclass(frozen=True)
class NPEFit:
    samples: np.ndarray
    sbc_coverage_90: np.ndarray
    sbc_rank_uniform_pvalues: np.ndarray
    training_converged: bool


def summary_statistics(
    panel: np.ndarray, target_impact: np.ndarray, seed: int = 0
) -> np.ndarray:
    """Build moment, persistence, volatility, and structural summaries."""
    values = np.asarray(panel, dtype=float)
    if values.ndim != 2 or values.shape[0] < 20:
        raise ValueError("summary statistics need a panel with at least 20 rows.")
    if not np.isfinite(values).all():
        raise ValueError("summary-statistic input must be finite.")

    reduced_form = fit_var(values, lags=2)
    impact, _, _ = estimate_impact(values, lags=2, seed=seed)
    means = values.mean(axis=0)
    standard_deviations = values.std(axis=0, ddof=1)
    if np.any(standard_deviations <= 1e-10):
        raise ValueError("Summary-statistic input contains a constant series.")
    centered = values - means
    autocorrelations = []
    for lag in (1, 4, 12):
        if lag >= len(values):
            autocorrelations.extend(np.zeros(values.shape[1]))
            continue
        numerator = np.mean(centered[lag:] * centered[:-lag], axis=0)
        denominator = np.mean(centered**2, axis=0)
        autocorrelations.extend(numerator / np.maximum(denominator, 1e-12))

    cross_correlations = np.corrcoef(values, rowvar=False)
    upper_triangle = np.triu_indices(values.shape[1], k=1)
    residuals = reduced_form.residuals
    jb_statistics = np.array(
        [
            np.log1p(
                max(float(jarque_bera(residuals[:, column]).statistic), 0.0)
            )
            for column in range(values.shape[1])
        ]
    )
    squared = (residuals - residuals.mean(axis=0)) ** 2
    volatility_acf = np.mean(
        (squared[1:] - squared[1:].mean(axis=0))
        * (squared[:-1] - squared[:-1].mean(axis=0)),
        axis=0,
    ) / np.maximum(squared.var(axis=0), 1e-12)
    structural_distance = mdi_score(target_impact, impact)
    features = np.concatenate(
        [
            means,
            np.log(np.maximum(standard_deviations, 1e-12)),
            np.asarray(autocorrelations),
            cross_correlations[upper_triangle],
            jb_statistics,
            volatility_acf,
            np.array([structural_distance]),
        ]
    )
    if not np.isfinite(features).all():
        raise ValueError("Generated summary statistics contain non-finite values.")
    return features


def build_simulation_bank(
    panel: np.ndarray,
    model: VARModel | None,
    space: ParameterSpace,
    n_simulations: int = 1500,
    seed: int = 2027,
    simulator: Simulator | None = None,
) -> SimulationBank:
    """Draw prior simulations and their observed-panel summary statistics.

    By default panels come from the pilot's VAR (`simulate_panel(model, ...)`).
    Pass `simulator(theta, n_steps, seed) -> (n_steps, n_series)` to use any
    other generator; `model` may then be None. At most 3 * n_simulations
    draws are attempted.
    """
    if simulator is None and model is None:
        raise ValueError("build_simulation_bank needs a VAR model or a simulator.")
    values = np.asarray(panel, dtype=float)
    target_impact, _, _ = estimate_impact(values, seed=seed)
    observed = summary_statistics(values, target_impact, seed=seed + 1)
    rng = np.random.default_rng(seed)
    parameters: list[np.ndarray] = []
    summaries: list[np.ndarray] = []
    failures: list[str] = []
    max_attempts = n_simulations * 3
    attempts = 0

    while len(parameters) < n_simulations and attempts < max_attempts:
        attempts += 1
        theta = rng.uniform(space.low, space.high)
        simulation_seed = int(rng.integers(0, np.iinfo(np.int32).max))
        try:
            if simulator is not None:
                simulated = np.asarray(
                    simulator(theta, n_steps=len(values), seed=simulation_seed),
                    dtype=float,
                )
            else:
                simulated = simulate_panel(
                    model,
                    theta,
                    n_steps=len(values),
                    burn_in=100,
                    seed=simulation_seed,
                )
            summary = summary_statistics(
                simulated, target_impact, seed=simulation_seed
            )
        except (ValueError, np.linalg.LinAlgError) as error:
            failures.append(str(error))
            continue
        parameters.append(theta)
        summaries.append(summary)

    if len(parameters) != n_simulations:
        raise RuntimeError(
            f"Only {len(parameters)} of {n_simulations} prior simulations "
            f"produced estimable summaries after {max_attempts} attempts."
        )
    theta_values = np.asarray(parameters)
    summary_values = np.asarray(summaries)
    summary_mean = summary_values.mean(axis=0)
    summary_scale = summary_values.std(axis=0)
    summary_scale = np.where(summary_scale < 1e-8, 1.0, summary_scale)
    return SimulationBank(
        parameters=theta_values,
        summaries=(summary_values - summary_mean) / summary_scale,
        observed_summary=(observed - summary_mean) / summary_scale,
        summary_mean=summary_mean,
        summary_scale=summary_scale,
        failures=tuple(failures),
    )


def fit_npe_maf(
    bank: SimulationBank,
    space: ParameterSpace,
    n_samples: int = 1000,
    max_epochs: int = 100,
    sbc_validation_pairs: int = 30,
    sbc_posterior_samples: int = 200,
    seed: int = 2028,
) -> NPEFit:
    """Fit a masked autoregressive-flow NPE to prior simulations."""
    try:
        import torch
        from sbi.inference import NPE
        from sbi.neural_nets import posterior_nn
        from sbi.utils import BoxUniform
    except ImportError as error:
        raise ImportError(
            "NPE requires the dependencies in requirements.txt; "
            "install them with `python -m pip install -r requirements.txt`."
        ) from error

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    prior = BoxUniform(
        low=torch.as_tensor(space.low, dtype=torch.float32),
        high=torch.as_tensor(space.high, dtype=torch.float32),
    )
    estimator_builder = posterior_nn(
        model="maf", hidden_features=64, num_transforms=4
    )
    inference = NPE(prior=prior, density_estimator=estimator_builder)
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(bank.parameters))
    n_validation = min(
        sbc_validation_pairs,
        max(1, len(permutation) // 5),
        max(1, len(permutation) - 2),
    )
    validation_indices = permutation[:n_validation]
    training_indices = permutation[n_validation:]
    with warnings.catch_warnings(record=True) as training_warnings:
        warnings.simplefilter("always")
        estimator = inference.append_simulations(
            torch.as_tensor(bank.parameters[training_indices], dtype=torch.float32),
            torch.as_tensor(bank.summaries[training_indices], dtype=torch.float32),
        ).train(
            training_batch_size=128,
            max_num_epochs=max_epochs,
            show_train_summary=True,
        )
    nonconvergence_warnings = [
        warning
        for warning in training_warnings
        if "not yet fully converged" in str(warning.message)
    ]
    for warning in training_warnings:
        if warning not in nonconvergence_warnings:
            warnings.warn(
                warning.message, warning.category, stacklevel=2
            )
    training_converged = not nonconvergence_warnings
    if nonconvergence_warnings:
        warnings.warn(
            f"NPE did not converge within max_num_epochs={max_epochs}.",
            RuntimeWarning,
            stacklevel=2,
        )
    posterior = inference.build_posterior(estimator)
    samples = posterior.sample(
        (n_samples,),
        x=torch.as_tensor(bank.observed_summary, dtype=torch.float32),
        show_progress_bars=False,
    )
    result = samples.detach().cpu().numpy()
    if result.shape != (n_samples, len(space.low)):
        raise RuntimeError(f"NPE returned unexpected samples shape {result.shape}.")
    if not np.isfinite(result).all():
        raise RuntimeError("NPE returned non-finite posterior samples.")
    if np.any(result < space.low - 1e-6) or np.any(result > space.high + 1e-6):
        raise RuntimeError("NPE samples escaped the configured prior support.")

    ranks = np.empty((n_validation, len(space.low)), dtype=float)
    covered = np.empty_like(ranks, dtype=bool)
    for row, index in enumerate(validation_indices):
        validation_samples = posterior.sample(
            (sbc_posterior_samples,),
            x=torch.as_tensor(bank.summaries[index], dtype=torch.float32),
            show_progress_bars=False,
        ).detach().cpu().numpy()
        truth = bank.parameters[index]
        ranks[row] = np.sum(validation_samples < truth, axis=0)
        lower, upper = np.quantile(validation_samples, [0.05, 0.95], axis=0)
        covered[row] = (truth >= lower) & (truth <= upper)
    rank_pvalues = np.array(
        [
            kstest(
                (ranks[:, parameter] + 0.5) / (sbc_posterior_samples + 1),
                "uniform",
            ).pvalue
            for parameter in range(len(space.low))
        ],
        dtype=float,
    )
    return NPEFit(
        samples=result,
        sbc_coverage_90=covered.mean(axis=0),
        sbc_rank_uniform_pvalues=rank_pvalues,
        training_converged=training_converged,
    )


def _nre_mcmc(
    classifier: MLPClassifier,
    observed_summary: np.ndarray,
    space: ParameterSpace,
    n_chains: int,
    samples_per_chain: int,
    burn_in: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)

    def log_ratio(unit_parameters: np.ndarray) -> float:
        row = np.concatenate([unit_parameters, observed_summary])[None, :]
        log_probabilities = classifier.predict_log_proba(row)[0]
        positive = int(np.flatnonzero(classifier.classes_ == 1)[0])
        negative = int(np.flatnonzero(classifier.classes_ == 0)[0])
        return float(log_probabilities[positive] - log_probabilities[negative])

    chain_samples = np.empty((n_chains, samples_per_chain, len(space.low)))
    acceptance_rates = np.zeros(n_chains)
    for chain_index in range(n_chains):
        current = rng.uniform(0.05, 0.95, size=len(space.low))
        current_score = log_ratio(current)
        proposal_scale = 0.08
        accepted_window = 0
        attempted_window = 0
        accepted = 0
        kept = 0
        iteration = 0
        total_iterations = burn_in + samples_per_chain * 3

        while kept < samples_per_chain:
            proposal = current + rng.normal(0, proposal_scale, size=len(current))
            iteration += 1
            attempted_window += 1
            if np.all((proposal >= 0) & (proposal <= 1)):
                proposal_score = log_ratio(proposal)
                if np.log(rng.uniform()) < min(0.0, proposal_score - current_score):
                    current, current_score = proposal, proposal_score
                    accepted += 1
                    accepted_window += 1

            if iteration <= burn_in and iteration % 50 == 0:
                rate = accepted_window / attempted_window
                proposal_scale = float(
                    np.clip(
                        proposal_scale * np.exp((rate - 0.25) / np.sqrt(iteration / 50)),
                        0.005,
                        0.5,
                    )
                )
                accepted_window = 0
                attempted_window = 0
            elif iteration > burn_in and (iteration - burn_in) % 3 == 0:
                chain_samples[chain_index, kept] = current
                kept += 1
            if iteration >= total_iterations and kept < samples_per_chain:
                raise RuntimeError(
                    "NRE MCMC failed to collect the requested number of draws."
                )
        acceptance_rates[chain_index] = accepted / iteration

    return space.from_unit(chain_samples.reshape(-1, len(space.low))), acceptance_rates


def fit_nre(
    bank: SimulationBank,
    space: ParameterSpace,
    n_chains: int = 4,
    samples_per_chain: int = 250,
    burn_in: int = 1000,
    seed: int = 2029,
) -> NREFit:
    """Train a joint-vs-product neural ratio classifier and sample by MCMC."""
    if min(n_chains, samples_per_chain, burn_in) < 1:
        raise ValueError("NRE needs positive chain, draw, and burn-in counts.")
    rng = np.random.default_rng(seed)
    unit_parameters = space.to_unit(bank.parameters)
    permuted = rng.permutation(len(unit_parameters))
    joint = np.column_stack([unit_parameters, bank.summaries])
    product = np.column_stack(
        [unit_parameters[permuted], bank.summaries]
    )
    features = np.vstack([joint, product])
    labels = np.concatenate(
        [np.ones(len(joint), dtype=int), np.zeros(len(product), dtype=int)]
    )
    classifier = MLPClassifier(
        hidden_layer_sizes=(64, 64),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=128,
        learning_rate_init=1e-3,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=25,
        random_state=seed,
    )
    classifier.fit(features, labels)
    samples, acceptance_rates = _nre_mcmc(
        classifier,
        bank.observed_summary,
        space,
        n_chains=n_chains,
        samples_per_chain=samples_per_chain,
        burn_in=burn_in,
        seed=seed + 1,
    )
    return NREFit(
        samples=samples,
        acceptance_rates=acceptance_rates,
        classifier_validation_score=float(classifier.best_validation_score_),
        failures=bank.failures,
    )
