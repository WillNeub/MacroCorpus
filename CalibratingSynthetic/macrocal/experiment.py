"""Reproducible FRED-MD yield-panel calibration and forecast experiment."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .data import DEFAULT_VINTAGE, YIELD_SERIES, load_fredmd_levels, load_fredmd_yields
from .forecast import future_levels
from .sbi_calibration import (
    build_simulation_bank,
    fit_npe_maf,
    fit_nre,
)
from .structural import (
    bootstrap_impact_edges,
    calibrate_mdi,
    validation_match,
)
from .var import (
    PARAMETER_NAMES,
    ParameterSpace,
    VARModel,
    fit_var,
    forecast_mean,
    simulate_panel,
    simulate_forecast,
)


def _forecast_levels_from_standardized(
    standardized_deltas: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    initial_level: float,
    target: int,
) -> np.ndarray:
    raw_deltas = standardized_deltas[:, target] * scale[target] + mean[target]
    return initial_level + np.cumsum(raw_deltas)


def _fit_ar1(values: np.ndarray) -> tuple[float, float]:
    series = np.asarray(values, dtype=float)
    if series.ndim != 1 or len(series) < 3 or not np.isfinite(series).all():
        raise ValueError("AR(1) fit needs at least three finite observations.")
    design = np.column_stack([np.ones(len(series) - 1), series[:-1]])
    intercept, coefficient = np.linalg.lstsq(
        design, series[1:], rcond=None
    )[0]
    return float(intercept), float(np.clip(coefficient, -0.99, 0.99))


def _forecast_ar1(
    history: np.ndarray, intercept: float, coefficient: float, horizon: int
) -> np.ndarray:
    current = float(history[-1])
    forecasts = np.empty(horizon)
    for step in range(horizon):
        current = intercept + coefficient * current
        forecasts[step] = current
    return forecasts


def _mixture_forecast(
    model: VARModel,
    parameter_samples: np.ndarray,
    history: np.ndarray,
    horizon: int,
    n_paths: int,
    n_parameter_draws: int,
    seed: int,
) -> np.ndarray:
    samples = np.asarray(parameter_samples, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != len(PARAMETER_NAMES):
        raise ValueError("parameter_samples has an invalid shape.")
    if len(samples) == 0:
        raise ValueError("At least one parameter sample is required.")
    rng = np.random.default_rng(seed)
    draw_count = min(n_parameter_draws, len(samples))
    selected = rng.choice(len(samples), size=draw_count, replace=False)
    path_counts = np.full(draw_count, n_paths // draw_count, dtype=int)
    path_counts[: n_paths % draw_count] += 1
    generated = []
    for draw_index, sample_index in enumerate(selected):
        count = int(path_counts[draw_index])
        if count == 0:
            continue
        generated.append(
            simulate_forecast(
                model,
                samples[sample_index],
                history,
                horizon,
                count,
                seed=seed + draw_index + 1,
            )
        )
    return np.concatenate(generated, axis=0)


def _select_origins(index: pd.DatetimeIndex, n_origins: int, max_horizon: int):
    eligible = np.flatnonzero(
        (index > pd.Timestamp("2015-12-01"))
        & (np.arange(len(index)) + max_horizon < len(index))
    )
    if len(eligible) < n_origins:
        raise ValueError(
            f"Only {len(eligible)} eligible forecast origins; requested {n_origins}."
        )
    picks = np.linspace(0, len(eligible) - 1, n_origins, dtype=int)
    return eligible[picks]


def _forecast_evaluation(
    changes: pd.DataFrame,
    levels: pd.DataFrame,
    train_end: pd.Timestamp,
    model: VARModel,
    parameter_sets: dict[str, np.ndarray],
    mean: np.ndarray,
    scale: np.ndarray,
    horizons: tuple[int, ...],
    n_origins: int,
    n_paths: int,
    n_parameter_draws: int,
    seed: int,
) -> pd.DataFrame:
    target = YIELD_SERIES.index("GS10")
    target_name = YIELD_SERIES[target]
    train_mask = changes.index <= train_end
    standardized = (changes.to_numpy() - mean) / scale
    ar_intercept, ar_coefficient = _fit_ar1(standardized[train_mask, target])
    origins = _select_origins(changes.index, n_origins, max(horizons))
    rows: list[dict[str, object]] = []
    max_horizon = max(horizons)
    for origin_number, origin_position in enumerate(origins):
        origin_date = changes.index[origin_position]
        history = standardized[: origin_position + 1]
        initial_level = float(levels.loc[origin_date, target_name])
        actual = future_levels(
            levels, changes.index, origin_position, target_name, max_horizon
        )

        forecast_deltas: dict[str, np.ndarray] = {}
        var_mean = forecast_mean(model, history, max_horizon)
        forecast_deltas["VAR(2)"] = np.broadcast_to(
            var_mean, (1, max_horizon, len(YIELD_SERIES))
        )
        ar_mean = _forecast_ar1(
            history[:, target], ar_intercept, ar_coefficient, max_horizon
        )
        ar_forecast = np.zeros((1, max_horizon, len(YIELD_SERIES)))
        ar_forecast[0, :, target] = ar_mean
        forecast_deltas["AR(1)"] = ar_forecast
        no_change = -mean / scale
        forecast_deltas["Random walk"] = np.broadcast_to(
            no_change[None, None, :],
            (1, max_horizon, len(YIELD_SERIES)),
        )
        for method, samples in parameter_sets.items():
            forecast_deltas[method] = _mixture_forecast(
                model,
                samples,
                history,
                max_horizon,
                n_paths=n_paths,
                n_parameter_draws=n_parameter_draws,
                seed=seed + origin_number * 1009 + len(rows),
            )

        for method, deltas in forecast_deltas.items():
            if deltas.ndim == 3:
                # Synthetic paths carry innovation noise; benchmark means do not.
                predictions = np.mean(
                    [
                        _forecast_levels_from_standardized(
                            path, mean, scale, initial_level, target
                        )
                        for path in deltas
                    ],
                    axis=0,
                )
            else:
                raise RuntimeError(f"Unexpected forecast array for {method}.")
            for horizon in horizons:
                rows.append(
                    {
                        "origin": origin_date.strftime("%Y-%m-%d"),
                        "method": method,
                        "horizon_months": horizon,
                        "forecast": float(predictions[horizon - 1]),
                        "actual": float(actual[horizon - 1]),
                        "error": float(predictions[horizon - 1] - actual[horizon - 1]),
                    }
                )
    return pd.DataFrame(rows)


def _summarize_forecasts(scores: pd.DataFrame) -> pd.DataFrame:
    summary = (
        scores.assign(squared_error=lambda frame: frame["error"] ** 2)
        .groupby(["method", "horizon_months"], as_index=False)
        .agg(
            rmse=("squared_error", lambda values: float(np.sqrt(values.mean()))),
            median_absolute_error=("error", lambda values: float(np.median(np.abs(values)))),
            mean_error=("error", "mean"),
            n_origins=("origin", "nunique"),
        )
    )
    return summary


def _sign_test_table(scores: pd.DataFrame) -> pd.DataFrame:
    benchmark = scores[scores["method"] == "VAR(2)"].set_index(
        ["origin", "horizon_months"]
    )["error"].abs()
    rows = []
    for method in sorted(set(scores["method"]) - {"VAR(2)"}):
        candidate = scores[scores["method"] == method].set_index(
            ["origin", "horizon_months"]
        )["error"].abs()
        for horizon, candidate_errors in candidate.groupby(level="horizon_months"):
            paired_benchmark = benchmark.loc[
                candidate_errors.index
            ].to_numpy()
            candidate_values = candidate_errors.to_numpy()
            wins = int(np.count_nonzero(candidate_values < paired_benchmark))
            ties = int(np.count_nonzero(candidate_values == paired_benchmark))
            n = len(candidate_values) - ties
            pvalue = (
                float(binomtest(wins, n, 0.5, alternative="two-sided").pvalue)
                if n
                else 1.0
            )
            rows.append(
                {
                    "method": method,
                    "horizon_months": int(horizon),
                    "wins_vs_VAR": wins,
                    "ties": ties,
                    "non_ties": n,
                    "sign_test_pvalue": pvalue,
                }
            )
    return pd.DataFrame(rows)


def _make_figure(summary: pd.DataFrame, path: Path) -> None:
    pivot = summary.pivot(
        index="horizon_months", columns="method", values="rmse"
    )
    axis = pivot.plot(kind="bar", figsize=(12, 6), width=0.82)
    axis.set_xlabel("Forecast horizon (months)")
    axis.set_ylabel("RMSE in 10-year Treasury yield percentage points")
    axis.set_title("FRED-MD Treasury-yield forecast comparison")
    axis.legend(title="Method", bbox_to_anchor=(1.02, 1), loc="upper left")
    axis.grid(axis="y", alpha=0.25)
    axis.figure.tight_layout()
    axis.figure.savefig(path, dpi=160)
    plt.close(axis.figure)


def _write_report(
    path: Path,
    data_file: str,
    summary: pd.DataFrame,
    sign_tests: pd.DataFrame,
    calibration,
    real_edges: np.ndarray,
    model_edges: np.ndarray,
    vm: float,
    train_end: pd.Timestamp,
    score_rows: int,
    n_origins: int,
    n_configs: int,
    runs_per_config: int,
    n_sbi_simulations: int,
    npe_sbc_coverage: np.ndarray,
    npe_sbc_pvalues: np.ndarray,
    npe_training_converged: bool,
    nre_validation_score: float,
    nre_acceptance_rates: np.ndarray,
    nre_chains: int,
    nre_samples_per_chain: int,
    npe_epochs: int,
    forecast_paths: int,
    forecast_parameter_draws: int,
    edge_bootstrap: int,
) -> None:
    overall = (
        summary.assign(
            relative_rmse=lambda frame: frame["rmse"]
            / frame.groupby("horizon_months")["rmse"].transform("min")
        )
        .groupby("method")["relative_rmse"]
        .mean()
        .sort_values()
    )
    winner = overall.index[0]
    survivor_count = len(calibration.mcs.survivors)
    real_non_gaussian = int(np.count_nonzero(calibration.real_jb_pvalues < 0.05))
    text = [
        "# Synthetic calibration experiment: FRED-MD Treasury yields",
        "",
        "## Setup",
        "",
        f"- Dataset file: `{data_file}`; series "
        "`GS10`, `GS5`, `GS1`, `TB3MS`, `AAA`, and `BAA`.",
        "- FRED-MD transformation code 2 is applied to all six series: first "
        "differences in percentage points. The forecast target is the level of "
        "`GS10` (10-year Treasury constant-maturity yield).",
        f"- Calibration cutoff: {train_end:%Y-%m}. The fixed calibration is "
        f"evaluated at {n_origins} subsequent rolling forecast origins, with "
        "horizons 1, 3, 6, and 12 months. Future observations are used only as "
        "realized targets and as observed conditioning history after each origin.",
        "- The empirical reduced form is a constant VAR(2), shared across the "
        "real and simulated panels. All series are standardized using the "
        "calibration window only.",
        f"- Structural calibration: {n_configs} Sobol configurations × "
        f"{runs_per_config} independent panels; MCS bootstrap with max-t "
        "elimination at 90% confidence.",
        f"- SBI: {n_sbi_simulations} prior simulations. NPE uses a masked "
        "autoregressive flow; NRE trains a joint-vs-product neural classifier "
        "and samples its ratio target by random-walk Metropolis.",
        f"- NPE training cap: {npe_epochs} epochs. NRE uses {nre_chains} "
        f"chains × {nre_samples_per_chain} retained draws. Posterior predictive "
        f"forecasts use {forecast_paths} paths per origin/method and at most "
        f"{forecast_parameter_draws} distinct parameter draws.",
        f"- Impact-edge intervals use {edge_bootstrap} block-bootstrap draws.",
        "",
        "## Forecast results",
        "",
        "| Method | Horizon (months) | RMSE (pp) | Median absolute error (pp) | Origins |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary.sort_values(["horizon_months", "rmse"]).itertuples():
        text.append(
            f"| {row.method} | {row.horizon_months} | {row.rmse:.4f} | "
            f"{row.median_absolute_error:.4f} | {row.n_origins} |"
        )
    text.extend(
        [
            "",
            f"Lowest mean horizon-normalized RMSE: **{winner}** "
            f"(mean normalized RMSE {overall.iloc[0]:.3f}; descriptive ranking "
            "over the four tested horizons).",
            "",
            "The sign tests below count origins on which absolute error is lower "
            "than VAR(2). Origins and overlapping multi-month horizons are not "
            "independent, so these p-values are descriptive rather than a "
            "confirmatory significance claim.",
            "",
            "| Method | Horizon | Wins / non-ties vs VAR(2) | Sign-test p |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in sign_tests.itertuples():
        text.append(
            f"| {row.method} | {row.horizon_months} | {row.wins_vs_VAR} / "
            f"{row.non_ties} | {row.sign_test_pvalue:.4f} |"
        )
    text.extend(
        [
            "",
            "## Structural calibration and validation",
            "",
            f"- Real-data residuals rejected Gaussianity by Jarque–Bera at 5% "
            f"for {real_non_gaussian}/{len(calibration.real_jb_pvalues)} "
            "series. This is a prerequisite check, not proof of ICA identification.",
            f"- MCS retained {survivor_count}/{n_configs} configurations; "
            f"{len(calibration.mcs.eliminated)} were eliminated.",
            "- Held-out NPE simulation-based calibration (SBC) 90% interval "
            "coverage by parameter: "
            + ", ".join(
                f"{name}={coverage:.2f}"
                for name, coverage in zip(
                    PARAMETER_NAMES, npe_sbc_coverage, strict=True
                )
            )
            + ".",
            f"- NPE optimization convergence flag: "
            f"{'converged' if npe_training_converged else 'hit epoch limit'}.",
            "- Discrete SBC-rank uniformity KS p-values (diagnostic, small "
            "validation sample): "
            + ", ".join(
                f"{name}={pvalue:.3f}"
                for name, pvalue in zip(
                    PARAMETER_NAMES, npe_sbc_pvalues, strict=True
                )
            )
            + ".",
            f"- NRE joint-vs-product classifier validation accuracy: "
            f"{nre_validation_score:.3f}; mean MCMC acceptance rate: "
            f"{float(np.mean(nre_acceptance_rates)):.3f}. A classifier accuracy "
            "near 0.5 indicates weak ratio information at the tested simulation "
            "budget.",
            f"- Bootstrap edge validation: {int(real_edges.sum())} empirical "
            f"and {int(model_edges.sum())} generated significant links; "
            f"VM = {vm:.3f}.",
            f"- Recorded simulation/ICA failures: {len(calibration.failures)}. "
            "Failed runs receive a finite worst-loss penalty and are listed in "
            "`structural_failures.csv`.",
            "",
            "## Interpretation and caveats",
            "",
            "- The Martinoli–Moneta–Pallante procedure is adapted to a six-series "
            "FRED-MD yield block: VAR(2) residuals, unrestricted FastICA, "
            "signed-permutation-invariant Hungarian MDI, repeated Sobol "
            "configurations, an MCS, and bootstrap edge validation.",
            "- This is not a literal replication of their seven-variable "
            "quarterly climate–macro application. In particular, we use the "
            "FRED-MD prescribed first differences rather than a levels VAR and "
            "the MCS loss matrix uses independent stochastic replicates.",
            "- Wiese et al.'s SBI machinery is adapted to a parsimonious "
            "heavy-tailed VAR(2) generator. The neural posterior is conditioned "
            "on first/second moments, lag/volatility summaries, cross-series "
            "correlation, residual non-Gaussianity, and the MDI to the observed "
            "impact matrix. This is not their agent-based macro model or its "
            "country-level 1,000-run forecasting design.",
            "- This single-country, single-target experiment cannot reproduce "
            "the original papers' cross-country inference or establish that a "
            "method is generally best. The yield-only block is highly "
            "interdependent; ICA's non-Gaussian and independence assumptions "
            "remain substantive.",
            "- No calibration information from dates after the cutoff enters "
            "the posterior or MCS. The forecast origins are overlapping and "
            "historical data use the 2026-10 revised vintage, not real-time "
            "vintages.",
            "",
            "## Sources",
            "",
            "- FRED-MD data page and vintage archive: "
            "https://www.stlouisfed.org/research/economists/mccracken/fred-databases",
            "- Martinoli, Moneta, and Pallante (2024), *Calibration and validation "
            "of macroeconomic simulation models by statistical causal search*, "
            "https://doi.org/10.1016/j.jebo.2024.106786",
            "- Wiese et al. (2024), *Forecasting Macroeconomic Dynamics using a "
            "Calibrated Data-Driven Agent-based Model*, "
            "https://arxiv.org/abs/2409.18760",
            "",
            f"Forecast rows written: {score_rows}. See `forecast_summary.csv`, "
            "`forecast_scores.csv`, `structural_config_losses.csv`, "
            "`structural_validation.json`, and `forecast_rmse.png`.",
        ]
    )
    path.write_text("\n".join(text) + "\n", encoding="utf-8")


def run_experiment(args: argparse.Namespace) -> dict[str, object]:
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    levels = load_fredmd_levels(args.data)
    changes = load_fredmd_yields(args.data)
    common = changes.index.intersection(levels.index)
    changes, levels = changes.loc[common], levels.loc[common]

    train_end = pd.Timestamp(args.calibration_end)
    train_mask = changes.index <= train_end
    train_values = changes.loc[train_mask].to_numpy(dtype=float)
    if len(train_values) <= 4 * len(YIELD_SERIES):
        raise ValueError("Calibration window is too short for six-variable VAR(2).")
    mean = train_values.mean(axis=0)
    scale = train_values.std(axis=0, ddof=1)
    if np.any(scale < 1e-8):
        raise ValueError("A calibration-window yield series is nearly constant.")
    standardized_train = (train_values - mean) / scale
    model = fit_var(standardized_train, lags=2)
    space = ParameterSpace.for_model(model)

    calibration = calibrate_mdi(
        standardized_train,
        model,
        space,
        n_configs=args.n_configs,
        runs_per_config=args.runs_per_config,
        mcs_bootstrap_samples=args.mcs_bootstrap,
        seed=args.seed,
    )
    bank = build_simulation_bank(
        standardized_train,
        model,
        space,
        n_simulations=args.n_sbi_simulations,
        seed=args.seed + 100,
    )
    npe_result = fit_npe_maf(
        bank,
        space,
        n_samples=args.npe_samples,
        max_epochs=args.npe_epochs,
        seed=args.seed + 200,
    )
    npe_samples = npe_result.samples
    nre_result = fit_nre(
        bank,
        space,
        n_chains=args.nre_chains,
        samples_per_chain=args.nre_samples_per_chain,
        burn_in=args.nre_burn_in,
        seed=args.seed + 300,
    )
    mcs_parameters = calibration.parameters[calibration.mcs.survivors]
    parameter_sets = {
        "Prior predictive": np.random.default_rng(args.seed + 400).uniform(
            space.low, space.high, size=(args.forecast_parameter_draws, len(space.low))
        ),
        "MDI-MCS": mcs_parameters,
        "NPE-MAF": npe_samples,
        "NRE-MCMC": nre_result.samples,
    }

    scores = _forecast_evaluation(
        changes=changes,
        levels=levels,
        train_end=train_end,
        model=model,
        parameter_sets=parameter_sets,
        mean=mean,
        scale=scale,
        horizons=(1, 3, 6, 12),
        n_origins=args.forecast_origins,
        n_paths=args.forecast_paths,
        n_parameter_draws=args.forecast_parameter_draws,
        seed=args.seed + 500,
    )
    summary = _summarize_forecasts(scores)
    sign_tests = _sign_test_table(scores)

    real_edges, real_impact = bootstrap_impact_edges(
        standardized_train,
        n_bootstrap=args.edge_bootstrap,
        seed=args.seed + 600,
    )
    best_survivor = int(
        calibration.mcs.survivors[
            np.argmin(
                calibration.losses[calibration.mcs.survivors].mean(axis=1)
            )
        ]
    )
    representative = calibration.parameters[best_survivor]
    synthetic_validation = simulate_panel(
        model,
        representative,
        n_steps=len(standardized_train),
        burn_in=100,
        seed=args.seed + 601,
    )
    model_edges, model_impact = bootstrap_impact_edges(
        synthetic_validation,
        n_bootstrap=args.edge_bootstrap,
        seed=args.seed + 602,
    )
    vm = validation_match(real_edges, model_edges)

    scores.to_csv(output / "forecast_scores.csv", index=False)
    summary.to_csv(output / "forecast_summary.csv", index=False)
    sign_tests.to_csv(output / "forecast_sign_tests.csv", index=False)
    loss_table = pd.DataFrame(
        calibration.losses,
        columns=[f"run_{index + 1}" for index in range(args.runs_per_config)],
    )
    loss_table.insert(0, "configuration", np.arange(args.n_configs))
    loss_table.to_csv(output / "structural_config_losses.csv", index=False)
    config_table = pd.DataFrame(
        calibration.parameters, columns=list(PARAMETER_NAMES)
    )
    config_table.insert(0, "configuration", np.arange(args.n_configs))
    config_table["mean_mdi"] = calibration.losses.mean(axis=1)
    config_table["sd_mdi"] = calibration.losses.std(axis=1, ddof=1)
    config_table["non_gaussian_fraction"] = (
        calibration.simulated_non_gaussian_fraction.mean(axis=1)
    )
    config_table["in_mcs"] = config_table["configuration"].isin(
        calibration.mcs.survivors
    )
    config_table.to_csv(output / "structural_configurations.csv", index=False)
    pd.DataFrame(real_edges, index=YIELD_SERIES, columns=YIELD_SERIES).to_csv(
        output / "real_impact_edges.csv"
    )
    pd.DataFrame(model_edges, index=YIELD_SERIES, columns=YIELD_SERIES).to_csv(
        output / "model_impact_edges.csv"
    )
    pd.DataFrame(real_impact, index=YIELD_SERIES, columns=YIELD_SERIES).to_csv(
        output / "real_impact_matrix.csv"
    )
    pd.DataFrame(model_impact, index=YIELD_SERIES, columns=YIELD_SERIES).to_csv(
        output / "model_impact_matrix.csv"
    )
    (output / "structural_validation.json").write_text(
        json.dumps(
            {
                "mcs_survivors": calibration.mcs.survivors.tolist(),
                "mcs_eliminated": list(calibration.mcs.eliminated),
                "mean_mdi_by_configuration": calibration.losses.mean(axis=1).tolist(),
                "real_jb_pvalues": calibration.real_jb_pvalues.tolist(),
                "simulated_non_gaussian_fraction_by_configuration": (
                    calibration.simulated_non_gaussian_fraction.mean(axis=1).tolist()
                ),
                "simulation_failures": list(calibration.failures),
                "nre_classifier_validation_score": (
                    nre_result.classifier_validation_score
                ),
                "nre_mcmc_acceptance_rates": nre_result.acceptance_rates.tolist(),
                "npe_sbc_coverage_90": npe_result.sbc_coverage_90.tolist(),
                "npe_sbc_rank_uniform_pvalues": (
                    npe_result.sbc_rank_uniform_pvalues.tolist()
                ),
                "npe_training_converged": npe_result.training_converged,
                "validation_match_vm": vm,
                "real_significant_edge_count": int(real_edges.sum()),
                "model_significant_edge_count": int(model_edges.sum()),
                "calibration_window": [
                    str(changes.index[0].date()),
                    str(changes.loc[train_mask].index[-1].date()),
                ],
                "yield_series": list(YIELD_SERIES),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if calibration.failures:
        pd.DataFrame(calibration.failures).to_csv(
            output / "structural_failures.csv", index=False
        )
    _make_figure(summary, output / "forecast_rmse.png")
    _write_report(
        output / "experiment_report.md",
        Path(args.data).name,
        summary,
        sign_tests,
        calibration,
        real_edges,
        model_edges,
        vm,
        train_end,
        len(scores),
        args.forecast_origins,
        args.n_configs,
        args.runs_per_config,
        args.n_sbi_simulations,
        npe_result.sbc_coverage_90,
        npe_result.sbc_rank_uniform_pvalues,
        npe_result.training_converged,
        nre_result.classifier_validation_score,
        nre_result.acceptance_rates,
        args.nre_chains,
        args.nre_samples_per_chain,
        args.npe_epochs,
        args.forecast_paths,
        args.forecast_parameter_draws,
        args.edge_bootstrap,
    )
    experiment_config = {
        "data_file": Path(args.data).name,
        "data_vintage": (
            "2026-10" if Path(args.data).name == DEFAULT_VINTAGE.name else None
        ),
        "yield_series": list(YIELD_SERIES),
        "forecast_target": "GS10",
        "calibration_end": args.calibration_end,
        "forecast_horizons_months": [1, 3, 6, 12],
        "n_configs": args.n_configs,
        "runs_per_config": args.runs_per_config,
        "mcs_bootstrap": args.mcs_bootstrap,
        "n_sbi_simulations": args.n_sbi_simulations,
        "npe_samples": args.npe_samples,
        "npe_epochs": args.npe_epochs,
        "nre_chains": args.nre_chains,
        "nre_samples_per_chain": args.nre_samples_per_chain,
        "nre_burn_in": args.nre_burn_in,
        "forecast_origins": args.forecast_origins,
        "forecast_paths": args.forecast_paths,
        "forecast_parameter_draws": args.forecast_parameter_draws,
        "edge_bootstrap": args.edge_bootstrap,
        "seed": args.seed,
        "python": sys.version.split()[0],
        "package_versions": {
            package: importlib.metadata.version(package)
            for package in (
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "sbi",
                "torch",
            )
        },
    }
    (output / "experiment_config.json").write_text(
        json.dumps(experiment_config, indent=2), encoding="utf-8"
    )
    return {
        "summary": summary,
        "sign_tests": sign_tests,
        "mcs_survivors": calibration.mcs.survivors,
        "validation_vm": vm,
        "output_dir": output,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_VINTAGE)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--calibration-end", default="2015-12-01")
    parser.add_argument("--n-configs", type=int, default=32)
    parser.add_argument("--runs-per-config", type=int, default=20)
    parser.add_argument("--mcs-bootstrap", type=int, default=500)
    parser.add_argument("--n-sbi-simulations", type=int, default=800)
    parser.add_argument("--npe-samples", type=int, default=500)
    parser.add_argument("--npe-epochs", type=int, default=75)
    parser.add_argument("--nre-chains", type=int, default=4)
    parser.add_argument("--nre-samples-per-chain", type=int, default=200)
    parser.add_argument("--nre-burn-in", type=int, default=800)
    parser.add_argument("--forecast-origins", type=int, default=16)
    parser.add_argument("--forecast-paths", type=int, default=300)
    parser.add_argument("--forecast-parameter-draws", type=int, default=30)
    parser.add_argument("--edge-bootstrap", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)
    return parser


def main() -> None:
    result = run_experiment(_parser().parse_args())
    print(result["summary"].to_string(index=False))
    print(f"\nMCS survivors: {len(result['mcs_survivors'])}")
    print(f"VM: {result['validation_vm']:.3f}")
    print(f"Results: {result['output_dir'].resolve()}")


if __name__ == "__main__":
    main()
