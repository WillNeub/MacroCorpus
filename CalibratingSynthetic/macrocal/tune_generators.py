"""Tune macro-series model orders on pre-test data and evaluate held-out forecasts."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys
from typing import Any
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from statsmodels.tsa.arima.model import ARIMA

from .data import DEFAULT_VINTAGE, YIELD_SERIES, load_fredmd_levels, load_fredmd_yields
from .forecast import future_levels
from .var import fit_var, forecast_mean


HORIZONS = (1, 3, 6, 12)
ARMA_ORDER_GRID = tuple(
    (p, q)
    for p in range(4)
    for q in range(4)
    if (p, q) != (0, 0)
)
VAR_LAGS = (1, 2, 3, 6)
BVAR_LAGS = (1, 2, 3, 6)
BVAR_PRIOR_SCALES = (0.05, 0.10, 0.20, 0.40)
DFM_CONFIGS = tuple((k, p) for k in (1, 2, 3) for p in (1, 2, 3))
RSOU_CONFIGS = tuple(
    (k, theta, concentration)
    for k in (2, 3, 4)
    for theta in (0.05, 0.2, 0.5, 1.0, 2.5, 5.0)
    for concentration in (15.0, 30.0, 50.0)
)
HH_MATRICES = {
    1: np.diag([0.5, 0.5]),
    2: np.array([[-0.5, 0.6], [0.4, -0.3]]),
    3: np.diag([-0.5, -0.5, -0.5, -0.5]),
    4: np.array(
        [
            [-0.5, 0.6, 0.0, 0.0],
            [0.4, -0.3, 0.0, 0.0],
            [0.0, 0.0, -0.3, 0.0],
            [0.0, 0.0, 0.0, -0.3],
        ]
    ),
}


@dataclass(frozen=True)
class Candidate:
    family: str
    name: str
    parameters: tuple[int | float, ...] = ()


def candidate_grid() -> tuple[Candidate, ...]:
    candidates = [
        Candidate("ARMA", f"ARMA({p},{q})", (p, q))
        for p, q in ARMA_ORDER_GRID
    ]
    candidates.extend(
        Candidate("VAR", f"VAR({lags})", (lags,)) for lags in VAR_LAGS
    )
    candidates.extend(
        Candidate(
            "BVAR",
            f"BVAR(lags={lags}, prior_scale={scale:.2f})",
            (lags, scale),
        )
        for lags in BVAR_LAGS
        for scale in BVAR_PRIOR_SCALES
    )
    candidates.extend(
        Candidate("DFM", f"DFM(k={k}, p={p})", (k, p))
        for k, p in DFM_CONFIGS
    )
    candidates.extend(
        Candidate("HH", f"HH(DGP{dgp})", (dgp,)) for dgp in (1, 2, 3, 4)
    )
    candidates.extend(
        Candidate(
            "RSOU",
            f"RSOU(K={k}, theta={theta:g}, diag_alpha={concentration:g})",
            (k, theta, concentration),
        )
        for k, theta, concentration in RSOU_CONFIGS
    )
    return tuple(candidates)


@lru_cache(maxsize=1)
def _legacy_bvar_class():
    repository_root = Path(__file__).resolve().parents[2]
    source = repository_root / "archive" / "BVAR" / "bvar.py"
    spec = importlib.util.spec_from_file_location(
        "macrocal_legacy_bvar", source
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load archived BVAR fitter from {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.BVAR


def _forecast_arma(
    training: np.ndarray,
    p: int,
    q: int,
    horizon: int,
    target_index: int,
    diagnostics: dict[str, Any] | None = None,
) -> np.ndarray:
    target = training[:, target_index]
    center = float(target.mean())
    scale = float(target.std(ddof=1))
    if not np.isfinite(scale) or scale < 1e-8:
        raise ValueError("ARMA target is nearly constant in the fitting window.")
    standardized = (target - center) / scale
    model = ARIMA(
        standardized,
        order=(p, 0, q),
        trend="c",
        enforce_stationarity=True,
        enforce_invertibility=True,
    )
    with warnings.catch_warnings(record=True) as first_warnings:
        warnings.simplefilter("always")
        fitted = model.fit(method_kwargs={"maxiter": 200})
    optimizer = "lbfgs"
    fallback = False
    recorded_warnings = [
        f"{warning.category.__name__}: {warning.message}"
        for warning in first_warnings
    ]
    if not fitted.mle_retvals.get("converged", False):
        fallback = True
        with warnings.catch_warnings(record=True) as retry_warnings:
            warnings.simplefilter("always")
            fitted = model.fit(
                method_kwargs={"method": "nm", "maxiter": 1000}
            )
        recorded_warnings.extend(
            f"{warning.category.__name__}: {warning.message}"
            for warning in retry_warnings
        )
        optimizer = "nelder-mead"
        if not fitted.mle_retvals.get("converged", False):
            raise RuntimeError(
                f"ARMA({p},{q}) failed to converge with L-BFGS and "
                "Nelder-Mead."
            )
    if diagnostics is not None:
        diagnostics.update(
            optimizer=optimizer,
            optimizer_fallback=fallback,
            fit_warning_count=len(recorded_warnings),
            fit_warnings=" | ".join(sorted(set(recorded_warnings))),
            converged=True,
        )
    result = np.zeros((horizon, training.shape[1]))
    result[:, target_index] = np.asarray(fitted.forecast(horizon)) * scale + center
    return result


def _forecast_var(
    training: np.ndarray, lags: int, horizon: int
) -> np.ndarray:
    center = training.mean(axis=0)
    scale = training.std(axis=0, ddof=1)
    if np.any(scale < 1e-8):
        raise ValueError("A VAR series is nearly constant in the fitting window.")
    standardized = (training - center) / scale
    fitted = fit_var(standardized, lags=lags)
    forecast = forecast_mean(fitted, standardized, horizon)
    return forecast * scale + center


def _forecast_bvar(
    training: np.ndarray, lags: int, prior_scale: float, horizon: int
) -> np.ndarray:
    bvar_class = _legacy_bvar_class()
    fitted = bvar_class(
        lags=lags,
        prior_scale=prior_scale,
        optimize_prior=False,
    ).fit(training)
    standardized = (training - fitted.mean_) / fitted.scale_
    history = [row.copy() for row in standardized[-lags:]]
    coefficients = fitted.bundle["coefficients"]
    prediction = np.empty((horizon, training.shape[1]))
    for step in range(horizon):
        regressors = np.concatenate(
            [np.ones(1)]
            + [history[-lag] for lag in range(1, lags + 1)]
        )
        current = regressors @ coefficients
        prediction[step] = current
        history.append(current)
    return prediction * fitted.scale_ + fitted.mean_


def _forecast_dfm(
    training: np.ndarray, factors_count: int, factor_lags: int, horizon: int
) -> np.ndarray:
    center = training.mean(axis=0)
    scale = training.std(axis=0, ddof=1)
    if np.any(scale < 1e-8):
        raise ValueError("A DFM series is nearly constant in the fitting window.")
    standardized = (training - center) / scale
    pca = PCA(n_components=factors_count, svd_solver="full")
    factors = pca.fit_transform(standardized)
    observations = len(factors)
    if observations <= factor_lags * factors_count:
        raise ValueError("Too few observations for the factor VAR.")
    design = np.concatenate(
        [
            factors[factor_lags - lag : observations - lag]
            for lag in range(1, factor_lags + 1)
        ],
        axis=1,
    )
    coefficients = np.linalg.lstsq(
        design, factors[factor_lags:], rcond=None
    )[0]
    state = [row.copy() for row in factors[-factor_lags:]]
    forecast_factors = np.empty((horizon, factors_count))
    for step in range(horizon):
        regressors = np.concatenate(
            [state[-lag] for lag in range(1, factor_lags + 1)]
        )
        current = regressors @ coefficients
        forecast_factors[step] = current
        state.append(current)
    standardized_forecast = (
        forecast_factors @ pca.components_ + pca.mean_
    )
    return standardized_forecast * scale + center


def _forecast_hh(training: np.ndarray, dgp: int, horizon: int) -> np.ndarray:
    g_matrix = HH_MATRICES[dgp]
    n_variables = g_matrix.shape[0]
    panel = training[:, :n_variables]
    center = panel.mean(axis=0)
    scale = panel.std(axis=0, ddof=1)
    if np.any(scale < 1e-8):
        raise ValueError("An HH series is nearly constant in the fitting window.")
    standardized = (panel - center) / scale
    gamma = -g_matrix
    intercept = np.mean(
        standardized[1:] - standardized[:-1] @ gamma.T,
        axis=0,
    )
    state = standardized[-1].copy()
    prediction = np.empty((horizon, n_variables))
    for step in range(horizon):
        state = intercept + gamma @ state
        prediction[step] = state
    result = np.zeros((horizon, training.shape[1]))
    result[:, :n_variables] = prediction * scale + center
    return result


@lru_cache(maxsize=1)
def _load_rsou_module():
    repository_root = Path(__file__).resolve().parents[2]
    source = repository_root / "RSOU" / "rs-ou.py"
    spec = importlib.util.spec_from_file_location("macrocal_rsou", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load RS-OU generator from {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _fit_rsou_params(
    target: np.ndarray,
    factors: int,
    theta: float,
    diagonal_concentration: float,
):
    module = _load_rsou_module()
    values = np.asarray(target, dtype=float)
    order = np.argsort(values, kind="stable")
    regimes = np.empty(len(values), dtype=np.int64)
    for regime, members in enumerate(np.array_split(order, factors)):
        regimes[members] = regime
    means = np.array(
        [values[regimes == regime].mean() for regime in range(factors)]
    )
    counts = np.zeros((factors, factors))
    np.add.at(counts, (regimes[:-1], regimes[1:]), 1.0)
    prior = np.ones((factors, factors))
    np.fill_diagonal(prior, diagonal_concentration)
    transition = (counts + prior) / (counts + prior).sum(axis=1, keepdims=True)

    persistence = np.exp(-theta)
    transition_scale = np.sqrt(
        (1.0 - np.exp(-2.0 * theta)) / (2.0 * theta)
    )
    sigma = np.empty(factors)
    for regime in range(factors):
        mask = regimes[:-1] == regime
        residual = values[1:][mask] - (
            means[regime]
            + (values[:-1][mask] - means[regime]) * persistence
        )
        sigma[regime] = residual.std(ddof=1) / transition_scale
    params = module.RSOUParams(
        mu=means,
        theta=np.full(factors, theta),
        sigma=sigma,
        P=transition,
        dt=1.0,
        pi0=np.full(factors, 1.0 / factors),
        x0=float(values[-1]),
    )
    return params, regimes


def _forecast_rsou(
    training: np.ndarray,
    factors: int,
    theta: float,
    diagonal_concentration: float,
    horizon: int,
    target_index: int,
) -> np.ndarray:
    target = training[:, target_index]
    center = float(target.mean())
    scale = float(target.std(ddof=1))
    if not np.isfinite(scale) or scale < 1e-8:
        raise ValueError("RS-OU target is nearly constant in the fitting window.")
    standardized = (target - center) / scale
    params, regimes = _fit_rsou_params(
        standardized, factors, theta, diagonal_concentration
    )
    probabilities = np.zeros(factors)
    probabilities[int(regimes[-1])] = 1.0
    current = float(standardized[-1])
    prediction = np.empty(horizon)
    persistence = np.exp(-params.theta * params.dt)
    for step in range(horizon):
        regime_means = params.mu + (current - params.mu) * persistence
        current = float(probabilities @ regime_means)
        prediction[step] = current
        probabilities = probabilities @ params.P
    result = np.zeros((horizon, training.shape[1]))
    result[:, target_index] = prediction * scale + center
    return result


def _forecast(
    candidate: Candidate,
    training: np.ndarray,
    horizon: int,
    target_index: int,
    diagnostics: dict[str, Any] | None = None,
) -> np.ndarray:
    if candidate.family == "ARMA":
        return _forecast_arma(
            training,
            int(candidate.parameters[0]),
            int(candidate.parameters[1]),
            horizon,
            target_index,
            diagnostics,
        )
    if candidate.family == "VAR":
        return _forecast_var(training, int(candidate.parameters[0]), horizon)
    if candidate.family == "BVAR":
        return _forecast_bvar(
            training,
            int(candidate.parameters[0]),
            float(candidate.parameters[1]),
            horizon,
        )
    if candidate.family == "DFM":
        return _forecast_dfm(
            training,
            int(candidate.parameters[0]),
            int(candidate.parameters[1]),
            horizon,
        )
    if candidate.family == "HH":
        return _forecast_hh(
            training, int(candidate.parameters[0]), horizon
        )
    if candidate.family == "RSOU":
        return _forecast_rsou(
            training,
            int(candidate.parameters[0]),
            float(candidate.parameters[1]),
            float(candidate.parameters[2]),
            horizon,
            target_index,
        )
    if candidate.family == "Baseline":
        return np.zeros((horizon, training.shape[1]))
    raise ValueError(f"Unknown candidate family: {candidate.family}")


def _select_origins(
    dates: pd.DatetimeIndex,
    n_origins: int,
    max_horizon: int,
    start: pd.Timestamp,
    end: pd.Timestamp,
    required_future_end: pd.Timestamp | None = None,
) -> np.ndarray:
    positions = np.arange(len(dates))
    eligible = positions[
        (dates >= start)
        & (dates <= end)
        & (positions + max_horizon < len(dates))
    ]
    if required_future_end is not None:
        eligible = eligible[
            dates[eligible + max_horizon] <= required_future_end
        ]
    if len(eligible) < n_origins:
        raise ValueError(
            f"Only {len(eligible)} eligible origins; requested {n_origins}."
        )
    return eligible[np.linspace(0, len(eligible) - 1, n_origins, dtype=int)]


def _evaluate_split(
    split: str,
    changes: pd.DataFrame,
    levels: pd.DataFrame,
    origins: np.ndarray,
    candidates: tuple[Candidate, ...],
    target_name: str,
    max_horizon: int,
) -> list[dict[str, Any]]:
    target_index = YIELD_SERIES.index(target_name)
    rows: list[dict[str, Any]] = []
    model_candidates = candidates + (Candidate("Baseline", "Random walk"),)
    for origin_position in origins:
        origin_position = int(origin_position)
        origin_date = changes.index[origin_position]
        training = changes.iloc[: origin_position + 1].to_numpy(dtype=float)
        initial_level = float(levels.loc[origin_date, target_name])
        actual = future_levels(
            levels,
            changes.index,
            origin_position,
            target_name,
            max_horizon,
        )
        for candidate in model_candidates:
            diagnostics: dict[str, Any] = {}
            forecast_changes = _forecast(
                candidate, training, max_horizon, target_index, diagnostics
            )
            predicted_levels = initial_level + np.cumsum(
                forecast_changes[:, target_index]
            )
            for horizon in HORIZONS:
                error = float(predicted_levels[horizon - 1] - actual[horizon - 1])
                rows.append(
                    {
                        "split": split,
                        "family": candidate.family,
                        "model": candidate.name,
                        "origin": origin_date.strftime("%Y-%m-%d"),
                        "horizon_months": horizon,
                        "forecast": float(predicted_levels[horizon - 1]),
                        "actual": float(actual[horizon - 1]),
                        "error": error,
                        "fit_observations": len(training),
                        "optimizer": diagnostics.get("optimizer", "n/a"),
                        "optimizer_fallback": diagnostics.get(
                            "optimizer_fallback", False
                        ),
                        "fit_warning_count": diagnostics.get(
                            "fit_warning_count", 0
                        ),
                        "fit_warnings": diagnostics.get("fit_warnings", ""),
                    }
                )
    return rows


def score_candidates(forecasts: pd.DataFrame) -> pd.DataFrame:
    summary = (
        forecasts.assign(squared_error=lambda frame: frame["error"] ** 2)
        .groupby(["split", "family", "model", "horizon_months"], as_index=False)
        .agg(
            rmse=("squared_error", lambda values: float(np.sqrt(values.mean()))),
            mae=("error", lambda values: float(np.abs(values).mean())),
            n_origins=("origin", "nunique"),
            optimizer_fallbacks=("optimizer_fallback", "sum"),
            fit_warnings=("fit_warning_count", "sum"),
        )
    )
    baseline = (
        summary[summary["model"] == "Random walk"]
        .set_index(["split", "horizon_months"])["rmse"]
    )
    summary["relative_rmse"] = [
        float(row.rmse / baseline.loc[(row.split, row.horizon_months)])
        for row in summary.itertuples()
    ]
    return summary


def _write_report(
    path: Path,
    summary: pd.DataFrame,
    selected: dict[str, str],
    selection_cutoff: pd.Timestamp,
    test_start: pd.Timestamp,
) -> None:
    selection = summary[summary["split"] == "selection"]
    test = summary[summary["split"] == "test"]
    model_selection = (
        selection.groupby(["family", "model"], as_index=False)["relative_rmse"]
        .mean()
        .rename(columns={"relative_rmse": "selection_score"})
    )
    rows = [
        "# Generator tuning pilot: FRED-MD Treasury yields",
        "",
        "## Design",
        "",
        "- Data: the existing 2026-10 FRED-MD six-yield block "
        "`GS10`, `GS5`, `GS1`, `TB3MS`, `AAA`, `BAA`; the vintage prescribes "
        "first differences for all six.",
        f"- Configurations were selected using only expanding-window origins "
        f"through {selection_cutoff:%Y-%m}; the later test origins start at "
        f"{test_start:%Y-%m}.",
        "- The target is the level of `GS10`. At each origin, models are refit "
        "using only the observations then available; forecasts are evaluated "
        "at 1, 3, 6, and 12 months. This differs from the original fixed-parameter "
        "SBI experiment, but mirrors the information available at each origin.",
        "- Selection score is the mean across horizons of candidate RMSE divided "
        "by the random-walk RMSE on the same selection origins. Lower is better.",
        "- ARMA orders cover the paper's `p,q in {0,1,2,3}` support, excluding "
        "`(0,0)` as the paper replaces it with AR(1). The grid tests the "
        "published order support; it does not assert a universal order.",
        "- BVAR sensitivity uses the archived conjugate Minnesota fitter's "
        "single `prior_scale`; it is not the MACROCAST two-tightness prior. "
        "DFM sensitivity is a PCA factor-VAR fit using the live DFM equation, "
        "not a full Kalman/EM re-estimation. HH uses the paper's fixed DGP "
        "matrices with intercepts estimated on each fitting window, and "
        "forecasts the first component rather than its aggregate. RS-OU uses "
        "quantile-binned regimes and the paper's mean-reversion and transition "
        "prior ranges; it is a screening estimator, not a latent-state "
        "maximum-likelihood fit.",
        "",
        "## Settings selected before the test period",
    ]
    arma_fits = summary[
        (summary["family"] == "ARMA")
        & (summary["horizon_months"] == HORIZONS[0])
    ]
    fallback_count = int(arma_fits["optimizer_fallbacks"].sum())
    fallback_label = "fallback" if fallback_count == 1 else "fallbacks"
    rows.extend(
        [
            "",
            f"Across selection and test origins, ARMA fits required "
            f"{fallback_count} Nelder–Mead {fallback_label} after L-BFGS; "
            f"{int(arma_fits['fit_warnings'].sum())} optimizer/start warnings "
            "were recorded. Non-converged fits are retried, and the run fails "
            "if the retry also fails.",
            "",
            "| Family | Selected setting | Selection relative RMSE | Test relative RMSE |",
            "|---|---|---:|---:|",
        ]
    )
    for family, model in selected.items():
        select_score = float(
            model_selection.loc[
                (model_selection["family"] == family)
                & (model_selection["model"] == model),
                "selection_score",
            ].iloc[0]
        )
        test_score = float(
            test.loc[
                (test["family"] == family) & (test["model"] == model),
                "relative_rmse",
            ].mean()
        )
        rows.append(
            f"| {family} | {model} | {select_score:.3f} | {test_score:.3f} |"
        )
    rows.extend(
        [
            "",
            "## Held-out level RMSE",
            "",
            "| Family | Setting selected on pre-test data | Horizon | RMSE (percentage points) |",
            "|---|---|---:|---:|",
        ]
    )
    for family, model in selected.items():
        chosen = test[(test["family"] == family) & (test["model"] == model)]
        for row in chosen.itertuples():
            rows.append(
                f"| {family} | {model} | {row.horizon_months} | {row.rmse:.4f} |"
            )
    baseline_test = test[test["model"] == "Random walk"]
    for row in baseline_test.itertuples():
        rows.append(
            f"| Baseline | Random walk | {row.horizon_months} | {row.rmse:.4f} |"
        )
    rows.extend(
        [
            "",
            "## Interpretation",
            "",
            "Treat the selected settings as candidates for this yield block, not "
            "as universal macroeconomic defaults. The single 10-year-yield "
            "target, revised 2026-10 vintage, overlapping horizons, and 16 test "
            "origins limit statistical power. The selection split prevents "
            "choosing a setting from the test results; differences should still "
            "be checked across additional vintages and broader FRED-MD series.",
            "",
            "This pilot evaluates forecasting utility rather than the full "
            "synthetic-panel distribution. RS-OU and HH results are screening "
            "evidence only: their shock-scale, regime-duration distribution, "
            "aggregate weights, and break behavior need separate panel-level "
            "moment validation before the settings are selected for corpus "
            "generation.",
            "",
            "## Source and reuse",
            "",
            "This extends the data loader and rolling forecast design in "
            "`macrocal.experiment`. Run with "
            "`python -m macrocal.tune_generators`; detailed per-origin values "
            "are in `generator_tuning_forecasts.csv` and per-candidate scores "
            "are in `generator_tuning_summary.csv`.",
        ]
    )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def run_tuning(args: argparse.Namespace) -> dict[str, object]:
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    levels = load_fredmd_levels(args.data)
    changes = load_fredmd_yields(args.data)
    common = changes.index.intersection(levels.index)
    changes, levels = changes.loc[common], levels.loc[common]

    calibration_cutoff = pd.Timestamp(args.calibration_end)
    selection_origins = _select_origins(
        changes.index,
        args.n_selection_origins,
        max(HORIZONS),
        pd.Timestamp(args.selection_start),
        calibration_cutoff,
        required_future_end=calibration_cutoff,
    )
    test_origins = _select_origins(
        changes.index,
        args.n_test_origins,
        max(HORIZONS),
        calibration_cutoff + pd.offsets.MonthBegin(1),
        changes.index[-1],
    )
    candidates = candidate_grid()
    forecasts = pd.DataFrame(
        _evaluate_split(
            "selection",
            changes,
            levels,
            selection_origins,
            candidates,
            "GS10",
            max(HORIZONS),
        )
        + _evaluate_split(
            "test",
            changes,
            levels,
            test_origins,
            candidates,
            "GS10",
            max(HORIZONS),
        )
    )
    summary = score_candidates(forecasts)
    selection_scores = (
        summary[summary["split"] == "selection"]
        .groupby(["family", "model"], as_index=False)["relative_rmse"]
        .mean()
    )
    selected: dict[str, str] = {}
    for family in ("ARMA", "VAR", "BVAR", "DFM", "HH", "RSOU"):
        family_scores = selection_scores[selection_scores["family"] == family]
        winner = family_scores.loc[family_scores["relative_rmse"].idxmin()]
        selected[family] = str(winner["model"])
    summary["selected_on_selection"] = [
        selected.get(family) == model
        for family, model in zip(summary["family"], summary["model"], strict=True)
    ]
    forecasts.to_csv(output / "generator_tuning_forecasts.csv", index=False)
    summary.to_csv(output / "generator_tuning_summary.csv", index=False)
    _write_report(
        output / "generator_tuning_report.md",
        summary,
        selected,
        calibration_cutoff,
        changes.index[int(test_origins[0])],
    )
    selected_test = summary[
        (summary["split"] == "test")
        & (
            summary["selected_on_selection"]
            | (summary["model"] == "Random walk")
        )
    ]
    pivot = selected_test.pivot(
        index="horizon_months", columns="model", values="rmse"
    )
    axis = pivot.plot(marker="o", figsize=(10, 5))
    axis.set_xlabel("Forecast horizon (months)")
    axis.set_ylabel("GS10 level RMSE (percentage points)")
    axis.set_title("Held-out FRED-MD generator-order tuning")
    axis.grid(alpha=0.25)
    axis.figure.tight_layout()
    axis.figure.savefig(output / "generator_tuning_rmse.png", dpi=160)
    plt.close(axis.figure)
    return {
        "selected": selected,
        "summary": summary,
        "forecasts": forecasts,
        "test_origins": len(test_origins),
        "selection_origins": len(selection_origins),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_VINTAGE)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results",
    )
    parser.add_argument("--calibration-end", default="2015-12-01")
    parser.add_argument("--selection-start", default="1990-01-01")
    parser.add_argument("--n-selection-origins", type=int, default=12)
    parser.add_argument("--n-test-origins", type=int, default=16)
    return parser


def main() -> None:
    result = run_tuning(_parser().parse_args())
    print("Selected settings by family:")
    for family, model in result["selected"].items():
        print(f"  {family}: {model}")
    print(
        f"Scored {len(result['forecasts'])} origin/horizon rows across "
        f"{result['selection_origins']} selection and "
        f"{result['test_origins']} test origins."
    )


if __name__ == "__main__":
    main()
