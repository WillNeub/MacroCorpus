import numpy as np
import pandas as pd
import pytest

from macrocal.forecast import future_levels
from macrocal.tune_generators import (
    ARMA_ORDER_GRID,
    Candidate,
    _forecast,
    _forecast_arma,
    candidate_grid,
    score_candidates,
)


def test_future_levels_starts_after_the_difference_origin():
    dates = pd.date_range("2020-01-01", periods=5, freq="MS")
    levels = pd.DataFrame({"GS10": [1.0, 2.0, 4.0, 7.0, 11.0]}, index=dates)
    changes_dates = dates[1:]

    result = future_levels(levels, changes_dates, 1, "GS10", 2)

    np.testing.assert_array_equal(result, [7.0, 11.0])


def test_future_levels_rejects_missing_horizon():
    dates = pd.date_range("2020-01-01", periods=3, freq="MS")
    levels = pd.DataFrame({"GS10": [1.0, 2.0, 3.0]}, index=dates)

    with pytest.raises(ValueError, match="requested horizon"):
        future_levels(levels, dates[1:], 1, "GS10", 2)


def test_order_grid_covers_paper_support_and_excludes_duplicate_white_noise():
    assert len(ARMA_ORDER_GRID) == 15
    assert all(0 <= p <= 3 and 0 <= q <= 3 for p, q in ARMA_ORDER_GRID)
    assert (0, 0) not in ARMA_ORDER_GRID


@pytest.mark.parametrize(
    "candidate",
    [
        Candidate("ARMA", "ARMA(2,1)", (2, 1)),
        Candidate("VAR", "VAR(2)", (2,)),
        Candidate("BVAR", "BVAR(lags=2, prior_scale=0.10)", (2, 0.1)),
        Candidate("DFM", "DFM(k=2, p=2)", (2, 2)),
        Candidate("HH", "HH(DGP4)", (4,)),
        Candidate("RSOU", "RSOU(K=2, theta=0.5)", (2, 0.5, 30.0)),
    ],
)
def test_candidate_forecasts_are_finite(candidate):
    rng = np.random.default_rng(42)
    innovations = rng.standard_normal((180, 6))
    panel = np.zeros_like(innovations)
    for time in range(1, len(panel)):
        panel[time] = 0.3 * panel[time - 1] + innovations[time]

    result = _forecast(candidate, panel, horizon=4, target_index=0)

    assert result.shape == (4, 6)
    assert np.isfinite(result).all()


def test_candidate_grid_contains_documented_families():
    families = {candidate.family for candidate in candidate_grid()}

    assert families == {"ARMA", "VAR", "BVAR", "DFM", "HH", "RSOU"}


def test_arma_retries_nonconverged_fit_and_records_optimizer(monkeypatch):
    class FitResult:
        def __init__(self, converged):
            self.mle_retvals = {"converged": converged}

        def forecast(self, horizon):
            return np.zeros(horizon)

    class FakeARIMA:
        def __init__(self, *args, **kwargs):
            self.methods = []

        def fit(self, method_kwargs):
            method = method_kwargs.get("method", "lbfgs")
            self.methods.append(method)
            return FitResult(converged=(method == "nm"))

    monkeypatch.setattr("macrocal.tune_generators.ARIMA", FakeARIMA)
    diagnostics = {}

    result = _forecast_arma(
        np.random.default_rng(42).standard_normal((30, 2)),
        p=3,
        q=3,
        horizon=2,
        target_index=0,
        diagnostics=diagnostics,
    )

    assert result.shape == (2, 2)
    assert diagnostics == {
        "optimizer": "nelder-mead",
        "optimizer_fallback": True,
        "fit_warning_count": 0,
        "fit_warnings": "",
        "converged": True,
    }


def test_score_candidates_normalizes_to_random_walk():
    forecasts = pd.DataFrame(
        [
            {"split": "selection", "family": "Baseline", "model": "Random walk",
             "horizon_months": 1, "origin": "a", "error": 2.0,
             "optimizer_fallback": False, "fit_warning_count": 0},
            {"split": "selection", "family": "VAR", "model": "VAR(1)",
             "horizon_months": 1, "origin": "a", "error": 1.0,
             "optimizer_fallback": False, "fit_warning_count": 0},
        ]
    )

    result = score_candidates(forecasts)

    relative = result.set_index("model")["relative_rmse"]
    assert relative["Random walk"] == pytest.approx(1.0)
    assert relative["VAR(1)"] == pytest.approx(0.5)
