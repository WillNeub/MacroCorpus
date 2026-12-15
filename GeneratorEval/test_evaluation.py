"""Tests for evaluation.py: training windows, the VAR, the COVID mask and the scores."""

import numpy as np
import pandas as pd
import pytest

import evaluation as ev

# ---------------------------------------------------------------- windows

MONTHS = pd.date_range("1960-01-01", "2025-12-01", freq="MS")
PANEL = pd.DataFrame({"a": np.arange(len(MONTHS), dtype=float)}, index=MONTHS)


@pytest.mark.parametrize("name, start, months", [
    ("full", "1962-07-01", 642), ("10y", "2006-01-01", 120), ("5y", "2011-01-01", 60),
])
def test_window_covers_the_right_months_and_ends_in_2015(name, start, months):
    part = ev.window(PANEL, name)
    assert part.index[0] == pd.Timestamp(start)
    assert part.index[-1] == pd.Timestamp("2015-12-01")
    assert len(part) == months


def test_unknown_window_raises():
    with pytest.raises(ValueError, match="unknown window"):
        ev.window(PANEL, "3y")


def test_window_must_be_fully_covered():
    with pytest.raises(ValueError, match="does not cover"):
        ev.window(PANEL.loc["2008-01-01":], "10y")


# ---------------------------------------------------------------- the VAR

def simulate_var2(B, n, seed=0):
    rng = np.random.default_rng(seed)
    y = np.zeros((n + 100, B.shape[1]))
    for t in range(2, len(y)):
        y[t] = np.concatenate([[1.0], y[t - 1], y[t - 2]]) @ B + rng.standard_normal(B.shape[1])
    return y[100:]


B_TRUE = np.vstack([np.full((1, 4), 0.1), 0.4 * np.eye(4) + 0.05, -0.2 * np.eye(4)])


def test_ols_recovers_a_known_var2():
    B_hat = ev.ols(*ev.lagged(simulate_var2(B_TRUE, 5000)))
    assert np.abs(B_hat - B_TRUE).max() < 0.05


def test_forecast_matches_a_hand_computed_step():
    y = simulate_var2(B_TRUE, 50)
    one_step = ev.forecast(B_TRUE, y[-2:], [1])[1]
    assert np.allclose(one_step, np.concatenate([[1.0], y[-1], y[-2]]) @ B_TRUE)


def test_forecast_iterates_and_handles_a_batch_of_origins():
    y = simulate_var2(B_TRUE, 50)
    histories = np.stack([y[10:12], y[20:22]])
    out = ev.forecast(B_TRUE, histories, [1, 2])
    step1 = np.concatenate([[1.0], y[21], y[20]]) @ B_TRUE
    step2 = np.concatenate([[1.0], step1, y[21]]) @ B_TRUE
    assert out[1].shape == (2, 4)
    assert np.allclose(out[2][1], step2)


def test_pool_never_builds_lags_across_panels():
    y = simulate_var2(B_TRUE, 100)
    X, Y = ev.pool(np.stack([y[:50], y[50:]]))
    assert len(X) == 2 * (50 - ev.LAGS)
    assert np.allclose(X[48, 1:5], y[51])          # first row of panel 2 uses only panel 2


def test_augmented_with_no_synthetic_weight_is_the_real_ols():
    real, syn = simulate_var2(B_TRUE, 200, seed=1), simulate_var2(B_TRUE, 400, seed=2)
    X_real, Y_real = ev.lagged(real)
    X_syn, Y_syn = ev.lagged(syn)
    assert np.allclose(ev.augmented(X_real, Y_real, X_syn, Y_syn, 0.0), ev.ols(X_real, Y_real), atol=1e-10)


def test_augmented_weight_ratio_balances_real_and_synthetic_rows():
    real, syn = simulate_var2(B_TRUE, 200, seed=1), 3.0 + simulate_var2(B_TRUE, 2000, seed=2)
    X_real, Y_real = ev.lagged(real)
    X_syn, Y_syn = ev.lagged(syn)
    B_syn = ev.ols(X_syn, Y_syn)
    distance = [np.abs(ev.augmented(X_real, Y_real, X_syn, Y_syn, r) - B_syn).max() for r in (0.1, 1.0, 10.0, 100.0)]
    assert all(a > b for a, b in zip(distance, distance[1:]))   # more synthetic weight, closer to the synthetic fit


def test_mean_model_forecasts_the_window_mean_at_every_horizon():
    values = np.array([[1.0, 2.0], [3.0, 6.0], [5.0, 4.0]])
    B = ev.mean_model(values)
    out = ev.forecast(B, np.array([[9.0, 9.0], [-9.0, 9.0]]), [1, 6])
    assert np.allclose(out[1], [3.0, 4.0]) and np.allclose(out[6], [3.0, 4.0])


# ---------------------------------------------------------------- COVID mask

@pytest.mark.parametrize("origin, h, expected", [
    ("2019-12-01", 1, False),   # target 2020-01, inputs 2019-11..12
    ("2020-01-01", 1, True),    # target 2020-02
    ("2019-11-01", 3, True),    # target 2020-02
    ("2020-07-01", 1, True),    # inside
    ("2021-07-01", 1, True),    # input 2021-06 is still COVID
    ("2021-08-01", 1, False),   # inputs 2021-07..08, target 2021-09
    ("2022-03-01", 12, False),
])
def test_touches_covid_checks_the_target_and_the_inputs(origin, h, expected):
    origins = pd.DatetimeIndex([origin])
    assert ev.touches_covid(origins, h)[0] == expected


def test_touches_covid_is_vectorised_over_rows():
    origins = pd.DatetimeIndex(["2019-01-01", "2020-05-01", "2023-01-01"])
    assert list(ev.touches_covid(origins, np.array([1, 1, 12]))) == [False, True, False]


# ---------------------------------------------------------------- scores

def toy_forecasts():
    """Two models (real_ols, a corpus), one window, one group, 2 series, h=1, 4 origins."""
    origins = pd.date_range("2016-01-01", periods=4, freq="MS")
    rows = []
    for variant, error in (("real_ols", 1.0), ("syn", 0.5)):
        for series, scale in (("x", 1.0), ("y", 2.0)):
            for origin in origins:
                rows.append({"window": "full", "group": 1, "generator": "G" if variant == "syn" else "-",
                             "method": "m" if variant == "syn" else "-", "variant": variant, "series": series,
                             "origin": origin, "h": 1, "y_true": 0.0, "y_pred": error * scale})
    return pd.DataFrame(rows)


def test_relative_rmse_divides_by_the_real_ols_rmse():
    rel = ev.relative_rmse(toy_forecasts())
    syn = rel[rel["variant"] == "syn"].set_index("series")["rel"]
    assert np.allclose(syn.to_numpy(), [0.5, 0.5])
    assert np.allclose(rel[rel["variant"] == "real_ols"]["rel"], 1.0)


def test_scores_take_geometric_means_over_cells_then_groups():
    frame = toy_forecasts()
    frame.loc[(frame["variant"] == "syn") & (frame["series"] == "y"), "y_pred"] = 2.0 * 2.0   # rel 2 for y
    groups, overall = ev.scores(ev.relative_rmse(frame))
    syn = overall[overall["variant"] == "syn"]["score"].iloc[0]
    assert np.isclose(syn, np.sqrt(0.5 * 2.0))
    assert set(groups.columns) >= {"window", "group", "generator", "method", "variant", "score"}


def test_geomean():
    assert np.isclose(ev.geomean([1.0, 4.0]), 2.0)


# ---------------------------------------------------------------- Diebold-Mariano

def test_diebold_mariano_is_zero_for_identical_losses_and_large_for_a_clear_gap():
    rng = np.random.default_rng(0)
    statistic, p_value = ev.diebold_mariano(rng.standard_normal(200) * 1e-9, h=1)
    assert abs(statistic) < 3
    statistic, p_value = ev.diebold_mariano(1.0 + 0.1 * rng.standard_normal(200), h=1)
    assert statistic > 10 and p_value < 1e-6


def test_diebold_mariano_matches_a_hand_computation():
    d = np.array([0.5, -0.2, 0.3, 0.1, 0.4, -0.1, 0.2, 0.0])
    T, c = len(d), d - d.mean()
    variance = c @ c / T + 2 * (1 - 1 / 2) * (c[1:] @ c[:-1]) / T
    expected = d.mean() / np.sqrt(variance / T) * np.sqrt((T + 1 - 2 * 1 + 0) / T)
    statistic, _ = ev.diebold_mariano(d, h=1, lags=1)
    assert np.isclose(statistic, expected)


# ---------------------------------------------------------------- per-window standardization

def test_standardize_uses_only_the_window_statistics():
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"a": rng.normal(5.0, 2.0, len(MONTHS)), "b": rng.normal(-1.0, 0.5, len(MONTHS))}, index=MONTHS)
    z = ev.standardize(frame, "5y")
    inside = ev.window(z, "5y")
    assert np.allclose(inside.mean(), 0.0) and np.allclose(inside.std(), 1.0)
    later = frame.copy()
    later.loc["2016-01-01":] += 100.0                          # changing test data must not change the constants
    z_later = ev.standardize(later, "5y")
    assert np.allclose(ev.window(z_later, "5y"), inside)
    expected = (later.loc["2020-01-01"] - ev.window(frame, "5y").mean()) / ev.window(frame, "5y").std()
    assert np.allclose(z_later.loc["2020-01-01"], expected)   # test data mapped with the window's constants
