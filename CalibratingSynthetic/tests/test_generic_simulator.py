"""Tests for the backward-compatible `simulator=` hooks and the full FRED-MD loader."""

import numpy as np
import pandas as pd
import pytest

from macrocal.data import (
    DEFAULT_VINTAGE,
    load_fredmd_transformed,
    load_fredmd_yields,
)
from macrocal.sbi_calibration import build_simulation_bank, fit_npe_maf
from macrocal.structural import calibrate_mdi, sobol_parameters
from macrocal.var import ParameterSpace

TWO_KNOB_SPACE = ParameterSpace(low=np.array([0.5, 0.2]), high=np.array([1.5, 0.9]))


def laplace_var_simulator(theta, n_steps, seed):
    """A 3-variable VAR(1) with Laplace shocks; theta = (shock scale, persistence)."""
    rng = np.random.default_rng(seed)
    scale, persistence = theta
    mixing = np.array([[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.2, 0.4, 1.0]])
    shocks = rng.laplace(size=(n_steps + 50, 3)) @ mixing.T * scale
    panel = np.zeros_like(shocks)
    for t in range(1, len(panel)):
        panel[t] = persistence * panel[t - 1] + shocks[t]
    return panel[50:]


@pytest.fixture
def observed_panel():
    return laplace_var_simulator(np.array([1.0, 0.5]), 400, seed=7)


def test_sobol_parameters_uses_space_dimension():
    draws = sobol_parameters(TWO_KNOB_SPACE, n_configs=8, seed=1)
    assert draws.shape == (8, 2)
    assert np.all(draws >= TWO_KNOB_SPACE.low) and np.all(draws <= TWO_KNOB_SPACE.high)


def test_calibrate_mdi_accepts_a_simulator_without_a_model(observed_panel):
    result = calibrate_mdi(
        observed_panel, None, TWO_KNOB_SPACE,
        n_configs=4, runs_per_config=3, mcs_bootstrap_samples=50,
        seed=3, simulator=laplace_var_simulator,
    )
    assert result.parameters.shape == (4, 2)
    assert result.losses.shape == (4, 3)
    assert len(result.mcs.survivors) >= 1


def test_calibrate_mdi_needs_a_model_or_a_simulator(observed_panel):
    with pytest.raises(ValueError, match="simulator"):
        calibrate_mdi(observed_panel, None, TWO_KNOB_SPACE, n_configs=4, runs_per_config=3)


def test_build_simulation_bank_accepts_a_simulator(observed_panel):
    bank = build_simulation_bank(
        observed_panel, None, TWO_KNOB_SPACE, n_simulations=12,
        seed=4, simulator=laplace_var_simulator,
    )
    assert bank.parameters.shape == (12, 2)
    assert bank.summaries.shape[0] == 12
    assert bank.observed_summary.shape == (bank.summaries.shape[1],)


class RunawayLoop(Exception):
    """Raised by the test simulator when the bank keeps retrying past its budget."""


def test_build_simulation_bank_stops_after_max_attempts(observed_panel):
    n_simulations = 5
    calls = {"count": 0}

    def always_fails(theta, n_steps, seed):
        calls["count"] += 1
        if calls["count"] > 3 * n_simulations + 5:
            raise RunawayLoop("bank kept retrying past max_attempts")
        raise ValueError("invalid draw")

    with pytest.raises(RuntimeError, match="prior simulations"):
        build_simulation_bank(
            observed_panel, None, TWO_KNOB_SPACE,
            n_simulations=n_simulations, simulator=always_fails,
        )
    assert calls["count"] == 3 * n_simulations


def test_build_simulation_bank_needs_a_model_or_a_simulator(observed_panel):
    with pytest.raises(ValueError, match="simulator"):
        build_simulation_bank(observed_panel, None, TWO_KNOB_SPACE, n_simulations=5)


def test_fit_npe_maf_works_for_any_space_dimension(observed_panel):
    pytest.importorskip("sbi")
    bank = build_simulation_bank(
        observed_panel, None, TWO_KNOB_SPACE, n_simulations=60,
        seed=5, simulator=laplace_var_simulator,
    )
    fit = fit_npe_maf(
        bank, TWO_KNOB_SPACE, n_samples=20, max_epochs=3,
        sbc_validation_pairs=3, sbc_posterior_samples=20, seed=6,
    )
    assert fit.samples.shape == (20, 2)
    assert fit.sbc_coverage_90.shape == (2,)


@pytest.fixture
def toy_vintage(tmp_path):
    """A 6-row FRED-MD-style file with one column per transform code 1-7."""
    levels = {
        "c1": [1.0, 2.0, 4.0, 7.0, 11.0, 16.0],
        "c2": [1.0, 2.0, 4.0, 7.0, 11.0, 16.0],
        "c3": [1.0, 2.0, 4.0, 7.0, 11.0, 16.0],
        "c4": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0],
        "c5": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0],
        "c6": [1.0, 2.0, 6.0, 24.0, 120.0, 720.0],
        "c7": [1.0, 2.0, 6.0, 24.0, 120.0, 720.0],
    }
    dates = ["1/1/2000", "2/1/2000", "3/1/2000", "4/1/2000", "5/1/2000", "6/1/2000"]
    lines = ["sasdate," + ",".join(levels), "Transform:,1,2,3,4,5,6,7"]
    for row, date in enumerate(dates):
        lines.append(date + "," + ",".join(str(levels[name][row]) for name in levels))
    path = tmp_path / "toy.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path, {name: pd.Series(values) for name, values in levels.items()}


def test_load_fredmd_transformed_applies_every_code(toy_vintage):
    path, raw = toy_vintage
    frame = load_fredmd_transformed(path)
    expected = {
        "c1": raw["c1"],
        "c2": raw["c2"].diff(),
        "c3": raw["c3"].diff().diff(),
        "c4": np.log(raw["c4"]),
        "c5": np.log(raw["c5"]).diff(),
        "c6": np.log(raw["c6"]).diff().diff(),
        "c7": (raw["c7"] / raw["c7"].shift(1) - 1.0).diff(),
    }
    assert list(frame.columns) == list(expected)
    assert isinstance(frame.index, pd.DatetimeIndex)
    for name, values in expected.items():
        np.testing.assert_allclose(frame[name].to_numpy(), values.to_numpy(), equal_nan=True)


def test_load_fredmd_transformed_selects_series_and_rejects_unknown(toy_vintage):
    path, _ = toy_vintage
    assert list(load_fredmd_transformed(path, series=("c5", "c2")).columns) == ["c5", "c2"]
    with pytest.raises(ValueError, match="missing"):
        load_fredmd_transformed(path, series=("nope",))


def test_load_fredmd_transformed_matches_yield_loader_on_real_vintage():
    yields = load_fredmd_yields()
    transformed = load_fredmd_transformed(DEFAULT_VINTAGE, series=tuple(yields.columns))
    aligned = transformed.loc[yields.index]
    np.testing.assert_allclose(aligned.to_numpy(), yields.to_numpy())
