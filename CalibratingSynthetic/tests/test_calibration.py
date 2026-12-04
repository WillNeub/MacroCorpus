import numpy as np
import pytest

from macrocal.data import (
    DEFAULT_VINTAGE,
    YIELD_SERIES,
    load_fredmd_levels,
    load_fredmd_yields,
)
from macrocal.structural import (
    align_impact,
    mdi_score,
    model_confidence_set,
)
from macrocal.var import (
    ParameterSpace,
    fit_var,
    forecast_mean,
    simulate_panel,
)


@pytest.fixture
def non_gaussian_panel():
    rng = np.random.default_rng(42)
    transition = np.array(
        [
            [0.45, 0.08, 0.00],
            [0.03, 0.35, 0.07],
            [0.00, 0.06, 0.25],
        ]
    )
    panel = np.zeros((360, 3))
    for time in range(1, len(panel)):
        panel[time] = (
            transition @ panel[time - 1]
            + rng.standard_t(df=5, size=3) * 0.5
        )
    return panel


def test_fredmd_yields_follow_code_two_first_differences():
    levels = load_fredmd_levels(DEFAULT_VINTAGE)
    differences = load_fredmd_yields(DEFAULT_VINTAGE)

    assert tuple(differences.columns) == YIELD_SERIES
    assert differences.index.equals(levels.index[1:])
    np.testing.assert_allclose(
        differences.to_numpy(),
        np.diff(levels.to_numpy(), axis=0),
        rtol=0,
        atol=1e-12,
    )
    assert np.isfinite(differences.to_numpy()).all()


def test_mdi_is_invariant_to_ica_sign_and_order():
    reference = np.array(
        [[1.0, 0.2, 0.1], [0.1, 1.2, 0.3], [0.2, 0.1, 0.9]]
    )
    permutation = [2, 0, 1]
    signs = np.array([-1.0, 1.0, -1.0])
    candidate = reference[:, permutation] * signs

    aligned = align_impact(reference, candidate)
    np.testing.assert_allclose(aligned, reference, atol=1e-12)
    assert mdi_score(reference, candidate) == pytest.approx(0.0, abs=1e-12)


def test_mcs_eliminates_clearly_worse_configuration():
    rng = np.random.default_rng(12)
    losses = np.vstack(
        [
            rng.normal(0.20, 0.02, 100),
            rng.normal(0.21, 0.02, 100),
            rng.normal(0.80, 0.02, 100),
        ]
    )

    result = model_confidence_set(
        losses, alpha=0.1, bootstrap_samples=200, seed=3
    )

    assert 2 not in result.survivors
    assert set(result.survivors).issubset({0, 1})
    assert result.eliminated[0]["configuration"] == 2


def test_var_simulator_and_forecast_are_finite_and_reproducible(
    non_gaussian_panel,
):
    model = fit_var(non_gaussian_panel, lags=2)
    space = ParameterSpace.for_model(model)
    theta = (space.low + space.high) / 2
    simulated = simulate_panel(model, theta, n_steps=120, seed=9)
    repeated = simulate_panel(model, theta, n_steps=120, seed=9)
    forecast = forecast_mean(model, non_gaussian_panel[-2:], horizon=6)

    assert simulated.shape == (120, 3)
    assert np.isfinite(simulated).all()
    np.testing.assert_array_equal(simulated, repeated)
    assert forecast.shape == (6, 3)
    assert np.isfinite(forecast).all()


def test_invalid_var_input_is_rejected():
    with pytest.raises(ValueError, match="finite"):
        fit_var(
            np.array(
                [
                    [0.0, np.nan],
                    [1.0, 2.0],
                    [3.0, 4.0],
                    [5.0, 6.0],
                    [7.0, 8.0],
                    [9.0, 10.0],
                ]
            ),
            lags=1,
        )
