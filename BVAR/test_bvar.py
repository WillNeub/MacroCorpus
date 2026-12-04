"""Tests for bvar.py and bvar_sv.py (caller-supplied parameters, rs-ou format)."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from bvar import BVARParams, bvar_kernel, simulate_bvar
from bvar_sv import BVARSVParams, simulate_bvar_sv

INTERCEPT = np.array([0.1, -0.1])
A1 = np.array([[0.5, 0.1], [0.0, 0.3]])  # y_t = c + A1 y_{t-1} + u_t (standardized scale)


def make_params(mean=(1.0, 2.0), scale=(2.0, 0.5)):
    # coefficients rows: [intercept, lag-1 block]; regressors @ coefficients, so the lag block is A1.T
    coefficients = np.vstack([INTERCEPT, A1.T])
    return BVARParams(
        coefficients=coefficients,
        covariance=[[1.0, 0.2], [0.2, 0.5]],
        mean=mean,
        scale=scale,
    )


@pytest.fixture
def params():
    return make_params()


# ---------------------------------------------------------------------------
# Params
# ---------------------------------------------------------------------------

def test_params_derive_dimensions(params):
    assert params.n_variables == 2
    assert params.lags == 1


def test_params_are_frozen(params):
    with pytest.raises(FrozenInstanceError):
        params.mean = np.zeros(2)


@pytest.mark.parametrize("change", [
    dict(coefficients=np.zeros((4, 2))),              # 4 rows is not 1 + lags * 2
    dict(coefficients=np.zeros(3)),                   # not 2-D
    dict(covariance=[[1.0, 0.5], [0.0, 1.0]]),        # not symmetric
    dict(covariance=[[1.0, 2.0], [2.0, 1.0]]),        # not positive definite
    dict(covariance=np.eye(3)),                       # wrong shape
    dict(mean=[0.0, 0.0, 0.0]),                       # wrong shape
    dict(scale=[1.0, 0.0]),                           # scale must be > 0
])
def test_invalid_params_raise(change):
    base = dict(coefficients=np.vstack([INTERCEPT, A1.T]), covariance=np.eye(2),
                mean=[0.0, 0.0], scale=[1.0, 1.0])
    base.update(change)
    with pytest.raises(ValueError):
        BVARParams(**base)


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def test_simulate_returns_panel(params):
    panel = simulate_bvar(params, 80, 20, np.random.default_rng(0))
    assert isinstance(panel, np.ndarray)
    assert panel.shape == (80, 2)
    assert np.all(np.isfinite(panel))


def test_same_seed_reproducible(params):
    a = simulate_bvar(params, 50, 10, np.random.default_rng(7))
    b = simulate_bvar(params, 50, 10, np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)


def test_different_seeds_differ(params):
    a = simulate_bvar(params, 50, 10, np.random.default_rng(1))
    b = simulate_bvar(params, 50, 10, np.random.default_rng(2))
    assert not np.allclose(a, b)


def test_burn_in_drops_leading_steps(params):
    with_burn = simulate_bvar(params, 40, 25, np.random.default_rng(3))
    without = simulate_bvar(params, 65, 0, np.random.default_rng(3))
    np.testing.assert_array_equal(with_burn, without[25:])


def test_output_is_rescaled_by_mean_and_scale():
    standard = simulate_bvar(make_params((0.0, 0.0), (1.0, 1.0)), 30, 5, np.random.default_rng(4))
    scaled = simulate_bvar(make_params((1.0, 2.0), (2.0, 0.5)), 30, 5, np.random.default_rng(4))
    np.testing.assert_allclose(scaled, standard * [2.0, 0.5] + [1.0, 2.0])


def test_long_run_mean_matches_var_theory():
    params = make_params((0.0, 0.0), (1.0, 1.0))
    panel = simulate_bvar(params, 20000, 200, np.random.default_rng(5))
    expected = np.linalg.solve(np.eye(2) - A1, INTERCEPT)
    np.testing.assert_allclose(panel.mean(axis=0), expected, atol=0.05)


def test_kernel_follows_var_recursion():
    coefficients = np.vstack([INTERCEPT, A1.T])
    innovations = np.zeros((5, 2))
    innovations[0] = [1.0, -1.0]
    path = bvar_kernel(coefficients, 1, innovations)
    np.testing.assert_allclose(path[0], INTERCEPT + innovations[0])
    for t in range(1, 5):
        np.testing.assert_allclose(path[t], INTERCEPT + A1 @ path[t - 1])


@pytest.mark.parametrize("n_steps, burn_in", [(0, 10), (10, -1)])
def test_invalid_lengths_raise(params, n_steps, burn_in):
    with pytest.raises(ValueError):
        simulate_bvar(params, n_steps, burn_in, np.random.default_rng(0))


# ---------------------------------------------------------------------------
# BVAR-SV
# ---------------------------------------------------------------------------

def test_sv_simulate_returns_panel(params):
    sv = BVARSVParams(bvar=params, sv_persistence=0.9, sv_vol_of_vol=0.5)
    panel = simulate_bvar_sv(sv, 80, 20, np.random.default_rng(0))
    assert panel.shape == (80, 2)
    assert np.all(np.isfinite(panel))


def test_sv_differs_from_constant_volatility(params):
    sv = BVARSVParams(bvar=params, sv_persistence=0.9, sv_vol_of_vol=0.8)
    a = simulate_bvar(params, 60, 10, np.random.default_rng(6))
    b = simulate_bvar_sv(sv, 60, 10, np.random.default_rng(6))
    assert not np.allclose(a, b)


def test_sv_innovations_have_fat_tails():
    sv = BVARSVParams(bvar=make_params((0.0, 0.0), (1.0, 1.0)), sv_persistence=0.95,
                      sv_vol_of_vol=0.4)
    panel = simulate_bvar_sv(sv, 20000, 200, np.random.default_rng(8))
    resid = panel[1:] - (INTERCEPT + panel[:-1] @ A1.T)
    x = resid[:, 0] - resid[:, 0].mean()
    assert np.mean(x**4) / np.mean(x**2) ** 2 > 3.5


@pytest.mark.parametrize("persistence, vol", [(1.0, 0.2), (-1.0, 0.2), (0.9, 0.0), (0.9, -0.1),
                                              (np.nan, 0.2), (0.9, np.nan)])
def test_sv_invalid_params_raise(params, persistence, vol):
    with pytest.raises(ValueError):
        BVARSVParams(bvar=params, sv_persistence=persistence, sv_vol_of_vol=vol)
