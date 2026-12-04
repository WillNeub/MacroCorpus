"""Tests for dfm.py, dfmsv.py and dfmgarch.py (caller-supplied parameters, rs-ou format)."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from dfm import DFMParams, dfm_kernel, simulate_dfm, split_covariance
from dfmgarch import DFMGARCHParams, simulate_dfm_garch
from dfmsv import DFMSVParams, simulate_dfm_sv

A = np.array([
    [[0.5, 0.1], [0.0, 0.4]],   # lag 1
    [[0.1, 0.0], [0.0, 0.1]],   # lag 2
])
COV = np.array([[1.0, 0.3], [0.3, 1.0]])
B = np.array([
    [1.0, 0.5, -0.3, 0.8],
    [0.0, 1.0, 0.7, -0.2],
])  # (k=2 factors, N=4 series)


@pytest.fixture
def params():
    return DFMParams(B=B, resid_std=[0.5, 0.4, 0.3, 0.2], factor_coefs=A, factor_cov=COV)


# ---------------------------------------------------------------------------
# Params
# ---------------------------------------------------------------------------

def test_params_derive_dimensions(params):
    assert (params.k, params.n_series, params.p) == (2, 4, 2)
    assert params.shock_scale == 1.0 and params.resid_scale == 1.0


def test_params_are_frozen(params):
    with pytest.raises(FrozenInstanceError):
        params.shock_scale = 2.0


@pytest.mark.parametrize("change", [
    dict(B=np.ones(4)),                               # not 2-D
    dict(resid_std=[0.5, 0.4, 0.3]),                  # wrong length
    dict(resid_std=[0.5, 0.4, 0.3, -0.1]),            # negative
    dict(factor_coefs=np.zeros((2, 3, 3))),           # does not match k = 2
    dict(factor_coefs=np.zeros((0, 2, 2))),           # needs at least one lag
    dict(factor_cov=[[1.0, 0.3], [0.0, 1.0]]),        # not symmetric
    dict(factor_cov=np.eye(3)),                       # wrong shape
    dict(shock_scale=-1.0),
    dict(resid_scale=-1.0),
    dict(shock_scale=np.nan),
    dict(resid_std=[0.5, 0.4, 0.3, np.nan]),
    dict(B=np.full((2, 4), np.inf)),
    dict(factor_coefs=np.full((2, 2, 2), np.nan)),
    dict(factor_cov=np.full((2, 2), np.nan)),
])
def test_invalid_params_raise(change):
    base = dict(B=B, resid_std=[0.5, 0.4, 0.3, 0.2], factor_coefs=A, factor_cov=COV)
    base.update(change)
    with pytest.raises(ValueError):
        DFMParams(**base)


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def test_simulate_returns_panel(params):
    panel = simulate_dfm(params, 120, 30, np.random.default_rng(0))
    assert isinstance(panel, np.ndarray)
    assert panel.shape == (120, 4)
    assert np.all(np.isfinite(panel))


def test_same_seed_reproducible(params):
    a = simulate_dfm(params, 50, 10, np.random.default_rng(7))
    b = simulate_dfm(params, 50, 10, np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)


def test_different_seeds_differ(params):
    a = simulate_dfm(params, 50, 10, np.random.default_rng(1))
    b = simulate_dfm(params, 50, 10, np.random.default_rng(2))
    assert not np.allclose(a, b)


def test_no_idiosyncratic_noise_lies_in_factor_span(params):
    panel = simulate_dfm(replace(params, resid_scale=0.0), 100, 20, np.random.default_rng(3))
    assert np.linalg.matrix_rank(panel) == 2


def test_no_factor_shocks_leaves_only_noise(params):
    panel = simulate_dfm(replace(params, shock_scale=0.0), 20000, 20, np.random.default_rng(4))
    np.testing.assert_allclose(panel.std(axis=0), params.resid_std, rtol=0.03)


def test_single_factor():
    params = DFMParams(B=[[1.0, -0.5, 0.3]], resid_std=[0.1, 0.1, 0.1],
                       factor_coefs=[[[0.6]], [[0.2]]], factor_cov=[[0.5]])
    panel = simulate_dfm(params, 60, 10, np.random.default_rng(5))
    assert panel.shape == (60, 3)
    assert np.all(np.isfinite(panel))


def test_kernel_follows_var_recursion():
    u = np.zeros((6, 2))
    u[0] = [1.0, -1.0]
    f = dfm_kernel(A, u)
    np.testing.assert_allclose(f[0], u[0])
    np.testing.assert_allclose(f[1], A[0] @ f[0])
    for t in range(2, 6):
        np.testing.assert_allclose(f[t], A[0] @ f[t - 1] + A[1] @ f[t - 2])


def test_split_covariance_recovers_correlation():
    base_var, L = split_covariance(np.array([[4.0, 1.2], [1.2, 1.0]]))
    np.testing.assert_allclose(base_var, [4.0, 1.0])
    np.testing.assert_allclose(L @ L.T, [[1.0, 0.6], [0.6, 1.0]])


@pytest.mark.parametrize("n_steps, burn_in", [(0, 10), (10, -1)])
def test_invalid_lengths_raise(params, n_steps, burn_in):
    with pytest.raises(ValueError):
        simulate_dfm(params, n_steps, burn_in, np.random.default_rng(0))


# ---------------------------------------------------------------------------
# DFM-SV and DFM-GARCH
# ---------------------------------------------------------------------------

def test_sv_simulate_returns_panel_and_differs(params):
    sv = DFMSVParams(dfm=params, sv_persistence=0.95, sv_vol_of_vol=0.5)
    a = simulate_dfm(params, 60, 10, np.random.default_rng(6))
    b = simulate_dfm_sv(sv, 60, 10, np.random.default_rng(6))
    assert b.shape == (60, 4) and np.all(np.isfinite(b))
    assert not np.allclose(a, b)


def test_garch_simulate_returns_panel_and_differs(params):
    garch = DFMGARCHParams(dfm=params, garch_alpha=0.2, garch_beta=0.7)
    a = simulate_dfm(params, 60, 10, np.random.default_rng(6))
    b = simulate_dfm_garch(garch, 60, 10, np.random.default_rng(6))
    assert b.shape == (60, 4) and np.all(np.isfinite(b))
    assert not np.allclose(a, b)


@pytest.mark.parametrize("persistence, vol", [(1.0, 0.2), (-1.0, 0.2), (0.9, 0.0),
                                              (np.nan, 0.2), (0.9, np.nan)])
def test_sv_invalid_params_raise(params, persistence, vol):
    with pytest.raises(ValueError):
        DFMSVParams(dfm=params, sv_persistence=persistence, sv_vol_of_vol=vol)


@pytest.mark.parametrize("alpha, beta", [(-0.1, 0.8), (0.1, -0.1), (0.5, 0.5), (0.3, 0.8),
                                         (np.nan, 0.8), (0.1, np.nan)])
def test_garch_invalid_params_raise(params, alpha, beta):
    with pytest.raises(ValueError):
        DFMGARCHParams(dfm=params, garch_alpha=alpha, garch_beta=beta)
