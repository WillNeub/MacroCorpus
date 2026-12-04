"""Tests for hh.py."""

import numpy as np
import pytest

import hh
from hh import HHParams, simulate_hh


@pytest.fixture
def params():
    return HHParams(
        G=[[-0.5, 0.0], [-0.1, -0.3]],
        mu=[0.2, -0.1],
        Sigma=np.eye(2),
        omega=[0.5, 0.5],
        y0=[0.0, 0.0],
    )


def test_simulate_returns_components_and_aggregate_tuple(params):
    out = simulate_hh(params, 100, 20, np.random.default_rng(0))
    assert isinstance(out, tuple) and len(out) == 2
    y, ya = out
    assert y.shape == (100, 2) and ya.shape == (100,)
    np.testing.assert_allclose(ya, y @ params.omega)


def test_break_still_supported():
    params = HHParams(
        G=[[-0.5, 0.0], [0.0, -0.5]], mu=[0.0, 0.0], Sigma=np.eye(2),
        omega=[0.5, 0.5], y0=[0.0, 0.0],
        break_at=50, mu_after=[5.0, 5.0], Sigma_after=np.eye(2),
    )
    y, ya = simulate_hh(params, 400, 20, np.random.default_rng(1))
    assert ya[:50].mean() < 2.0 < ya[200:].mean()


def test_path_dataclass_removed():
    assert not hasattr(hh, "HHPath")
    assert "HHPath" not in hh.__all__
