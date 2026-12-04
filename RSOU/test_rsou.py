"""Tests for rs-ou.py (loaded by path because the file name contains a hyphen)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location("rs_ou", Path(__file__).with_name("rs-ou.py"))
rs_ou = importlib.util.module_from_spec(_spec)
sys.modules["rs_ou"] = rs_ou  # dataclasses look the module up by name while the file executes
_spec.loader.exec_module(rs_ou)


@pytest.fixture
def params():
    return rs_ou.RSOUParams(
        mu=[0.0, 2.0],
        theta=[0.5, 1.5],
        sigma=[0.3, 1.0],
        P=[[0.95, 0.05], [0.10, 0.90]],
        dt=1.0,
        pi0=[0.5, 0.5],
        x0=0.0,
    )


def test_simulate_returns_series_and_regimes_tuple(params):
    out = rs_ou.simulate_rsou(params, 120, 30, np.random.default_rng(0))
    assert isinstance(out, tuple) and len(out) == 2
    x, regimes = out
    assert x.shape == (120,) and regimes.shape == (120,)
    assert np.all(np.isfinite(x))
    assert set(np.unique(regimes)) <= {0, 1}


def test_same_seed_reproducible(params):
    x1, r1 = rs_ou.simulate_rsou(params, 80, 10, np.random.default_rng(5))
    x2, r2 = rs_ou.simulate_rsou(params, 80, 10, np.random.default_rng(5))
    np.testing.assert_array_equal(x1, x2)
    np.testing.assert_array_equal(r1, r2)


def test_path_dataclass_removed():
    assert not hasattr(rs_ou, "RSOUPath")
    assert "RSOUPath" not in rs_ou.__all__
