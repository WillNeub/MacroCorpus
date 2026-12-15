"""Tests for the point-fit functions and the connect.py generator wrappers.

Run from the repo root: python -m pytest GeneratorEval -q
"""

import pickle

import numpy as np
import pandas as pd
import pytest

import connect  # noqa: F401  (puts the generator folders on sys.path)
from arma import fit_arma, generate_arma
from arma_garch import fit_arma_garch, generate_arma_garch
from arma_sv import fit_arma_sv, generate_arma_sv
from hh import HHParams, fit_hh, simulate_hh
from rsou import RSOUParams, fit_rsou, simulate_rsou
from utils import is_stationary

EXPECTED_GENERATORS = (
    "ARMA", "ARMA-GARCH", "ARMA-SV", "RS-OU", "DFM",
    "DFM-GARCH", "DFM-SV", "BVAR", "BVAR-SV", "HH",
)


# ---------------------------------------------------------------- point fits


def test_fit_arma_recovers_arma21():
    x = generate_arma(ar=[0.5, -0.3], ma=[0.4], n=5000, c=0.2, sigma=1.0, seed=1)[0]
    info = {}
    fit = fit_arma(x, info=info)
    assert set(fit) == {"ar", "ma", "c", "sigma"}
    np.testing.assert_allclose(fit["ar"], [0.5, -0.3], atol=0.05)
    np.testing.assert_allclose(fit["ma"], [0.4], atol=0.05)
    assert fit["c"] == pytest.approx(0.2, abs=0.05)
    assert fit["sigma"] == pytest.approx(1.0, abs=0.05)
    assert info == {"fallback": False, "guard": False}


def test_fit_arma_guards_a_random_walk():
    x = np.cumsum(np.random.default_rng(2).standard_normal(800))
    info = {}
    fit = fit_arma(x, info=info)
    roots = np.roots(np.concatenate(([1.0], -np.asarray(fit["ar"]))))
    assert np.max(np.abs(roots)) <= 0.98 + 1e-9
    assert is_stationary(fit["ar"])
    assert info["guard"] or info["fallback"]
    generate_arma(**fit, n=50, seed=0)  # the generator accepts the result


def test_fit_arma_garch_recovers_garch11():
    x = generate_arma_garch(ar=[0.5], omega=0.1, alpha=0.1, beta=0.8, n=5000, seed=3)[0]
    fit = fit_arma_garch(x)
    assert set(fit) == {"ar", "ma", "c", "omega", "alpha", "beta"}
    assert fit["alpha"] == pytest.approx(0.1, abs=0.05)
    assert fit["beta"] == pytest.approx(0.8, abs=0.1)
    assert fit["alpha"] + fit["beta"] < 0.995
    generate_arma_garch(**fit, n=50, seed=0)


def test_fit_arma_garch_cap_keeps_the_residual_variance():
    # near-IGARCH data: the alpha + beta cap fires and must not shrink the variance
    x = generate_arma_garch(ar=[], omega=0.002, alpha=0.2, beta=0.799, n=3000, seed=9)[0]
    fit = fit_arma_garch(x)
    persistence = fit["alpha"] + fit["beta"]
    assert persistence < 0.995
    assert fit["omega"] / (1.0 - persistence) == pytest.approx(np.var(x), rel=0.3)


def test_fit_arma_sv_recovers_volatility_persistence():
    x = generate_arma_sv(ar=[0.5], mu_x=0.0, rho=0.95, sigma_eta=0.3, n=5000, seed=4)[0]
    fit = fit_arma_sv(x)
    assert set(fit) == {"ar", "ma", "c", "mu_x", "rho", "sigma_eta"}
    assert fit["rho"] == pytest.approx(0.95, abs=0.1)
    assert fit["mu_x"] == pytest.approx(0.0, abs=0.4)
    assert 0.0 <= fit["rho"] <= 0.99 and fit["sigma_eta"] >= 0.05
    generate_arma_sv(**fit, n=50, seed=0)


def test_fit_rsou_recovers_two_separated_regimes():
    truth = RSOUParams(
        mu=np.array([-2.0, 2.0]), theta=np.array([0.3, 0.3]), sigma=np.array([0.5, 1.0]),
        P=np.array([[0.97, 0.03], [0.03, 0.97]]), dt=1.0, pi0=np.array([0.5, 0.5]), x0=0.0,
    )
    x = simulate_rsou(truth, 3000, 100, np.random.default_rng(5)).x
    info = {}
    fit = fit_rsou(x, info=info)
    assert isinstance(fit, RSOUParams)
    order = np.argsort(fit.mu)
    np.testing.assert_allclose(fit.mu[order], [-2.0, 2.0], atol=0.3)
    np.testing.assert_allclose(np.diag(fit.P)[order], [0.97, 0.97], atol=0.05)
    np.testing.assert_allclose(fit.pi0 @ fit.P, fit.pi0, atol=1e-8)
    assert info["fallback"] is False


def test_fit_rsou_falls_back_on_white_noise():
    x = np.random.default_rng(6).standard_normal(300)
    fit = fit_rsou(x)
    assert isinstance(fit, RSOUParams)  # validated, whichever branch ran
    simulate_rsou(fit, 50, 10, np.random.default_rng(0))


def test_fit_hh_recovers_var1():
    gamma = np.array([[0.5, 0.1, 0.0], [0.0, 0.3, 0.2], [0.1, 0.0, 0.4]])
    truth = HHParams(G=-gamma, mu=np.array([0.1, -0.2, 0.0]), Sigma=np.eye(3),
                     omega=np.ones(3) / 3, y0=np.zeros(3))
    y = simulate_hh(truth, 5000, 100, np.random.default_rng(7)).y
    fit = fit_hh(y)
    assert isinstance(fit, HHParams)
    np.testing.assert_allclose(fit.G, truth.G, atol=0.05)
    np.testing.assert_allclose(fit.Sigma, np.eye(3), atol=0.1)
    np.testing.assert_allclose(fit.omega, np.ones(3) / 3)
    assert fit.break_at is None


def test_fit_hh_guards_a_unit_root_panel():
    y = np.cumsum(np.random.default_rng(8).standard_normal((600, 3)), axis=0)
    info = {}
    fit = fit_hh(y, info=info)
    assert np.max(np.abs(np.linalg.eigvals(fit.Gamma))) <= 0.98 + 1e-9
    assert info["guard"] is True


# ---------------------------------------------------------------- helpers


def test_scale_lags_scales_the_companion_radius_exactly():
    lags = [np.array([[0.5, 0.1], [0.0, 0.3]]), np.array([[0.2, 0.0], [0.1, 0.1]])]
    radius = connect.companion_radius(lags)
    assert connect.companion_radius(connect.scale_lags(lags, 0.8)) == pytest.approx(0.8 * radius)


def test_guard_lags_caps_the_radius():
    lags = [np.array([[1.05]])]
    guarded, fired = connect.guard_lags(lags)
    assert fired and connect.companion_radius(guarded) == pytest.approx(0.98)
    same, fired = connect.guard_lags([np.array([[0.5]])])
    assert not fired and same[0][0, 0] == 0.5


# ---------------------------------------------------------------- generator wrappers


@pytest.fixture(scope="module")
def block():
    """A standardized 4-series VAR(1) block with heavy-tailed (t4) shocks, like macro data.

    ICA-based MDI needs non-Gaussian shocks to identify the structural impact.
    """
    rng = np.random.default_rng(11)
    gamma = np.array([[0.6, 0.1, 0.0, 0.0], [0.1, 0.5, 0.1, 0.0],
                      [0.0, 0.1, 0.4, 0.1], [0.0, 0.0, 0.1, 0.3]])
    y = np.zeros((400, 4))
    for t in range(1, len(y)):
        y[t] = gamma @ y[t - 1] + rng.standard_t(4, size=4)
    y = (y - y.mean(axis=0)) / y.std(axis=0)
    index = pd.date_range("1980-01-01", periods=len(y), freq="MS")
    return pd.DataFrame(y[100:], index=index[100:], columns=["a", "b", "c", "d"])


@pytest.fixture(scope="module")
def anchors(block):
    return {name: gen.fit(block) for name, gen in connect.GENS.items()}


def test_gens_lists_all_ten_generators():
    assert tuple(connect.GENS) == EXPECTED_GENERATORS
    for name, gen in connect.GENS.items():
        assert gen.name == name and len(gen.knobs) >= 2


@pytest.mark.parametrize("name", EXPECTED_GENERATORS)
def test_anchor_knobs_lie_in_the_space(anchors, name):
    gen = connect.GENS[name]
    space = gen.space(anchors[name])
    knobs = gen.anchor_knobs(anchors[name])
    assert space.low.shape == space.high.shape == knobs.shape == (len(gen.knobs),)
    assert np.all(space.low < space.high)
    assert space.contains(knobs)


@pytest.mark.parametrize("name", EXPECTED_GENERATORS)
def test_simulate_returns_a_finite_reproducible_panel(anchors, name):
    gen, anchor = connect.GENS[name], anchors[name]
    theta = gen.anchor_knobs(anchor)
    first = gen.simulate(anchor, theta, 120, seed=3)
    assert first.shape == (120, 4) and np.isfinite(first).all()
    np.testing.assert_array_equal(first, gen.simulate(anchor, theta, 120, seed=3))
    assert not np.array_equal(first, gen.simulate(anchor, theta, 120, seed=4))


@pytest.mark.parametrize("name", EXPECTED_GENERATORS)
def test_simulate_at_space_corners_never_mutates_the_anchor(anchors, name):
    gen, anchor = connect.GENS[name], anchors[name]
    before = pickle.dumps(anchor)
    space = gen.space(anchor)
    for corner in (space.low, space.high):
        panel = gen.simulate(anchor, corner, 80, seed=1)
        assert panel.shape == (80, 4) and np.isfinite(panel).all()
    assert pickle.dumps(anchor) == before


def test_anchor_status_reports_fallback_and_guard(anchors):
    for anchor in anchors.values():
        assert set(anchor.status) >= {"fallback", "guard"}


def test_dyn_knob_changes_persistence(anchors):
    gen, anchor = connect.GENS["BVAR"], anchors["BVAR"]
    space = gen.space(anchor)
    low = gen.anchor_knobs(anchor).copy()
    low[0] = space.low[0]
    slow = gen.simulate(anchor, gen.anchor_knobs(anchor), 4000, seed=2)
    fast = gen.simulate(anchor, low, 4000, seed=2)

    def lag1(panel):
        return np.mean([np.corrcoef(panel[1:, i], panel[:-1, i])[0, 1] for i in range(4)])

    assert lag1(fast) < lag1(slow)


VOLATILITY_SETTINGS = [
    ("ARMA-GARCH", {"garch_persist": 0.6}),
    ("ARMA-GARCH", {"garch_persist": 0.99}),
    ("ARMA-SV", {"sv_rho": 0.97, "sv_sigma": 0.5}),
    ("DFM-SV", {"sv_persistence": 0.97, "sv_vol_of_vol": 0.5}),
    ("BVAR-SV", {"sv_persistence": 0.97, "sv_vol_of_vol": 0.5}),
]


@pytest.mark.parametrize("name, overrides", VOLATILITY_SETTINGS)
def test_volatility_knobs_keep_the_variance_level(anchors, name, overrides):
    """Persistence knobs must not also act as a scale knob (that confounds tuning)."""
    gen, anchor = connect.GENS[name], anchors[name]
    base = gen.anchor_knobs(anchor)
    moved = base.copy()
    for knob, value in overrides.items():
        moved[gen.knobs.index(knob)] = value

    def mean_variance(theta):
        return np.mean([gen.simulate(anchor, theta, 20000, seed=s).var(axis=0).mean() for s in (1, 2)])

    ratio = mean_variance(moved) / mean_variance(base)
    assert 1 / 3 < ratio < 3, f"variance changed {ratio:.2f}x"


# ---------------------------------------------------------------- tuning wrapper

SMALL_BUDGET = {
    "mcs_configs": 4, "mcs_runs": 3, "mcs_bootstrap": 50,
    "n_sim": 60, "npe_epochs": 3, "sbc_pairs": 3,
    "nre_chains": 2, "nre_burn_in": 100,
}


@pytest.mark.parametrize("method", ["prior", "pointfit", "mdi_mcs"])
def test_tune_returns_m_draws_inside_the_space(anchors, block, method):
    gen, anchor = connect.GENS["ARMA"], anchors["ARMA"]
    kappa, diag = connect.tune(gen, anchor, block.to_numpy(), method, M=10,
                               budget=SMALL_BUDGET, seed=1)
    space = gen.space(anchor)
    assert kappa.shape == (10, len(gen.knobs))
    assert all(space.contains(row) for row in kappa)
    assert diag["method"] == method
    if method == "mdi_mcs":
        assert 0 < diag["mcs_survivor_ratio"] <= 1


def test_tune_rejects_unknown_method(anchors, block):
    with pytest.raises(ValueError, match="method"):
        connect.tune(connect.GENS["ARMA"], anchors["ARMA"], block.to_numpy(), "magic",
                     M=5, budget=SMALL_BUDGET, seed=1)


def test_tune_npe_and_nre_share_one_bank(anchors, block):
    pytest.importorskip("sbi")
    gen, anchor = connect.GENS["HH"], anchors["HH"]
    values = block.to_numpy()
    bank = connect.simulation_bank(gen, anchor, values, n_simulations=60, seed=2)
    space = gen.space(anchor)
    for method, key in (("npe", "npe_sbc_coverage_90"), ("nre", "nre_classifier_score")):
        kappa, diag = connect.tune(gen, anchor, values, method, M=12,
                                   budget=SMALL_BUDGET, seed=3, bank=bank)
        assert kappa.shape == (12, len(gen.knobs))
        assert all(space.contains(row) for row in kappa)
        assert key in diag
