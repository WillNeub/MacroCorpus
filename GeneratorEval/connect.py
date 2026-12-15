"""Make the 10 MacroCorpus generators look the same to macrocal and the notebook.

Each generator is a `Gen` record that point-fits one 4-series FRED-MD group block
(an `Anchor`), exposes a few knobs around that fit (GENERATOR_EVAL_SPEC.md §2.2)
and simulates (n_steps, 4) panels. `tune` runs the five tuning methods (§2.3).

Anchors are never mutated: every simulation works on a deep copy or on
`dataclasses.replace`. Knobs that set a level shared by the 4 series (such as
`garch_persist`) move each series by (knob - anchor mean), so `anchor_knobs`
reproduces the point fit exactly.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
for _folder in ("ARMA", "RSOU", "DFM", "BVAR", "HH", "CalibratingSynthetic"):
    if str(REPO / _folder) not in sys.path:
        sys.path.append(str(REPO / _folder))  # append: never shadow the stdlib

from arma import fit_arma, generate_arma  # noqa: E402
from arma_garch import fit_arma_garch, generate_arma_garch  # noqa: E402
from arma_sv import fit_arma_sv, generate_arma_sv  # noqa: E402
from bvar import BVAR  # noqa: E402
from bvar_sv import BVAR_SV  # noqa: E402
from dfm import DFM  # noqa: E402
from dfmgarch import DFM_GARCH  # noqa: E402
from dfmsv import DFM_SV  # noqa: E402
from hh import fit_hh, simulate_hh  # noqa: E402
from macrocal.sbi_calibration import (  # noqa: E402
    SimulationBank,
    build_simulation_bank,
    fit_npe_maf,
    fit_nre,
)
from macrocal.structural import calibrate_mdi  # noqa: E402
from macrocal.var import ParameterSpace, Simulator  # noqa: E402
from rsou import fit_rsou, simulate_rsou  # noqa: E402
from utils import ar_radius  # noqa: E402

MAX_RADIUS = 0.98
DYN_LOW, DYN_HIGH = 0.7, 1.15
BURN_IN = 100
DFM_FACTORS, DFM_ORDER = 2, 1
BVAR_LAGS = 2
MAX_GARCH_PERSIST = 0.995

KNOB_RANGES: dict[str, tuple[float, float]] = {
    "scale": (0.5, 1.5),
    "garch_persist": (0.5, 0.995),
    "sv_rho": (0.0, 0.99),
    "sv_sigma": (0.03, 0.8),
    "theta_scale": (0.5, 2.0),
    "stay_prob": (0.8, 0.995),
    "shock_scale": (0.5, 1.5),
    "resid_scale": (0.5, 1.5),
    "sv_persistence": (0.0, 0.98),
    "sv_vol_of_vol": (0.03, 0.6),
    "break_size": (0.0, 2.0),
}
MULTIPLIER_KNOBS = frozenset({"dyn", "scale", "theta_scale", "shock_scale", "resid_scale"})


@dataclass(frozen=True)
class Anchor:
    """A point fit for one group block. `params` is never mutated."""

    params: Any
    n_series: int
    radius: float                 # companion spectral radius after the guard
    values: dict[str, float]      # anchor values of the level knobs (and helpers)
    status: dict[str, bool]       # `fallback` / `guard` flags for the status table


# ---------------------------------------------------------------- lag helpers


def companion_radius(lags: list[np.ndarray]) -> float:
    """Spectral radius of the companion matrix of VAR lag matrices A_1..A_p."""
    lags = [np.atleast_2d(np.asarray(a, dtype=float)) for a in lags]
    if not lags:
        return 0.0
    k, p = lags[0].shape[0], len(lags)
    companion = np.zeros((k * p, k * p))
    companion[:k] = np.hstack(lags)
    companion[k:, :-k] = np.eye(k * (p - 1))
    return float(np.max(np.abs(np.linalg.eigvals(companion))))


def scale_lags(lags: list[np.ndarray], s: float) -> list[np.ndarray]:
    """Multiply lag-l matrices by s^l, which scales the companion eigenvalues by s."""
    return [np.asarray(a, dtype=float) * s ** (lag + 1) for lag, a in enumerate(lags)]


def guard_lags(lags: list[np.ndarray]) -> tuple[list[np.ndarray], bool]:
    """Scale lags so the companion radius is at most 0.98; report whether it fired."""
    radius = companion_radius(lags)
    if radius <= MAX_RADIUS:
        return [np.asarray(a, dtype=float) for a in lags], False
    return scale_lags(lags, MAX_RADIUS / radius), True


def dyn_range(radius: float) -> tuple[float, float]:
    """[0.7, min(1.15, 0.98 / radius)]; the upper end is at least 1 after the guard."""
    high = DYN_HIGH if radius <= 0 else min(DYN_HIGH, MAX_RADIUS / radius)
    return DYN_LOW, max(high, 1.0)


def sv_log_variance(rho: float | np.ndarray, sigma: float | np.ndarray) -> float | np.ndarray:
    """Stationary variance v of an AR(1) log-variance; SV inflates E[eps^2] by exp(v / 2)."""
    return np.asarray(sigma) ** 2 / (1.0 - np.asarray(rho) ** 2)


def _sv_level_correction(k: dict, anchor: Anchor) -> float:
    """Variance multiplier that undoes the SV inflation a knob change would add (1 at the anchor)."""
    if "sv_persistence" not in k:
        return 1.0
    moved = sv_log_variance(k["sv_persistence"], k["sv_vol_of_vol"])
    fitted = sv_log_variance(anchor.values["sv_persistence"], anchor.values["sv_vol_of_vol"])
    return float(np.exp(-(moved - fitted) / 2.0))


def _keep_mean(intercept: np.ndarray, old_lags: list[np.ndarray], new_lags: list[np.ndarray]) -> np.ndarray:
    """Intercept that keeps the VAR mean (I - sum A)^-1 c when the lags change."""
    eye = np.eye(len(intercept))
    mean = np.linalg.solve(eye - sum(old_lags), intercept)
    return (eye - sum(new_lags)) @ mean


def _seeds(rng: np.random.Generator, n: int) -> list[int]:
    return [int(s) for s in rng.integers(0, np.iinfo(np.int32).max, size=n)]


def _merge_status(infos: list[dict]) -> dict[str, bool]:
    return {key: any(bool(i.get(key, False)) for i in infos) for key in ("fallback", "guard")}


# ---------------------------------------------------------------- the record


@dataclass(frozen=True)
class Gen:
    """One generator: fit a block, expose knobs, simulate (n_steps, n_series) panels."""

    name: str
    knobs: tuple[str, ...]
    fit_block: Callable[[pd.DataFrame], Anchor]
    simulate_knobs: Callable[[Anchor, dict[str, float], int, np.random.Generator], np.ndarray]

    def fit(self, block_df: pd.DataFrame) -> Anchor:
        if block_df.isna().any().any():
            raise ValueError(f"{self.name}: the block to fit contains missing values")
        return self.fit_block(block_df)

    def anchor_knobs(self, anchor: Anchor) -> np.ndarray:
        def value(knob: str) -> float:
            if knob in MULTIPLIER_KNOBS:
                return 1.0
            if knob == "break_size":
                return 0.0
            return float(anchor.values[knob])

        return np.array([value(knob) for knob in self.knobs])

    def space(self, anchor: Anchor) -> ParameterSpace:
        low, high = [], []
        for knob, value in zip(self.knobs, self.anchor_knobs(anchor)):
            lo, hi = dyn_range(anchor.radius) if knob == "dyn" else KNOB_RANGES[knob]
            low.append(min(lo, value))
            high.append(max(hi, value))
        return ParameterSpace(low=np.array(low), high=np.array(high))

    def simulate(self, anchor: Anchor, theta: np.ndarray, n_steps: int, seed: int) -> np.ndarray:
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (len(self.knobs),):
            raise ValueError(f"{self.name}: theta must have shape ({len(self.knobs)},)")
        knobs = dict(zip(self.knobs, theta.tolist()))
        rng = np.random.default_rng(seed)
        with np.errstate(over="ignore", invalid="ignore"):
            panel = np.asarray(self.simulate_knobs(anchor, knobs, int(n_steps), rng), dtype=float)
        if panel.shape != (n_steps, anchor.n_series):
            raise ValueError(f"{self.name}: simulated shape {panel.shape} is wrong")
        if not np.isfinite(panel).all():
            raise ValueError(f"{self.name}: simulated panel is not finite")
        return panel


# ---------------------------------------------------------------- ARMA family


def _fit_columns(block: pd.DataFrame, fit_fn: Callable) -> tuple[tuple, list[dict]]:
    params, infos = [], []
    for column in block.columns:
        info: dict = {}
        params.append(fit_fn(block[column].to_numpy(dtype=float), info=info))
        infos.append(info)
    return tuple(params), infos


def _fit_arma_family(block: pd.DataFrame, fit_fn: Callable,
                     level_values: Callable[[tuple], dict[str, float]]) -> Anchor:
    params, infos = _fit_columns(block, fit_fn)
    radius = max(ar_radius(p["ar"]) for p in params)
    return Anchor(params, len(params), radius, level_values(params), _merge_status(infos))


def _arma_mean_part(p: dict, dyn: float) -> dict:
    """Scale AR lags by dyn^l, keeping the process mean."""
    ar = np.asarray(p["ar"], dtype=float)
    new_ar = ar * dyn ** np.arange(1, ar.size + 1)
    mean = p["c"] / (1.0 - ar.sum())
    return dict(ar=new_ar, ma=np.asarray(p["ma"], dtype=float), c=mean * (1.0 - new_ar.sum()))


def _stack_series(make_series: Callable[[dict, int], np.ndarray], params: tuple,
                  rng: np.random.Generator) -> np.ndarray:
    return np.column_stack([make_series(p, s) for p, s in zip(params, _seeds(rng, len(params)))])


def _sim_arma(anchor: Anchor, k: dict, n_steps: int, rng: np.random.Generator) -> np.ndarray:
    def one(p: dict, seed: int) -> np.ndarray:
        return generate_arma(**_arma_mean_part(p, k["dyn"]), sigma=p["sigma"] * k["scale"],
                             n=n_steps, burn_in=BURN_IN, seed=seed)[0]

    return _stack_series(one, anchor.params, rng)


def _sim_arma_garch(anchor: Anchor, k: dict, n_steps: int, rng: np.random.Generator) -> np.ndarray:
    shift = k["garch_persist"] - anchor.values["garch_persist"]

    def one(p: dict, seed: int) -> np.ndarray:
        total = p["alpha"] + p["beta"]
        share = p["alpha"] / total if total > 1e-8 else 0.1
        persist = float(np.clip(total + shift, 0.01, MAX_GARCH_PERSIST))
        unconditional = p["omega"] / (1.0 - total)       # held fixed: persistence is not a scale knob
        omega = unconditional * (1.0 - persist) * k["scale"] ** 2
        return generate_arma_garch(**_arma_mean_part(p, k["dyn"]), omega=omega,
                                   alpha=persist * share, beta=persist * (1.0 - share),
                                   n=n_steps, burn_in=BURN_IN, seed=seed)[0]

    return _stack_series(one, anchor.params, rng)


def _sim_arma_sv(anchor: Anchor, k: dict, n_steps: int, rng: np.random.Generator) -> np.ndarray:
    rho_shift = k["sv_rho"] - anchor.values["sv_rho"]
    sigma_ratio = k["sv_sigma"] / anchor.values["sv_sigma"]

    def one(p: dict, seed: int) -> np.ndarray:
        rho = float(np.clip(p["rho"] + rho_shift, 0.0, 0.99))
        sigma_eta = max(p["sigma_eta"] * sigma_ratio, 1e-3)
        # hold E[eps^2] at the fit: undo the change in SV inflation exp(v / 2)
        level = -(sv_log_variance(rho, sigma_eta) - sv_log_variance(p["rho"], p["sigma_eta"])) / 2.0
        return generate_arma_sv(**_arma_mean_part(p, k["dyn"]),
                                mu_x=p["mu_x"] + 2.0 * math.log(k["scale"]) + level,
                                rho=rho, sigma_eta=sigma_eta, n=n_steps, burn_in=BURN_IN, seed=seed)[0]

    return _stack_series(one, anchor.params, rng)


# ---------------------------------------------------------------- RS-OU


def _fit_rsou_block(block: pd.DataFrame) -> Anchor:
    params, infos = _fit_columns(block, fit_rsou)
    radius = max(float(np.max(np.exp(-p.theta * p.dt))) for p in params)
    stay = float(np.mean([np.diag(p.P) for p in params]))
    return Anchor(params, len(params), radius, {"stay_prob": stay}, _merge_status(infos))


def _set_stay(P: np.ndarray, shift: float) -> np.ndarray:
    """Move the diagonal of P by `shift`, keeping the off-diagonal proportions."""
    K = P.shape[0]
    stay = np.clip(np.diag(P) + shift, 0.5, 0.999)
    off = P - np.diag(np.diag(P))
    row = off.sum(axis=1, keepdims=True)
    even = (1.0 - np.eye(K)) / (K - 1)
    proportions = np.where(row > 0, off / np.where(row > 0, row, 1.0), even)
    return proportions * (1.0 - stay)[:, None] + np.diag(stay)


def _sim_rsou(anchor: Anchor, k: dict, n_steps: int, rng: np.random.Generator) -> np.ndarray:
    shift = k["stay_prob"] - anchor.values["stay_prob"]
    columns = []
    for p in anchor.params:
        knobbed = dataclasses.replace(p, theta=p.theta * k["theta_scale"],
                                      sigma=p.sigma * k["scale"], P=_set_stay(p.P, shift))
        columns.append(simulate_rsou(knobbed, n_steps, BURN_IN, rng).x)
    return np.column_stack(columns)


# ---------------------------------------------------------------- DFM family


def _factor_lags(model: DFM) -> list[np.ndarray]:
    meta = model.bundle["var_meta"]
    if meta["kind"] == "var":
        return [np.asarray(a, dtype=float) for a in meta["coefs"]]
    return [np.array([[phi]]) for phi in meta["phi"]]


def _set_factor_lags(model: DFM, lags: list[np.ndarray]) -> None:
    """Write lags into a model this module owns (a fresh fit or a deep copy)."""
    meta = model.bundle["var_meta"]
    if meta["kind"] == "var":
        meta["coefs"] = np.stack(lags)
    else:
        meta["phi"] = np.array([a[0, 0] for a in lags])


def _var_residuals(values: np.ndarray, lags: list[np.ndarray],
                   intercept: np.ndarray | None = None) -> np.ndarray:
    """u_t = y_t - c - sum_l A_l y_{t-l} for t >= p."""
    p, T = len(lags), len(values)
    fitted = sum(values[p - lag - 1:T - lag - 1] @ a.T for lag, a in enumerate(lags))
    resid = values[p:] - fitted
    return resid if intercept is None else resid - intercept


def _volatility_values(resid: np.ndarray, kind: str) -> tuple[dict[str, float], list[dict]]:
    """Average GARCH or SV fits across the columns of a residual matrix."""
    fits, infos = [], []
    for column in resid.T:
        info: dict = {}
        fits.append((fit_arma_garch if kind == "garch" else fit_arma_sv)(column, info=info))
        infos.append(info)
    if kind == "garch":
        totals = np.array([f["alpha"] + f["beta"] for f in fits])
        shares = np.array([f["alpha"] / t if t > 1e-8 else 0.1 for f, t in zip(fits, totals)])
        return {"garch_persist": float(totals.mean()), "garch_share": float(shares.mean())}, infos
    return {"sv_persistence": float(np.mean([f["rho"] for f in fits])),
            "sv_vol_of_vol": float(np.mean([f["sigma_eta"] for f in fits]))}, infos


def _monthly(block: pd.DataFrame) -> pd.DataFrame:
    frame = block.astype(float).copy()
    frame.index = pd.DatetimeIndex(frame.index, freq="MS")
    return frame


def _fit_dfm_block(block: pd.DataFrame, cls: type, kind: str | None) -> Anchor:
    model = cls(k_factors=DFM_FACTORS, factor_order=DFM_ORDER)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_dfm(_monthly(block))
    lags, guarded = guard_lags(_factor_lags(model))
    _set_factor_lags(model, lags)
    values, infos = {}, [{"fallback": False, "guard": guarded}]
    if kind is not None:
        resid = _var_residuals(np.asarray(model.bundle["factors_hist"], dtype=float), lags)
        values, vol_infos = _volatility_values(resid, kind)
        infos += [{"fallback": i.get("fallback", False)} for i in vol_infos]
        _apply_volatility(model, values)
    return Anchor(model, block.shape[1], companion_radius(lags), values, _merge_status(infos))


def _apply_volatility(model: Any, k: dict[str, float], share: float = 0.1) -> None:
    """Set GARCH or SV attributes on a model this module owns."""
    if "garch_persist" in k:
        share = k.get("garch_share", share)
        model.garch_alpha = k["garch_persist"] * share
        model.garch_beta = k["garch_persist"] * (1.0 - share)
    if "sv_persistence" in k:
        model.sv_persistence = k["sv_persistence"]
        model.sv_vol_of_vol = k["sv_vol_of_vol"]


def _sim_dfm(anchor: Anchor, k: dict, n_steps: int, rng: np.random.Generator) -> np.ndarray:
    model = copy.deepcopy(anchor.params)
    _set_factor_lags(model, scale_lags(_factor_lags(model), k["dyn"]))
    _apply_volatility(model, k, share=anchor.values.get("garch_share", 0.1))
    meta = model.bundle["var_meta"]
    meta["cov"] = np.asarray(meta["cov"], dtype=float) * _sv_level_correction(k, anchor)
    return model.generate(n_steps, BURN_IN, rng, shock_scale=k["shock_scale"],
                          resid_scale=k["resid_scale"])


# ---------------------------------------------------------------- BVAR family


def _coefficient_lags(bundle: dict) -> list[np.ndarray]:
    n, C = bundle["n_variables"], bundle["coefficients"]
    return [C[1 + lag * n:1 + (lag + 1) * n].T for lag in range(bundle["lags"])]


def _set_coefficient_lags(bundle: dict, lags: list[np.ndarray]) -> None:
    """Write lags into a bundle this module owns (a fresh fit or a deep copy)."""
    n = bundle["n_variables"]
    coefficients = bundle["coefficients"].copy()
    for lag, a in enumerate(lags):
        coefficients[1 + lag * n:1 + (lag + 1) * n] = a.T
    bundle["coefficients"] = coefficients


def _fit_bvar_block(block: pd.DataFrame, cls: type) -> Anchor:
    values = block.to_numpy(dtype=float)
    model = cls(lags=BVAR_LAGS).fit(values)
    lags, guarded = guard_lags(_coefficient_lags(model.bundle))
    _set_coefficient_lags(model.bundle, lags)
    knob_values, infos = {}, [{"fallback": False, "guard": guarded}]
    if cls is BVAR_SV:
        standardized = (values - model.mean_) / model.scale_
        resid = _var_residuals(standardized, lags, model.bundle["coefficients"][0])
        knob_values, vol_infos = _volatility_values(resid, "sv")
        infos += [{"fallback": i.get("fallback", False)} for i in vol_infos]
        _apply_volatility(model, knob_values)
    return Anchor(model, values.shape[1], companion_radius(lags), knob_values, _merge_status(infos))


def _sim_bvar(anchor: Anchor, k: dict, n_steps: int, rng: np.random.Generator) -> np.ndarray:
    model = copy.deepcopy(anchor.params)
    old_lags = _coefficient_lags(model.bundle)
    new_lags = scale_lags(old_lags, k["dyn"])
    _set_coefficient_lags(model.bundle, new_lags)
    coefficients = model.bundle["coefficients"].copy()
    coefficients[0] = _keep_mean(coefficients[0], old_lags, new_lags)
    model.bundle["coefficients"] = coefficients
    model.bundle["covariance"] = model.bundle["covariance"] * k["scale"] ** 2 * _sv_level_correction(k, anchor)
    _apply_volatility(model, k)
    return model.generate(n_steps, burn_in=BURN_IN, rng=rng)


# ---------------------------------------------------------------- HH


def _fit_hh_block(block: pd.DataFrame) -> Anchor:
    info: dict = {}
    params = fit_hh(block.to_numpy(dtype=float), info=info)
    radius = float(np.max(np.abs(np.linalg.eigvals(params.Gamma))))
    return Anchor(params, params.n, radius, {}, _merge_status([info]))


def _sim_hh(anchor: Anchor, k: dict, n_steps: int, rng: np.random.Generator) -> np.ndarray:
    p = anchor.params
    Sigma = p.Sigma * k["scale"] ** 2
    mu = _keep_mean(p.mu, [p.Gamma], [p.Gamma * k["dyn"]])
    changes = dict(G=p.G * k["dyn"], mu=mu, Sigma=Sigma)
    if k["break_size"] > 0:
        changes.update(break_at=n_steps // 2, Sigma_after=Sigma,
                       mu_after=mu + k["break_size"] * np.sqrt(np.diag(Sigma)))
    return simulate_hh(dataclasses.replace(p, **changes), n_steps, BURN_IN, rng).y


# ---------------------------------------------------------------- registry


def _mean_of(key: str) -> Callable[[tuple], float]:
    return lambda params: float(np.mean([p[key] for p in params]))


DFM_KNOBS = ("dyn", "shock_scale", "resid_scale")
BVAR_KNOBS = ("dyn", "scale")
SV_KNOBS = ("sv_persistence", "sv_vol_of_vol")

GENS: dict[str, Gen] = {
    gen.name: gen for gen in (
        Gen("ARMA", ("dyn", "scale"),
            lambda b: _fit_arma_family(b, fit_arma, lambda ps: {}), _sim_arma),
        Gen("ARMA-GARCH", ("dyn", "scale", "garch_persist"),
            lambda b: _fit_arma_family(b, fit_arma_garch, lambda ps: {
                "garch_persist": float(np.mean([p["alpha"] + p["beta"] for p in ps]))}),
            _sim_arma_garch),
        Gen("ARMA-SV", ("dyn", "scale", "sv_rho", "sv_sigma"),
            lambda b: _fit_arma_family(b, fit_arma_sv, lambda ps: {
                "sv_rho": _mean_of("rho")(ps), "sv_sigma": _mean_of("sigma_eta")(ps)}),
            _sim_arma_sv),
        Gen("RS-OU", ("theta_scale", "scale", "stay_prob"), _fit_rsou_block, _sim_rsou),
        Gen("DFM", DFM_KNOBS, lambda b: _fit_dfm_block(b, DFM, None), _sim_dfm),
        Gen("DFM-GARCH", DFM_KNOBS + ("garch_persist",),
            lambda b: _fit_dfm_block(b, DFM_GARCH, "garch"), _sim_dfm),
        Gen("DFM-SV", DFM_KNOBS + SV_KNOBS, lambda b: _fit_dfm_block(b, DFM_SV, "sv"), _sim_dfm),
        Gen("BVAR", BVAR_KNOBS, lambda b: _fit_bvar_block(b, BVAR), _sim_bvar),
        Gen("BVAR-SV", BVAR_KNOBS + SV_KNOBS, lambda b: _fit_bvar_block(b, BVAR_SV), _sim_bvar),
        Gen("HH", ("dyn", "scale", "break_size"), _fit_hh_block, _sim_hh),
    )
}


# ---------------------------------------------------------------- tuning (§2.3)

TUNE_METHODS = ("prior", "pointfit", "mdi_mcs", "npe", "nre")
POINTFIT_NOISE = 0.02     # as a fraction of each knob's range
PRIOR_CHECK_STEPS = 120   # length of the trial simulation that screens prior draws
PRIOR_MAX_TRIES = 20      # redraws per prior draw before giving up


def make_simulator(gen: Gen, anchor: Anchor) -> Simulator:
    """The macrocal simulator contract for one fitted generator."""
    return lambda theta, n_steps, seed: gen.simulate(anchor, theta, n_steps, seed)


def simulation_bank(gen: Gen, anchor: Anchor, block_fit: np.ndarray,
                    n_simulations: int, seed: int) -> SimulationBank:
    """Prior simulations shared by NPE and NRE."""
    return build_simulation_bank(np.asarray(block_fit, dtype=float), None, gen.space(anchor),
                                 n_simulations=n_simulations, seed=seed,
                                 simulator=make_simulator(gen, anchor))


def _resample(draws: np.ndarray, M: int, rng: np.random.Generator) -> np.ndarray:
    if len(draws) >= M:
        return draws[np.linspace(0, len(draws) - 1, M).round().astype(int)]
    return draws[rng.integers(0, len(draws), size=M)]


def _tune_prior(gen, anchor, space, M, rng) -> tuple[np.ndarray, dict]:
    draws, rejected = [], 0
    while len(draws) < M:
        for _ in range(PRIOR_MAX_TRIES):
            theta = rng.uniform(space.low, space.high)
            try:
                gen.simulate(anchor, theta, PRIOR_CHECK_STEPS, _seeds(rng, 1)[0])
                draws.append(theta)
                break
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError):
                rejected += 1
        else:
            raise RuntimeError(f"{gen.name}: {PRIOR_MAX_TRIES} prior draws in a row were rejected")
    return np.array(draws), {"prior_rejected": rejected}


def _tune_mdi(gen, anchor, values, space, M, budget, seed, rng) -> tuple[np.ndarray, dict]:
    result = calibrate_mdi(values, None, space, n_configs=budget["mcs_configs"],
                           runs_per_config=budget["mcs_runs"],
                           mcs_bootstrap_samples=budget.get("mcs_bootstrap", 500),
                           seed=seed, simulator=make_simulator(gen, anchor))
    survivors = result.parameters[result.mcs.survivors]
    return survivors[rng.integers(0, len(survivors), size=M)], {
        "mcs_survivor_ratio": len(survivors) / len(result.parameters),
        "mcs_failure_rate": len(result.failures) / result.losses.size,
    }


def tune(gen: Gen, anchor: Anchor, block_fit: np.ndarray, method: str, M: int,
         budget: dict, seed: int, bank: SimulationBank | None = None) -> tuple[np.ndarray, dict]:
    """Return M knob draws (M, d) for one tuning method and a diagnostics dict.

    budget keys: mcs_configs, mcs_runs, mcs_bootstrap, n_sim, npe_epochs, sbc_pairs,
    nre_chains, nre_burn_in. NPE and NRE should share one `bank` (see simulation_bank).
    """
    if method not in TUNE_METHODS:
        raise ValueError(f"Unknown tuning method {method!r}; choose from {TUNE_METHODS}.")
    space = gen.space(anchor)
    rng = np.random.default_rng(seed)
    values = np.asarray(block_fit, dtype=float)
    if method in ("npe", "nre") and bank is None:
        bank = simulation_bank(gen, anchor, values, budget["n_sim"], seed)

    if method == "prior":
        kappa, diag = _tune_prior(gen, anchor, space, M, rng)
    elif method == "pointfit":
        noise = POINTFIT_NOISE * (space.high - space.low) * rng.standard_normal((M, len(space.low)))
        kappa, diag = gen.anchor_knobs(anchor) + noise, {}
    elif method == "mdi_mcs":
        kappa, diag = _tune_mdi(gen, anchor, values, space, M, budget, seed, rng)
    elif method == "npe":
        fit = fit_npe_maf(bank, space, n_samples=M, max_epochs=budget.get("npe_epochs", 100),
                          sbc_validation_pairs=budget.get("sbc_pairs", 30), seed=seed)
        kappa = fit.samples
        diag = {"npe_sbc_coverage_90": float(np.mean(fit.sbc_coverage_90)),
                "npe_converged": fit.training_converged}
    else:
        chains = budget.get("nre_chains", 4)
        fit = fit_nre(bank, space, n_chains=chains, samples_per_chain=math.ceil(M / chains),
                      burn_in=budget.get("nre_burn_in", 1000), seed=seed)
        kappa = _resample(fit.samples, M, rng)
        diag = {"nre_classifier_score": fit.classifier_validation_score,
                "nre_acceptance": float(np.mean(fit.acceptance_rates))}
    return np.clip(kappa, space.low, space.high), {"method": method, **diag}
