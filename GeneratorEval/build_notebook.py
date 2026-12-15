"""Write GeneratorEval/pipeline.ipynb from the cell sources below.

Usage: .venv/Scripts/python GeneratorEval/build_notebook.py [output.ipynb]
Edit cells here, not in the notebook: a rebuild overwrites the notebook (and clears its outputs).
"""

import sys
from pathlib import Path

import nbformat as nbf

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("pipeline.ipynb")
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md("""
# MacroCorpus generator evaluation

An internal progress check: **how good is each synthetic corpus as pretraining data for a forecaster?**

```
Transformed FRED-MD -> tune every generator (Prior, Point fit, MDI-MCS, NPE-MAF, NRE-MCMC)
  -> generate synthetic data (single generators and fixed mixes) -> VAR(2) on synthetic only (syn) and synthetic + real (aug)
  -> forecast real data 2016-2026 -> accuracy overall and for each FRED-MD group
```

Spec: `GENERATOR_EVAL_SPEC.md` (v4). Generator wrappers and tuning live in `connect.py`; the VAR,
forecasting and scoring are in this notebook because they *are* the method. Every expensive step is
cached under `cache/`, so re-running the notebook is fast. Run it from the `GeneratorEval/` folder.
""")

code("""
import contextlib
import io
import json
import os
import pickle
import time
import warnings
import zlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy import stats
from tqdm.auto import tqdm

import connect
import mixing
from macrocal.data import DEFAULT_VINTAGE, load_fredmd_transformed

warnings.filterwarnings("ignore")  # statsmodels/arch convergence chatter; failures are recorded explicitly
""")

md("## §0 Config")

code("""
SEED = 2026
QUICK = True                              # first pass: 3 groups, small budgets
GROUPS = [1, 6, 7] if QUICK else list(range(1, 9))
METHODS = ["prior", "pointfit", "mdi_mcs", "npe", "nre"]
M = 100
N_SIM = 150 if QUICK else 400
MCS_CONFIGS, MCS_RUNS = (8, 6) if QUICK else (16, 10)
R_PANELS, T_SYN = 100, 240
AUG_RATIO = 1.0
LAGS, HORIZONS = 2, [1, 3, 6, 12]
REBUILD = False

# Smoke mode (environment variable GENEVAL_SMOKE=1) runs every section in a few minutes.
SMOKE = os.environ.get("GENEVAL_SMOKE") == "1"
if SMOKE:
    GROUPS, M, N_SIM, (MCS_CONFIGS, MCS_RUNS), R_PANELS = [6], 20, 60, (4, 3), 10

BUDGET = dict(
    mcs_configs=MCS_CONFIGS, mcs_runs=MCS_RUNS, mcs_bootstrap=500, n_sim=N_SIM,
    npe_epochs=50 if (QUICK or SMOKE) else 100, sbc_pairs=10 if (QUICK or SMOKE) else 30,
    nre_chains=4, nre_burn_in=300 if SMOKE else 1000,
)
FIT_START, FIT_END = pd.Timestamp("1962-07-01"), pd.Timestamp("2015-12-01")
FIRST_ORIGIN, LAST_ORIGIN = pd.Timestamp("2015-12-01"), pd.Timestamp("2025-09-01")
RUN = "smoke" if SMOKE else "quick" if QUICK else "full"
CACHE = Path("cache") / RUN
RESULTS = CACHE / "results" if SMOKE else Path("results") / ("quick" if QUICK else "")
CACHE.mkdir(parents=True, exist_ok=True)
print(f"run={RUN}  groups={GROUPS}  methods={METHODS}  cache={CACHE}  results={RESULTS}")
""")

code("""
# Plot style: one validated categorical order (tuning methods), recessive axes, a blue<->red
# diverging scale centred on 1 (= the real-data VAR) for scores.
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
METHOD_COLORS = dict(zip(METHODS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
LINE_COLORS = ["#257de0", "#f47230", "#00b894"]
SCORE_CMAP = LinearSegmentedColormap.from_list("score", ["#1757ac", "#84b9f3", "#efefef", "#f18a59", "#c53334"])
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": INK2,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
})
FIGS = {}   # name -> figure, exported as PDF in §9


def cached(path, build):
    \"\"\"Load a pickle if present (and not REBUILD); otherwise build it and save it.\"\"\"
    path = Path(path)
    if path.exists() and not REBUILD:
        with path.open("rb") as file:
            return pickle.load(file)
    value = build()
    with path.open("wb") as file:
        pickle.dump(value, file)
    return value


def slug(name):
    return name.replace("-", "").lower()


def stable_seed(*parts):
    return SEED + zlib.crc32("|".join(map(str, parts)).encode()) % 1_000_000


def geomean(values):
    return float(np.exp(np.mean(np.log(np.asarray(values, dtype=float)))))
""")

md("""
## §1 Data

FRED-MD vintage 2026-10, every series transformed by its FRED-MD code (1 level, 2 Δ, 3 Δ², 4 log,
5 Δlog, 6 Δ²log, 7 Δ growth) and standardized with its 1962-07..2015-12 mean and standard deviation.
Each FRED-MD group is represented by a hand-picked block of 4 series.
""")

code("""
BLOCKS = {
    1: ("Output & income", ["INDPRO", "RPI", "IPFINAL", "CUMFNS"]),
    2: ("Labor market", ["UNRATE", "PAYEMS", "CE16OV", "CLAIMSx"]),
    3: ("Housing", ["HOUST", "PERMIT", "HOUSTNE", "HOUSTS"]),
    4: ("Consumption, orders & inventories", ["DPCERA3M086SBEA", "RETAILx", "CMRMTSPLx", "ISRATIOx"]),
    5: ("Money & credit", ["M2SL", "BUSLOANS", "REALLN", "NONREVSL"]),
    6: ("Interest & exchange rates", ["GS10", "FEDFUNDS", "TB3MS", "GS1"]),
    7: ("Prices", ["CPIAUCSL", "PCEPI", "CPIULFSL", "WPSFD49207"]),
    8: ("Stock market", ["S&P 500", "VIXCLSx", "S&P div yield", "S&P PE ratio"]),
}
ALL_SERIES = tuple(name for _, members in BLOCKS.values() for name in members)
raw = load_fredmd_transformed(series=ALL_SERIES)
fit_window = raw.loc[FIT_START:FIT_END]
assert len(fit_window) == 642 and not fit_window.isna().any().any(), "fit window must be complete"
Z = (raw - fit_window.mean()) / fit_window.std()       # standardized with fit-window statistics only
Z_fit = Z.loc[FIT_START:FIT_END]
assert Z_fit.index.max() <= FIT_END

codes = pd.read_csv(DEFAULT_VINTAGE, nrows=1).iloc[0]
pd.DataFrame(
    [{"group": g, "name": title, "members (transform code)": ", ".join(f"{s} ({int(float(codes[s]))})" for s in members),
      "missing after 2016": int(Z.loc["2016-01":, members].isna().sum().sum())}
     for g, (title, members) in BLOCKS.items()]
).set_index("group")
""")

code("""
def plot_block(g):
    title, members = BLOCKS[g]
    fig, axes = plt.subplots(4, 1, figsize=(10, 6.5), sharex=True)
    for ax, series in zip(axes, members):
        ax.axvspan(FIT_END, Z.index.max(), color="#f2f2f2", lw=0)
        ax.plot(Z.index, Z[series], color=LINE_COLORS[0], lw=0.8)
        ax.set_title(series, loc="left", fontsize=10)
        ax.set_ylabel("sd")
    axes[0].text(FIT_END, axes[0].get_ylim()[1], "  test period", va="top", color=INK2, fontsize=9)
    fig.suptitle(f"Group {g}: {title} (standardized, transformed)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


FIGS["block_example"] = plot_block(GROUPS[0])
""")

md("""
## §2 Point fits

Every generator is fitted to every group block on the fit window. The status table flags fits that
needed a fallback (the primary estimator failed) or the stationarity guard (companion spectral
radius capped at 0.98).
""")

code("""
ANCHORS, fit_rows = {}, []
for g in tqdm(GROUPS, desc="point fits"):
    block = Z_fit[BLOCKS[g][1]]
    assert block.index.max() <= FIT_END
    for name, gen in connect.GENS.items():
        anchor = cached(CACHE / f"fit_{slug(name)}_g{g}.pkl", lambda: gen.fit(block))
        ANCHORS[(name, g)] = anchor
        flags = [flag for flag in ("fallback", "guard") if anchor.status[flag]]
        fit_rows.append({"generator": name, "group": g, "status": ", ".join(flags) or "ok",
                         "radius": round(anchor.radius, 3)})
fit_status = pd.DataFrame(fit_rows)
fit_status.pivot(index="generator", columns="group", values="status").loc[list(connect.GENS)]
""")

code("""
def plot_sanity(g):
    \"\"\"First series of the block: the last T_SYN real months next to one panel per generator at its point fit.\"\"\"
    series = BLOCKS[g][1][0]
    real = Z_fit[series].to_numpy()[-T_SYN:]
    fig, axes = plt.subplots(3, 4, figsize=(12, 6.5), sharex=True, sharey=True)
    panels = [("real data", real)] + [
        (name, gen.simulate(ANCHORS[(name, g)], gen.anchor_knobs(ANCHORS[(name, g)]), T_SYN, SEED)[:, 0])
        for name, gen in connect.GENS.items()
    ]
    for ax, (label, path) in zip(axes.flat, panels):
        ax.plot(path, color=INK if label == "real data" else LINE_COLORS[0], lw=0.9)
        ax.set_title(label, loc="left", fontsize=10)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    fig.suptitle(f"Sanity check, group {g}: {series}, {T_SYN} months at each point fit", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    return fig


FIGS["sanity_panels"] = plot_sanity(GROUPS[0])
""")

md("""
## §3 Tuning

Each method searches a few multipliers around the point fit (`connect.KNOB_RANGES`). `prior` draws
uniformly from the ranges (the untuned baseline); `pointfit` stays at the point fit with 2% noise;
`mdi_mcs` keeps the Sobol configurations in the model confidence set of structural (ICA impact)
distance; `npe` and `nre` are neural posterior / ratio estimators trained on one shared simulation
bank. A cell that fails is recorded with its error and left out of later sections.
""")

code("""
def bank_for(name, g):
    gen, anchor = connect.GENS[name], ANCHORS[(name, g)]
    block = Z_fit[BLOCKS[g][1]].to_numpy()
    return cached(CACHE / f"bank_{slug(name)}_g{g}.pkl",
                  lambda: connect.simulation_bank(gen, anchor, block, N_SIM, stable_seed(name, "bank", g)))


def tune_cell(name, method, g):
    path = CACHE / f"tune_{slug(name)}_{method}_g{g}.npz"
    if path.exists() and not REBUILD:
        saved = np.load(path)
        return saved["kappa"], json.loads(str(saved["diag"]))
    gen, anchor = connect.GENS[name], ANCHORS[(name, g)]
    block = Z_fit[BLOCKS[g][1]].to_numpy()
    start = time.time()
    try:
        bank = bank_for(name, g) if method in ("npe", "nre") else None
        with contextlib.redirect_stdout(io.StringIO()):   # sbi prints a line per training epoch
            kappa, diag = connect.tune(gen, anchor, block, method, M, BUDGET, stable_seed(name, method, g), bank=bank)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
        kappa = np.empty((0, len(gen.knobs)))
        diag = {"method": method, "error": f"{type(error).__name__}: {error}"[:300]}
    diag["seconds"] = round(time.time() - start, 1)
    np.savez(path, kappa=kappa, diag=json.dumps(diag, default=float))
    return kappa, diag


CELLS = [(name, method, g) for g in GROUPS for name in connect.GENS for method in METHODS]
KAPPA, diag_rows = {}, []
for name, method, g in tqdm(CELLS, desc="tuning"):
    kappa, diag = tune_cell(name, method, g)
    KAPPA[(name, method, g)] = kappa
    diag_rows.append({"group": g, "generator": name, **diag})
diagnostics = pd.DataFrame(diag_rows)
if "error" not in diagnostics:
    diagnostics["error"] = np.nan
failed = diagnostics[diagnostics["error"].notna()]
print(f"{len(CELLS) - len(failed)} of {len(CELLS)} tuning cells succeeded; "
      f"{diagnostics['seconds'].sum() / 60:.1f} min of tuning in this run's cache")
failed[["group", "generator", "method", "error"]]
""")

code("""
DIAG_COLUMNS = {
    "mcs_survivor_ratio": ("mdi_mcs", "MCS survivors / configs"),
    "npe_sbc_coverage_90": ("npe", "NPE 90% SBC coverage"),
    "nre_classifier_score": ("nre", "NRE classifier accuracy"),
    "nre_acceptance": ("nre", "NRE MCMC acceptance"),
}
diag_table = pd.concat(
    {label: diagnostics[diagnostics["method"] == method].pivot(index="generator", columns="group", values=column)
     for column, (method, label) in DIAG_COLUMNS.items() if column in diagnostics},
    axis=1,
).reindex(list(connect.GENS))
diag_table.round(2)
""")

md("""
NPE coverage near 0.9 means the posterior is calibrated; the NRE classifier accuracy is how well
it tells matched (knobs, summaries) pairs from shuffled ones (0.5 = it learned nothing). A low MCS
survivor ratio means the structural distance separated the configurations sharply.
""")

code("""
def plot_knobs(name, g):
    gen, anchor = connect.GENS[name], ANCHORS[(name, g)]
    space, point = gen.space(anchor), gen.anchor_knobs(anchor)
    fig, axes = plt.subplots(1, len(gen.knobs), figsize=(3.2 * len(gen.knobs), 3.2))
    for j, (ax, knob) in enumerate(zip(np.atleast_1d(axes), gen.knobs)):
        bins = np.linspace(space.low[j], space.high[j], 21)
        for method in METHODS:
            draws = KAPPA[(name, method, g)]
            if len(draws):
                ax.hist(draws[:, j], bins=bins, histtype="step", lw=2, color=METHOD_COLORS[method], label=method)
        ax.axvline(point[j], color=INK2, ls="--", lw=1)
        ax.set_title(knob, loc="left")
        ax.set_yticks([])
    np.atleast_1d(axes)[0].legend(loc="upper left", fontsize=8)
    np.atleast_1d(axes)[-1].text(point[-1], np.atleast_1d(axes)[-1].get_ylim()[1], " point fit", color=INK2,
                                 fontsize=8, va="top")
    fig.suptitle(f"Knob draws by tuning method: {name}, group {g}", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


FIGS["knob_draws"] = plot_knobs("ARMA-SV", GROUPS[0])
""")

md("""
## §4 Generate

For each (generator, method, group): `R_PANELS` panels of `T_SYN` months; panel *i* uses knob draw
*i* mod *M*.
""")

code("""
def synthetic(name, method, g):
    path = CACHE / f"syn_{slug(name)}_{method}_g{g}.npy"
    if path.exists() and not REBUILD:
        return np.load(path)
    kappa = KAPPA[(name, method, g)]
    if len(kappa) == 0:
        return None
    gen, anchor = connect.GENS[name], ANCHORS[(name, g)]
    base, panels = stable_seed(name, method, g, "syn"), []
    for i in range(R_PANELS):
        for attempt in range(5):
            try:
                panels.append(gen.simulate(anchor, kappa[i % len(kappa)], T_SYN, base + 1000 * i + attempt))
                break
            except ValueError:
                continue
        else:
            raise RuntimeError(f"{name}/{method}/g{g}: panel {i} failed 5 times")
    syn = np.stack(panels)
    np.save(path, syn)
    return syn


SYN = {cell: synthetic(*cell) for cell in tqdm(CELLS, desc="generating")}
print({cell: s.shape for cell, s in list(SYN.items())[:2] if s is not None})
""")

md("""
## §5 VAR helpers

Regressors x_t = [1, y_{t−1}, y_{t−2}] (9 values); B is 9 × 4. `pool` builds lags inside each
synthetic panel and never across panel boundaries.
""")

code("""
def lagged(panel, p=LAGS):
    \"\"\"(X, Y) for a VAR(p) with intercept: X rows are [1, y_{t-1}, ..., y_{t-p}].\"\"\"
    panel = np.asarray(panel, dtype=float)
    T = len(panel)
    X = np.hstack([np.ones((T - p, 1))] + [panel[p - lag:T - lag] for lag in range(1, p + 1)])
    return X, panel[p:]


def pool(syn):
    \"\"\"Stack lagged rows panel by panel.\"\"\"
    parts = [lagged(panel) for panel in syn]
    return np.vstack([X for X, _ in parts]), np.vstack([Y for _, Y in parts])


def ols(X, Y, w=None):
    \"\"\"(Weighted) least squares B = argmin sum_i w_i ||Y_i - X_i B||^2.\"\"\"
    if w is None:
        return np.linalg.lstsq(X, Y, rcond=None)[0]
    root = np.sqrt(np.asarray(w, dtype=float))[:, None]
    return np.linalg.lstsq(X * root, Y * root, rcond=None)[0]


def forecast(B, history, horizons):
    \"\"\"Iterated forecasts. history (..., LAGS, k) ends at the origin; returns {h: (..., k)}.\"\"\"
    hist, out = np.array(history, dtype=float), {}
    for step in range(1, max(horizons) + 1):
        X = np.concatenate([np.ones(hist.shape[:-2] + (1,))] + [hist[..., -lag, :] for lag in range(1, LAGS + 1)],
                           axis=-1)
        nxt = X @ B
        hist = np.concatenate([hist[..., 1:, :], nxt[..., None, :]], axis=-2)
        if step in horizons:
            out[step] = nxt
    return out
""")

code("""
# Unit tests: ols recovers a known VAR(2); forecast matches a hand-computed step; pool never crosses panels.
rng = np.random.default_rng(SEED)
B_true = np.vstack([np.full((1, 4), 0.1), 0.4 * np.eye(4) + 0.05, -0.2 * np.eye(4)])
y = np.zeros((5100, 4))
for t in range(2, len(y)):
    y[t] = np.concatenate([[1.0], y[t - 1], y[t - 2]]) @ B_true + rng.standard_normal(4)
B_hat = ols(*lagged(y[100:]))
assert np.abs(B_hat - B_true).max() < 0.05, np.abs(B_hat - B_true).max()
one_step = forecast(B_true, y[-2:], [1])[1]
assert np.allclose(one_step, np.concatenate([[1.0], y[-1], y[-2]]) @ B_true)
X_pool, _ = pool(np.stack([y[:50], y[50:100]]))
assert len(X_pool) == 2 * (50 - LAGS)
print(f"VAR helpers OK: max |B_hat - B| = {np.abs(B_hat - B_true).max():.3f}")
""")

md("""
## §6 Estimate the VARs

* `syn` (primary, zero-shot): OLS on the stacked synthetic panels only.
* `aug` (secondary): weighted OLS on the real fit-window rows plus synthetic rows weighted to total
  `AUG_RATIO` × the real row count.
* References: `real_ols` (OLS on the real fit window; every score is relative to it) and `hist_mean`
  (forecast 0, the fit-window mean: the floor).
""")

code("""
REF = "-"


def augmented(X_real, Y_real, X_syn, Y_syn, ratio):
    weights = np.concatenate([np.ones(len(X_real)), np.full(len(X_syn), ratio * len(X_real) / len(X_syn))])
    return ols(np.vstack([X_real, X_syn]), np.vstack([Y_real, Y_syn]), weights)


MODELS = {}
for g in GROUPS:
    X_real, Y_real = lagged(Z_fit[BLOCKS[g][1]].to_numpy())
    B_real = ols(X_real, Y_real)
    MODELS[(g, REF, REF, "real_ols")] = B_real
    MODELS[(g, REF, REF, "hist_mean")] = np.zeros_like(B_real)
    for name in connect.GENS:
        for method in METHODS:
            syn = SYN[(name, method, g)]
            if syn is None:
                continue
            X_syn, Y_syn = pool(syn)
            MODELS[(g, name, method, "syn")] = ols(X_syn, Y_syn)
            MODELS[(g, name, method, "aug")] = augmented(X_real, Y_real, X_syn, Y_syn, AUG_RATIO)
    # sanity: aug with AUG_RATIO = 0 equals real_ols
    assert np.allclose(augmented(X_real, Y_real, X_syn, Y_syn, 0.0), B_real, atol=1e-10)
print(f"{len(MODELS)} VARs estimated")
""")

md("""
## §6b Mixed corpora (option A)

Does a diverse corpus beat a single generator? Each mix pools whole panels from several generators
tuned with the **same** method. Mixes are defined by generator family, not by searching test scores:

* `MIX-all` (all 10), `MIX-multi` (DFM, BVAR and HH families: model links between series), `MIX-uni`
  (ARMA family and RS-OU: each series on its own).
* `MIX-noHH` (all but HH) is **test-informed**: it was added after the QUICK run showed HH's random
  mean breaks hurting its `prior`, `mdi_mcs` and `nre` corpora. Read it as a diagnostic, not a result.
* Equal size: a mix has `R_PANELS` panels split evenly across its members (the remainder goes to
  randomly chosen members), so comparing it with a single generator compares diversity at the same
  corpus size.
* `MIX-all-full` keeps every panel of all 10 generators (10× the size).
* `COMB-<mix>` (built in §7) averages the members' single-generator *forecasts*. Each member VAR saw a
  full corpus, so `COMB-all` uses as many panels as `MIX-all-full`: those two are the size-matched
  pair. With a linear VAR, pooled data is roughly a weighted average of the members' VARs, so a full
  pool that does not beat `COMB` adds nothing beyond forecast averaging.
""")

code("""
FULL_POOL = "MIX-all-full"
MIX_ROWS = []
for mix in mixing.MIXES:
    MIX_ROWS += [mix] + ([FULL_POOL] if mix == "MIX-all" else []) + ["COMB" + mix[3:]]

mix_rows = []
for g in GROUPS:
    X_real, Y_real = lagged(Z_fit[BLOCKS[g][1]].to_numpy())
    for method in METHODS:
        corpora = {name: SYN[(name, method, g)] for name in connect.GENS}
        requests = [(mix, members, R_PANELS) for mix, members in mixing.MIXES.items()]
        requests.append((FULL_POOL, mixing.MIXES["MIX-all"], None))
        for mix, members, size in requests:
            try:
                pooled = mixing.mix_panels(corpora, members, n_panels=size, seed=stable_seed(mix, method, g, "mix"))
            except ValueError as error:          # e.g. every member's tuning failed
                mix_rows.append(dict(group=g, method=method, mix=mix, panels=0, skipped=str(error)))
                continue
            X_syn, Y_syn = pool(pooled.panels)
            MODELS[(g, mix, method, "syn")] = ols(X_syn, Y_syn)
            MODELS[(g, mix, method, "aug")] = augmented(X_real, Y_real, X_syn, Y_syn, AUG_RATIO)
            mix_rows.append(dict(group=g, method=method, mix=mix, panels=len(pooled.panels),
                                 skipped=", ".join(pooled.skipped)))
mix_info = pd.DataFrame(mix_rows)

# sanity: a one-generator "mix" of a whole corpus reproduces that generator's VAR
_name, _method, _g = next(cell for cell in CELLS if SYN[cell] is not None)
_corpus = SYN[(_name, _method, _g)]
_single = mixing.mix_panels({_name: _corpus}, [_name], n_panels=len(_corpus), seed=0)
assert np.allclose(ols(*pool(_single.panels)), MODELS[(_g, _name, _method, "syn")], atol=1e-10)
print(f"{(mix_info['panels'] > 0).sum()} of {len(mix_info)} mixed corpora built; "
      f"{(mix_info['skipped'] != '').sum()} with a member skipped")
mix_info.pivot_table(index="mix", columns="method", values="panels", aggfunc="min").reindex(
    [r for r in MIX_ROWS if not r.startswith("COMB")])
""")

md("""
## §7 Forecast

Frozen coefficients, history up to each origin (2015-12 … 2025-09, 118 origins), horizons 1, 3, 6
and 12 months. A missing *context* value is filled with the previous value; a cell whose *target* is
missing is skipped for every model.
""")

code("""
origins = pd.date_range(FIRST_ORIGIN, LAST_ORIGIN, freq="MS")
assert len(origins) == 118
frames = []
for g in GROUPS:
    members = BLOCKS[g][1]
    context = Z[members].ffill()                 # only past values are carried forward
    positions = Z.index.get_indexer(origins)
    history = np.stack([context.to_numpy()[i - LAGS + 1:i + 1] for i in positions])
    # sanity: every forecast uses only history up to its origin
    assert all(context.index[i - LAGS + 1:i + 1].max() == origin for i, origin in zip(positions, origins))
    targets = {h: Z[members].reindex(origins + pd.DateOffset(months=h)).to_numpy() for h in HORIZONS}
    for (group, name, method, variant), B in MODELS.items():
        if group != g:
            continue
        predictions = forecast(B, history, HORIZONS)
        for h in HORIZONS:
            frames.append(pd.DataFrame({
                "group": g, "generator": name, "method": method, "variant": variant,
                "series": np.tile(members, len(origins)), "origin": np.repeat(origins, len(members)),
                "h": h, "y_true": targets[h].ravel(), "y_pred": predictions[h].ravel(),
            }))
forecasts = pd.concat(frames, ignore_index=True)
skipped = int(forecasts["y_true"].isna().sum())
forecasts = forecasts.dropna(subset=["y_true"])

# COMB-<mix>: average the members' single-generator forecasts (the baseline for each mix)
singles = forecasts[forecasts["generator"].isin(list(connect.GENS))]
CELL_KEYS = ["group", "method", "variant", "series", "origin", "h"]
combined = []
for mix, members in mixing.MIXES.items():
    part = singles[singles["generator"].isin(members)]
    assert (part.groupby(CELL_KEYS)["y_true"].nunique() == 1).all(), "members disagree on a target"
    comb = part.groupby(CELL_KEYS, as_index=False).agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"))
    combined.append(comb.assign(generator="COMB" + mix[3:]))
forecasts = pd.concat([forecasts] + combined, ignore_index=True)
assert forecasts["y_pred"].notna().all()
print(f"{len(forecasts):,} forecasts; {skipped:,} skipped for a missing target")
forecasts.head()
""")

md("""
## §8 Accuracy

**Relative RMSE** = RMSE over origins ÷ `real_ols` RMSE, per series and horizon. **Group score** =
geometric mean over 4 series × 4 horizons. **Overall score** = geometric mean over groups. Below 1
beats the real-data VAR; lower is better.
""")

code("""
KEYS = ["group", "generator", "method", "variant"]
rmse = (forecasts.assign(se=(forecasts["y_pred"] - forecasts["y_true"]) ** 2)
        .groupby(KEYS + ["series", "h"])["se"].mean().pow(0.5).rename("rmse").reset_index())
baseline = rmse[rmse["variant"] == "real_ols"].set_index(["group", "series", "h"])["rmse"]
rmse["rel"] = rmse["rmse"].to_numpy() / baseline.reindex(pd.MultiIndex.from_frame(rmse[["group", "series", "h"]])).to_numpy()
group_scores = rmse.groupby(KEYS)["rel"].apply(geomean).rename("score").reset_index()
overall = (group_scores.groupby(["generator", "method", "variant"])
           .agg(score=("score", geomean), n_groups=("group", "nunique")).reset_index())
FLOOR = float(overall.query("variant == 'hist_mean'")["score"].iloc[0])
corpora_scores = overall[overall["variant"].isin(["syn", "aug"])]
combos = corpora_scores[corpora_scores["generator"].isin(list(connect.GENS))]       # single generators
mix_combos = corpora_scores[corpora_scores["generator"].isin(MIX_ROWS)]             # §8b
assert len(combos) + len(mix_combos) == len(corpora_scores)
print(f"hist_mean (floor) overall score: {FLOOR:.3f}")
combos.sort_values("score").head(10)
""")

code("""
def score_table(variant, source=None, rows=None):
    source = combos if source is None else source
    table = source[source["variant"] == variant].pivot(index="generator", columns="method", values="score")
    return table.reindex(index=list(connect.GENS) if rows is None else rows, columns=METHODS)


def draw_heatmap(ax, table, title, norm):
    values = np.log2(table.to_numpy(dtype=float))
    image = ax.imshow(values, cmap=SCORE_CMAP, norm=norm, aspect="auto")
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=30, ha="right")
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.grid(False)
    for (i, j), v in np.ndenumerate(table.to_numpy(dtype=float)):
        if np.isfinite(v):
            dark = abs(norm(np.log2(v)) - 0.5) > 0.35
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8, color="white" if dark else INK)
    ax.set_title(title, loc="left")
    return image


def score_norm(*tables):
    extreme = max(np.nanmax(np.abs(np.log2(t.to_numpy(dtype=float)))) for t in tables)
    extreme = max(extreme, np.log2(1.03))
    return TwoSlopeNorm(vmin=-extreme, vcenter=0.0, vmax=extreme)


def score_colorbar(fig, image, axes, norm):
    colorbar = fig.colorbar(image, ax=axes, shrink=0.8, label="relative RMSE (log scale)")
    ticks = np.array([0.25, 0.5, 0.8, 0.9, 0.95, 0.98, 1.0, 1.02, 1.05, 1.1, 1.25, 2.0, 4.0, 8.0])
    ticks = ticks[(np.log2(ticks) >= norm.vmin) & (np.log2(ticks) <= norm.vmax)]
    colorbar.set_ticks(np.log2(ticks), labels=[f"{t:g}" for t in ticks])


syn_table, aug_table = score_table("syn"), score_table("aug")
norm = score_norm(syn_table, aug_table)
fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
draw_heatmap(axes[0], syn_table, "syn: synthetic only (zero-shot)", norm)
image = draw_heatmap(axes[1], aug_table, "aug: synthetic + real", norm)
score_colorbar(fig, image, axes, norm)
fig.suptitle(f"Overall score by generator and tuning method (real_ols = 1; floor: hist_mean = {FLOOR:.2f})",
             x=0.01, ha="left", fontweight="bold")
FIGS["heatmap_overall"] = fig
""")

code("""
best_syn = combos[combos["variant"] == "syn"].nsmallest(1, "score").iloc[0]
best_aug = combos[combos["variant"] == "aug"].nsmallest(1, "score").iloc[0]
beat_floor = int((syn_table < FLOOR).sum().sum())
display(Markdown(
    f"**Takeaway.** Best zero-shot corpus: **{best_syn.generator} / {best_syn.method}** "
    f"(score {best_syn.score:.2f}); {beat_floor} of {syn_table.notna().sum().sum()} syn cells beat the "
    f"hist_mean floor ({FLOOR:.2f}). Best augmented: **{best_aug.generator} / {best_aug.method}** "
    f"({best_aug.score:.2f}; below 1 means mixing in this corpus improved on real data alone)."
))
""")

code("""
def best_method_by_group(variant):
    best = combos[combos["variant"] == variant].sort_values("score").groupby("generator")["method"].first()
    picked = group_scores.merge(best.rename("method").reset_index(), on=["generator", "method"])
    table = picked[picked["variant"] == variant].pivot(index="generator", columns="group", values="score")
    table = table.reindex(index=list(connect.GENS))
    table.index = [f"{name} ({best.get(name, '-')})" for name in table.index]
    table.columns = [f"{g} {BLOCKS[g][0].split(' ')[0]}" for g in table.columns]
    return table


by_group = {variant: best_method_by_group(variant) for variant in ("syn", "aug")}
norm = score_norm(*by_group.values())
fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
for ax, (variant, table) in zip(axes, by_group.items()):
    image = draw_heatmap(ax, table, f"{variant}: each generator with its best method", norm)
score_colorbar(fig, image, axes, norm)
fig.suptitle("Group score by FRED-MD group (real_ols = 1)", x=0.01, ha="left", fontweight="bold")
FIGS["heatmap_groups"] = fig
""")

code("""
singles_by_group = group_scores[group_scores["generator"].isin(list(connect.GENS))]
group_best = (singles_by_group[singles_by_group["variant"] == "syn"].sort_values("score").groupby("group").first())
display(Markdown("**Takeaway.** Best zero-shot corpus per group: " + "; ".join(
    f"group {g}: {row.generator}/{row.method} ({row.score:.2f})" for g, row in group_best.iterrows()) + "."))
""")

code("""
def method_summary(variant):
    table = score_table(variant)
    return pd.DataFrame({"mean": table.apply(lambda c: geomean(c.dropna())), "min": table.min(),
                         "max": table.max()}).reindex(METHODS)


fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
above, below = dict(xytext=(2, 2), va="bottom"), dict(xytext=(2, -2), va="top")
for ax, variant in zip(axes, ("syn", "aug")):
    summary = method_summary(variant).dropna()
    x = np.arange(len(summary))
    ax.vlines(x, summary["min"], summary["max"], color=INK2, lw=1.5)
    ax.scatter(x, summary["mean"], s=90, color=[METHOD_COLORS[m] for m in summary.index], zorder=3,
               edgecolor=SURFACE, linewidth=2)
    for xi, value in zip(x, summary["mean"]):
        ax.annotate(f"{value:.2f}", (xi, value), xytext=(9, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK)
    ax.axhline(1.0, color=INK2, lw=1)
    ax.axhline(FLOOR, color=INK2, lw=1, ls="--")
    for label, level, place in (("real_ols", 1.0, below if FLOOR > 1 else above),
                                ("hist_mean", FLOOR, above if FLOOR > 1 else below)):
        ax.annotate(label, xy=(0, level), xycoords=("axes fraction", "data"), textcoords="offset points",
                    fontsize=8, color=INK2, **place)
    ax.set_xticks(x, summary.index)
    ax.set_xlim(-0.5, len(x) - 0.5)
    ax.set_title(variant, loc="left")
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("overall score")
fig.suptitle("Do the tuning methods help? Dots: geometric mean over generators; lines: min to max",
             x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
FIGS["methods"] = fig
""")

code("""
syn_methods = method_summary("syn")["mean"]
gain = syn_methods.drop("prior", errors="ignore") / syn_methods.get("prior", np.nan) - 1
display(Markdown(
    f"**Takeaway.** Relative to the untuned `prior` baseline (syn {syn_methods.get('prior', np.nan):.2f}), "
    + ", ".join(f"`{m}` changes the zero-shot score by {100 * v:+.0f}%" for m, v in gain.items())
    + ". Negative is better."
))
""")

code("""
by_h = (rmse.groupby(["generator", "method", "variant", "h"])["rel"].apply(geomean).rename("score").reset_index())
top3 = combos[combos["variant"] == "syn"].nsmallest(3, "score")
fig, ax = plt.subplots(figsize=(8, 4.5))
for color, (_, row) in zip(LINE_COLORS, top3.iterrows()):
    line = by_h.query("generator == @row.generator and method == @row.method and variant == 'syn'")
    label = f"{row.generator} / {row.method}"
    ax.plot(line["h"], line["score"], marker="o", ms=8, color=color, label=label)
    ax.annotate(label, (line["h"].iloc[-1], line["score"].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=8, color=INK)
floor_line = by_h.query("variant == 'hist_mean'")
ax.plot(floor_line["h"], floor_line["score"], color=INK2, ls="--", lw=1.5, label="hist_mean")
ax.axhline(1.0, color=INK2, lw=1.5, label="real_ols")
ax.set_xticks(HORIZONS)
ax.set_xlabel("horizon (months)")
ax.set_ylabel("relative RMSE (geometric mean)")
ax.set_xlim(0.5, max(HORIZONS) + 3.5)
ax.legend(loc="upper left", fontsize=8)
ax.set_title("Top 3 zero-shot corpora by horizon", loc="left")
fig.tight_layout()
FIGS["horizons"] = fig
""")

code("""
first = top3.iloc[0]
line = by_h.query("generator == @first.generator and method == @first.method and variant == 'syn'").set_index("h")
display(Markdown(
    f"**Takeaway.** The best zero-shot corpus ({first.generator}/{first.method}) scores "
    f"{line['score'].iloc[0]:.2f} at h=1 and {line['score'].iloc[-1]:.2f} at h={HORIZONS[-1]}; "
    f"hist_mean scores {floor_line['score'].iloc[0]:.2f} and {floor_line['score'].iloc[-1]:.2f}."
))
""")

md("""
### Optional: Diebold–Mariano tests (descriptive only)

Top 5 zero-shot corpora against `real_ols`, per horizon. Loss at each origin = mean squared error
over the groups and series; Newey–West variance with 11 lags; Harvey–Leybourne–Newbold small-sample
correction; two-sided *t*(T−1) p-values. Positive statistic = the corpus forecasts worse than `real_ols`.
""")

code("""
def per_origin_loss(generator, method, variant, h):
    rows = forecasts[(forecasts["generator"] == generator) & (forecasts["method"] == method)
                     & (forecasts["variant"] == variant) & (forecasts["h"] == h)]
    return ((rows["y_pred"] - rows["y_true"]) ** 2).groupby(rows["origin"]).mean()


def diebold_mariano(d, h, lags=11):
    d = np.asarray(d, dtype=float)
    T, centered = len(d), d - d.mean()
    variance = centered @ centered / T
    for lag in range(1, lags + 1):
        variance += 2 * (1 - lag / (lags + 1)) * (centered[lag:] @ centered[:-lag]) / T
    statistic = d.mean() / np.sqrt(variance / T)
    statistic *= np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return statistic, 2 * stats.t.sf(abs(statistic), df=T - 1)


dm_rows = []
for _, row in combos[combos["variant"] == "syn"].nsmallest(5, "score").iterrows():
    for h in HORIZONS:
        corpus, reference = per_origin_loss(row.generator, row.method, "syn", h), per_origin_loss(REF, REF, "real_ols", h)
        d = (corpus - reference).dropna()
        statistic, p_value = diebold_mariano(d, h)
        dm_rows.append({"corpus": f"{row.generator} / {row.method}", "h": h, "DM (HLN)": statistic, "p": p_value})
dm_table = pd.DataFrame(dm_rows).pivot(index="corpus", columns="h", values=["DM (HLN)", "p"])
dm_table.round(3)
""")

md("""
## §8b Mixed corpora vs single generators

Heatmap: every mix (equal size), the full pool and each forecast combination, per tuning method.
Dot plot: for each mix definition, geometric mean over methods of the typical member (all member ×
method cells), the **best member per method** (an oracle: a different member may win under each
method, picked after seeing the test scores), the equal-size mix and `COMB`. Only methods for which
every column exists are averaged, so the four are comparable.
""")

code("""
mix_tables = {variant: score_table(variant, mix_combos, MIX_ROWS) for variant in ("syn", "aug")}
for table in mix_tables.values():
    assert set(table.dropna(how="all").index) == set(mix_combos["generator"]), "a mix row was dropped"
norm = score_norm(*mix_tables.values())
fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
for ax, (variant, table) in zip(axes, mix_tables.items()):
    image = draw_heatmap(ax, table, f"{variant}: mixes and forecast combinations", norm)
    for row in range(2, len(MIX_ROWS) - 1):
        if MIX_ROWS[row].startswith("COMB"):
            ax.axhline(row + 0.5, color=SURFACE, lw=3)
score_colorbar(fig, image, axes, norm)
fig.suptitle("Overall score of mixed corpora (real_ols = 1)", x=0.01, ha="left", fontweight="bold")
FIGS["heatmap_mixes"] = fig
""")

code("""
COMPARE = ["members (mean)", "best member", "mix", "COMB"]          # legend: best member = per-method oracle
COMPARE_COLORS = dict(zip(COMPARE, ["#257de0", "#f47230", "#00b894", "#f2a600"]))


def mix_comparison(variant):
    singles_table, mixes_table = score_table(variant), mix_tables[variant]
    rows = []
    for mix, members in mixing.MIXES.items():
        member_scores = singles_table.loc[list(members)]
        columns = pd.DataFrame({"members": member_scores.mean(), "mix": mixes_table.loc[mix],
                                "comb": mixes_table.loc["COMB" + mix[3:]]})
        common = columns.dropna().index                    # methods present in every column
        rows.append({"definition": mix, "methods": len(common),
                     "members (mean)": geomean(member_scores[common].stack().dropna()),
                     "best member": geomean(member_scores[common].min()),
                     "mix": geomean(mixes_table.loc[mix, common]),
                     "COMB": geomean(mixes_table.loc["COMB" + mix[3:], common])})
    return pd.DataFrame(rows).set_index("definition")


comparison = {variant: mix_comparison(variant) for variant in ("syn", "aug")}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
offsets = np.linspace(-0.27, 0.27, len(COMPARE))
for ax, (variant, table) in zip(axes, comparison.items()):
    x = np.arange(len(table))
    for offset, column in zip(offsets, COMPARE):
        ax.scatter(x + offset, table[column], s=80, color=COMPARE_COLORS[column], label=column, zorder=3,
                   edgecolor=SURFACE, linewidth=2)
    ax.axhline(1.0, color=INK2, lw=1)
    ax.axhline(FLOOR, color=INK2, lw=1, ls="--")
    ax.set_xticks(x, table.index)
    ax.set_title(variant, loc="left")
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("overall score (geometric mean over methods)")
axes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
fig.suptitle("Does mixing generators help? Solid line: real_ols; dashed: hist_mean",
             x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
FIGS["mixes"] = fig
pd.concat(comparison, names=["variant"]).round(4)
""")

code("""
def mix_sentence(variant):
    row = comparison[variant].loc["MIX-all"]
    full = geomean(mix_tables[variant].loc[FULL_POOL].dropna())
    verdict = "beats" if full < row["COMB"] else "does not beat"
    return (f"{variant}: at equal size, `MIX-all` {row['mix']:.3f} vs the typical member "
            f"{row['members (mean)']:.3f} and the per-method best member (oracle) {row['best member']:.3f}. "
            f"With all panels, the full pool {full:.3f} {verdict} `COMB-all` {row['COMB']:.3f} (forecast averaging)")


display(Markdown("**Takeaway.** " + ". ".join(mix_sentence(v) for v in ("syn", "aug"))
                 + ". Below 1 beats the real-data VAR; differences under about 0.005 are within noise at "
                 "this budget (see the Diebold–Mariano tests below)."))
""")

md("Diebold–Mariano tests for the 5 best mix or `COMB` rows (selected on test scores, so descriptive only).")

code("""
dm_mix_rows = []
for _, row in mix_combos[mix_combos["variant"] == "syn"].nsmallest(5, "score").iterrows():
    for h in HORIZONS:
        d = (per_origin_loss(row.generator, row.method, "syn", h) - per_origin_loss(REF, REF, "real_ols", h)).dropna()
        statistic, p_value = diebold_mariano(d, h)
        dm_mix_rows.append({"corpus": f"{row.generator} / {row.method}", "h": h, "DM (HLN)": statistic, "p": p_value})
pd.DataFrame(dm_mix_rows).pivot(index="corpus", columns="h", values=["DM (HLN)", "p"]).round(3)
""")

md("## §9 Export")

code("""
RESULTS.mkdir(parents=True, exist_ok=True)
combos.sort_values(["variant", "score"]).to_csv(RESULTS / "overall_scores.csv", index=False)
is_single = group_scores["generator"].isin(list(connect.GENS) + [REF])
group_scores[is_single].to_csv(RESULTS / "group_scores.csv", index=False)
group_scores[~is_single].to_csv(RESULTS / "mix_group_scores.csv", index=False)
mix_combos.sort_values(["variant", "score"]).to_csv(RESULTS / "mix_scores.csv", index=False)
pd.concat(comparison, names=["variant"]).to_csv(RESULTS / "mix_comparison.csv")
mix_info.to_csv(RESULTS / "mix_corpora.csv", index=False)
diagnostics.to_csv(RESULTS / "tuning_diagnostics.csv", index=False)
fit_status.to_csv(RESULTS / "fit_status.csv", index=False)
for name, figure in FIGS.items():
    figure.savefig(RESULTS / f"{name}.pdf", bbox_inches="tight")
print("wrote", sorted(path.name for path in RESULTS.iterdir()))
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
nbf.write(nb, OUT)
print(f"wrote {OUT} ({len(cells)} cells)")
