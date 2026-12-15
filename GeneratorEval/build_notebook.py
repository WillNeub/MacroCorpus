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

**Question: does synthetic data from our generators help a forecaster, especially when real data is
scarce?**

For each FRED-MD group (a block of 4 series), each of the 10 generators and each of the 5 tuning
methods, and for three amounts of real training data (**full** 1962–2015, **10y** 2006–2015,
**5y** 2011–2015):

1. fit and tune the generator on that window only, and simulate 100 synthetic panels;
2. train a VAR(2) on the synthetic panels only (**syn**) and on synthetic + real (**aug**);
3. forecast the real 2016–2025 data (frozen coefficients, horizons 1, 3, 6, 12 months).

Every score is the RMSE relative to the same VAR trained on the window's real data alone
(**real_ols = 1**; below 1 = the synthetic data helped). `hist_mean` (always forecast the window's
mean) is the no-model floor. Headline scores leave out every forecast whose target month or input
months fall in Feb 2020 – Jun 2021 (COVID: at h=1 that removes targets Feb 2020 – Aug 2021, more at
longer horizons), which otherwise dominate the errors; §5 shows why. "Best" generators below are
picked on these test scores, so they describe this test rather than a selection rule.

The method (windows, VAR, COVID mask, scores) is in `evaluation.py`; the generators and tuning are in
`connect.py`; both are unit-tested. Expensive steps are cached under `cache/`. Run from `GeneratorEval/`.
""")

md("## §0 Setup")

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
from tqdm.auto import tqdm

import connect
import evaluation as ev
from macrocal.data import load_fredmd_transformed

warnings.filterwarnings("ignore")  # statsmodels/arch convergence chatter; failures are recorded explicitly

SEED = 2026
QUICK = True                              # first pass: 3 groups, small budgets
GROUPS = [1, 6, 7] if QUICK else list(range(1, 9))
WINDOWS = list(ev.WINDOWS)                # full, 10y, 5y
METHODS = ["prior", "pointfit", "mdi_mcs", "npe", "nre"]
M, R_PANELS, T_SYN = 100, 100, 240        # knob draws, synthetic panels per corpus, months per panel
N_SIM = 150 if QUICK else 400
MCS_CONFIGS, MCS_RUNS = (8, 6) if QUICK else (16, 10)
AUG_RATIO = 1.0                           # synthetic rows weigh as much as the real rows in total
HORIZONS = [1, 3, 6, 12]
ORIGINS = pd.date_range("2015-12-01", "2025-09-01", freq="MS")
REBUILD = False

SMOKE = os.environ.get("GENEVAL_SMOKE") == "1"   # GENEVAL_SMOKE=1 runs every section in a few minutes
if SMOKE:
    GROUPS, M, N_SIM, (MCS_CONFIGS, MCS_RUNS), R_PANELS = [6], 20, 60, (4, 3), 10

BUDGET = dict(
    mcs_configs=MCS_CONFIGS, mcs_runs=MCS_RUNS, mcs_bootstrap=500, n_sim=N_SIM,
    npe_epochs=50 if (QUICK or SMOKE) else 100, sbc_pairs=10 if (QUICK or SMOKE) else 30,
    nre_chains=4, nre_burn_in=300 if SMOKE else 1000,
)
RUN = "smoke" if SMOKE else "quick" if QUICK else "full"
SETTINGS = zlib.crc32(json.dumps([M, R_PANELS, T_SYN, BUDGET, SEED, "standardize-per-window"]).encode())
CACHE = Path("cache") / f"{RUN}_{SETTINGS:08x}"           # new settings never reuse stale results
RESULTS = CACHE / "results" if SMOKE else Path("results") / ("quick" if QUICK else "")
CACHE.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
WINDOW_COLORS = dict(zip(WINDOWS, ["#257de0", "#f47230", "#00b894"]))
plt.rcParams.update({
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False,
})
FIGS = {}


def slug(name):
    return name.replace("-", "").lower()


def seed(*parts):
    return SEED + zlib.crc32("|".join(map(str, parts)).encode()) % 1_000_000


def cached(path, build):
    \"\"\"Load a pickle if present (and not REBUILD); otherwise build it and save it.\"\"\"
    if path.exists() and not REBUILD:
        return pickle.loads(path.read_bytes())
    value = build()
    path.write_bytes(pickle.dumps(value))
    return value


print(f"run={RUN}  groups={GROUPS}  windows={WINDOWS}  cache={CACHE}  results={RESULTS}")
""")

md("""
## §1 Data

FRED-MD (vintage 2026-10), each series transformed by its FRED-MD code. Each window is standardized
with **its own** mean and standard deviation (the test data uses the same constants), so a short
window carries no information from the longer history.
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
raw = load_fredmd_transformed(series=[s for _, members in BLOCKS.values() for s in members])
assert not ev.window(raw, "full").isna().any().any(), "the training period must be complete"
Z = {w: ev.standardize(raw, w) for w in WINDOWS}       # window -> all months, in that window's units


def block(g, w):
    \"\"\"Real training data of group g in window w (dated frame, 4 columns).\"\"\"
    return ev.window(Z[w], w)[BLOCKS[g][1]]


pd.DataFrame({"group": g, "name": BLOCKS[g][0], "series": ", ".join(BLOCKS[g][1])} for g in GROUPS).set_index("group")
""")

md("""
## §2 Fit, tune and simulate (per window)

Each generator is fitted to each group **on the window only**, then each tuning method draws `M`
knob settings around that fit (`prior` uniform over the knob ranges, `pointfit` the fit itself,
`mdi_mcs`, `npe` and `nre` calibrated). Panel *i* of a corpus uses knob draw *i*. A cell whose tuning
fails is recorded and left out.
""")

code("""
def fit(name, g, w):
    return cached(CACHE / f"fit_{slug(name)}_g{g}_{w}.pkl", lambda: connect.GENS[name].fit(block(g, w)))


def tune(name, method, g, w):
    path = CACHE / f"tune_{slug(name)}_{method}_g{g}_{w}.npz"
    if path.exists() and not REBUILD:
        saved = np.load(path)
        return saved["kappa"], json.loads(str(saved["diag"]))
    gen, anchor, data, start = connect.GENS[name], fit(name, g, w), block(g, w).to_numpy(), time.time()
    try:
        bank = None
        if method in ("npe", "nre"):          # npe and nre share one simulation bank
            bank = cached(CACHE / f"bank_{slug(name)}_g{g}_{w}.pkl", lambda: connect.simulation_bank(
                gen, anchor, data, N_SIM, seed(name, "bank", g, w)))
        with contextlib.redirect_stdout(io.StringIO()):   # sbi prints a line per training epoch
            kappa, diag = connect.tune(gen, anchor, data, method, M, BUDGET, seed(name, method, g, w), bank=bank)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
        kappa, diag = np.empty((0, len(gen.knobs))), {"method": method, "error": f"{type(error).__name__}: {error}"[:300]}
    diag["seconds"] = round(time.time() - start, 1)
    np.savez(path, kappa=kappa, diag=json.dumps(diag, default=float))
    return kappa, diag


def simulate(name, method, g, w, kappa):
    path = CACHE / f"syn_{slug(name)}_{method}_g{g}_{w}.npy"
    if path.exists() and not REBUILD:
        return np.load(path)
    gen, anchor, base = connect.GENS[name], fit(name, g, w), seed(name, method, g, w, "syn")
    panels = []
    for i in range(R_PANELS):
        for attempt in range(5):
            try:
                panels.append(gen.simulate(anchor, kappa[i % len(kappa)], T_SYN, base + 1000 * i + attempt))
                break
            except ValueError:
                continue
        else:
            raise RuntimeError(f"{name}/{method}/g{g}/{w}: panel {i} failed 5 times")
    np.save(path, np.stack(panels))
    return np.stack(panels)


CELLS = [(name, method, g, w) for w in WINDOWS for g in GROUPS for name in connect.GENS for method in METHODS]
SYN, fit_rows, diag_rows = {}, [], []
for name, method, g, w in tqdm(CELLS, desc="fit, tune, simulate"):
    if method == METHODS[0]:
        anchor = fit(name, g, w)
        fit_rows.append({"window": w, "group": g, "generator": name,
                         "status": ", ".join(f for f in ("fallback", "guard") if anchor.status[f]) or "ok"})
    kappa, diag = tune(name, method, g, w)
    diag_rows.append({"window": w, "group": g, "generator": name, **diag})
    if len(kappa):
        SYN[(name, method, g, w)] = simulate(name, method, g, w, kappa)
fit_status, diagnostics = pd.DataFrame(fit_rows), pd.DataFrame(diag_rows)
if "error" not in diagnostics:
    diagnostics["error"] = np.nan
print(f"{len(SYN)} of {len(CELLS)} corpora built")
""")

code("""
# Fits that needed a fallback or the stationarity guard, and tuning cells that failed, per window.
flagged = fit_status[fit_status["status"] != "ok"]
failed = diagnostics[diagnostics["error"].notna()]
display(pd.DataFrame({
    "fits flagged": flagged.groupby("window").size(), "tuning cells failed": failed.groupby("window").size(),
}).reindex(WINDOWS).fillna(0).astype(int))
pd.concat([flagged.assign(issue=flagged["status"]), failed.assign(issue=failed["error"])])[
    ["window", "group", "generator", "issue"]].reset_index(drop=True)
""")

code("""
# Did the calibrated methods learn anything? Mean over groups and generators. NPE coverage near 0.9 =
# calibrated; NRE accuracy 0.5 = learned nothing; an MCS survivor ratio of 1 = nothing was ruled out.
DIAG = {"mcs_survivor_ratio": "MCS survivors", "npe_sbc_coverage_90": "NPE coverage", "nre_classifier_score": "NRE accuracy"}
present = [column for column in DIAG if column in diagnostics]
diagnostics.groupby("window")[present].mean().reindex(WINDOWS).rename(columns=DIAG).round(2)
""")

md("""
## §3 Train the VARs and forecast

Per window and group: `real_ols` (real window data), `hist_mean` (the window's mean), and for every
corpus `syn` (synthetic panels only) and `aug` (real + synthetic). Forecasts use only data up to each
origin (a missing input is filled with the previous value; a missing target is skipped).
""")

code("""
REF = "-"
MODELS = {}
for w in WINDOWS:
    for g in GROUPS:
        real = block(g, w).to_numpy()
        X_real, Y_real = ev.lagged(real)
        MODELS[(w, g, REF, REF, "real_ols")] = ev.ols(X_real, Y_real)
        MODELS[(w, g, REF, REF, "hist_mean")] = ev.mean_model(real)
        for name in connect.GENS:
            for method in METHODS:
                if (name, method, g, w) in SYN:
                    X_syn, Y_syn = ev.pool(SYN[(name, method, g, w)])
                    MODELS[(w, g, name, method, "syn")] = ev.ols(X_syn, Y_syn)
                    MODELS[(w, g, name, method, "aug")] = ev.augmented(X_real, Y_real, X_syn, Y_syn, AUG_RATIO)

frames = []
for w, g in [(w, g) for w in WINDOWS for g in GROUPS]:
    members = BLOCKS[g][1]
    context = Z[w][members].ffill()                # only past values are carried forward
    positions = Z[w].index.get_indexer(ORIGINS)
    assert all(context.index[i] == origin for i, origin in zip(positions, ORIGINS)), "history ends at the origin"
    history = np.stack([context.to_numpy()[i - ev.LAGS + 1:i + 1] for i in positions])
    targets = {h: Z[w][members].reindex(ORIGINS + pd.DateOffset(months=h)).to_numpy() for h in HORIZONS}
    for (window_, group, name, method, variant), B in MODELS.items():
        if group == g and window_ == w:
            predictions = ev.forecast(B, history, HORIZONS)
            for h in HORIZONS:
                frames.append(pd.DataFrame({
                    "window": w, "group": g, "generator": name, "method": method, "variant": variant,
                    "series": np.tile(members, len(ORIGINS)), "origin": np.repeat(ORIGINS, len(members)), "h": h,
                    "y_true": targets[h].ravel(), "y_pred": predictions[h].ravel()}))
forecasts = pd.concat(frames, ignore_index=True).dropna(subset=["y_true"])
forecasts["covid"] = ev.touches_covid(pd.DatetimeIndex(forecasts["origin"]), forecasts["h"].to_numpy())
print(f"{len(MODELS)} VARs, {len(forecasts):,} forecasts ({forecasts['covid'].mean():.0%} touch COVID)")
""")

md("""
## §4 Scores

Relative RMSE per series and horizon → geometric mean over the group's 4 series × 4 horizons →
geometric mean over groups. Computed on three samples: all forecasts, **ex-COVID** (the headline) and
COVID only (the forecasts the mask removes; descriptive). The table: each generator's ex-COVID score,
geometric mean over its tuning methods; `cells` counts the (method, group) scores behind it, and a
generator with fewer than the others (a failed tuning cell) is flagged.
""")

code("""
SAMPLES = {"all": forecasts, "ex-COVID": forecasts[~forecasts["covid"]], "COVID only": forecasts[forecasts["covid"]]}
group_scores, overall = [], []
for sample, part in SAMPLES.items():
    rel = ev.relative_rmse(part)
    assert rel["rel"].notna().all(), "every score needs a real_ols baseline"
    groups, total = ev.scores(rel)
    group_scores.append(groups.assign(sample=sample))
    overall.append(total.assign(sample=sample))
group_scores, overall = pd.concat(group_scores), pd.concat(overall)

HEADLINE = "ex-COVID"
corpora = overall[(overall["sample"] == HEADLINE) & overall["variant"].isin(["syn", "aug"])]
floor = overall[(overall["sample"] == HEADLINE) & (overall["variant"] == "hist_mean")].set_index("window")["score"]
by_generator = (corpora.groupby(["window", "variant", "generator"])
                .agg(score=("score", ev.geomean), cells=("n_groups", "sum")).reset_index())
complete = len(METHODS) * len(GROUPS)
incomplete = by_generator[by_generator["cells"] < complete]
if len(incomplete):
    print(f"Incomplete (fewer than {complete} method x group scores; failed tuning):")
    display(incomplete)
by_generator.pivot_table(index="generator", columns=["variant", "window"], values="score")[
    [(v, w) for v in ("syn", "aug") for w in WINDOWS]].reindex(list(connect.GENS)).round(3)
""")

md("""
## §5 Results

### Does synthetic data help, and more so when real data is scarce?

Each dot is one generator's score (geometric mean over its tuning methods and the groups) for one
training window. Left of the line at 1 = better than the VAR trained on the same real data alone.
Rows are sorted by the 5y aug score.
""")

code("""
order = by_generator[(by_generator["window"] == WINDOWS[-1]) & (by_generator["variant"] == "aug")].sort_values(
    "score", ascending=False)["generator"].tolist()
rows = order + ["hist_mean (no model)"]
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
for ax, variant in zip(axes, ("syn", "aug")):
    table = by_generator[by_generator["variant"] == variant].pivot(index="generator", columns="window", values="score")
    table.loc["hist_mean (no model)"] = floor
    table = table.reindex(index=rows, columns=WINDOWS)
    y = np.arange(len(rows))
    ax.hlines(y, table.min(axis=1), table.max(axis=1), color=GRID, lw=3, zorder=1)
    for w in WINDOWS:
        ax.scatter(table[w], y, s=60, color=WINDOW_COLORS[w], label=f"{w} ({len(ev.window(Z[w], w))} months)", zorder=3,
                   edgecolor="white", linewidth=1.5)
    ax.axvline(1.0, color=INK2, lw=1)
    ax.axhline(len(order) - 0.5, color=GRID, lw=1)
    ax.set_yticks(y, rows)
    ax.set_xlabel("RMSE relative to the real-data VAR (ex-COVID)")
    ax.set_title({"syn": "syn: VAR trained on synthetic data only", "aug": "aug: synthetic + real"}[variant])
    ax.grid(axis="y", visible=False)
axes[1].legend(title="real training data", loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8,
               title_fontsize=8)
fig.suptitle("Synthetic data vs real data alone, by amount of real data", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
FIGS["help_by_window"] = fig
""")

code("""
def best(variant, w):
    rows = by_generator[(by_generator["variant"] == variant) & (by_generator["window"] == w)]
    top = rows.nsmallest(1, "score").iloc[0]
    return top["generator"], top["score"], int((rows["score"] < 1).sum())


lines = []
for w in WINDOWS:
    (syn_name, syn_score, syn_count), (aug_name, aug_score, aug_count) = best("syn", w), best("aug", w)
    lines.append(f"* **{w}**: aug lowest {aug_name} {aug_score:.3f} ({aug_count} of {len(connect.GENS)} generators "
                 f"below 1); syn lowest {syn_name} {syn_score:.3f} ({syn_count} below 1); hist_mean {floor[w]:.3f}.")
display(Markdown("**Takeaway** (lowest = picked on test scores, descriptive).\\n" + "\\n".join(lines)))
""")

md("""
### Does the tuning method matter?

Shortest window (5y). Grey dots: the 10 generators; black: their geometric mean.
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, variant in zip(axes, ("syn", "aug")):
    table = corpora[(corpora["window"] == WINDOWS[-1]) & (corpora["variant"] == variant)].pivot(
        index="generator", columns="method", values="score").reindex(columns=METHODS)
    for i, method in enumerate(METHODS):
        values = table[method].dropna()
        if len(values):
            ax.scatter(i + np.linspace(-0.12, 0.12, len(values)), values, s=18, color="#b3b3b3")
            ax.scatter(i, ev.geomean(values), s=70, color=INK, zorder=3)
            ax.annotate(f"{ev.geomean(values):.3f}", (i, ev.geomean(values)), xytext=(10, 0),
                        textcoords="offset points", va="center", fontsize=8)
    ax.axhline(1.0, color=INK2, lw=1)
    ax.set_xticks(range(len(METHODS)), METHODS)
    ax.set_title(variant)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("RMSE relative to the real-data VAR (ex-COVID)")
fig.suptitle(f"Tuning methods, {WINDOWS[-1]} window", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
FIGS["tuning_methods"] = fig
""")

md("""
### Why COVID is scored separately

One-month-ahead squared error of the real-data VAR and of `hist_mean`, both trained on the full
window, averaged over all series, by target month. Shaded: target months of the h=1 forecasts the
COVID mask removes (Feb 2020 – Aug 2021: the target or an input month is in Feb 2020 – Jun 2021).
""")

code("""
h1 = forecasts[(forecasts["h"] == 1) & (forecasts["window"] == "full") & forecasts["variant"].isin(["real_ols", "hist_mean"])]
h1 = h1.assign(se=(h1["y_pred"] - h1["y_true"]) ** 2, target=h1["origin"] + pd.DateOffset(months=1))
monthly = h1.groupby(["variant", "target"])["se"].mean().unstack(0)
share = h1[h1["covid"]].groupby("variant")["se"].sum() / h1.groupby("variant")["se"].sum()
covid_targets = h1.loc[h1["covid"], "target"]
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.axvspan(covid_targets.min(), covid_targets.max(), color="#f2f2f2", lw=0)
ax.plot(monthly.index, monthly["real_ols"], color="#257de0", lw=1.5, label="real-data VAR")
ax.plot(monthly.index, monthly["hist_mean"], color=INK2, lw=1, ls="--", label="hist_mean")
ax.set_yscale("log")
ax.set_ylabel("squared error (log scale)")
ax.legend(loc="upper right", fontsize=8)
ax.set_title(f"Full window: the masked months carry {share['real_ols']:.0%} of the real-data VAR's one-month "
             f"squared error ({covid_targets.nunique()} of {len(monthly)} months)")
fig.tight_layout()
FIGS["covid_errors"] = fig
""")

code("""
# Does leaving COVID out change the conclusion? Median over all generator x method scores (hist_mean: its one score).
summary = (overall[overall["variant"].isin(["syn", "aug", "hist_mean"])]
           .groupby(["sample", "window", "variant"])["score"].median().unstack("variant"))
summary.reindex(pd.MultiIndex.from_product([list(SAMPLES), WINDOWS]))[["syn", "aug", "hist_mean"]].round(3)
""")

md("""
### Is any improvement statistically significant?

Diebold–Mariano tests (one-month horizon, ex-COVID) of each generator's `pointfit` corpus against
`real_ols`, per window: loss = squared error averaged over groups and series at each origin;
Newey–West variance with 11 lags and the Harvey–Leybourne–Newbold correction (the masked COVID months
leave a gap that the variance treats as adjacent; a small distortion). Negative statistic = the corpus
forecasts better. Descriptive: many tests, no multiple-testing correction. Table: p-values.
""")

code("""
def origin_loss(part):
    return ((part["y_pred"] - part["y_true"]) ** 2).groupby(part["origin"]).mean()


calm = forecasts[~forecasts["covid"] & (forecasts["h"] == 1)]
dm_rows = []
for w in WINDOWS:
    reference = origin_loss(calm[(calm["window"] == w) & (calm["variant"] == "real_ols")])
    for name in connect.GENS:
        for variant in ("syn", "aug"):
            part = calm[(calm["window"] == w) & (calm["generator"] == name) & (calm["method"] == "pointfit")
                        & (calm["variant"] == variant)]
            if len(part):
                statistic, p_value = ev.diebold_mariano((origin_loss(part) - reference).dropna(), h=1)
                dm_rows.append({"window": w, "generator": name, "variant": variant, "DM": statistic, "p": p_value})
dm = pd.DataFrame(dm_rows)
print(f"{(dm['p'] < 0.05).sum()} of {len(dm)} tests have p < 0.05 "
      f"({((dm['p'] < 0.05) & (dm['DM'] < 0)).sum()} in favour of the synthetic data)")
dm.pivot_table(index="generator", columns=["variant", "window"], values="p")[
    [(v, w) for v in ("syn", "aug") for w in WINDOWS]].reindex(list(connect.GENS)).round(3)
""")

md("## §6 Export")

code("""
overall.to_csv(RESULTS / "overall_scores.csv", index=False)
group_scores.to_csv(RESULTS / "group_scores.csv", index=False)
by_generator.to_csv(RESULTS / "generator_scores.csv", index=False)
dm.to_csv(RESULTS / "dm_tests.csv", index=False)
fit_status.to_csv(RESULTS / "fit_status.csv", index=False)
diagnostics.to_csv(RESULTS / "tuning_diagnostics.csv", index=False)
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
