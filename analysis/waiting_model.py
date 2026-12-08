#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "polars>=1.0",
#   "numpy>=2.0",
#   "scipy>=1.13",
#   "matplotlib>=3.9",
# ]
# ///
"""Six models of how a run's offset moves, fitted and tested (TASK-117)

`minimal_model.py` measured what a model has to reproduce. This writes the
candidates down as processes, fits each to the panel (01a09e21, 150 text
states) network by network, and tests it on the long follow-up (01a10613,
1,000 text states), which it has not seen.

THE COMMON PART. A caption's position is its prompt's centre, plus the run's
offset `u`, plus jitter. Every candidate confines `u` to a region about the
centre and differs only in its clock:

    u(t) = e(t) u0 + (what the region has added since)

`u0` is where the prompt starts the run, shared by the runs of a prompt, with
`Q = |u0|^2`. `e(t)` is how much of the start is left. The region has variance
`V`, so what it has added has variance `V (1 - e(t)^2)`. Between two times the
same holds with `r = e(t0 + k) / e(t0)` in place of `e`. With distance as half
the squared difference, which is what cosine distance is between unit vectors:

    twin(t)   = jitter + Var[e(t)] Q + V (1 - E[e(t)^2])
    D(t0, k)  = jitter + E[ V (1 - r) + (1 - r)^2 e(t0)^2 (Q - V) / 2 ]

where the expectations are over runs. Jitter is a parameter fitted with the
rest, in place of `2 D(1) - D(2)`.

THE CLOCKS. Age is the text state plus one, since state 0 is already one step
from the prompt.

    one timescale      e = exp(-age / tau)
    two timescales     two such parts added, each with its own V and tau
    a rate for each    e = exp(-rate age), the run's rate drawn once from a
    run                gamma distribution: a mixture of stationary runs
    waits, full jumps  the run waits a time drawn from a heavy-tailed
                       distribution, P(wait > x) = (1 + x / tau0)^-alpha, then
                       jumps to a fresh place in the region (e becomes 0): a
                       trap model (Bouchaud 1992)
    waits, part jumps  the same waits, and each jump keeps a share `rho` of
                       the offset (e is multiplied by rho)
    waits, two scales  the same waits, and two kinds of jump. The offset has
                       a near part and a far part, each with its own V. Every
                       jump redraws the near part, and a share `far` of the
                       jumps, taken at random, redraw the far part as well

The first three are stationary once the start is forgotten. Under the wait models
a run that has waited long is likely to be in a long wait, so an older run
moves less: with `alpha < 1` the waits have no mean and the slowing never
ends.

THE FIT. Per network, least squares on the logarithms of the panel's twin
distance (in bins of text states) and of `D` over start-age windows and lags.

THE TEST. Each fitted model is run forward to 1,000 states and set against the
follow-up's `D` at ages 100-950 and lags to 500, its twin distance, its lag
and ageing exponents, how far a run gets toward its twin by lag 500, and
memory at the end (with the prompt gap held where the panel left it). Each
model is also fitted to the follow-up itself, which shows whether the form can
fit at all and tests nothing.

The fit sees mean distances only. The wait models also say how often a run
does not move at all: the share of runs that make no jump over a lag, by age.
That is set against the share of the follow-up's runs found within two nuggets
of where they were (`minimal_model.py`), which no model was fitted to. Jitter
alone puts some pairs past two nuggets, so the observed share has a ceiling
below one, read at a lag of 1 in the oldest window. With it goes how uneven
the movement is: the share of the displacement over 50 states that the tenth
of blocks which moved furthest account for.

    ./analysis/waiting_model.py 01a09e21_parquet 01a10613_parquet

The fits take about half an hour on 24 cores and are reused from the results
file when it exists; `--refit` fits again.

Results -> analysis/waiting_model.json, figure in analysis/waiting_model/,
summary to stdout.
"""

import argparse
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import gamma, spearmanr

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import drift_memory as panel
import minimal_model as mm

OUT = pathlib.Path(__file__).with_suffix(".json")
FIGURES = pathlib.Path(__file__).with_suffix("")

SEED = 0
SIMULATED_RUNS = 3000
MAX_JUMPS = 2000
QUANTILES = 400
STARTS_PER_MODEL = 8
WORKERS = 24
TWIN_BINS = ((0, 1), (1, 2), (2, 5), (5, 10), (10, 20), (20, 40), (40, 70), (70, 110), (110, 150))  # fmt: skip
LATE_TWIN_BINS = ((150, 250), (250, 400), (400, 600), (600, 800), (800, 1000))
REACH_FROM, REACH_LAG, REACH_EVERY = 150, 500, 10
END = 20

# name -> (parameter names, lower bounds, upper bounds)
MODELS = {
    "one timescale": (
        ("jitter", "V", "Q", "tau"),
        (1e-3, 1e-2, 1e-4, 0.5),
        (0.2, 2.0, 4.0, 1e5),
    ),
    "two timescales": (
        ("jitter", "V1", "tau1", "V2", "tau2", "Q_over_V"),
        (1e-3, 1e-3, 0.5, 1e-3, 10.0, 1e-3),
        (0.2, 2.0, 30.0, 2.0, 1e5, 10.0),
    ),
    "a rate for each run": (
        ("jitter", "V", "Q", "tau", "shape"),
        (1e-3, 1e-2, 1e-4, 0.5, 0.05),
        (0.2, 2.0, 4.0, 1e5, 50.0),
    ),
    "waits, full jumps": (
        ("jitter", "V", "Q", "tau0", "alpha"),
        (1e-3, 1e-2, 1e-4, 0.2, 0.05),
        (0.2, 2.0, 4.0, 500.0, 3.0),
    ),
    "waits, part jumps": (
        ("jitter", "V", "Q", "tau0", "alpha", "kept"),
        (1e-3, 1e-2, 1e-4, 0.2, 0.05, 1e-3),
        (0.2, 2.0, 4.0, 500.0, 3.0, 0.98),
    ),
    "waits, two scales": (
        ("jitter", "V_near", "V_far", "Q_over_V", "tau0", "alpha", "far"),
        (1e-3, 1e-3, 1e-3, 1e-3, 0.2, 0.05, 1e-3),
        (0.2, 2.0, 2.0, 10.0, 500.0, 3.0, 0.98),
    ),
}
STATIONARY = ("one timescale", "two timescales", "a rate for each run")
# what is left after a full jump: small enough to be nothing, and its log finite
NOTHING = 1e-12
LOG_UNIFORMS = np.log(np.random.default_rng(SEED).random((SIMULATED_RUNS, MAX_JUMPS)))
# one more draw for each jump, which decides whether it is a far one
FAR_UNIFORMS = np.random.default_rng(SEED + 1).random((SIMULATED_RUNS, MAX_JUMPS))


def jumps_by_age(tau0: float, alpha: float, ages: int) -> np.ndarray:
    """(run, age): jumps a run has made by each age, the same draws every call."""
    waits = tau0 * np.expm1(-LOG_UNIFORMS / alpha)
    at = np.minimum(np.ceil(np.cumsum(waits, axis=1)), ages).astype(np.int64)
    flat = (np.arange(SIMULATED_RUNS)[:, None] * (ages + 1) + at).ravel()
    counts = np.bincount(flat, minlength=SIMULATED_RUNS * (ages + 1))
    return np.cumsum(counts.reshape(SIMULATED_RUNS, ages + 1), axis=1)[:, :ages]


def parts(name: str, p: dict, states: int) -> list[tuple]:
    """Each part of the offset as (V, Q, log of what is left of the start by age).

    The last is (run, age) with age 1 first; one row when every run is alike.
    """
    age = np.arange(1, states + 1, dtype=np.float64)
    if name == "one timescale":
        return [(p["V"], p["Q"], -age[None] / p["tau"])]
    if name == "two timescales":
        return [
            (p[v], p["Q_over_V"] * p[v], -age[None] / p[tau])
            for v, tau in (("V1", "tau1"), ("V2", "tau2"))
        ]
    if name == "a rate for each run":
        q = (np.arange(QUANTILES) + 0.5) / QUANTILES
        rate = gamma.ppf(q, p["shape"], scale=1.0 / (p["shape"] * p["tau"]))
        return [(p["V"], p["Q"], -rate[:, None] * age[None])]
    jumps = jumps_by_age(p["tau0"], p["alpha"], states + 1)[:, 1:]
    n = jumps.astype(np.float64)
    if name == "waits, two scales":
        far_by_jump = np.concatenate(
            [
                np.zeros((SIMULATED_RUNS, 1)),
                np.cumsum(FAR_UNIFORMS < p["far"], axis=1),
            ],
            axis=1,
        )
        far = np.take_along_axis(far_by_jump, jumps, axis=1)
        return [
            (p["V_near"], p["Q_over_V"] * p["V_near"], n * np.log(NOTHING)),
            (p["V_far"], p["Q_over_V"] * p["V_far"], far * np.log(NOTHING)),
        ]
    kept = NOTHING if name == "waits, full jumps" else p["kept"]
    return [(p["V"], p["Q"], n * np.log(kept))]


def left(log_e: np.ndarray, t0: np.ndarray, t1: np.ndarray) -> np.ndarray:
    """What is left at t1 of the offset a run had at t0."""
    return np.exp(log_e[:, t1] - log_e[:, t0])


def predict(name: str, p: dict, states: int, windows: tuple, lags: tuple) -> dict:
    """The model's twin curve and D surface, jitter included, and the cross curve."""
    twin = np.full(states, p["jitter"])
    surface = np.full((len(windows), len(lags)), np.nan)
    within = np.zeros(max(0, states - REACH_LAG))
    cross = np.zeros_like(within)
    for V, Q, log_e in parts(name, p, states):
        e = np.exp(log_e)
        mean, square = e.mean(axis=0), (e**2).mean(axis=0)
        twin += (square - mean**2) * Q + V * (1.0 - square)
        for j, k in enumerate(lags):
            t0 = np.arange(states - k)
            r = left(log_e, t0, t0 + k)
            g = (V * (1 - r) + 0.5 * (1 - r) ** 2 * e[:, t0] ** 2 * (Q - V)).mean(
                axis=0
            )
            for i, (lo, hi) in enumerate(windows):
                top = min(hi, states - k)
                if top - lo >= max(1, (hi - lo) // 2):
                    part = g[lo:top].mean()
                    surface[i, j] = (
                        part if np.isnan(surface[i, j]) else surface[i, j] + part
                    )
            if k == REACH_LAG and within.size:
                within += g
        if within.size:
            a, b = np.arange(states - REACH_LAG), np.arange(REACH_LAG, states)
            cross += 0.5 * (square[a] + square[b] - 2 * mean[a] * mean[b]) * Q
            cross += V * (1.0 - 0.5 * (square[a] + square[b]))
    return {
        "twin": twin,
        "surface": surface + p["jitter"],
        "within": within,
        "cross": cross,
    }


def binned(curve: np.ndarray, bins: tuple) -> np.ndarray:
    return np.array([curve[lo : min(hi, curve.size)].mean() for lo, hi in bins])


def observed(x: np.ndarray, windows: tuple, lags: tuple) -> dict:
    twin = mm.twin_curve(x)
    surface = mm.surface(x, windows, lags, 0.0)
    return {"twin": twin, "surface": surface, "nugget": mm.nugget(x)}


def residuals(name, values, names, obs, states, windows, lags, bins) -> np.ndarray:
    pred = predict(name, dict(zip(names, values, strict=True)), states, windows, lags)
    keep = np.isfinite(obs["surface"])
    return np.concatenate(
        [
            np.log(pred["surface"][keep]) - np.log(obs["surface"][keep]),
            np.log(binned(pred["twin"], bins)) - np.log(binned(obs["twin"], bins)),
        ]
    )


def fit(name: str, obs: dict, states: int, windows: tuple, lags: tuple, bins: tuple):
    names, lower, upper = MODELS[name]
    lo, hi = np.log(lower), np.log(upper)
    rng = np.random.default_rng(SEED)
    best = None
    for _ in range(STARTS_PER_MODEL):
        start = rng.uniform(lo, hi)
        # the jitter and the region start near what the data show directly
        start[0] = np.log(np.clip(obs["nugget"], lower[0] * 1.1, upper[0] * 0.9))
        result = least_squares(
            lambda z: residuals(
                name, np.exp(z), names, obs, states, windows, lags, bins
            ),
            start,
            bounds=(lo, hi),
            # the wait models are simulated, so the steps must be large enough to see
            diff_step=0.02,
        )
        if best is None or result.cost < best.cost:
            best = result
    values = np.exp(best.x)
    return dict(zip(names, (float(v) for v in values), strict=True)), float(
        np.sqrt(np.mean(best.fun**2))
    )


def reach(x: np.ndarray, s: float) -> float:
    """How far a run gets toward another run of its prompt by REACH_LAG."""
    n = x.shape[2]
    within = mm.lagged(x, REACH_LAG)[:, :, REACH_FROM:].mean()
    starts = range(REACH_FROM, n - REACH_LAG, REACH_EVERY)
    cross = np.mean([mm.cross_from(x, t0)[t0 + REACH_LAG] for t0 in starts])
    return float((within - s) / (cross - s))


def gap_at_end(x: np.ndarray) -> float:
    """What the prompt fixes at the end of the panel: stranger less twin distance."""
    s = panel.cell_statistics(x)
    twin = s["twin"][:, -panel.END_BINS :].mean()
    far = np.where(np.eye(len(x), dtype=bool)[:, :, None], np.nan, s["stranger"])
    return float(np.nanmean(far[:, :, -panel.END_BINS :]) - twin)


def memory_at_end(x: np.ndarray, s: float) -> float:
    n = x.shape[2]
    twin = mm.twin_curve(x)[-END:].mean()
    ends = x[:, :, n - END :]
    gram = np.einsum("prtd,qstd->pqt", ends, ends) / x.shape[1] ** 2
    far = 1.0 - gram[~np.eye(len(x), dtype=bool)].mean()
    return float((far - twin) / (far - s))


def test(name: str, p: dict, x: np.ndarray, gap: float) -> dict:
    """A model with the panel's parameters against the follow-up's own numbers."""
    states = x.shape[2]
    obs = observed(x, mm.FOLLOW_WINDOWS, mm.FOLLOW_LAGS)
    pred = predict(name, p, states, mm.FOLLOW_WINDOWS, mm.FOLLOW_LAGS)
    late = [mm.FOLLOW_WINDOWS.index(w) for w in mm.LATE_WINDOWS]
    seen, said = obs["surface"][late], pred["surface"][late]
    keep = np.isfinite(seen)
    error = np.log(said[keep]) - np.log(seen[keep])
    twin_seen = binned(obs["twin"], LATE_TWIN_BINS)
    twin_said = binned(pred["twin"], LATE_TWIN_BINS)
    shape_seen = mm.exponents(
        obs["surface"] - obs["nugget"], mm.FOLLOW_WINDOWS, mm.FOLLOW_LAGS
    )
    shape_said = mm.exponents(
        pred["surface"] - p["jitter"], mm.FOLLOW_WINDOWS, mm.FOLLOW_LAGS
    )
    since = slice(REACH_FROM, None)
    reach_said = (pred["within"][since].mean()) / (pred["cross"][since].mean())
    offset_said = pred["twin"][-END:].mean() - p["jitter"]
    return {
        "displacement_ages_100_to_950": {
            "cells": int(keep.sum()),
            "rms_log_error": float(np.sqrt(np.mean(error**2))),
            "median_predicted_over_observed": float(np.exp(np.median(error))),
            "at_lag_500_predicted_over_observed": float(
                np.nanmean(said[:, -1] / seen[:, -1])
            ),
        },
        "twin_distance_after_150": {
            "predicted": twin_said.tolist(),
            "observed": twin_seen.tolist(),
            "rms_log_error": float(
                np.sqrt(np.mean((np.log(twin_said) - np.log(twin_seen)) ** 2))
            ),
        },
        "lag_exponent": {
            "predicted": shape_said["lag_exponent"],
            "observed": shape_seen["lag_exponent"],
        },
        "ageing_exponent_at_lag_50": {
            "predicted": shape_said["ageing_exponent_by_lag"]["50"],
            "observed": shape_seen["ageing_exponent_by_lag"]["50"],
        },
        "reached_by_lag_500": {
            "predicted": float(reach_said),
            "observed": reach(x, obs["nugget"]),
        },
        "memory_at_1000": {
            "predicted": float(gap / (gap + offset_said)),
            "observed": memory_at_end(x, obs["nugget"]),
        },
    }


def staying(p: dict, states: int, windows: tuple, lags: tuple) -> np.ndarray:
    """Share of runs that make no jump over each lag, by start-age window."""
    n = jumps_by_age(p["tau0"], p["alpha"], states + 1)[:, 1:]
    out = np.full((len(windows), len(lags)), np.nan)
    for j, k in enumerate(lags):
        same = (n[:, k:] == n[:, :-k]).mean(axis=0)
        for i, (lo, hi) in enumerate(windows):
            top = min(hi, states - k)
            if top - lo >= max(1, (hi - lo) // 2):
                out[i, j] = same[lo:top].mean()
    return out


def furthest_tenth(name: str, p: dict, states: int) -> list[float]:
    """Share of the displacement at RUN_LAG in its top tenth of blocks, by late window.

    Each simulated run's displacement over a block is its expectation given the
    run's jumps, so this leaves out the scatter of single distances.
    """
    k = mm.RUN_LAG
    out = []
    for lo, hi in mm.LATE_WINDOWS:
        t0 = np.arange(lo, min(hi, states - k), k)
        moved = 0.0
        for V, Q, log_e in parts(name, p, states):
            r = left(log_e, t0, t0 + k)
            gap = 0.5 * (1 - r) ** 2 * np.exp(2 * log_e[:, t0]) * (Q - V)
            moved = moved + V * (1 - r) + gap
        moved = np.sort(moved.ravel())
        out.append(float(moved[-max(1, moved.size // 10) :].sum() / moved.sum()))
    return out


def test_staying(name: str, p: dict, x: np.ndarray) -> dict:
    """The wait model's share of runs that stay put against the share seen still."""
    windows, lags = mm.FOLLOW_WINDOWS, mm.FOLLOW_LAGS
    seen = mm.still(x, windows, lags, mm.nugget(x))
    ceiling = seen[-1, 0]
    said = staying(p, x.shape[2], windows, lags) * ceiling
    keep = np.isfinite(seen) & (np.arange(len(lags)) > 0)[None]
    at = lags.index(mm.RUN_LAG)
    early, late = windows.index((5, 15)), len(windows) - 1
    return {
        "ceiling_still_at_lag_1_oldest_window": float(ceiling),
        "cells": int(keep.sum()),
        "spearman": float(spearmanr(said[keep], seen[keep]).statistic),
        "mean_absolute_error": float(np.abs(said[keep] - seen[keep]).mean()),
        "at_lag_50": {
            "ages_5_to_15": {
                "predicted": float(said[early, at]),
                "observed": float(seen[early, at]),
            },
            "ages_700_to_950": {
                "predicted": float(said[late, at]),
                "observed": float(seen[late, at]),
            },
        },
        "share_of_displacement_in_the_furthest_tenth_of_blocks": {
            "windows": mm.LATE_WINDOWS,
            "predicted": furthest_tenth(name, p, x.shape[2]),
            "observed": mm.furthest_tenth(x, mm.nugget(x)),
        },
    }


def name_of(network: str) -> str:
    return " + ".join(json.loads(network))


def figure(rows: dict, cells: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = ("one timescale", "a rate for each run", "waits, full jumps")
    colours = dict(zip(shown, (panel.MUTED, panel.ORANGE, panel.AQUA), strict=True))
    windows = mm.LATE_WINDOWS[::3]
    fig, axes = plt.subplots(
        2, 3, figsize=(11, 6.4), sharex=True, sharey=True, facecolor=panel.SURFACE
    )
    lags = np.array(mm.FOLLOW_LAGS)
    for ax, (network, x) in zip(axes.ravel(), cells.items(), strict=True):
        panel.styled(ax)
        obs = observed(x, mm.FOLLOW_WINDOWS, mm.FOLLOW_LAGS)
        for w, marker in zip(windows, ("o", "s"), strict=True):
            i = mm.FOLLOW_WINDOWS.index(w)
            ax.plot(
                lags,
                obs["surface"][i],
                marker,
                color=panel.INK,
                markersize=4,
                fillstyle="none" if marker == "s" else "full",
                label=f"observed, ages {w[0]}-{w[1]}",
            )
            for model in shown:
                pred = predict(
                    model,
                    rows[name_of(network)][model]["fitted_to_the_panel"]["parameters"],
                    x.shape[2],
                    mm.FOLLOW_WINDOWS,
                    mm.FOLLOW_LAGS,
                )
                ax.plot(
                    lags,
                    pred["surface"][i],
                    color=colours[model],
                    linewidth=1.4,
                    linestyle="-" if marker == "o" else "--",
                    label=model if marker == "o" else None,
                )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(name_of(network), fontsize=9, loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("separation in text states")
    for ax in axes[:, 0]:
        ax.set_ylabel("distance between two states of a run")
    axes[0, 0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle(
        "The follow-up's displacement, and three models fitted to the panel's 150 states"
        " (dashed: the older ages)",
        fontsize=10,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(FIGURES / f"projection.{suffix}", dpi=200, facecolor=panel.SURFACE)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("panel_export", type=pathlib.Path)
    parser.add_argument("follow_up_export", type=pathlib.Path)
    parser.add_argument(
        "--refit", action="store_true", help="fit again where fits are stored"
    )
    args = parser.parse_args()

    follow_cells, _, _ = panel.load_cells(args.follow_up_export)
    panel_cells, _, _ = panel.load_cells(args.panel_export)

    jobs = [
        (model, observed(x, mm.PANEL_WINDOWS, mm.PANEL_LAGS), x.shape[2],
         mm.PANEL_WINDOWS, mm.PANEL_LAGS, TWIN_BINS)
        for x in panel_cells.values()
        for model in MODELS
    ] + [
        (model, observed(x, mm.FOLLOW_WINDOWS, mm.FOLLOW_LAGS), x.shape[2],
         mm.FOLLOW_WINDOWS, mm.FOLLOW_LAGS, (*TWIN_BINS, *LATE_TWIN_BINS))
        for x in follow_cells.values()
        for model in MODELS
    ]  # fmt: skip
    stored = {} if args.refit or not OUT.exists() else json.loads(OUT.read_text())["by_network"]  # fmt: skip
    kept = [
        stored.get(name_of(network), {}).get(model, {}).get(which)
        for cells, which in (
            (panel_cells, "fitted_to_the_panel"),
            (follow_cells, "fitted_to_the_follow_up"),
        )
        for network in cells
        for model in MODELS
    ]
    todo = [job for job, have in zip(jobs, kept, strict=True) if have is None]
    with ProcessPoolExecutor(WORKERS) as pool:
        fresh = (
            iter(list(pool.map(fit, *zip(*todo, strict=True)))) if todo else iter(())
        )
    fits = iter(
        [
            next(fresh) if have is None else (have["parameters"], have["rms_log_error"])
            for have in kept
        ]
    )

    rows: dict = {}
    for network, x in panel_cells.items():
        gap = gap_at_end(x)
        row = {}
        for model in MODELS:
            p, rms = next(fits)
            row[model] = {
                "fitted_to_the_panel": {"parameters": p, "rms_log_error": rms}
            }
            if network in follow_cells:
                row[model]["on_the_follow_up"] = test(
                    model, p, follow_cells[network], gap
                )
                if model not in STATIONARY:
                    row[model]["on_the_follow_up"]["staying_put"] = test_staying(
                        model, p, follow_cells[network]
                    )
        rows[name_of(network)] = row
    for network in follow_cells:
        for model in MODELS:
            p, rms = next(fits)
            rows[name_of(network)][model]["fitted_to_the_follow_up"] = {
                "parameters": p,
                "rms_log_error": rms,
            }

    tested = [name_of(n) for n in follow_cells]
    summary = {}
    for model in MODELS:
        on = [rows[n][model]["on_the_follow_up"] for n in tested]
        ratio = [r["displacement_ages_100_to_950"]["median_predicted_over_observed"] for r in on]  # fmt: skip
        summary[model] = {
            "parameters": len(MODELS[model][0]),
            "panel_rms_log_error_median_of_16": float(
                np.median(
                    [
                        rows[n][model]["fitted_to_the_panel"]["rms_log_error"]
                        for n in rows
                    ]
                )
            ),
            "follow_up_displacement_rms_log_error": [
                r["displacement_ages_100_to_950"]["rms_log_error"] for r in on
            ],
            "follow_up_displacement_predicted_over_observed": ratio,
            "follow_up_twin_rms_log_error": [
                r["twin_distance_after_150"]["rms_log_error"] for r in on
            ],
            "ageing_exponent_predicted": [
                r["ageing_exponent_at_lag_50"]["predicted"] for r in on
            ],
            "lag_exponent_predicted": [r["lag_exponent"]["predicted"] for r in on],
            "reached_predicted": [r["reached_by_lag_500"]["predicted"] for r in on],
            "memory_at_1000_predicted": [r["memory_at_1000"]["predicted"] for r in on],
            "own_fit_to_the_follow_up_rms_log_error": [
                rows[n][model]["fitted_to_the_follow_up"]["rms_log_error"]
                for n in tested
            ],
        }
    seen = {
        key: [
            rows[n]["one timescale"]["on_the_follow_up"][key]["observed"]
            for n in tested
        ]
        for key in (
            "lag_exponent",
            "ageing_exponent_at_lag_50",
            "reached_by_lag_500",
            "memory_at_1000",
        )
    }
    result = {
        "panel": args.panel_export.name,
        "follow_up": args.follow_up_export.name,
        "simulated_runs": SIMULATED_RUNS,
        "networks_tested": tested,
        "observed_on_the_follow_up": seen,
        "summary": summary,
        "by_network": rows,
    }
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    figure(rows, follow_cells)

    def span(values: list[float]) -> str:
        return f"{min(values):.2f}-{max(values):.2f}"

    print(f"\n{'model':22}{'panel':>7}{'follow D':>10}{'pred/obs':>11}{'twin':>11}"
          f"{'ageing':>12}{'lag':>11}{'reached':>11}{'memory':>11}{'own fit':>11}")  # fmt: skip
    for model, s in summary.items():
        print(
            f"{model:22}{s['panel_rms_log_error_median_of_16']:7.3f}"
            f"{np.median(s['follow_up_displacement_rms_log_error']):10.2f}"
            f"{span(s['follow_up_displacement_predicted_over_observed']):>11}"
            f"{span(s['follow_up_twin_rms_log_error']):>11}"
            f"{span(s['ageing_exponent_predicted']):>12}"
            f"{span(s['lag_exponent_predicted']):>11}"
            f"{span(s['reached_predicted']):>11}"
            f"{span(s['memory_at_1000_predicted']):>11}"
            f"{span(s['own_fit_to_the_follow_up_rms_log_error']):>11}"
        )
    print(
        f"{'observed':22}{'':7}{'':10}{'':11}{'':11}"
        f"{span(seen['ageing_exponent_at_lag_50']):>12}{span(seen['lag_exponent']):>11}"
        f"{span(seen['reached_by_lag_500']):>11}{span(seen['memory_at_1000']):>11}"
    )


if __name__ == "__main__":
    main()
