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
"""What a minimal model of the loop has to reproduce (TASK-117, first pass)

`drift-and-memory.md` describes a caption as its prompt's centre, plus the
run's own offset, plus seed noise. TASK-117 asks for the smallest stochastic
model of how the offset moves. This measures, on the panel (01a09e21) and the
long follow-up (01a10613), the facts such a model is fitted to, and scores four
candidate forms for the one function they all have to supply.

That function is the two-time semivariogram of a run, less the nugget:

    G(t0, k) = mean cosine distance between states t0 and t0 + k of one run,
               less the seed noise

taken over start ages `t0` in a window and over prompts and runs. A stationary
process gives a `G` that depends on the lag `k` alone.

1. The shape of `G`. Its exponent in the lag at a fixed age, and its exponent
   in the age at a fixed lag (ageing), from the follow-up.

2. Whether a run is pulled back toward its prompt's centre. Between a start
   state `t0` and a later state `t`, the distance between two runs of a prompt
   changes by

       twin(t) - twin(t0) = 2 G(t0, t - t0) - 2 shared - 2 A(t0) b

   where `shared` is the covariance of the two runs' displacements (the
   cross-variogram), `A(t0) = twin(t0) - nugget` is the variance among the runs
   at the start, and `b` is the share of a run's starting offset from its
   prompt-mates that its later displacement has undone. A random walk has
   `b = 0` and its twins separate by `2 G`. A process confined about a common
   centre has `b` rising to 1 while the twin distance stays level. Every term
   but `b` is measured directly and the nugget cancels in each, so `b` is read
   off as the remainder.

3. Whether runs differ in how fast they move: each run's displacement at a lag
   of 50, less its own nugget, in successive windows of the run.

4. Whether a run moves steadily or in jumps. `still(t0, k)` is the share of
   runs whose states `t0` and `t0 + k` are within twice the nugget of each
   other, which is where two captions of one place sit. A steady walk empties
   it within a few lags at any age. A run that waits in one place and then
   jumps keeps it high, and one whose waits lengthen keeps it higher the older
   the run is. The share of the displacement at a lag of 50 that the tenth of
   runs which moved furthest carries says the same thing from the other side.

5. Four forms for `G`, each fitted to the panel's 150 states and carried to the
   follow-up's later ages and longer lags:

       one timescale     a (1 - exp(-k / tau))
       two timescales    a1 (1 - exp(-k / tau1)) + a2 (1 - exp(-k / tau2))
       power law         a k^h
       ageing power law  a k^h (1 + t0 + k / 2)^-g

   The first three are stationary. Fits are least squares on log `G`, once on
   every start age the panel has and once from state 40 on, past its fast first
   states.

    ./analysis/minimal_model.py 01a09e21_parquet 01a10613_parquet

Results -> analysis/minimal_model.json, summary to stdout.
"""

import argparse
import json
import pathlib
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import drift_memory as panel

OUT = pathlib.Path(__file__).with_suffix(".json")

# start-age windows and lags, in text states
PANEL_WINDOWS = ((0, 1), (1, 5), (5, 15), (15, 40), (40, 75), (75, 110))
PANEL_LAGS = (1, 2, 5, 10, 20, 40, 70)
LATE_WINDOWS = ((100, 200), (200, 400), (400, 700), (700, 950))
FOLLOW_WINDOWS = ((0, 1), (1, 5), (5, 15), (15, 40), (40, 100), *LATE_WINDOWS)
FOLLOW_LAGS = (1, 2, 5, 10, 20, 50, 100, 200, 500)
# the nugget is read where the panel reads it
NUGGET_FROM = 75
# exponents: the lag exponent inside one age window, ageing across the windows
LAG_FIT_WINDOW, LAG_FIT_LAGS = (200, 400), (5, 10, 20, 50, 100)
AGE_FIT_WINDOWS, AGE_FIT_LAGS = ((40, 100), *LATE_WINDOWS), (5, 20, 50)
STARTS = (0, 150)
AHEAD = (5, 20, 50, 150, 400, 800)
RUN_LAG = 50
# where the panel's own description takes a run to have settled
SETTLED = 40
# two captions of one place are within this many nuggets of each other
STILL = 2.0


def lagged(x: np.ndarray, k: int) -> np.ndarray:
    """(prompt, run, t): cosine distance between states t and t + k of a run."""
    n = x.shape[2]
    return 1.0 - np.einsum("prtd,prtd->prt", x[:, :, : n - k], x[:, :, k:])


def nugget(x: np.ndarray) -> float:
    one = lagged(x, 1)[:, :, NUGGET_FROM:].mean()
    two = lagged(x, 2)[:, :, NUGGET_FROM:].mean()
    return float(2 * one - two)


def surface(x: np.ndarray, windows: tuple, lags: tuple, s: float) -> np.ndarray:
    """G(window, lag); nan where under half the window's start states fit the run."""
    n = x.shape[2]
    g = np.full((len(windows), len(lags)), np.nan)
    for j, k in enumerate(lags):
        d = lagged(x, k).mean(axis=(0, 1))
        for i, (lo, hi) in enumerate(windows):
            top = min(hi, n - k)
            if top - lo >= max(1, (hi - lo) // 2):
                g[i, j] = d[lo:top].mean() - s
    return g


def still(x: np.ndarray, windows: tuple, lags: tuple, s: float) -> np.ndarray:
    """Share of (run, start state) pairs within STILL nuggets after each lag."""
    n = x.shape[2]
    out = np.full((len(windows), len(lags)), np.nan)
    for j, k in enumerate(lags):
        d = lagged(x, k)
        for i, (lo, hi) in enumerate(windows):
            top = min(hi, n - k)
            if top - lo >= max(1, (hi - lo) // 2):
                out[i, j] = (d[:, :, lo:top] < STILL * s).mean()
    return out


def furthest_tenth(x: np.ndarray, s: float) -> list[float]:
    """Share of the displacement at RUN_LAG, less the nugget, in its top tenth."""
    d = lagged(x, RUN_LAG)
    out = []
    for lo, hi in LATE_WINDOWS:
        # blocks end to end, so that no stretch of a run is counted twice
        moved = np.sort((d[:, :, lo : min(hi, d.shape[2]) : RUN_LAG] - s).ravel())
        out.append(float(moved[-max(1, moved.size // 10) :].sum() / moved.sum()))
    return out


def age(window: tuple[int, int], k: int) -> float:
    """The age a window and lag stand for: the middle of the interval they span."""
    return (window[0] + window[1] - 1) / 2 + k / 2


def twin_curve(x: np.ndarray) -> np.ndarray:
    runs = x.shape[1]
    gram = np.einsum("prtd,pstd->prst", x, x)
    return 1.0 - gram[:, ~np.eye(runs, dtype=bool)].mean(axis=(0, 1))


def cross_from(x: np.ndarray, t0: int) -> np.ndarray:
    """(t): distance from one run at t0 to another run of its prompt at t."""
    runs = x.shape[1]
    gram = np.einsum("prd,pstd->prst", x[:, :, t0], x)
    return 1.0 - gram[:, ~np.eye(runs, dtype=bool)].mean(axis=(0, 1))


def exponents(g: np.ndarray, windows: tuple, lags: tuple) -> dict:
    i = windows.index(LAG_FIT_WINDOW)
    cols = [lags.index(k) for k in LAG_FIT_LAGS]
    h = np.polyfit(np.log(LAG_FIT_LAGS), np.log(g[i, cols]), 1)[0]
    rows = [windows.index(w) for w in AGE_FIT_WINDOWS]
    ageing = {}
    for k in AGE_FIT_LAGS:
        ages = [age(w, k) for w in AGE_FIT_WINDOWS]
        slope = np.polyfit(np.log(ages), np.log(g[rows, lags.index(k)]), 1)[0]
        ageing[str(k)] = float(-slope)
    return {
        "lag_exponent": float(h),
        "lag_exponent_from": {"window": LAG_FIT_WINDOW, "lags": LAG_FIT_LAGS},
        "ageing_exponent_by_lag": ageing,
        "ageing_exponent_from": {"windows": AGE_FIT_WINDOWS},
    }


def pull(x: np.ndarray, s: float) -> list[dict]:
    """Twin separation from a start state, split into its parts."""
    n = x.shape[2]
    twin = twin_curve(x)
    out = []
    for t0 in STARTS:
        cross = cross_from(x, t0)
        spread = twin[t0] - s
        for ahead in AHEAD:
            t = t0 + ahead
            if t >= n:
                continue
            moved = lagged(x, ahead)[:, :, t0].mean() - s
            shared = cross[t] - (twin[t0] + twin[t]) / 2
            growth = twin[t] - twin[t0]
            undone = (2 * moved - 2 * shared - growth) / (2 * spread)
            out.append(
                {
                    "from_text_state": t0,
                    "ahead": ahead,
                    "spread_at_start": float(spread),
                    "twin_growth": float(growth),
                    "displacement": float(moved),
                    "shared_share_of_displacement": float(shared / moved),
                    "start_offset_undone": float(undone),
                }
            )
    return out


def by_run(x: np.ndarray) -> dict:
    """Each run's displacement at RUN_LAG, less its own nugget, window by window."""
    d = lagged(x, RUN_LAG)
    one, two = lagged(x, 1), lagged(x, 2)
    rows = []
    for lo, hi in LATE_WINDOWS:
        top = min(hi, d.shape[2])
        own = 2 * one[:, :, lo:hi].mean(axis=2) - two[:, :, lo:hi].mean(axis=2)
        rows.append(d[:, :, lo:top].mean(axis=2) - own)
    moved = np.stack(rows)  # (window, prompt, run)
    flat = moved.reshape(len(LATE_WINDOWS), -1)
    # runs compared within their prompt, so that prompts differing does not count
    centred = (moved - moved.mean(axis=2, keepdims=True)).reshape(len(LATE_WINDOWS), -1)
    return {
        "lag": RUN_LAG,
        "windows": LATE_WINDOWS,
        "mean": flat.mean(axis=1).tolist(),
        "median": np.median(flat, axis=1).tolist(),
        "lower_decile": np.percentile(flat, 10, axis=1).tolist(),
        "upper_decile": np.percentile(flat, 90, axis=1).tolist(),
        "correlation_between_windows_within_prompt": {
            f"{a[0]}-{a[1]} with {b[0]}-{b[1]}": float(
                np.corrcoef(centred[i], centred[j])[0, 1]
            )
            for (i, a), (j, b) in zip(
                enumerate(LATE_WINDOWS[:-1]),
                enumerate(LATE_WINDOWS[1:], 1),
                strict=True,
            )
        },
    }


FORMS = {
    "one timescale": (
        lambda k, t, a, tau: a * (1 - np.exp(-k / tau)),
        [0.1, 30.0],
        ([1e-4, 1.0], [2.0, 1e6]),
    ),
    "two timescales": (
        lambda k, t, a1, tau1, a2, tau2: (
            a1 * (1 - np.exp(-k / tau1)) + a2 * (1 - np.exp(-k / tau2))
        ),
        [0.03, 5.0, 0.2, 100.0],
        ([1e-4, 1.0, 1e-4, 20.0], [2.0, 20.0, 2.0, 1e6]),
    ),
    "power law": (
        lambda k, t, a, h: a * k**h,
        [0.01, 0.5],
        ([1e-5, 0.05], [1.0, 2.0]),
    ),
    "ageing power law": (
        lambda k, t, a, h, g: a * k**h * (1 + t) ** -g,
        [0.05, 0.5, 0.3],
        ([1e-5, 0.05, 0.0], [5.0, 2.0, 2.0]),
    ),
}


def cells(g: np.ndarray, windows: tuple, lags: tuple, keep) -> tuple:
    """Lag, age and value of every measured cell of a surface that `keep` admits."""
    rows = [
        (k, age(w, k), g[i, j])
        for i, w in enumerate(windows)
        for j, k in enumerate(lags)
        if np.isfinite(g[i, j]) and g[i, j] > 0 and keep(w, k)
    ]
    k, t, v = (np.array(col, dtype=float) for col in zip(*rows, strict=True))
    return k, t, v


def score(form, params, k, t, v) -> dict:
    error = np.log(form(k, t, *params)) - np.log(v)
    return {
        "cells": int(v.size),
        "rms_log_error": float(np.sqrt(np.mean(error**2))),
        "median_predicted_over_observed": float(np.exp(np.median(error))),
    }


def fitted(form, start, bounds, k, t, v) -> np.ndarray:
    return least_squares(
        lambda p: np.log(form(k, t, *p)) - np.log(v), start, bounds=bounds
    ).x


def candidates(panel_g: np.ndarray, follow_g: np.ndarray) -> dict:
    """Fit each form to the panel's surface; score it past the panel's reach.

    Twice: on every start age the panel has, and on its settled part alone, so
    that a stationary form is not marked down for the fast first states.
    """
    beyond = cells(
        follow_g, FOLLOW_WINDOWS, FOLLOW_LAGS, lambda w, k: w in LATE_WINDOWS
    )
    out = {}
    for label, keep in (
        ("fitted_from_state_0", lambda w, k: True),
        (f"fitted_from_state_{SETTLED}", lambda w, k: w[0] >= SETTLED),
    ):
        fit_on = cells(panel_g, PANEL_WINDOWS, PANEL_LAGS, keep)
        out[label] = {}
        for name, (form, start, bounds) in FORMS.items():
            params = fitted(form, start, bounds, *fit_on)
            out[label][name] = {
                "parameters": [float(p) for p in params],
                "on_the_panel": score(form, params, *fit_on),
                "on_the_follow_up_from_state_100": score(form, params, *beyond),
            }
    return out


def analyse(follow: np.ndarray, panel_x: np.ndarray | None) -> dict:
    s = nugget(follow)
    g = surface(follow, FOLLOW_WINDOWS, FOLLOW_LAGS, s)
    out = {
        "nugget": s,
        "surface": {
            "windows": FOLLOW_WINDOWS,
            "lags": FOLLOW_LAGS,
            "G": [[None if np.isnan(v) else float(v) for v in row] for row in g],
        },
        **exponents(g, FOLLOW_WINDOWS, FOLLOW_LAGS),
        "twin_separation": pull(follow, s),
        "still": {
            "within_nuggets": STILL,
            "windows": FOLLOW_WINDOWS,
            "lags": FOLLOW_LAGS,
            "share": [
                [None if np.isnan(v) else float(v) for v in row]
                for row in still(follow, FOLLOW_WINDOWS, FOLLOW_LAGS, s)
            ],
            "furthest_tenth_share_of_displacement": {
                "lag": RUN_LAG,
                "windows": LATE_WINDOWS,
                "share": furthest_tenth(follow, s),
            },
        },
        "by_run": by_run(follow),
    }
    if panel_x is not None:
        panel_s = nugget(panel_x)
        panel_g = surface(panel_x, PANEL_WINDOWS, PANEL_LAGS, panel_s)
        out["panel_nugget"] = panel_s
        out["candidates"] = candidates(panel_g, g)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("panel_export", type=pathlib.Path)
    parser.add_argument("follow_up_export", type=pathlib.Path)
    args = parser.parse_args()
    panel_cells, _, _ = panel.load_cells(args.panel_export)
    follow_cells, prompts, _ = panel.load_cells(args.follow_up_export)

    networks = {
        " + ".join(json.loads(name)): analyse(x, panel_cells.get(name))
        for name, x in follow_cells.items()
    }
    result = {
        "panel_export": args.panel_export.name,
        "follow_up_export": args.follow_up_export.name,
        "prompts": prompts,
        "networks": networks,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")

    print("Exponents of G(t0, k), and what a run's displacement does to twin distance")
    print(
        f"{'network':26}{'lag exp':>8}{'ageing exp':>11}"
        f"{'from 150, 800 on: twin growth':>31}{'2 x moved':>10}"
        f"{'shared':>8}{'undone':>8}"
    )
    for name, r in networks.items():
        late = next(
            row
            for row in r["twin_separation"]
            if row["from_text_state"] == 150 and row["ahead"] == 800
        )
        print(
            f"{name:26}{r['lag_exponent']:8.2f}"
            f"{r['ageing_exponent_by_lag']['50']:11.2f}"
            f"{late['twin_growth']:31.3f}{2 * late['displacement']:10.3f}"
            f"{late['shared_share_of_displacement']:8.2f}"
            f"{late['start_offset_undone']:8.2f}"
        )
    print()
    for label in next(iter(networks.values()))["candidates"]:
        print(f"Each form {label.replace('_', ' ')} of the panel, scored on the")
        print("follow-up from state 100: median predicted over observed, rms log error")
        print(f"{'network':26}" + "".join(f"{name:>18}" for name in FORMS))
        for name, r in networks.items():
            row = "".join(
                f"{c['on_the_follow_up_from_state_100']['median_predicted_over_observed']:11.2f}"
                f"{c['on_the_follow_up_from_state_100']['rms_log_error']:7.2f}"
                for c in r["candidates"][label].values()
            )
            print(f"{name:26}{row}")
        print()
    print()
    shown = [FOLLOW_WINDOWS.index(w) for w in ((5, 15), (40, 100), *LATE_WINDOWS)]
    print(
        f"Share of runs within {STILL:g} nuggets of where they were 1 state and"
        f" {RUN_LAG} states before, by start age;"
    )
    print(f"then the furthest tenth's share of the displacement at lag {RUN_LAG}")
    print(f"{'network':26}" + "".join(f"{FOLLOW_WINDOWS[i]!s:>12}" for i in shown))
    for name, r in networks.items():
        share = r["still"]["share"]
        one, far = FOLLOW_LAGS.index(1), FOLLOW_LAGS.index(RUN_LAG)
        cols = "".join(f"{share[i][one]:7.2f}{share[i][far]:5.2f}" for i in shown)
        top = " ".join(
            f"{v:.2f}"
            for v in r["still"]["furthest_tenth_share_of_displacement"]["share"]
        )
        print(f"{name:26}{cols}   {top}")
    print()
    print(
        f"A run's displacement at lag {RUN_LAG} less its nugget, by window: median, deciles"
    )
    for name, r in networks.items():
        b = r["by_run"]
        cols = "  ".join(
            f"{m:.3f} [{lo:.3f}, {hi:.3f}]"
            for m, lo, hi in zip(
                b["median"], b["lower_decile"], b["upper_decile"], strict=True
            )
        )
        corr = " ".join(
            f"{v:+.2f}" for v in b["correlation_between_windows_within_prompt"].values()
        )
        print(f"{name:26}{cols}   r between windows {corr}")


if __name__ == "__main__":
    main()
