#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "numpy>=2.0",
#   "scipy>=1.13",
# ]
# ///
"""Two premises of the next tasks, checked on the long follow-up (TASK-115, TASK-117)

Both read `long_follow_up.json`, which `long_follow_up.py` wrote from experiment
01a10613 (six networks, five prompts, eight runs of each, 1,000 text states).

1. Does one timescale fit displacement against separation? (TASK-117)

   `D(k)` is the mean cosine distance between two states of one run `k` text
   states apart, from state 150 on, for `k` up to 500. A slow part that follows
   an AR(1) or Ornstein-Uhlenbeck process, plus fresh noise at every step,
   gives `D(k) = s + A (1 - exp(-k / tau))`: it levels off at `s + A` after a
   few `tau`. That form is set beside a power law, `D(k) = s + a k^h`, and a sum
   of two such processes with different `tau`. Each is fitted to all 500 lags,
   and the one-timescale form and the power law are also fitted to lags of 70
   or less (as far as the panel's 150-state runs reach) and carried on to lag
   500, which is the test TASK-117 sets a model. Fits weight short and long
   separations alike by taking lags evenly spaced in the logarithm.

   The same section reports ageing: `D(50)` over the first hundred states of a
   run and over the last hundred. A stationary process gives the same figure in
   both.

2. Does memory after 150 text states say what it is after 1,000? (TASK-115)

   For each of the 30 prompt-and-network pairs, memory over states 130--149
   against memory over states 900--999, both from the same eight runs. Rank
   correlation over all 30, and over the five prompts within each network.

    ./analysis/follow_up_premises.py

Results -> analysis/follow_up_premises.json, summary to stdout.
"""

import json
import pathlib

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import spearmanr

HERE = pathlib.Path(__file__).parent
SOURCE = HERE / "long_follow_up.json"
OUT = pathlib.Path(__file__).with_suffix(".json")

# The longest separation the panel's settled half allows (drift_memory.py).
PANEL_MAX_LAG = 70
FIT_POINTS = 60


def one_timescale(k, s, a, tau):
    return s + a * (1 - np.exp(-k / tau))


def two_timescales(k, s, a1, tau1, a2, tau2):
    return s + a1 * (1 - np.exp(-k / tau1)) + a2 * (1 - np.exp(-k / tau2))


def power_law(k, s, a, h):
    return s + a * k**h


FORMS = {
    "one_timescale": (
        one_timescale,
        ["offset", "plateau_above_offset", "tau"],
        [0.03, 0.2, 100.0],
        ([0, 0, 1], [0.2, 2, 1e5]),
    ),
    "two_timescales": (
        two_timescales,
        ["offset", "amplitude_fast", "tau_fast", "amplitude_slow", "tau_slow"],
        [0.03, 0.03, 8.0, 0.2, 300.0],
        ([0, 0, 1, 0, 30], [0.2, 2, 30, 2, 1e5]),
    ),
    "power_law": (
        power_law,
        ["offset", "amplitude", "exponent"],
        [0.03, 0.01, 0.5],
        ([0, 0, 0.05], [0.2, 1, 2]),
    ),
}


def fit(name: str, lags: np.ndarray, d: np.ndarray) -> dict:
    form, names, start, bounds = FORMS[name]
    params, _ = curve_fit(form, lags, d, p0=start, bounds=bounds, maxfev=40_000)
    residual = d - form(lags, *params)
    return {
        "parameters": dict(zip(names, (float(p) for p in params), strict=True)),
        "rms_residual": float(np.sqrt(np.mean(residual**2))),
        "worst_residual": float(np.abs(residual).max()),
    }


def log_spaced(n: int) -> np.ndarray:
    return np.unique(np.round(np.geomspace(1, n, FIT_POINTS)).astype(int)) - 1


def displacement_form(network: dict) -> dict:
    d = np.array(network["displacement"]["within"], dtype=float)[1:]
    lags = np.arange(1, d.size + 1, dtype=float)
    every = log_spaced(d.size)
    fits = {name: fit(name, lags[every], d[every]) for name in FORMS}

    short = lags <= PANEL_MAX_LAG
    short_every = log_spaced(int(short.sum()))
    projected = {}
    for name in ("one_timescale", "power_law"):
        form = FORMS[name][0]
        params = fit(name, lags[short][short_every], d[short][short_every])[
            "parameters"
        ]
        at_end = float(form(lags[-1], *params.values()))
        projected[name] = {
            "parameters": params,
            "predicted": at_end,
            "predicted_over_observed": at_end / float(d[-1]),
        }

    ageing = [v for v in network["ageing"]["lag_50"] if v is not None]
    return {
        "max_lag": int(lags[-1]),
        "observed_at_max_lag": float(d[-1]),
        "fitted_to_all_lags": fits,
        "fitted_to_panel_lags_and_projected": projected,
        "displacement_at_lag_50": {
            "first_hundred_states": ageing[0],
            "last_hundred_states": ageing[-1],
            "last_over_first": ageing[-1] / ageing[0],
        },
    }


def memory_by_horizon(networks: dict, prompts: list[str]) -> dict:
    at_150 = np.array(
        [
            [n["memory_by_prompt"][p]["at_150"] for p in prompts]
            for n in networks.values()
        ]
    )
    at_end = np.array(
        [[n["memory_by_prompt"][p]["end"] for p in prompts] for n in networks.values()]
    )
    over_all = spearmanr(at_150.ravel(), at_end.ravel())
    return {
        "pairs": int(at_150.size),
        "spearman": float(over_all.statistic),
        "spearman_p": float(over_all.pvalue),
        "pearson": float(np.corrcoef(at_150.ravel(), at_end.ravel())[0, 1]),
        "spearman_within_network": {
            name: float(spearmanr(a, b).statistic)
            for name, a, b in zip(networks, at_150, at_end, strict=True)
        },
        "by_prompt_over_networks": [
            {"prompt": p, "at_150": float(a), "at_end": float(b)}
            for p, a, b in zip(
                prompts, at_150.mean(axis=0), at_end.mean(axis=0), strict=True
            )
        ],
    }


def label(key: str) -> str:
    return " + ".join(json.loads(key))


def main() -> None:
    source = json.loads(SOURCE.read_text())
    networks = {label(key): value for key, value in source["networks"].items()}
    result = {
        "source": SOURCE.name,
        "export": source["export"],
        "panel_max_lag": PANEL_MAX_LAG,
        "displacement_form": {
            name: displacement_form(n) for name, n in networks.items()
        },
        "memory_by_horizon": memory_by_horizon(networks, source["prompts"]),
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")

    print("Displacement against separation, lags 1-500 from state 150 on")
    print(
        f"{'network':26} {'rms: one':>9} {'two':>7} {'power':>7} {'exponent':>9}"
        f" {'tau':>5} {'projected from lags <= 70: one':>31} {'power':>6} {'D(50) late/early':>17}"
    )
    for name, r in result["displacement_form"].items():
        f, p = r["fitted_to_all_lags"], r["fitted_to_panel_lags_and_projected"]
        print(
            f"{name:26} {f['one_timescale']['rms_residual']:9.4f}"
            f" {f['two_timescales']['rms_residual']:7.4f}"
            f" {f['power_law']['rms_residual']:7.4f}"
            f" {f['power_law']['parameters']['exponent']:9.2f}"
            f" {p['one_timescale']['parameters']['tau']:5.0f}"
            f" {p['one_timescale']['predicted_over_observed']:31.0%}"
            f" {p['power_law']['predicted_over_observed']:6.0%}"
            f" {r['displacement_at_lag_50']['last_over_first']:17.2f}"
        )

    m = result["memory_by_horizon"]
    print()
    print("Memory over states 130-149 against memory over states 900-999")
    print(
        f"{m['pairs']} prompt-and-network pairs: Spearman {m['spearman']:.2f}"
        f" (p = {m['spearman_p']:.3f}), Pearson {m['pearson']:.2f}"
    )
    for name, r in m["spearman_within_network"].items():
        print(f"  {name:26} five prompts ranked within the network: {r:+.2f}")
    for row in m["by_prompt_over_networks"]:
        print(f"  {row['prompt'][:48]:48} {row['at_150']:.2f} -> {row['at_end']:.2f}")


if __name__ == "__main__":
    main()
