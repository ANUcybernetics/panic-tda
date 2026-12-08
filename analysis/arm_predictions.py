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
"""What an ablation arm can show, through the model and without it (TASK-117 AC#3, CPU)

TASK-112 changes one ingredient of the loop at a time and TASK-113 generates
the runs. `waiting_model.py` chose a model: a run waits in a place for a time
drawn from a heavy-tailed distribution and then jumps inside a region. This
says, before any arm is run, how large a difference between two arms has to be
to be seen, and what the model expects of the caption-length arm.

1. How well one arm fixes each number. An arm the size of a follow-up cell
   (five prompts, eight runs each) is imitated by resampling a follow-up
   cell's runs within each prompt and cutting them to 150, 400 or 1,000 text
   states. Each resample is refitted with the chosen model, from the fit to
   the whole cell, and has its plain numbers taken: the twin distance, the
   stranger distance and memory over the last 20 states, and displacement at a
   lag of 50. The spread over resamples is the uncertainty of one arm. Two
   arms differ detectably, at 80% power and a two-sided 5% test, when their
   difference is 2.8 standard errors of a difference, which for a number
   fitted on a log scale is a ratio of exp(2.8 sqrt(2) sd).

   The five prompts are held fixed, so this is the uncertainty from the runs
   alone, as in `long_follow_up.py`. A pair of twins drawn as the same run
   twice is left out of the twin distance.

2. What caption length should do, if it is what separates the captioners. The
   model's parameters fitted to the panel's 16 networks are set against the
   mean length of each network's captions, within generator. The slope is the
   change a caption-length arm should produce if length is the cause, and what
   the arm is to be tested against.

    ./analysis/arm_predictions.py 01a10613_parquet

It reads the panel's fits from analysis/waiting_model.json, so that runs first.

Results -> analysis/arm_predictions.json, summary to stdout.
"""

import argparse
import json
import multiprocessing
import pathlib
import sqlite3
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import spearmanr

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import drift_memory as panel
import minimal_model as mm
import waiting_model as wm

OUT = pathlib.Path(__file__).with_suffix(".json")
FITS = pathlib.Path(wm.__file__).with_suffix(".json")
DB = (pathlib.Path(__file__).parent.parent / "priv" / "panic_tda_dev.db").resolve()

CHOSEN = "waits, full jumps"
SEED = 0
RESAMPLES = 60
WORKERS = 24
# the multiple of a standard error two arms must differ by: 80% power, two-sided 5%
DETECTABLE = 2.8
END = 20
LAG = 50
# horizon -> (start-age windows, lags, bins of the twin curve)
HORIZONS = {
    150: (mm.PANEL_WINDOWS, mm.PANEL_LAGS, wm.TWIN_BINS),
    400: (
        mm.FOLLOW_WINDOWS[:7],
        mm.FOLLOW_LAGS[:8],
        (*wm.TWIN_BINS, (150, 250), (250, 400)),
    ),
    1000: (mm.FOLLOW_WINDOWS, mm.FOLLOW_LAGS, (*wm.TWIN_BINS, *wm.LATE_TWIN_BINS)),
}
PANEL_EXPERIMENT = "01a09e21"
LENGTH_STATES = (50, 100, 149)
# the follow-up's cells, set before the workers are forked so that they share them
CELLS: dict[str, np.ndarray] = {}


def drawn(x: np.ndarray, draw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The cell with each prompt's runs resampled, and which pairs are two runs."""
    y = np.stack([x[p, draw[p]] for p in range(len(x))])
    return y, draw[:, :, None] != draw[:, None, :]


def twin_curve(y: np.ndarray, different: np.ndarray) -> np.ndarray:
    gram = np.einsum("prtd,pstd->prst", y, y)
    return 1.0 - (gram * different[..., None]).sum(axis=(0, 1, 2)) / different.sum()


def plain(y: np.ndarray, twin: np.ndarray, s: float) -> dict[str, float]:
    """The numbers an arm is read with if no model is fitted."""
    n = y.shape[2]
    ends = y[:, :, n - END :]
    gram = np.einsum("prtd,qstd->pqt", ends, ends) / y.shape[1] ** 2
    far = 1.0 - gram[~np.eye(len(y), dtype=bool)].mean()
    near = twin[-END:].mean()
    moved = mm.lagged(y, LAG)[:, :, n - LAG - 2 * END :].mean()
    return {
        "twin distance at the end": float(near),
        "stranger distance at the end": float(far),
        "memory at the end": float((far - near) / (far - s)),
        f"displacement at lag {LAG}, less the jitter": float(moved - s),
    }


def one(job: tuple) -> dict:
    """One resample of one cell at one horizon: the model refitted, and the plain numbers."""
    network, draw, horizon, start = job
    windows, lags, bins = HORIZONS[horizon]
    y, different = drawn(CELLS[network][:, :, :horizon], draw)
    twin = twin_curve(y, different)
    obs = {"twin": twin, "surface": mm.surface(y, windows, lags, 0.0)}
    names, lower, upper = wm.MODELS[CHOSEN]
    fitted = least_squares(
        lambda z: wm.residuals(
            CHOSEN, np.exp(z), names, obs, horizon, windows, lags, bins
        ),
        np.log([start[k] for k in names]),
        bounds=(np.log(lower), np.log(upper)),
        diff_step=0.02,
    )
    return {
        "parameters": dict(zip(names, np.exp(fitted.x).tolist(), strict=True)),
        "plain": plain(y, twin, mm.nugget(y)),
    }


def point(job: tuple) -> dict:
    network, horizon = job
    windows, lags, bins = HORIZONS[horizon]
    cut = CELLS[network][:, :, :horizon]
    p, _ = wm.fit(CHOSEN, wm.observed(cut, windows, lags), horizon, windows, lags, bins)
    return p


def spread(values: np.ndarray, log: bool) -> dict:
    """The spread over resamples, and the smallest difference two arms can show."""
    if log:
        sd = float(np.log(values).std(ddof=1))
        return {
            "median": float(np.median(values)),
            "sd_of_log": sd,
            "detectable_ratio": float(np.exp(DETECTABLE * np.sqrt(2) * sd)),
        }
    sd = float(values.std(ddof=1))
    return {
        "median": float(np.median(values)),
        "sd": sd,
        "detectable_difference": float(DETECTABLE * np.sqrt(2) * sd),
    }


def caption_lengths() -> dict[str, float]:
    """Mean words in a caption, by network, at three late states of the panel."""
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=60)
    marks = ",".join("?" * len(LENGTH_STATES))
    words: dict[str, list[int]] = {}
    for network, text in con.execute(
        "select r.network, i.output_text from runs r join invocations i "
        f"on i.run_id = r.id where r.experiment_id like ? and i.sequence_number in ({marks})",
        (PANEL_EXPERIMENT + "%", *(2 * t + 1 for t in LENGTH_STATES)),
    ):
        words.setdefault(wm.name_of(network), []).append(len(text.split()))
    return {n: float(np.mean(w)) for n, w in words.items()}


def with_length(fits: dict) -> dict:
    """Each fitted parameter against caption length over the 16 networks, within generator."""
    length = caption_lengths()
    networks = sorted(fits)
    generators = [n.split(" + ")[0] for n in networks]
    captioners = [n.split(" + ")[1] for n in networks]

    def centred(values: np.ndarray) -> np.ndarray:
        out = values.copy()
        for g in set(generators):
            at = np.array([x == g for x in generators])
            out[at] -= values[at].mean()
        return out

    names = wm.MODELS[CHOSEN][0]
    log_length = np.log([length[n] for n in networks])
    out = {
        "words_per_caption_by_captioner": {
            c: float(np.mean([length[n] for n, k in zip(networks, captioners, strict=True) if k == c]))
            for c in sorted(set(captioners))
        },
        "by_parameter": {},
    }  # fmt: skip
    for name in names:
        value = np.log(
            [fits[n][CHOSEN]["fitted_to_the_panel"]["parameters"][name] for n in networks]
        )  # fmt: skip
        a, b = centred(log_length), centred(value)
        slope = float(a @ b / (a @ a))
        out["by_parameter"][name] = {
            "median_by_captioner": {
                c: float(np.exp(np.median(value[[k == c for k in captioners]])))
                for c in sorted(set(captioners))
            },
            "spearman_with_length_within_generator": float(spearmanr(a, b).statistic),
            "slope_of_log_on_log_length": slope,
            "ratio_for_a_doubling_of_length": float(2.0**slope),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("follow_up_export", type=pathlib.Path)
    args = parser.parse_args()

    cells, _, _ = panel.load_cells(args.follow_up_export)
    CELLS.update(cells)
    fits = json.loads(FITS.read_text())["by_network"]
    rng = np.random.default_rng(SEED)
    prompts, runs = next(iter(cells.values())).shape[:2]
    draws = rng.integers(0, runs, (RESAMPLES, prompts, runs))

    keys = [(n, h) for n in cells for h in HORIZONS]
    fork = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(WORKERS, mp_context=fork) as pool:
        points = dict(zip(keys, pool.map(point, keys), strict=True))
        jobs = [(n, draw, h, points[n, h]) for n, h in keys for draw in draws]
        results = iter(list(pool.map(one, jobs, chunksize=4)))

    names = wm.MODELS[CHOSEN][0]
    by_network: dict = {}
    for n, h in keys:
        boots = [next(results) for _ in draws]
        row = {
            "fitted_to_the_whole_cell": points[n, h],
            "parameters": {
                k: spread(np.array([b["parameters"][k] for b in boots]), log=True)
                for k in names
            },
            "plain": {
                k: spread(
                    np.array([b["plain"][k] for b in boots]), log="memory" not in k
                )
                for k in boots[0]["plain"]
            },
        }
        by_network.setdefault(wm.name_of(n), {})[str(h)] = row

    def across(horizon: int, group: str, key: str, field: str) -> list[float]:
        return [by_network[n][str(horizon)][group][key][field] for n in by_network]

    summary = {
        str(h): {
            "detectable_ratio_by_parameter": {
                k: [min(v), float(np.median(v)), max(v)]
                for k in names
                for v in [across(h, "parameters", k, "detectable_ratio")]
            },
            "detectable_by_plain_number": {
                k: [min(v), float(np.median(v)), max(v)]
                for k in next(iter(by_network.values()))[str(h)]["plain"]
                for v in [
                    across(h, "plain", k, "detectable_difference" if "memory" in k else "detectable_ratio")
                ]
            },
        }
        for h in HORIZONS
    }  # fmt: skip
    result = {
        "model": CHOSEN,
        "arm": {"prompts": prompts, "runs_per_prompt": runs, "resamples": RESAMPLES},
        "detectable": "the difference between two such arms seen with 80% power at a two-sided 5% test",
        "summary_min_median_max_over_networks": summary,
        "caption_length": with_length(fits),
        "by_network": by_network,
    }  # fmt: skip
    OUT.write_text(json.dumps(result, indent=1) + "\n")

    for h, s in summary.items():
        print(f"\nhorizon {h}: smallest detectable difference between two arms (min, median, max over networks)")  # fmt: skip
        for k, v in s["detectable_ratio_by_parameter"].items():
            print(f"  {k:44} x{v[0]:.2f}  x{v[1]:.2f}  x{v[2]:.2f}")
        for k, v in s["detectable_by_plain_number"].items():
            mark = "+-" if "memory" in k else "x"
            print(f"  {k:44} {mark}{v[0]:.2f}  {mark}{v[1]:.2f}  {mark}{v[2]:.2f}")
    print("\ncaption length:", json.dumps(result["caption_length"], indent=1))


if __name__ == "__main__":
    main()
