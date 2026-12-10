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
"""The ablation arms against their baseline (TASK-112, CPU)

Each arm is one experiment on one network, five prompts by eight runs of 150
text states, that changes one thing from the baseline arm generated beside it
(TASK-113). This reads every arm the way `arm_predictions.py` said an arm would
be read, so the predictions made there can be checked:

- the trap model of `waiting_model.py` fitted to the arm, and the plain
  numbers (twin and stranger distance and memory over the last 20 states,
  displacement at a lag of 50);
- the uncertainty of each from resampling the arm's runs within prompt;
- each arm over the baseline as a ratio, with the standard error of its log
  from the two arms' resamples. Memory is compared as a difference;
- how long the arm's captions are, and what the panel's captioners predict
  for a change of that size in length (`arm_predictions.json`);
- which runs come back to a caption they have already had, when and with what
  period, and how many late steps leave the caption unchanged. A run with a
  fixed seed is a deterministic map, so a caption that returns repeats from
  there on;
- each arm over every other arm, since every comparison with the baseline
  shares the baseline's draw;
- stranger distance at the end between runs that share a run number, which in
  a fixed-seed arm is a shared seed.

    ./analysis/arms.py baseline=<export> "fixed seed"=<export> ...

The first arm named is the baseline. An export that holds several networks
gives one of them as `<export>@Flux2Klein + Gemma4`. It reads the predictions
from analysis/arm_predictions.json.

Results -> analysis/arms.json, summary to stdout.
"""

import argparse
import json
import multiprocessing
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import arm_predictions as sizing
import drift_memory as panel
import waiting_model as wm

OUT = pathlib.Path(__file__).with_suffix(".json")
PREDICTIONS = pathlib.Path(sizing.__file__).with_suffix(".json")

HORIZON = 150
SEED = 0
RESAMPLES = 200
WORKERS = 24
# states over which caption length is taken: after the first captions' transient
LENGTH_FROM = 50
SHUFFLES = 2000
# a late step is one from this state on, as in the panel's count of frozen steps
LATE = 75


def load(source: str) -> tuple[str, np.ndarray, np.ndarray]:
    """An arm's network, embeddings and captions; an arm is one network."""
    export, _, wanted = source.partition("@")
    cells, _, captions = panel.load_cells(pathlib.Path(export))
    if wanted:
        cells = {k: x for k, x in cells.items() if wm.name_of(k) == wanted}
    ((network, x),) = cells.items()
    assert x.shape[2] >= HORIZON, x.shape
    return wm.name_of(network), x[:, :, :HORIZON], captions[network][:, :, :HORIZON]


def returns(captions: np.ndarray) -> dict:
    """Per run: the first state whose caption the run has had before, and the gap.

    Also, over all runs, how many states carry a caption the run has had before
    and how many late steps leave the caption exactly as it was.
    """
    runs = []
    flat = captions.reshape(-1, captions.shape[-1])
    seen_before = np.array(
        [[c in set(run[:t]) for t, c in enumerate(run)] for run in flat]
    )
    unchanged = flat[:, LATE:] == flat[:, LATE - 1 : -1]
    for run in flat:
        seen: dict[str, int] = {}
        first = None
        for t, caption in enumerate(run):
            if caption in seen:
                first = {"state": t, "period": t - seen[caption]}
                break
            seen[caption] = t
        runs.append({"distinct_captions": len(set(run)), "first_return": first})
    back = [r["first_return"] for r in runs if r["first_return"] is not None]
    return {
        "runs": len(runs),
        "runs_that_return_to_a_caption": len(back),
        "first_return_state_min_median_max": (
            [float(v) for v in np.quantile([b["state"] for b in back], [0, 0.5, 1])]
            if back
            else None
        ),
        "periods": sorted(b["period"] for b in back),
        "share_of_states_with_a_caption_the_run_has_had": float(seen_before.mean()),
        "share_of_late_steps_that_leave_the_caption_unchanged": float(unchanged.mean()),
        "runs_with_a_late_step_that_leaves_the_caption_unchanged": int(
            unchanged.any(axis=1).sum()
        ),
        "distinct_captions_min_median_max": [
            float(v)
            for v in np.quantile([r["distinct_captions"] for r in runs], [0, 0.5, 1])
        ],
    }


def by_run_number(x: np.ndarray) -> dict:
    """Stranger distance at the end, between runs with the same run number.

    In a fixed-seed arm run number k of every prompt has the same seed, so two
    such runs are strangers on one seed's map. Shuffling the run numbers within
    each prompt says how low the figure falls by chance, and the baseline, where
    a run number means nothing, is the control.
    """
    prompts, runs = x.shape[:2]
    late = x[:, :, -sizing.END :]
    d = 1.0 - np.einsum("pitd,qjtd->piqj", late, late) / sizing.END
    upper = np.triu_indices(prompts, 1)

    def matched(order: np.ndarray) -> float:
        picked = d[np.arange(prompts)[:, None], order][
            :, :, np.arange(prompts)[:, None], order
        ]
        return float(np.einsum("piqi->pq", picked)[upper].mean() / runs)

    same = matched(np.tile(np.arange(runs), (prompts, 1)))
    everything = float(d.sum(axis=(1, 3))[upper].mean() / runs**2)
    rng = np.random.default_rng(SEED)
    shuffled = np.array(
        [
            matched(np.array([rng.permutation(runs) for _ in range(prompts)]))
            for _ in range(SHUFFLES)
        ]
    )
    return {
        "same_run_number": same,
        "another_run_number": (everything * runs - same) / (runs - 1),
        "shuffles": SHUFFLES,
        "share_of_shuffles_at_or_below_the_same_run_number": float(
            (shuffled <= same).mean()
        ),
    }


def words(captions: np.ndarray) -> dict:
    counts = np.vectorize(lambda c: len(c.split()))(captions[:, :, LENGTH_FROM:])
    return {
        "mean": float(counts.mean()),
        "median": float(np.median(counts)),
        "tenth": float(np.quantile(counts, 0.1)),
        "ninetieth": float(np.quantile(counts, 0.9)),
    }


def against(arm: dict, base: dict, log: bool) -> dict:
    """An arm's number over the baseline's, with the resamples' standard error."""
    if log:
        se = float(np.hypot(arm["sd_of_log"], base["sd_of_log"]))
        log_ratio = float(np.log(arm["value"] / base["value"]))
        return {
            "ratio": float(np.exp(log_ratio)),
            "interval_95": [
                float(np.exp(log_ratio - 1.96 * se)),
                float(np.exp(log_ratio + 1.96 * se)),
            ],
            "z": log_ratio / se,
        }
    se = float(np.hypot(arm["sd"], base["sd"]))
    difference = arm["value"] - base["value"]
    return {
        "difference": float(difference),
        "interval_95": [float(difference - 1.96 * se), float(difference + 1.96 * se)],
        "z": float(difference / se),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("arms", nargs="+", help="name=export, the baseline first")
    args = parser.parse_args()
    exports = dict(a.split("=", 1) for a in args.arms)
    assert len(exports) >= 2, "a baseline and at least one arm"

    loaded = {name: load(path) for name, path in exports.items()}
    sizing.CELLS.update({name: x for name, (_, x, _) in loaded.items()})
    prompts, runs = next(iter(sizing.CELLS.values())).shape[:2]
    draws = np.random.default_rng(SEED).integers(0, runs, (RESAMPLES, prompts, runs))
    whole = np.tile(np.arange(runs), (prompts, 1))

    fork = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(WORKERS, mp_context=fork) as pool:
        names = list(loaded)
        points = dict(
            zip(
                names,
                pool.map(sizing.point, [(n, HORIZON) for n in names]),
                strict=True,
            )
        )
        jobs = [(n, draw, HORIZON, points[n]) for n in names for draw in draws]
        results = iter(list(pool.map(sizing.one, jobs, chunksize=4)))

    parameters = wm.MODELS[sizing.CHOSEN][0]
    arms: dict = {}
    for name in names:
        network, x, captions = loaded[name]
        boots = [next(results) for _ in draws]
        observed = sizing.one((name, whole, HORIZON, points[name]))["plain"]
        numbers = {}
        for k in parameters:
            values = np.array([b["parameters"][k] for b in boots])
            numbers[k] = {
                "value": points[name][k],
                "sd_of_log": float(np.log(values).std(ddof=1)),
            }
        for k, value in observed.items():
            values = np.array([b["plain"][k] for b in boots])
            if "memory" in k:
                numbers[k] = {"value": value, "sd": float(values.std(ddof=1))}
            else:
                numbers[k] = {
                    "value": value,
                    "sd_of_log": float(np.log(values).std(ddof=1)),
                }
        arms[name] = {
            "export": exports[name],
            "network": network,
            "prompts": prompts,
            "runs_per_prompt": runs,
            "caption_words": words(captions),
            "returns_to_a_caption": returns(captions),
            "stranger_distance_at_the_end_by_run_number": by_run_number(x),
            "numbers": numbers,
        }

    baseline = names[0]
    slopes = json.loads(PREDICTIONS.read_text())["caption_length"]["by_parameter"]
    for name in names[1:]:
        length = (
            arms[name]["caption_words"]["mean"]
            / arms[baseline]["caption_words"]["mean"]
        )
        arms[name]["over_the_baseline"] = {
            "caption_words": float(length),
            "numbers": {
                k: against(v, arms[baseline]["numbers"][k], log="sd_of_log" in v)
                for k, v in arms[name]["numbers"].items()
            },
            # what a change in length of this size goes with across the panel's captioners
            "predicted_from_caption_length": {
                k: float(length ** slopes[k]["slope_of_log_on_log_length"])
                for k in parameters
            },
        }

    # every pair of arms, so that no reading rests on the one baseline's draw
    for name in names:
        arms[name]["over_each_other_arm"] = {
            other: {
                k: against(v, arms[other]["numbers"][k], log="sd_of_log" in v)
                for k, v in arms[name]["numbers"].items()
            }
            for other in names
            if other != name
        }

    result = {
        "model": sizing.CHOSEN,
        "text_states": HORIZON,
        "resamples": RESAMPLES,
        "baseline": baseline,
        "arms": arms,
    }
    OUT.write_text(json.dumps(result, indent=1) + "\n")

    for name in names:
        arm = arms[name]
        back = arm["returns_to_a_caption"]
        print(
            f"\n{name} ({arm['network']}): {arm['caption_words']['mean']:.0f} words a caption, "
            f"{back['runs_that_return_to_a_caption']} of {back['runs']} runs return to a caption"
        )
        for k, v in arm["numbers"].items():
            line = f"  {k:44} {v['value']:.4g}"
            if name != baseline:
                vs = arm["over_the_baseline"]["numbers"][k]
                if "ratio" in vs:
                    line += f"   x{vs['ratio']:.2f} ({vs['interval_95'][0]:.2f}-{vs['interval_95'][1]:.2f})"
                    predicted = arm["over_the_baseline"][
                        "predicted_from_caption_length"
                    ].get(k)
                    if predicted is not None:
                        line += f"   length predicts x{predicted:.2f}"
                else:
                    line += f"   {vs['difference']:+.3f} ({vs['interval_95'][0]:+.3f} to {vs['interval_95'][1]:+.3f})"
            print(line)


if __name__ == "__main__":
    main()
