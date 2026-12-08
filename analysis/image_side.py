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
"""Does a measure taken from the images tell the captions' story? (TASK-118)

Everything in `drift-and-memory.md` is read from caption embeddings, so it
passes through the captioner and the text embedder. An image's compressed size
passes through neither (`image_size.py`, TASK-108, which studied one cell).
This puts the log of that size through the same statistics as the captions, for
all six cells of the long follow-up (01a10613), and compares the two.

Both are read as half a squared difference: between two unit vectors that is
their cosine distance, and between two log sizes it is the semivariogram's
summand, so one function serves both. For each network and each measure:

- the nugget, and memory over text states 130-149 and over the last hundred:
  `(stranger - twin) / (stranger - nugget)`
- the two-time semivariogram's exponent in the lag and in the age, as
  `minimal_model.py` reads them
- the displacement at a lag of 50 over the last hundred start states that have
  one, as a share of the first hundred's

and, between the measures: across a network's 40 runs, whether the runs that
move furthest in their captions after state 150 move furthest in size, and
across its five prompts, whether the prompts whose runs sit furthest apart in
captions sit furthest apart in size.

    ./analysis/image_side.py 01a10613

Results -> analysis/image_side.json, summary to stdout.
"""

import argparse
import json
import pathlib
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import image_size
import minimal_model as model

OUT = pathlib.Path(__file__).with_suffix(".json")

NETWORKS = [
    [generator, captioner]
    for generator in ("Flux2Klein", "SD35Medium", "ZImageTurbo")
    for captioner in ("Gemma4", "Moondream3")
]
AT_150, END = (130, 150), (900, 1000)
LAG = 50
SETTLED = 150


def apart(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Half the squared difference: cosine distance between unit vectors."""
    return 0.5 * ((a - b) ** 2).sum(axis=-1)


def lagged(z: np.ndarray, k: int) -> np.ndarray:
    """(prompt, run, t): how far apart states t and t + k of a run are."""
    return apart(z[:, :, : z.shape[2] - k], z[:, :, k:])


def twin(z: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """(prompt): mean over pairs of its runs, same state, states lo to hi."""
    runs = z.shape[1]
    pairs = [
        apart(z[:, a, lo:hi], z[:, b, lo:hi]).mean(axis=1)
        for a in range(runs)
        for b in range(a + 1, runs)
    ]
    return np.mean(pairs, axis=0)


def stranger(z: np.ndarray, lo: int, hi: int) -> float:
    """Mean over runs of different prompts, same state, states lo to hi."""
    chunk = z[:, :, lo:hi]
    prompts = len(chunk)
    square = (chunk**2).sum(axis=-1).mean(axis=1)  # (prompt, t)
    centre = chunk.mean(axis=1)  # (prompt, t, dim)
    # half |a - b|^2 averaged over the runs of two prompts, from their moments
    d = (
        0.5 * (square[:, None] + square[None, :])
        - np.einsum("ptd,qtd->pqt", centre, centre)
    ).mean(axis=2)
    return float(d[~np.eye(prompts, dtype=bool)].mean())


def describe(z: np.ndarray) -> dict:
    n = z.shape[2]
    one = lagged(z, 1)[:, :, model.NUGGET_FROM :].mean()
    two = lagged(z, 2)[:, :, model.NUGGET_FROM :].mean()
    s = float(2 * one - two)
    windows, lags = model.FOLLOW_WINDOWS, model.FOLLOW_LAGS
    g = np.full((len(windows), len(lags)), np.nan)
    for j, k in enumerate(lags):
        d = lagged(z, k).mean(axis=(0, 1))
        for i, (lo, hi) in enumerate(windows):
            top = min(hi, n - k)
            if top - lo >= max(1, (hi - lo) // 2):
                g[i, j] = d[lo:top].mean() - s
    at_lag = lagged(z, LAG)
    by_run = at_lag[:, :, SETTLED:].mean(axis=2) - (
        2 * lagged(z, 1)[:, :, SETTLED:].mean(axis=2)
        - lagged(z, 2)[:, :, SETTLED:].mean(axis=2)
    )
    out = {"nugget": s}
    for name, (lo, hi) in (("at_150", AT_150), ("end", END)):
        t, far = twin(z, lo, hi), stranger(z, lo, hi)
        out[f"twin_{name}"] = float(t.mean())
        out[f"stranger_{name}"] = far
        out[f"memory_{name}"] = float((far - t.mean()) / (far - s))
        out[f"twin_by_prompt_{name}"] = t.tolist()
    shape = model.exponents(g, windows, lags)
    out |= {
        "lag_exponent": shape["lag_exponent"],
        "ageing_exponent": shape["ageing_exponent_by_lag"][str(LAG)],
        "displacement_last_over_first_hundred": float(
            (at_lag[:, :, -100:].mean() - s) / (at_lag[:, :, :100].mean() - s)
        ),
        "displacement_by_run": by_run.ravel().tolist(),
    }
    return out


def spearman(a, b) -> float:
    return float(stats.spearmanr(a, b).statistic)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", help="experiment id prefix")
    args = parser.parse_args()

    networks = {}
    for network in NETWORKS:
        data = image_size.load(args.experiment, network)
        size = describe(np.log(data["size"])[..., None])
        captions = describe(data["captions"])
        networks[" + ".join(network)] = {
            "captions": captions,
            "log_image_size": size,
            "runs_that_move_in_both": spearman(
                captions["displacement_by_run"], size["displacement_by_run"]
            ),
        }
        print(" + ".join(network), "read", flush=True)

    scalars = (
        "memory_at_150",
        "memory_end",
        "lag_exponent",
        "ageing_exponent",
        "displacement_last_over_first_hundred",
    )
    centred = {
        measure: np.concatenate(
            [
                np.array(r[measure]["twin_by_prompt_end"])
                - np.mean(r[measure]["twin_by_prompt_end"])
                for r in networks.values()
            ]
        )
        for measure in ("captions", "log_image_size")
    }
    result = {
        "experiment": args.experiment,
        "networks": networks,
        "across_networks": {
            name: spearman(
                [r["captions"][name] for r in networks.values()],
                [r["log_image_size"][name] for r in networks.values()],
            )
            for name in scalars
        },
        "twin_by_prompt_at_the_end_within_network": {
            "prompt_and_network_pairs": int(centred["captions"].size),
            "spearman": spearman(centred["captions"], centred["log_image_size"]),
        },
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")

    print()
    print("Captions, then log image size")
    print(
        f"{'network':26}{'memory 150':>14}{'memory end':>14}{'lag exp':>14}"
        f"{'ageing exp':>14}{'D(50) last/first':>18}{'runs move in both':>19}"
    )
    for name, r in networks.items():
        c, s = r["captions"], r["log_image_size"]
        cols = "".join(f"{c[k]:8.2f}{s[k]:6.2f}" for k in scalars[:4])
        last = scalars[4]
        print(
            f"{name:26}{cols}{c[last]:12.2f}{s[last]:6.2f}"
            f"{r['runs_that_move_in_both']:19.2f}"
        )
    print(
        "rank agreement across the six networks: "
        + ", ".join(f"{k} {v:+.2f}" for k, v in result["across_networks"].items())
    )
    t = result["twin_by_prompt_at_the_end_within_network"]
    print(
        f"twin distance by prompt at the end, within network, over "
        f"{t['prompt_and_network_pairs']} pairs: Spearman {t['spearman']:+.2f}"
    )


if __name__ == "__main__":
    main()
