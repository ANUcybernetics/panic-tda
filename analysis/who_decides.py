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
"""Who decides what a run shows: its prompt, the two models, or chance?

Both experiments are factorial. Every generator meets every captioner on every
prompt, and the runs of one prompt in one network differ only in the seeds they
drew. So the spread of the runs at a text state divides among its causes:

    spread = prompt + generator + captioner + pairing + chance

Each part is a difference between mean inner products of runs that share some of
those things and not others, always of two different runs. `chance` is the spread of
runs alike in everything but their seeds, with the jitter of a single state taken out.
`prompt` is what two runs of a prompt share within a network, and it divides again:
what the prompt does in every network, and what it does in this one only, which may
come of the generator, of the captioner or of the two together. As shares of the
spread the parts answer both research questions. Convergence of all the runs would show
as a fall in the spread, and convergence within a network as a fall in the spread less
the models' part.

Four rulers: the images and their captions in EmbeddingGemma 2
(`image_embedding.py`), and the captions in Qwen3Embed and in BGE-M3
(`second_embedder.py`).

- shares: by age, in the panel (01a09e21) and the long follow-up (01a10613). An age
  is a text state plus one, since state 0 is already one step from the prompt
- law: the odds of prompt against chance as a power of age, beside five other laws of
  forgetting, each fitted to the follow-up's first 150 states and scored on the rest.
  And whether the fall needs a level under it
- speed: whether networks, and prompts, differ in more than the age at which the odds
  are even. Fitted on half of the prompts (or networks), scored on the other half
- loss: how much of what a prompt still fixes at an age was already in the first
  state. 100% is a prompt that gains nothing and whose runs lose the same things. If
  each run lost things of its own it would be more, by an amount the sizes give. Read
  within a network, and between networks
- left out: the panel's shares and exponent without each generator, captioner, prompt
- variety: how many different states the runs hold between them (the Vendi score,
  which Kong et al. 2026 use for collapse)
- recognition: how often a state is nearest its own prompt among the panel's twenty

    ./analysis/who_decides.py 01a09e21_parquet 01a10613_parquet

Intervals resample prompts in the panel, and runs within a prompt and network in the
follow-up. Results -> analysis/who_decides.json, figure in analysis/who_decides/,
summary to stdout.
"""

import argparse
import itertools
import json
import os
import pathlib
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import polars as pl
from scipy.optimize import least_squares

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import drift_memory as panel
from embedder_robustness import SECOND, second_cells

HERE = pathlib.Path(__file__).parent
OUT = pathlib.Path(__file__).with_suffix(".json")
VECTORS = HERE.parent / "output" / "image_embedding"

# ages half a doubling apart, with a break where the panel stops
EDGES = (1, 2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 64, 91, 128, 151, 214, 302, 427, 604, 854, 1001)  # fmt: skip
FITTED = 150
SETTLED = 75  # the jitter is read from here on, as the notes read it
BOOTSTRAPS = 1000
SPLITS = 200
PARTS = ("prompt", "generator", "captioner", "pairing", "chance")
LIGHT_BLUE = "#74aaf0"
OF_PROMPT = ("in every network", "in one network only", "with this generator", "with this captioner", "in this pairing")  # fmt: skip
RULERS = ("images, EmbeddingGemma 2", "captions, EmbeddingGemma 2", "captions, Qwen3Embed", "captions, BGE-M3")  # fmt: skip

LAWS = {
    "odds a power of age": (lambda a, even, g: 1 / (1 + (a / np.exp(even)) ** g), (3.5, 0.4)),
    "straight in log age": (lambda a, c, b: c - b * np.log2(a), (0.85, 0.07)),
    "stretched exponential": (lambda a, t, g: np.exp(-((a / np.exp(t)) ** g)), (5.0, 0.35)),
    "power of age, whole at age 0": (lambda a, t, g: (1 + a / np.exp(t)) ** -g, (0.5, 0.2)),
    "exponential to a level": (lambda a, c, t, to: (c - to) * np.exp(-a / np.exp(t)) + to, (0.8, 3.0, 0.3)),
    "exponential": (lambda a, c, t: c * np.exp(-a / np.exp(t)), (0.8, 5.0)),
}  # fmt: skip
ODDS = LAWS["odds a power of age"][0]


def above_a_level(a: np.ndarray, even: float, g: float, level: float) -> np.ndarray:
    return level + (1 - level) * ODDS(a, even, g)


def bins(states: int) -> list[tuple[int, int]]:
    """First age and one past the last, for each bin a run of this length fills."""
    return [(a, b) for a, b in itertools.pairwise(EDGES) if b <= states + 1]


def mid_ages(states: int) -> np.ndarray:
    return np.array([np.exp(np.log(np.arange(a, b)).mean()) for a, b in bins(states)])


# --- the rulers


def embedded(export: pathlib.Path, side: str) -> np.ndarray:
    """One side of every run in EmbeddingGemma 2, in the order of `load_cells`."""
    runs = pl.read_parquet(export / "runs.parquet").sort("network", "initial_prompt", "run_number")  # fmt: skip
    folder = VECTORS / export.name.split("_")[0]
    return np.stack([np.load(folder / f"{run}.npz")[side] for run in runs["id"]])


def load(export: pathlib.Path, ruler: str) -> tuple[np.ndarray, list, list]:
    """Vectors as (network, prompt, run, state, dimension), the networks, the prompts."""
    cells, prompts, captions = panel.load_cells(export)
    networks = [tuple(json.loads(n)) for n in cells]
    assert networks == sorted(networks)
    if ruler == "captions, BGE-M3":
        texts = json.loads((SECOND / "captions.json").read_text())
        cells = second_cells(captions, {t: i for i, t in enumerate(texts)}, np.load(SECOND / "vectors.npy", mmap_mode="r"))  # fmt: skip
    shape = (len(cells), *next(iter(cells.values())).shape[:3], -1)
    if ruler.endswith("EmbeddingGemma 2"):
        side = ruler.split("s, ")[0]
        return embedded(export, side).reshape(shape), networks, prompts
    return np.stack([c.astype(np.float32) for c in cells.values()]), networks, prompts


def in_parallel(work: Callable, jobs: list[tuple], threads: int = 4) -> list:
    """`work(*job)` for each job, each in a process of its own with a few threads."""
    os.environ["OMP_NUM_THREADS"] = str(threads)
    with ProcessPoolExecutor(len(jobs), mp_context=get_context("spawn")) as pool:
        return [f.result() for f in [pool.submit(work, *job) for job in jobs]]


# --- what everything is computed from


def measure(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Over pairs of runs: mean inner product at the same state, and of one run's first
    state with the other's, both as (age bin, run, run). And each run's jitter."""
    flat = x.reshape(-1, *x.shape[-2:])
    ages = bins(flat.shape[1])
    same, first = (np.empty((len(ages), len(flat), len(flat))) for _ in range(2))
    for b, (lo, hi) in enumerate(ages):
        part = flat[:, lo - 1 : hi - 1].astype(np.float64)
        wide = part.reshape(len(flat), -1)
        same[b] = wide @ wide.T / (hi - lo)
        first[b] = flat[:, 0] @ part.mean(axis=1).T
    step = np.diff(flat[:, SETTLED:].astype(np.float64), axis=1)
    jitter = -np.einsum("rtd,rtd->rt", step[:, :-1], step[:, 1:]).mean(axis=1)
    return same, first, jitter


def between_cells(pairs: np.ndarray, weight: np.ndarray, shape: tuple) -> np.ndarray:
    """(age, network, prompt, network, prompt): means over pairs of different runs.

    `weight`: (network x prompt, run), how often each run was drawn.
    """
    cells, runs = weight.shape
    pairs = pairs.reshape(-1, cells, runs, cells, runs)
    total = weight.sum(axis=1)
    out = np.einsum("bxrys,xr,ys->bxy", pairs, weight, weight, optimize=True)
    out /= np.outer(total, total)
    i = np.arange(cells)
    drawn = weight[:, :, None] * weight[:, None] * (1 - np.eye(runs))
    out[:, i, i] = np.einsum("xbrs,xrs->bx", pairs[:, i, :, i], drawn) / drawn.sum(axis=(1, 2))  # fmt: skip
    return out.reshape(-1, *shape, *shape)


def by_sharing(table: np.ndarray, networks: list) -> np.ndarray:
    """(age, shares the generator, shares the captioner, prompt, prompt)."""
    g, k = (np.array([n[i] for n in networks]) for i in (0, 1))
    out = np.empty((len(table), 2, 2, table.shape[2], table.shape[2]))
    pairs = table.transpose(0, 1, 3, 2, 4)
    for a in (0, 1):
        for b in (0, 1):
            out[:, a, b] = pairs[:, ((g[:, None] == g) == a) & ((k[:, None] == k) == b)].mean(axis=1)  # fmt: skip
    return out


def near_and_far(tables: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Means over a prompt with itself and with the others, over the prompts drawn."""
    apart = idx[:, None] != idx
    far = (tables[..., idx[:, None], idx] * apart).sum(axis=(-2, -1)) / apart.sum()
    return tables[..., idx, idx].mean(axis=-1), far


def components(shared: np.ndarray, jitter: np.ndarray, idx: np.ndarray, length: float | np.ndarray = 1.0) -> dict:  # fmt: skip
    """The parts of the spread by age, over the prompts drawn. `jitter` by prompt, over
    the networks; `length`, a state's mean squared length, likewise if it is not 1."""
    near, far = near_and_far(shared, idx)
    held = near - far
    out = {
        "prompt": held[:, 1, 1],
        "in every network": held[:, 0, 0],
        "in one network only": held[:, 1, 1] - held[:, 0, 0],
        "with this generator": held[:, 1, 0] - held[:, 0, 0],
        "with this captioner": held[:, 0, 1] - held[:, 0, 0],
        "in this pairing": held[:, 1, 1]
        - held[:, 1, 0]
        - held[:, 0, 1]
        + held[:, 0, 0],
        "generator": far[:, 1, 0] - far[:, 0, 0],
        "captioner": far[:, 0, 1] - far[:, 0, 0],
        "pairing": far[:, 1, 1] - far[:, 1, 0] - far[:, 0, 1] + far[:, 0, 0],
        "chance": (length - jitter)[idx].mean() - near[:, 1, 1],
    }
    return out | {"spread": sum(out[p] for p in PARTS)}


def hold(own: np.ndarray, jitter: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """(2, network, age): the prompt's part, and the prompt's and chance's together.

    `own`: (network, age, prompt, prompt), within each network.
    """
    near, far = near_and_far(own, idx)
    return np.stack([near - far, 1 - jitter[:, idx].mean(axis=1)[:, None] - far])


def hold_by_prompt(own: np.ndarray, jitter: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """As `hold`, for each prompt against the others, over the networks in idx."""
    table, prompts = own[idx].mean(axis=0), np.arange(own.shape[2])
    others = prompts[:, None] != prompts
    far = np.stack([table[:, i, others[i]].mean(axis=1) for i in prompts])
    near = table[:, prompts, prompts].T
    return np.stack([near - far, 1 - jitter[idx].mean(axis=0)[:, None] - far])


def within(table: np.ndarray) -> np.ndarray:
    i = np.arange(table.shape[1])
    return table[:, i, :, i]


# --- the laws


def fit(law: Callable, start: tuple, ages: np.ndarray, seen: np.ndarray) -> np.ndarray:
    return least_squares(lambda p: law(ages, *p) - seen, start, x_scale="jac", max_nfev=400).x  # fmt: skip


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def interval(x: np.ndarray) -> list:
    return np.percentile(x, [2.5, 97.5], axis=0).T.tolist()


def compare_laws(ages: np.ndarray, seen: np.ndarray, drawn: np.ndarray) -> dict:
    """Each law fitted to the first 150 states and scored after. `drawn`: resamples."""
    early = ages < FITTED
    out = {}
    for name, (law, start) in LAWS.items():
        p = fit(law, start, ages[early], seen[early])
        said = law(ages[~early], *p)
        out[name] = {
            "numbers": len(start),
            "error_on_the_first_150": rms(law(ages[early], *p) - seen[early]),
            "error_after": rms(said - seen[~early]),
            "said_at_the_end": float(said[-1]),
            "error_fitted_to_all": rms(law(ages, *fit(law, start, ages, seen)) - seen),
        }
    law, start = LAWS["odds a power of age"]
    whole = fit(law, start, ages, seen)
    fits = [fit(law, start, ages, d) for d in drawn]
    short = [law(ages[-1], *fit(law, start, ages[early], d[early])) - d[-1] for d in drawn]  # fmt: skip
    levels = [fit(above_a_level, (3.5, 0.45, 0.05), ages, d) for d in (seen, *drawn)]
    clocks = {}
    for name, a in (("one state earlier", np.maximum(ages - 1, 0.5)), ("one state later", ages + 1)):  # fmt: skip
        p = fit(law, start, a[early], seen[early])
        clocks[name] = {
            "exponent": float(fit(law, start, a, seen)[1]),
            "error_after": rms(law(a[~early], *p) - seen[~early]),
        }
    return {
        "laws": out,
        "seen_at_the_end": float(seen[-1]),
        "sampling_error_at_the_end": float(drawn[:, -1].std()),
        "exponent": float(whole[1]),
        "exponent_interval": interval(np.array([f[1] for f in fits])),
        "if_age_is_counted_from": clocks,
        "level_under_it": float(levels[0][2]),
        "level_under_it_interval": interval(np.array([v[2] for v in levels[1:]])),
        "error_with_a_level": rms(above_a_level(ages, *levels[0]) - seen),
        "even_at_age": float(np.exp(whole[0])),
        "even_at_age_interval": interval(np.exp([f[0] for f in fits])),
        "said_less_seen_at_the_end": float(law(ages[-1], *fit(law, start, ages[early], seen[early])) - seen[-1]),
        "said_less_seen_at_the_end_interval": interval(np.array(short)),
    }  # fmt: skip


def speeds(ages: np.ndarray, curves: np.ndarray) -> tuple[np.ndarray, float]:
    """Each curve's log age of even odds, under one exponent for all of them."""
    n = len(curves)

    def miss(p: np.ndarray) -> np.ndarray:
        return (ODDS(ages, p[:n, None], p[n]) - curves).ravel()

    p = least_squares(miss, [3.5] * n + [0.42]).x
    return p[:n], float(p[n])


def held_out(ages: np.ndarray, half: Callable, others: int, rng: np.random.Generator) -> dict:  # fmt: skip
    """Error on the unseen half of `others` (prompts, or networks) by what is shared.

    `half(idx)`: (2, curve, age), as `hold`, over the prompts or networks in idx.
    """
    errors = []
    for _ in range(SPLITS):
        order = rng.permutation(others)
        a, b = (half(np.sort(o)) for o in np.array_split(order, 2))
        curves, unseen = a[0] / a[1], b[0] / b[1]
        one = ODDS(ages, *fit(*LAWS["odds a power of age"], ages, a[0].mean(axis=0) / a[1].mean(axis=0)))  # fmt: skip
        even, g = speeds(ages, curves)
        free = [least_squares(lambda p, c=c: ODDS(ages, *p) - c, (3.5, 0.42), bounds=((-20, 0.02), (30, 5))).x for c in curves]  # fmt: skip
        errors.append(
            [
                rms(one - unseen),
                rms(ODDS(ages, even[:, None], g) - unseen),
                rms(np.array([ODDS(ages, *p) for p in free]) - unseen),
            ]
        )
    names = ("one curve", "own speed, one exponent", "own speed and exponent")
    mean = np.mean(errors, axis=0).tolist()
    return dict(zip(names, mean, strict=True))


# --- readings that need no partition


def vendi(x: np.ndarray) -> float:
    x = x.astype(np.float64)
    v = np.linalg.eigvalsh(x @ x.T / len(x))
    v = v[v > 1e-12]
    return float(np.exp(-(v * np.log(v)).sum()))


def variety(x: np.ndarray) -> dict:
    states = x.shape[3]
    ages = [a for a in (1, 2, 4, 8, 16, 32, 64, 128, 150, 256, 512, 1000) if a <= states]  # fmt: skip
    one_each = x[:, :, 0]
    return {
        "ages": ages,
        "all_runs": [vendi(x[:, :, :, a - 1].reshape(-1, x.shape[-1])) for a in ages],
        "one_run_a_prompt_in_a_network": [
            float(np.mean([vendi(n[:, a - 1]) for n in one_each])) for a in ages
        ],
    }


def recognition(x: np.ndarray, prompts: list, resample: Callable) -> dict:
    """Share of states nearest their own prompt of the twenty, by age.

    A prompt's similarity is taken less its mean over the runs of the other prompts at
    that state, since a few prompts sit near everything.
    """
    names = json.loads((VECTORS / "prompts.json").read_text())
    like = x @ np.load(VECTORS / "prompts.npy").T
    ref = np.array([names.index(p) for p in prompts])
    base = np.stack(
        [like[:, ref != m][..., m].mean(axis=(0, 1, 2)) for m in range(len(names))],
        axis=-1,
    )
    right = (like - base).argmax(axis=-1) == ref[None, :, None, None]
    by_age = np.stack([right[..., a - 1 : b - 1].mean(axis=-1) for a, b in bins(x.shape[3])])  # fmt: skip
    drawn = np.array([resample(by_age) for _ in range(BOOTSTRAPS)])
    return {
        "right": by_age.mean(axis=(1, 2, 3)).tolist(),
        "interval": interval(drawn),
        "chance": 1 / len(names),
    }


# --- one ruler on one experiment


def read(export: pathlib.Path, ruler: str) -> dict:
    x, networks, prompts = load(export, ruler)
    rng = np.random.default_rng(0)
    shape, runs, states = x.shape[:2], x.shape[2], x.shape[3]
    cells, everyone = shape[0] * shape[1], np.arange(shape[1])
    ages, follow = mid_ages(states), states > FITTED
    same, first, noise = measure(x)
    noise = noise.reshape(cells, runs)

    def statistics(weight: np.ndarray) -> tuple:
        jitter = ((noise * weight).sum(axis=1) / weight.sum(axis=1)).reshape(shape)
        table, early = (between_cells(p, weight, shape) for p in (same, first))
        return by_sharing(table, networks), by_sharing(early, networks), within(table), jitter  # fmt: skip

    def summary(s: tuple, idx: np.ndarray) -> dict[str, np.ndarray]:
        shared, early, _, jitter = s
        parts = components(shared, jitter.mean(axis=0), idx)
        out = {p: parts[p] / parts["spread"] for p in (*PARTS, *OF_PROMPT)}
        near, far = near_and_far(early, idx)
        kept = {"prompt": (near - far)[:, 1, 1], "in every network": (near - far)[:, 0, 0]}  # fmt: skip
        for p, was in kept.items():
            out[f"kept, {p}"] = was / parts[p]
            out[f"kept if independent, {p}"] = np.sqrt(np.maximum(parts[p][0] / parts[p], 0))  # fmt: skip
        return out | {
            "models": out["generator"] + out["captioner"] + out["pairing"],
            "spread": parts["spread"],
            "memory": parts["prompt"] / (parts["prompt"] + parts["chance"]),
        }

    whole = statistics(np.ones((cells, runs)))
    seen = summary(whole, everyone)
    if follow:
        weights = (np.array([np.bincount(d, minlength=runs) for d in rng.integers(0, runs, (cells, runs))], dtype=float) for _ in range(BOOTSTRAPS))  # fmt: skip
        drawn = [summary(statistics(w), everyone) for w in weights]
    else:
        draws = rng.integers(0, shape[1], (BOOTSTRAPS, shape[1]))
        drawn = [summary(whole, d) for d in draws]
    drawn = {k: np.array([d[k] for d in drawn]) for k in seen}
    out = {
        "ages": ages.tolist(),
        "jitter": float(noise.mean()),
        "spread": seen["spread"].tolist(),
        "spread_end_over_start": float(seen["spread"][-1] / seen["spread"][0]),
        "spread_end_over_start_interval": interval(drawn["spread"][:, -1] / drawn["spread"][:, 0]),
        "share": {k: {"value": seen[k].tolist(), "interval": interval(drawn[k])} for k in (*PARTS, *OF_PROMPT, "models")},
        "memory": {"value": seen["memory"].tolist(), "interval": interval(drawn["memory"])},
        "kept_from_the_first_state": {
            p: {
                "value": seen[f"kept, {p}"].tolist(),
                "interval": interval(drawn[f"kept, {p}"]),
                "if_each_run_lost_its_own": seen[f"kept if independent, {p}"].tolist(),
            }
            for p in ("prompt", "in every network")
        },
        "variety": variety(x),
    }  # fmt: skip
    if follow:
        out["law"] = compare_laws(ages, seen["memory"], drawn["memory"])
        curves = np.divide(*hold_by_prompt(whole[2], whole[3], np.arange(shape[0])))
        out["law"]["prompt_by_prompt"] = {
            prompt: {name: rms(law(ages, *fit(law, start, ages, c)) - c) for name, (law, start) in LAWS.items()}
            for prompt, c in zip(prompts, curves, strict=True)
        }  # fmt: skip
    else:
        out["law"] = read_speeds(ages, whole, networks, prompts, seen["memory"], rng)
        table = between_cells(same, np.ones((cells, runs)), shape)
        out["left_out"] = leave_out(ages, table, whole[3], networks)

    def resample(by_age: np.ndarray) -> np.ndarray:
        if not follow:
            return by_age[:, :, rng.integers(0, shape[1], shape[1])].mean(axis=(1, 2, 3))  # fmt: skip
        d = rng.integers(0, runs, (*shape, runs))
        return np.take_along_axis(by_age, d[None], axis=3).mean(axis=(1, 2, 3))

    if ruler.endswith("EmbeddingGemma 2"):  # the only one the prompts are held in
        out["recognition"] = recognition(x, prompts, resample)
    return out


def leave_out(ages: np.ndarray, table: np.ndarray, jitter: np.ndarray, networks: list) -> dict:  # fmt: skip
    """The panel's shares at the end and its exponent, without one model or one prompt.

    `table`: from `between_cells`. Lowest and highest over what is left out.
    """
    everything = [np.arange(n) for n in jitter.shape]

    def read_without(nets: np.ndarray, prompts: np.ndarray) -> dict:
        shared = by_sharing(table[:, nets][:, :, :, nets], [networks[i] for i in nets])
        c = components(shared, jitter[nets].mean(axis=0), prompts)
        memory = c["prompt"] / (c["prompt"] + c["chance"])
        models = c["generator"] + c["captioner"] + c["pairing"]
        shares = {"prompt": c["prompt"], "models": models, "chance": c["chance"]}
        out = {k: float(v[-1] / c["spread"][-1]) for k, v in shares.items()}
        return out | {"exponent": float(fit(*LAWS["odds a power of age"], ages, memory)[1])}  # fmt: skip

    without = {
        "a generator or captioner": [
            read_without(np.array([i for i, n in enumerate(networks) if n[side] != model]), everything[1])
            for side in (0, 1)
            for model in sorted({n[side] for n in networks})
        ],
        "a prompt": [read_without(everything[0], np.delete(everything[1], k)) for k in everything[1]],
    }  # fmt: skip
    return {
        what: {k: [f(r[k] for r in rows) for f in (min, max)] for k in rows[0]}
        for what, rows in without.items()
    }


def read_speeds(ages: np.ndarray, whole: tuple, networks: list, prompts: list, memory: np.ndarray, rng: np.random.Generator) -> dict:  # fmt: skip
    """The panel's part of the law: one curve, or one for each network and prompt?"""
    _, _, own, jitter = whole
    everyone = np.arange(len(prompts))

    def networks_over(idx: np.ndarray) -> np.ndarray:
        return hold(own, jitter, idx)

    def prompts_over(idx: np.ndarray) -> np.ndarray:
        return hold_by_prompt(own, jitter, idx)

    law, start = LAWS["odds a power of age"]
    even, exponent = speeds(ages, np.divide(*networks_over(everyone)))
    curves = np.divide(*prompts_over(np.arange(len(networks))))
    by_prompt, prompt_exponent = speeds(ages, curves)
    errors = {
        name: [rms(LAWS[name][0](ages, *fit(*LAWS[name], ages, c)) - c) for c in curves]
        for name in ("odds a power of age", "exponential")
    }
    one = fit(law, start, ages, memory)
    return {
        "exponent": float(one[1]),
        "even_at_age": float(np.exp(one[0])),
        "error": rms(law(ages, *one) - memory),
        "networks": {
            "exponent_with_own_speeds": exponent,
            "even_at_age": {" + ".join(n): float(np.exp(e)) for n, e in zip(networks, even, strict=True)},
            "error_on_held_out_prompts": held_out(ages, networks_over, len(prompts), rng),
        },
        "prompts": {
            "exponent_with_own_speeds": prompt_exponent,
            "even_at_age": {prompts[i]: float(np.exp(by_prompt[i])) for i in np.argsort(-by_prompt)},
            "prompts_the_law_fits_better_than_an_exponential": int(np.sum(np.less(*errors.values()))),
            "error_on_held_out_networks": held_out(ages, prompts_over, len(networks), rng),
        },
    }  # fmt: skip


# --- the figure


def draw(result: dict) -> None:
    import matplotlib.pyplot as plt
    from drift_memory import AQUA, BLUE, INK, MUTED, ORANGE, SECONDARY, SURFACE, styled

    images = RULERS[0]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.4), width_ratios=(1, 1, 1.1), layout="constrained")  # fmt: skip
    fig.patch.set_facecolor(SURFACE)
    top = max(max(result[name][images]["spread"]) for name in ("panel", "follow_up"))
    titles = (
        ("panel", "16 networks, 20 prompts, 150 states"),
        ("follow_up", "6 networks, 5 prompts, 1,000 states"),
    )
    for ax, (name, title) in zip(axes[:2], titles, strict=True):
        r = result[name][images]
        ages, spread = np.array(result[name]["ages"]), np.array(r["spread"])
        share = {k: np.array(v["value"]) for k, v in r["share"].items()}
        styled(ax)
        low, middle = np.zeros(len(ages)), {}
        bands = (
            ("in every network", BLUE, "the prompt, in every network"),
            ("in one network only", LIGHT_BLUE, "the prompt, in this network only"),
            ("models", AQUA, "the models themselves"),
            ("chance", ORANGE, "chance (the seeds)"),
        )
        for part, colour, label in bands:
            high = low + share[part] * spread
            ax.fill_between(ages, low, high, color=colour, alpha=0.9, linewidth=0, label=label)  # fmt: skip
            ax.plot(ages, high, color=SURFACE, linewidth=2)
            middle[part] = (low[-1] + high[-1]) / 2
            ax.annotate(f"{100 * share[part][-1]:.0f}%", (ages[-1], middle[part]), (5, 0), textcoords="offset points", va="center", fontsize=8.5, color=SECONDARY, annotation_clip=False)  # fmt: skip
            low = high
        ticks = [t for t in (1, 10, 100, 1000) if t <= ages[-1] * 1.1]
        ax.set(xscale="log", xlim=(1, ages[-1]), ylim=(0, 1.08 * top))
        ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel("times round the loop", color=SECONDARY, fontsize=9)
        ax.set_title(f"Why the images of two runs differ\n{title}", loc="left", color=INK, fontsize=10)  # fmt: skip
    axes[0].set_ylabel("spread between runs (cosine distance)", color=SECONDARY, fontsize=9)  # fmt: skip
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower left", ncols=4, frameon=False, fontsize=8.5, labelcolor=SECONDARY)  # fmt: skip

    ax, r = styled(axes[2]), result["follow_up"]
    ages = np.array(r["ages"])
    early, line = ages < FITTED, np.geomspace(1, 1000, 60)
    for ruler, colour in ((RULERS[2], ORANGE), (images, BLUE)):
        m = np.array(r[ruler]["memory"]["value"])
        said = ODDS(line, *fit(*LAWS["odds a power of age"], ages[early], m[early]))
        ax.plot(line, said / (1 - said), color=colour, linewidth=1.4)
        ax.plot(ages, m / (1 - m), "o", color=colour, markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.2, label=ruler)  # fmt: skip
    ax.axhline(1, color=MUTED, linewidth=0.8)
    ax.text(1.05, 1.06, "even odds", color=SECONDARY, fontsize=8)
    ax.axvline(FITTED, color=MUTED, linewidth=0.8)
    ax.text(FITTED * 1.08, 5.2, "lines fitted\nup to here", color=SECONDARY, fontsize=8, va="top")  # fmt: skip
    ax.set(xscale="log", yscale="log", xlim=(0.9, 1150), ylim=(0.18, 7))
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax.set_yticks([0.25, 0.5, 1, 2, 4], ["1:4", "1:2", "1:1", "2:1", "4:1"])
    ax.minorticks_off()
    ax.set_xlabel("times round the loop", color=SECONDARY, fontsize=9)
    ax.set_title("Odds of the prompt against chance\nin the 1,000-state runs", loc="left", color=INK, fontsize=10)  # fmt: skip
    ax.legend(loc="lower left", frameon=False, fontsize=8.5, labelcolor=SECONDARY)
    panel.FIGURES = OUT.with_suffix("")
    panel.save(fig, "shares")


# --- the summary


def show(result: dict) -> None:
    for name in ("panel", "follow_up"):
        ages = np.array(result[name]["ages"])
        print(f"\n== {name}: ages", np.round(ages).astype(int))
        for ruler, r in result[name].items():
            if ruler == "ages":
                continue
            share = {k: np.round(100 * np.array(v["value"])).astype(int) for k, v in r["share"].items()}  # fmt: skip
            last = {k: np.round(100 * np.array(v["interval"][-1])).astype(int).tolist() for k, v in r["share"].items()}  # fmt: skip
            print(f"{ruler}: spread {r['spread'][0]:.3f} -> {r['spread'][-1]:.3f}, x{r['spread_end_over_start']:.2f} {np.round(r['spread_end_over_start_interval'], 2)}")  # fmt: skip
            for k in ("prompt", *OF_PROMPT, "generator", "captioner", "pairing", "chance"):  # fmt: skip
                print(f"   {k:25}", share[k], last[k])
            print("   memory                   ", np.round(r["memory"]["value"], 2))
            for p, kept in r["kept_from_the_first_state"].items():
                print(f"   from the first state, {p}:", np.round(100 * np.array(kept["value"])).astype(int), np.round(100 * np.array(kept["interval"][-1])).astype(int), "if each run lost its own", round(100 * kept["if_each_run_lost_its_own"][-1]))  # fmt: skip
            v = r["variety"]
            print("   different states         ", dict(zip(v["ages"], np.round(v["all_runs"], 1).tolist(), strict=True)), "one run a prompt", np.round(v["one_run_a_prompt_in_a_network"], 1)[[0, -1]])  # fmt: skip
            if "recognition" in r:
                print("   nearest its own prompt   ", np.round(100 * np.array(r["recognition"]["right"])).astype(int), np.round(100 * np.array(r["recognition"]["interval"][-1])).astype(int))  # fmt: skip
            law = r["law"]
            if name == "follow_up":
                print(f"   exponent {law['exponent']:.3f} {np.round(law['exponent_interval'], 3)}, even at {law['even_at_age']:.0f} {np.round(law['even_at_age_interval'])}; said less seen at the end {law['said_less_seen_at_the_end']:+.3f} {np.round(law['said_less_seen_at_the_end_interval'], 3)}; seen {law['seen_at_the_end']:.3f} +- {law['sampling_error_at_the_end']:.3f}")  # fmt: skip
                print("      counted from", {k: {a: round(b, 3) for a, b in v.items()} for k, v in law["if_age_is_counted_from"].items()})  # fmt: skip
                print(f"      level under it {law['level_under_it']:.3f} {np.round(law['level_under_it_interval'], 3)}, error {law['error_with_a_level']:.4f}")  # fmt: skip
                best = [min(v, key=v.get) for v in law["prompt_by_prompt"].values()]
                print("      best for each prompt alone:", best)
                for k, v in law["laws"].items():
                    print(f"      {k:30} {v['numbers']} numbers, first 150 {v['error_on_the_first_150']:.3f}, after {v['error_after']:.3f}, says {v['said_at_the_end']:.3f}, fitted to all {v['error_fitted_to_all']:.3f}")  # fmt: skip
                continue
            print(f"   exponent {law['exponent']:.3f}, even at {law['even_at_age']:.0f}, error {law['error']:.4f}")  # fmt: skip
            for what, ranges in r["left_out"].items():
                print(f"   without {what}:", {k: np.round(v, 2).tolist() for k, v in ranges.items()})  # fmt: skip
            for k in ("networks", "prompts"):
                q = law[k]
                even = list(q["even_at_age"].values())
                errors = q.get("error_on_held_out_prompts") or q["error_on_held_out_networks"]  # fmt: skip
                print(f"   {k}: exponent {q['exponent_with_own_speeds']:.3f}, even at {min(even):.1f}-{max(even):.0f}, median {np.median(even):.0f}; held out", {a: round(b, 4) for a, b in errors.items()})  # fmt: skip
            print("   better than an exponential in", law["prompts"]["prompts_the_law_fits_better_than_an_exponential"], "prompts")  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("panel_export", type=pathlib.Path)
    parser.add_argument("follow_up_export", type=pathlib.Path)
    args = parser.parse_args()
    exports = {"panel": args.panel_export, "follow_up": args.follow_up_export}
    jobs = [(name, ruler) for name in exports for ruler in RULERS]
    found = in_parallel(read, [(exports[name], ruler) for name, ruler in jobs])
    result: dict = {name: {} for name in exports}
    for (name, ruler), r in zip(jobs, found, strict=True):
        result[name]["ages"] = r.pop("ages")
        result[name][ruler] = r
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    draw(result)
    show(result)


if __name__ == "__main__":
    main()
