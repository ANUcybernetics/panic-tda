#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "polars>=1.0",
#   "numpy>=2.0",
#   "scipy>=1.14",
#   "matplotlib>=3.9",
# ]
# ///
"""The analysis of variance of Hintze et al. (Patterns 2025), on the panel

They ran 4 generators x 4 captioners x 40 runs for 100 steps and put each run's cosine
distance between consecutive embeddings through a two-way analysis of variance. Eta
squared was 13.6% for the captioner, 0.2% for the generator, 0.8% for the pairing. The
panel (01a09e21) has the same shape: 4 x 4 x 40 runs, here cut to their 100 steps.

- step: their response, the mean distance between consecutive states of a run
- jitter: the part of a step that the next step undoes, and kept: the rest of it. The
  same analysis is done on each
- through jitter: step = jitter + kept, so the variance of the four captioners' mean
  steps divides into their covariance with each part. The share through jitter is how
  much of the captioner's effect on step size is an effect on jitter. Likewise for the
  generator

- networks' jitter: the variance of the 16 networks' mean jitter divided between
  generator, captioner and pairing, over the same 100 steps and from state 75 on, where
  `drift-and-memory.md` reads it

    ./analysis/hintze_table.py 01a09e21_parquet

Intervals resample prompts. Results -> analysis/hintze_table.json, summary to stdout.
"""

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from who_decides import RULERS, load

OUT = pathlib.Path(__file__).with_suffix(".json")
STEPS = 100
SETTLED = 75
BOOTSTRAPS = 2000
PARTS = ("step", "jitter", "kept")
THEIRS = {"generator": 0.002, "captioner": 0.136, "pairing": 0.008}


def parts(x: np.ndarray) -> np.ndarray:
    """(part of a step, network, prompt, run), over all the states given."""
    step = np.diff(x.astype(np.float64), axis=-2)
    size = np.einsum("...td,...td->...", step, step) / 2 / step.shape[-2]
    undone = -np.einsum("...td,...td->...", step[..., :-1, :], step[..., 1:, :])
    jitter = undone / (step.shape[-2] - 1)
    return np.stack([size, jitter, size - jitter])


def eta_squared(y: np.ndarray) -> dict:
    """Two-way analysis of variance of y: (generator, captioner, run)."""
    mean = y.mean()
    g, k = y.mean(axis=(1, 2)) - mean, y.mean(axis=(0, 2)) - mean
    cell = y.mean(axis=2) - mean
    total = ((y - mean) ** 2).mean()
    return {
        "generator": (g**2).mean() / total,
        "captioner": (k**2).mean() / total,
        "pairing": ((cell - g[:, None] - k) ** 2).mean() / total,
    }


def of_networks(jitter: np.ndarray) -> dict:
    """Shares of the variance among networks. jitter: (generator, captioner, run)."""
    shares = eta_squared(jitter.mean(axis=2, keepdims=True))
    return {k: float(v) for k, v in shares.items()}


def figures(y: np.ndarray) -> dict:
    """y: (part, generator, captioner, run)."""
    out = {p: eta_squared(v) for p, v in zip(PARTS, y, strict=True)}
    through = {}
    for who, axes in (("generator", (2, 3)), ("captioner", (1, 3))):
        m = y.mean(axis=axes)
        m = m - m.mean(axis=1, keepdims=True)
        through[who] = (m[1] * m[0]).sum() / (m[0] ** 2).sum()
    return out | {"through jitter": through}


def everything(y: np.ndarray, late: np.ndarray, idx: np.ndarray) -> dict:
    """All figures over the prompts drawn. y, late: (part, generator, captioner, prompt,
    run), over the first STEPS steps and from state SETTLED on."""
    early, settled = (v[:, :, :, idx].reshape(*v.shape[:3], -1) for v in (y, late))
    return figures(early) | {
        "networks' jitter": of_networks(early[1]),
        "networks' jitter from state 75": of_networks(settled[1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("panel_export", type=pathlib.Path)
    export = parser.parse_args().panel_export
    result: dict = {"steps": STEPS, "Hintze et al.": THEIRS}
    for ruler in RULERS:
        x, networks, prompts = load(export, ruler)
        generators, captioners = (sorted({n[i] for n in networks}) for i in (0, 1))
        assert networks == [(g, k) for g in generators for k in captioners]
        shape = (len(PARTS), len(generators), len(captioners), len(prompts), -1)
        y = parts(x[..., : STEPS + 1, :]).reshape(shape)
        late = parts(x[..., SETTLED:, :]).reshape(shape)  # fmt: skip
        rng = np.random.default_rng(0)
        draws = [everything(y, late, rng.integers(0, len(prompts), len(prompts))) for _ in range(BOOTSTRAPS)]  # fmt: skip
        result[ruler] = {
            part: {
                who: {"value": round(float(v), 3), "interval": np.percentile([d[part][who] for d in draws], [2.5, 97.5]).round(3).tolist()}
                for who, v in of.items()
            }
            for part, of in everything(y, late, np.arange(len(prompts))).items()
        } | {
            "mean step by captioner": dict(zip(captioners, y[0].mean(axis=(0, 2, 3)).round(4).tolist(), strict=True)),
            "mean step by generator": dict(zip(generators, y[0].mean(axis=(1, 2, 3)).round(4).tolist(), strict=True)),
            "jitter share of a step": round(float(y[1].mean() / y[0].mean()), 3),
        }  # fmt: skip
        print(f"\n== {ruler}")
        for part, of in result[ruler].items():
            print(f"   {part:24}", of)
    OUT.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
