#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "polars>=1.0",
#   "numpy>=2.0",
#   "scipy>=1.13",
#   "matplotlib>=3.9",
#   "huggingface-hub>=1.0",
#   "safetensors>=0.5",
# ]
# ///
"""What does each part of the loop decide? The shares of `who_decides.py`, by name (RQ2)

A Universal Concept Encoder (Peng, Kleinberg & Garg 2026) names 62,311 directions in
EmbeddingGemma 2. Along each one a state has a single number, how strongly it shows
the concept, and that number's spread over the panel's runs (01a09e21) divides among
prompt, generator, captioner, pairing and chance as the whole spread does. No concept
has to be called present or absent, which `concept_encoder_pilot.py` found the
shipped cut does poorly, and an image needs no correction for sitting apart from
the texts, since a shift common to all images has no spread.

- kinds: everyday words in five kinds, each read off the concept the pilot chose for it
  on half of the prompts. A word counts if on the other half its concept tells the
  captions that use it from the rest, and their images likewise, at an AUC of 0.8 or
  more. Shares over ages 1-6 and from state 130, and the factor by which the odds of
  prompt against chance fall between
- concepts: over those seen in at least 1 in 200 of the panel's images and captions,
  the ones each part decides most at the end

    ./analysis/named_shares.py 01a09e21_parquet

Intervals resample prompts. Results -> analysis/named_shares.json, summary to stdout.
"""

import argparse
import csv
import json
import pathlib
import sys

import numpy as np
import polars as pl
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file
from scipy.stats import spearmanr

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from who_decides import PARTS, SETTLED, between_cells, by_sharing, components, embedded

HERE = pathlib.Path(__file__).parent
OUT = pathlib.Path(__file__).with_suffix(".json")
PILOT = HERE / "concept_encoder_pilot.json"
START, END = range(6), range(130, 150)
SEEN_IN, SAMPLE = 0.005, range(0, 150, 10)
TOP, LISTED, ALIKE = 128, 8, 0.45
DRAWS = 500

CLEAR = 0.8

KINDS = {
    "things": "window tree table bowl apple flower book chair door lamp car suit hat",
    "places and materials": "wall building street city field forest road house water glass wood brick grass",
    "sky and weather": "sky cloud sun light shadow smoke rain fire storm night star",
    "colours": "red blue green yellow black white orange purple",
    "people": "man woman child person",
}  # fmt: skip


def shares_of(y: np.ndarray, networks: list, draws: np.ndarray) -> np.ndarray:
    """One concept: (draw, start or end, part), y as (network, prompt, run, state)."""
    shape, runs = y.shape[:2], y.shape[2]
    flat = y.reshape(-1, y.shape[3])
    pairs = np.stack([flat[:, w] @ flat[:, w].T / len(w) for w in (START, END)])
    table = between_cells(pairs, np.ones((shape[0] * shape[1], runs)), shape)
    shared = by_sharing(table, networks)
    step = np.diff(y[..., SETTLED:], axis=3)
    jitter = -(step[..., :-1] * step[..., 1:]).mean(axis=(0, 2, 3))
    length = np.stack([np.square(y[..., w]).mean(axis=(0, 2, 3)) for w in (START, END)])
    out = np.empty((len(draws), 2, len(PARTS)))
    for i, idx in enumerate(draws):
        for w in (0, 1):
            c = components(shared[w : w + 1], jitter, idx, length[w])
            out[i, w] = [c[p][0] / c["spread"][0] for p in PARTS]
    return out


def seen(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, cut: float) -> np.ndarray:
    """Share of states that show each concept, by the shipped rule."""
    count = np.zeros(len(weight))
    for lo in range(0, len(x), 2048):
        z = x[lo : lo + 2048] @ weight.T + bias
        floor = np.partition(z, -TOP, axis=1)[:, -TOP, None]
        count += (z >= np.maximum(floor, cut)).sum(axis=0)
    return count / len(x)


def distinct(order: np.ndarray, directions: np.ndarray) -> list[int]:
    """The first few in order that do not point the way of one already taken."""
    out: list[int] = []
    for i in order:
        if all(directions[i] @ directions[j] < ALIKE for j in out):
            out.append(int(i))
        if len(out) == LISTED:
            break
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("panel_export", type=pathlib.Path)
    args = parser.parse_args()
    runs = pl.read_parquet(args.panel_export / "runs.parquet")
    networks = sorted(tuple(json.loads(n)) for n in runs["network"].unique())
    prompts = runs["initial_prompt"].n_unique()
    sides = {
        f"{side}s": embedded(args.panel_export, side).reshape(len(networks), prompts, 2, 150, -1)
        for side in ("image", "caption")
    }  # fmt: skip

    pilot = json.loads(PILOT.read_text())
    repo, revision = pilot["models"]["concepts"]
    head = load_file(hf_hub_download(repo, "encoder.safetensors", revision=revision))
    weight, bias = (head[k].astype(np.float32) for k in ("weight", "bias"))
    with open(hf_hub_download(repo, "labels.csv", revision=revision), newline="") as f:
        labels = [r["label"] for r in csv.DictReader(f)]
    chosen = {r["word"]: r for r in pilot["labels"]["by_word"]}
    clear = {
        w for w, r in chosen.items() if min(r[s]["auc"] for s in ("caption", "image")) >= CLEAR
    }  # fmt: skip

    rng = np.random.default_rng(0)
    everyone = np.arange(prompts)[None]
    draws = np.concatenate([everyone, rng.integers(0, prompts, (DRAWS, prompts))])
    result: dict = {"concepts": {"model": repo, "revision": revision}, "kinds": {}}

    def along(x: np.ndarray, i: int) -> np.ndarray:
        return (x @ weight[i]).astype(np.float64)

    for side, x in sides.items():
        result["kinds"][side] = {}
        for kind, all_words in KINDS.items():
            words = [w for w in all_words.split() if w in clear]
            ids = [labels.index(chosen[w][side[:-1]]["concept"]) for w in words]
            s = np.mean([shares_of(along(x, i), networks, draws) for i in ids], axis=0)
            odds = s[..., PARTS.index("prompt")] / s[..., PARTS.index("chance")]
            result["kinds"][side][kind] = {
                "words": words,
                "start": dict(zip(PARTS, s[0, 0].tolist(), strict=True)),
                "end": dict(zip(PARTS, s[0, 1].tolist(), strict=True)),
                "end_interval": {
                    p: np.percentile(s[1:, 1, j], [2.5, 97.5]).tolist()
                    for j, p in enumerate(PARTS)
                },
                "odds_fall_by_a_factor_of": float(odds[0, 0] / odds[0, 1]),
                "odds_interval": np.percentile(
                    odds[1:, 0] / odds[1:, 1], [2.5, 97.5]
                ).tolist(),
            }

    # images sit apart from the texts the concepts were learned from, so for the
    # question of which concepts are in use they are moved by the gap between the means
    flat = {k: x[:, :, :, SAMPLE].reshape(-1, x.shape[-1]) for k, x in sides.items()}
    moved = flat["images"] + flat["captions"].mean(axis=0) - flat["images"].mean(axis=0)
    flat["images"] = moved / np.linalg.norm(moved, axis=1, keepdims=True)
    cut = float(np.log(0.92278 / (1 - 0.92278)))
    rate = {k: seen(x, weight, bias, cut) for k, x in flat.items()}
    ids = np.flatnonzero(np.minimum(*rate.values()) >= SEEN_IN)
    directions = weight[ids] / np.linalg.norm(weight[ids], axis=1, keepdims=True)
    whole = {
        side: np.array([shares_of(along(x, i), networks, everyone)[0] for i in ids])
        for side, x in sides.items()
    }
    result["concepts"] |= {
        "in_use": len(ids),
        "images_against_captions_spearman": {
            p: float(spearmanr(whole["images"][:, 1, j], whole["captions"][:, 1, j]).statistic)
            for j, p in enumerate(PARTS)
        },
        "median_share_at_the_end": {
            side: dict(zip(PARTS, np.median(s[:, 1], axis=0).tolist(), strict=True))
            for side, s in whole.items()
        },
        "most_decided_by": {
            side: {
                p: [
                    {
                        "concept": labels[ids[i]],
                        "share_at_start": float(s[i, 0, j]),
                        "share_at_end": float(s[i, 1, j]),
                        "seen_in": float(rate[side][ids[i]]),
                    }
                    for i in distinct(np.argsort(-s[:, 1, j]), directions)
                ]
                for j, p in enumerate(PARTS)
            }
            for side, s in whole.items()
        },
    }  # fmt: skip
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    show(result)


def show(result: dict) -> None:
    def line(s: dict) -> str:
        return " ".join(f"{100 * s[p]:4.0f}" for p in PARTS)

    for side, kinds in result["kinds"].items():
        print(f"{side}, % decided by {', '.join(PARTS)}: start, end")
        for kind, r in kinds.items():
            lo, hi = r["odds_interval"]
            print(f"   {kind:21}({len(r['words']):2}) {line(r['start'])}  ->{line(r['end'])}   odds down by {r['odds_fall_by_a_factor_of']:.1f} ({lo:.1f}-{hi:.1f})")  # fmt: skip
    c = result["concepts"]
    print(f"{c['in_use']} concepts in use; images against captions", {k: round(v, 2) for k, v in c["images_against_captions_spearman"].items()})  # fmt: skip
    for side, parts in c["most_decided_by"].items():
        for part, rows in parts.items():
            print(f"{side}, most decided by {part}: " + "; ".join(f"{r['concept'][:44]} {100 * r['share_at_end']:.0f}%" for r in rows))  # fmt: skip


if __name__ == "__main__":
    main()
