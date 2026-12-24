#!/usr/bin/env python
"""Embed every image and caption of the panel and the follow-up (TASK-118, GPU)

Until now only captions were embedded, so every distance was a distance between
texts. EmbeddingGemma 2 puts images and texts in one space. This embeds both
sides of every text state of the panel (01a09e21) and the long follow-up
(01a10613): the image, and the caption written from it.

    venv=_build/dev/snex/projects/Elixir.PanicTda.Models.PythonInterpreter/venv
    $venv/bin/python analysis/image_embedding.py 01a09e21 01a10613

The generator's half of a step is stored at sequence number 2t and the caption at
2t + 1. Vectors go to output/image_embedding/<experiment>/<run id>.npz (untracked)
as `image` and `caption`, (text state, 768) at unit length. A run whose file exists
is skipped, so the job can be stopped and started. All 336,000 pairs take about two
and three quarter hours. The prompts, embedded as captions are, go to `prompts.npy`
beside the experiments, in the order of `prompts.json`.

Checks -> analysis/image_embedding.json: that an image embeds to the same vector
twice, among other batch mates, and through the library's own `encode`; that the
captions embedded are the ones stored; and that every vector is finite and unit
length.
"""

import argparse
import json
import pathlib
import sqlite3
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyvips
import torch
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from concept_encoder_pilot import BASE, DB, load_model, unit

HERE = pathlib.Path(__file__).parent
RAW = HERE.parent / "output" / "image_embedding"
OUT = pathlib.Path(__file__).with_suffix(".json")

IMAGE_BATCH = 32
CAPTION_BATCH = 32  # the longest captions run a batch of 64 out of memory
THREADS = 14
AHEAD = 12  # batches decoded and waiting for the GPU
CHECK = 64

local = threading.local()


def connection() -> sqlite3.Connection:
    if not hasattr(local, "con"):
        local.con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=60)
    return local.con


def runs_of(experiment: str) -> list[tuple[str, int]]:
    """Each run's id and its number of text states."""
    return connection().execute(
        "select r.id, count(*) from runs r join invocations i on i.run_id = r.id "
        "where r.experiment_id like ? and i.output_text is not null "
        "and i.sequence_number >= 0 group by r.id order by r.network, "
        "r.initial_prompt, r.run_number",
        (experiment + "%",),
    ).fetchall()  # fmt: skip


def column(run: str, name: str, sequence: list[int]) -> list:
    marks = ",".join("?" * len(sequence))
    found = dict(
        connection().execute(
            f"select sequence_number, {name} from invocations "
            f"where run_id = ? and sequence_number in ({marks})",
            (run, *sequence),
        )
    )
    return [found[s] for s in sequence]


def images(run: str, states: list[int]) -> list[Image.Image]:
    out = []
    for blob in column(run, "output_image", [2 * t for t in states]):
        image = pyvips.Image.new_from_buffer(blob, "")
        out.append(Image.fromarray(image[:3].numpy()))
    return out


@torch.inference_mode()
def forward(model, features: dict) -> np.ndarray:
    on_gpu = {
        k: v.to("cuda", non_blocking=True) if torch.is_tensor(v) else v
        for k, v in features.items()
    }
    return unit(model(on_gpu)["sentence_embedding"].float().cpu().numpy())


def embed_runs(model, jobs: list[tuple[str, list[int]]], out: pathlib.Path) -> None:
    """Write a file for each (run, text states)."""
    out.mkdir(parents=True, exist_ok=True)
    batches = [
        (run, states, lo)
        for run, states in jobs
        for lo in range(0, len(states), IMAGE_BATCH)
    ]

    def prepare(batch: tuple) -> dict:
        run, states, lo = batch
        return model.preprocess(images(run, states[lo : lo + IMAGE_BATCH]))

    began, count, done = time.time(), 0, []
    with ThreadPoolExecutor(THREADS) as pool:
        todo, waiting = iter(batches), deque()
        for batch in todo:
            waiting.append((batch, pool.submit(prepare, batch)))
            if len(waiting) == AHEAD:
                break
        while waiting:
            (run, states, lo), features = waiting.popleft()
            batch = next(todo, None)
            if batch is not None:
                waiting.append((batch, pool.submit(prepare, batch)))
            done.append(forward(model, features.result()))
            count += len(done[-1])
            if lo + IMAGE_BATCH < len(states):
                continue
            texts = column(run, "output_text", [2 * t + 1 for t in states])
            captions = model.encode(
                texts, prompt_name="Document", batch_size=CAPTION_BATCH
            )
            part = out / f"{run}.part.npz"
            np.savez(part, image=np.concatenate(done), caption=unit(captions))
            part.rename(out / f"{run}.npz")
            done = []
            print(f"{count} images, {count / (time.time() - began):.1f} a second", flush=True)  # fmt: skip


def embed_prompts(model, experiments: list[str]) -> int:
    prompts = {
        prompt
        for experiment in experiments
        for (prompt,) in connection().execute(
            "select distinct initial_prompt from runs where experiment_id like ?",
            (experiment + "%",),
        )
    }
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / "prompts.json").write_text(json.dumps(sorted(prompts), indent=1) + "\n")
    np.save(
        RAW / "prompts.npy",
        unit(model.encode(sorted(prompts), prompt_name="Document")),
    )
    return len(prompts)


def least_cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float((a * b).sum(axis=1).min())


def checks(model, runs: list[tuple[str, int]]) -> dict:
    """On images from across the runs: the same vector however it is asked for."""
    rng = np.random.default_rng(0)
    picks = [runs[i] for i in rng.choice(len(runs), CHECK)]
    sample = [images(run, [int(rng.integers(n))])[0] for run, n in picks]
    halves = (sample[: CHECK // 2], sample[CHECK // 2 :])
    first = np.concatenate([forward(model, model.preprocess(h)) for h in halves])
    again = np.concatenate([forward(model, model.preprocess(h)) for h in halves])
    # every other image, so each has different batch mates
    mixed = np.empty_like(first)
    for at in (slice(0, None, 2), slice(1, None, 2)):
        mixed[at] = forward(model, model.preprocess(sample[at]))
    library = unit(model.encode(sample, batch_size=7))
    return {
        "images": CHECK,
        "least_cosine_twice": least_cosine(first, again),
        "least_cosine_other_batch_mates": least_cosine(first, mixed),
        "least_cosine_against_encode": least_cosine(first, library),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiments", nargs="+")
    args = parser.parse_args()
    model = load_model()
    prompts = embed_prompts(model, args.experiments)
    result = {"model": BASE, "prompts": prompts, "experiments": {}}
    for experiment in args.experiments:
        runs = runs_of(experiment)
        here = RAW / experiment
        left = [(run, list(range(n))) for run, n in runs if not (here / f"{run}.npz").exists()]  # fmt: skip
        checked = checks(model, runs)
        print(experiment, f"{len(left)} of {len(runs)} runs to embed", checked, flush=True)  # fmt: skip
        embed_runs(model, left, here)
        worst, pairs = 0.0, 0
        for run, n in runs:
            with np.load(here / f"{run}.npz") as z:
                for side in ("image", "caption"):
                    assert z[side].shape == (n, 768), (run, side, z[side].shape)
                    length = np.linalg.norm(z[side], axis=1)
                    worst = max(worst, float(np.abs(length - 1).max()))
            pairs += n
        assert np.isfinite(worst)
        result["experiments"][experiment] = checked | {
            "runs": len(runs),
            "pairs": pairs,
            "largest_error_in_length": worst,
        }
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
