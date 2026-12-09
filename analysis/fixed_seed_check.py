#!/usr/bin/env python
"""Is the loop a deterministic map once the seed is fixed? (TASK-112 AC#3, GPU)

TASK-112's fixed-seed arm reuses one text-to-image seed at every step of a
run. With greedy captioners that should make a run a deterministic map of its
prompt, so a caption that recurs means a cycle. Before any pipeline work this
checks the premise and takes a first look at what such runs do.

Six runs: three of the follow-up's prompts at two seeds each, on Flux2Klein +
Gemma4 and again on Flux2Klein + Moondream3, whose captions are a quarter as
long. Each step goes through the production invoke path: the image is encoded
to AVIF as the pipeline stores it before the captioner reads it.

    run a      30 text states, the six runs in order
    run b      30 text states in another process, with the runs rotated by one
               so that every image shares its text-to-image batch of two with a
               different run
    run long   150 text states, the six runs in order

`a` against `b` asks whether a caption depends on what shares its batch, and
`a` against the first 30 states of `long` whether a second process repeats the
first. `long` is then read for what a deterministic run does: whether a caption
recurs exactly (the run is on a cycle from there), how large a step is with no
fresh noise in it, and how far apart the two seeds of a prompt and the prompts
of a seed sit. The same distances from the long follow-up's runs of these
prompts on this network, where every image has a fresh seed, are set beside
them.

    venv=_build/dev/snex/projects/Elixir.PanicTda.Models.PythonInterpreter/venv
    $venv/bin/python analysis/fixed_seed_check.py run a
    $venv/bin/python analysis/fixed_seed_check.py run b --rotate 1
    $venv/bin/python analysis/fixed_seed_check.py run long --states 150
    $venv/bin/python analysis/fixed_seed_check.py summarise

`run` takes `--captioner Moondream3` for the second network. Captions and
embeddings of each pass are kept under output/fixed_seed_check/<captioner>/
(untracked). Results -> analysis/fixed_seed_check.json.
"""

import argparse
import base64
import itertools
import json
import pathlib
import sqlite3
import sys
import time

import numpy as np
import pyvips

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "priv" / "python"))

OUT = pathlib.Path(__file__).with_suffix(".json")
RAW = HERE.parent / "output" / "fixed_seed_check"

GENERATOR, EMBEDDER = "Flux2Klein", "Qwen3Embed"
CAPTIONERS = ("Gemma4", "Moondream3")
PROMPTS = [
    "a red apple on a wooden table",
    "a man standing in a doorway",
    "a city slowly turning into a forest",
]
SEEDS = [20261208, 1123581321]
RUNS = [(p, s) for p in PROMPTS for s in SEEDS]
SHORT = 30
FOLLOW_UP = "01a10613"
DB = (HERE.parent / "priv" / "panic_tda_dev.db").resolve()


def to_avif(png_b64: str) -> str:
    """The pipeline's storage encoding (ImageConverter.to_avif!/2), as base64."""
    image = pyvips.Image.new_from_buffer(base64.b64decode(png_b64), "")
    return base64.b64encode(image.heifsave_buffer(compression="av1", Q=50)).decode()


def run(captioner: str, label: str, states: int, rotate: int) -> None:
    import panic_models as pm

    pm.setup()
    order = [(i + rotate) % len(RUNS) for i in range(len(RUNS))]
    texts = [RUNS[i][0] for i in order]
    seeds = [RUNS[i][1] for i in order]
    captions: list[list[str]] = [[] for _ in RUNS]
    # as the engine does: one model on the GPU at a time
    for name in (GENERATOR, captioner):
        pm.load_model(name)
        pm.swap_to_cpu(name)
    t0 = time.time()
    for state in range(states):
        pm.swap_to_gpu(GENERATOR)
        pngs = pm.invoke_t2i_batch(GENERATOR, texts, seeds)
        pm.swap_to_cpu(GENERATOR)
        pm.swap_to_gpu(captioner)
        texts = pm.invoke_i2t_batch(captioner, [to_avif(p) for p in pngs])
        pm.swap_to_cpu(captioner)
        for slot, text in zip(order, texts, strict=True):
            captions[slot].append(text)
        if state % 10 == 9:
            per = (time.time() - t0) / (state + 1)
            print(
                f"[{label}] state {state + 1}/{states}, {per:.0f} s a state", flush=True
            )

    pm.unload_all_models()
    pm.load_model(EMBEDDER)
    flat = [c for run_captions in captions for c in run_captions]
    vectors = np.stack(
        [
            np.frombuffer(base64.b64decode(b), dtype=np.float32)
            for b in pm.embed_text(EMBEDDER, flat)
        ]
    ).reshape(len(RUNS), states, -1)
    pm.unload_all_models()

    raw = RAW / captioner
    raw.mkdir(parents=True, exist_ok=True)
    (raw / f"{label}.json").write_text(
        json.dumps(
            {
                "label": label,
                "rotate": rotate,
                "runs": [{"prompt": p, "seed": s} for p, s in RUNS],
                "captions": captions,
            },
            indent=1,
        )
    )
    np.save(raw / f"{label}.npy", vectors)


def load(captioner: str, label: str) -> tuple[list[list[str]], np.ndarray]:
    raw = RAW / captioner
    captions = json.loads((raw / f"{label}.json").read_text())["captions"]
    vectors = np.load(raw / f"{label}.npy").astype(np.float64)
    return captions, vectors / np.linalg.norm(vectors, axis=2, keepdims=True)


def first_difference(a: list[str], b: list[str]) -> int | None:
    """The first text state at which two passes of one run disagree."""
    return next((t for t, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None)


def recurrence(captions: list[str]) -> dict | None:
    """The first caption that repeats an earlier one exactly, and what follows."""
    seen: dict[str, int] = {}
    for t, caption in enumerate(captions):
        if caption in seen:
            period = t - seen[caption]
            rest = range(t, len(captions))
            return {
                "first_recurrence_at": t,
                "returns_to": seen[caption],
                "period": period,
                # a deterministic map repeats the whole cycle from here on
                "periodic_from_there": all(
                    captions[u] == captions[u - period] for u in rest
                ),
            }
        seen[caption] = t
    return None


def distances(x: np.ndarray, lo: int, hi: int) -> dict:
    """Mean cosine distances over text states [lo, hi), x as (run, state, dim)."""
    by = {key: i for i, key in enumerate(RUNS)}
    gram = 1.0 - np.einsum("atd,btd->abt", x[:, lo:hi], x[:, lo:hi]).mean(axis=2)
    same_prompt = [gram[by[p, s], by[p, t]] for p in PROMPTS for s, t in [SEEDS]]
    same_seed = [
        gram[by[p, s], by[q, s]]
        for s in SEEDS
        for p, q in itertools.combinations(PROMPTS, 2)
    ]
    neither = [
        gram[by[p, s], by[q, t]]
        for p, q in itertools.permutations(PROMPTS, 2)
        for s, t in [SEEDS]
    ]
    step = 1.0 - np.einsum("atd,atd->at", x[:, lo : hi - 1], x[:, lo + 1 : hi])
    two = 1.0 - np.einsum("atd,atd->at", x[:, lo : hi - 2], x[:, lo + 2 : hi])
    return {
        "text_states": [lo, hi],
        "step": float(step.mean()),
        "two_steps": float(two.mean()),
        "one_prompt_two_seeds": float(np.mean(same_prompt)),
        "two_prompts_one_seed": float(np.mean(same_seed)),
        "two_prompts_two_seeds": float(np.mean(neither)),
    }


def fresh_seed_reference(captioner: str, states: int) -> list[dict]:
    """The same distances in the follow-up's runs of these prompts on this network,
    where every image has a fresh seed."""
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=60)
    network = json.dumps([GENERATOR, captioner], separators=(",", ":"))
    x = []
    for prompt in PROMPTS:
        runs = con.execute(
            "select id from runs where experiment_id like ? and network = ? "
            "and initial_prompt = ? order by run_number",
            (FOLLOW_UP + "%", network, prompt),
        ).fetchall()
        x.append(
            [
                [
                    np.frombuffer(v, dtype="<f4")
                    for (v,) in con.execute(
                        "select e.vector from invocations i "
                        "join embeddings e on e.invocation_id = i.id "
                        "where i.run_id = ? and e.embedding_model = ? "
                        "and i.sequence_number < ? order by i.sequence_number",
                        (run_id, EMBEDDER, 2 * states),
                    )
                ]
                for (run_id,) in runs
            ]
        )
    x = np.asarray(x, dtype=np.float64)  # (prompt, run, state, dim)
    x /= np.linalg.norm(x, axis=3, keepdims=True)
    n_prompts, n_runs = x.shape[:2]
    out = []
    for lo in range(0, states - 49, 50):
        hi = lo + 50
        chunk = x[:, :, lo:hi]
        gram = 1.0 - np.einsum("prtd,qstd->pqrs", chunk, chunk) / (hi - lo)
        same = np.eye(n_prompts, dtype=bool)
        step = 1.0 - np.einsum("prtd,prtd->prt", chunk[:, :, :-1], chunk[:, :, 1:])
        two = 1.0 - np.einsum("prtd,prtd->prt", chunk[:, :, :-2], chunk[:, :, 2:])
        out.append(
            {
                "text_states": [lo, hi],
                "step": float(step.mean()),
                "two_steps": float(two.mean()),
                "one_prompt_two_runs": float(
                    gram[same][:, ~np.eye(n_runs, dtype=bool)].mean()
                ),
                "two_prompts": float(gram[~same].mean()),
            }
        )
    return out


def summarise_network(captioner: str) -> dict:
    a, _ = load(captioner, "a")
    b, _ = load(captioner, "b")
    result: dict = {
        "network": [GENERATOR, captioner],
        "runs": [{"prompt": p, "seed": s} for p, s in RUNS],
        "short_text_states": SHORT,
        "other_batch_mates": {
            "compared": "a against b (another process, runs rotated by one)",
            "first_difference": [
                first_difference(x, y) for x, y in zip(a, b, strict=True)
            ],
        },
    }
    if (RAW / captioner / "long.json").exists():
        long, x = load(captioner, "long")
        states = x.shape[1]
        result["another_process"] = {
            "compared": f"a against the first {SHORT} states of long (same order)",
            "first_difference": [
                first_difference(u, v) for u, v in zip(a, long, strict=True)
            ],
        }
        result["long"] = {
            "text_states": states,
            "recurrence": [recurrence(c) for c in long],
            "distinct_captions": [len(set(c)) for c in long],
            "windows": [distances(x, lo, lo + 50) for lo in range(0, states - 49, 50)],
            "step_by_run_last_50": (
                1.0 - np.einsum("atd,atd->at", x[:, -50:-1], x[:, -49:])
            )
            .mean(axis=1)
            .tolist(),
            "last_captions": [c[-1] for c in long],
        }
        result["fresh_seed_reference"] = {
            "experiment": FOLLOW_UP,
            "windows": fresh_seed_reference(captioner, states),
        }
    return result


def summarise() -> None:
    results = {
        f"{GENERATOR} + {c}": summarise_network(c)
        for c in CAPTIONERS
        if (RAW / c / "a.json").exists()
    }
    OUT.write_text(json.dumps({"networks": results}, indent=2) + "\n")
    for name, result in results.items():
        print(f"\n{name}")
        print(json.dumps({k: v for k, v in result.items() if k != "long"}, indent=2))
        if "long" in result:
            r = result["long"]
            print("recurrence:", json.dumps(r["recurrence"]))
            print("distinct captions per run:", r["distinct_captions"])
            for w in r["windows"]:
                print(json.dumps(w))
            print("with a fresh seed at every step:")
            for w in result["fresh_seed_reference"]["windows"]:
                print(json.dumps(w))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("label")
    p.add_argument("--states", type=int, default=SHORT)
    p.add_argument("--rotate", type=int, default=0)
    p.add_argument("--captioner", choices=CAPTIONERS, default=CAPTIONERS[0])
    sub.add_parser("summarise")
    args = parser.parse_args()
    if args.command == "run":
        run(args.captioner, args.label, args.states, args.rotate)
    else:
        summarise()


if __name__ == "__main__":
    main()
