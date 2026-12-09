#!/usr/bin/env python
"""Where does the jitter come from? (TASK-113 pilot, GPU)

Jitter is the part of a step that the next step does not keep. Redrawing a
caption at a new seed produces it (`seed_resample.py`), and with Gemma4 a
loop with its seed held fixed keeps about four fifths of it
(`fixed_seed_check.py`). So the seed is one way in and there is at least one
other. This asks how small a
change to a step's input gives a full-size change in its output, and which
half of the step, the generator or the captioner, makes it large.

Forty stored steps of the long follow-up (01a10613) per network: one late step
of each run, with the caption that went in, the seed it was drawn at, and the
caption the run produced next. Each step is replayed and then redone with one
thing changed:

    replay         the stored caption at the stored seed, twice, in different
                   batches: the zero the others are read against
    new seed       the stored caption at two other seeds
    full stop      the stored caption with its final full stop removed (or
                   added), stored seed
    one word       the stored caption less one word, stored seed
    one sentence   the stored caption less its last sentence, stored seed
    one step on    the run's next caption, stored seed
    word and seed  the caption less one word, at a new seed
    same image     the replayed image stored at a lower AVIF quality and
                   captioned again: nothing upstream of the captioner changes

For each the output caption is compared with the replay's, and the image with
the replay's image (root mean square difference of pixels, on a 0-1 scale).
The run's own step, two-step distance and jitter around that state are set
beside them from the stored embeddings.

`stored` is the control on the replay itself. It captions the image the run
stored, byte for byte, twice in different batches, and sets the result against
the caption the run stored; and it sets the replayed image against the stored
one. That says whether a replay months later differs from the run in the
generator, the captioner or neither.

    venv=_build/dev/snex/projects/Elixir.PanicTda.Models.PythonInterpreter/venv
    $venv/bin/python analysis/jitter_source.py run Gemma4
    $venv/bin/python analysis/jitter_source.py run Moondream3
    $venv/bin/python analysis/jitter_source.py stored Gemma4
    $venv/bin/python analysis/jitter_source.py stored Moondream3
    $venv/bin/python analysis/jitter_source.py summarise

Captions, images and embeddings are kept under output/jitter_source/
(untracked). Results -> analysis/jitter_source.json.
"""

import argparse
import base64
import json
import pathlib
import random
import re
import sqlite3
import sys
import time

import numpy as np
import pyvips

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "priv" / "python"))

OUT = pathlib.Path(__file__).with_suffix(".json")
RAW = HERE.parent / "output" / "jitter_source"
DB = (HERE.parent / "priv" / "panic_tda_dev.db").resolve()

EXPERIMENT = "01a10613"
GENERATOR, EMBEDDER = "Flux2Klein", "Qwen3Embed"
CAPTIONERS = ("Gemma4", "Moondream3")
STATE = 500  # the text state whose caption goes in
AROUND = 50  # the run's own step and jitter are taken over STATE +- AROUND
SEED_OFFSET = 0x9E3779B1
QUALITY, LOWER_QUALITY = 50, 40
EDIT_SEED = 0
MIN_WORD = 4
# (name, which input, which seed): inputs and seeds are built in `conditions`
GENERATED = (
    ("replay", "stored", 0),
    ("replay again", "stored", 0),
    ("new seed", "stored", 1),
    ("another new seed", "stored", 2),
    ("full stop", "full stop", 0),
    ("one word", "one word", 0),
    ("one sentence", "one sentence", 0),
    ("one step on", "one step on", 0),
    ("word and seed", "one word", 1),
)
RECAPTIONED = "same image"


def to_avif(png_b64: str, quality: int = QUALITY) -> bytes:
    """The pipeline's storage encoding (ImageConverter.to_avif!/2)."""
    image = pyvips.Image.new_from_buffer(base64.b64decode(png_b64), "")
    return image.heifsave_buffer(compression="av1", Q=quality)


def pixels(png_b64: str) -> np.ndarray:
    image = pyvips.Image.new_from_buffer(base64.b64decode(png_b64), "")
    return image.numpy()[..., :3].astype(np.float32) / 255.0


def toggle_full_stop(text: str) -> str:
    stripped = text.rstrip()
    return stripped[:-1] if stripped.endswith(".") else stripped + "."


def drop_word(text: str, rng: random.Random) -> str:
    """The text less one word of MIN_WORD letters or more, chosen at random."""
    words = list(re.finditer(rf"[A-Za-z]{{{MIN_WORD},}}", text))
    m = rng.choice(words)
    return re.sub(r"  +", " ", text[: m.start()] + text[m.end() :])


def drop_sentence(text: str) -> str:
    """The text less its last sentence, or less its last fifth if it has one."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    if len(sentences) > 1:
        return " ".join(sentences[:-1])
    words = text.split()
    return " ".join(words[: max(1, len(words) * 4 // 5)])


def stored(captioner: str) -> list[dict]:
    """One step of each run: caption in, seed, caption out, and embeddings around it."""
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=60)
    network = json.dumps([GENERATOR, captioner], separators=(",", ":"))
    text_in, image, text_out = 2 * STATE + 1, 2 * STATE + 2, 2 * STATE + 3
    rows = []
    for run_id, prompt, run_number in con.execute(
        "select id, initial_prompt, run_number from runs where experiment_id like ? "
        "and network = ? order by initial_prompt, run_number",
        (EXPERIMENT + "%", network),
    ).fetchall():
        steps = {
            sn: (seed, text)
            for sn, seed, text in con.execute(
                "select sequence_number, seed, output_text from invocations "
                "where run_id = ? and sequence_number between ? and ?",
                (run_id, text_in, text_out),
            )
        }
        around = [
            np.frombuffer(v, dtype="<f4")
            for (v,) in con.execute(
                "select e.vector from invocations i join embeddings e "
                "on e.invocation_id = i.id where i.run_id = ? and e.embedding_model = ? "
                "and i.sequence_number between ? and ? order by i.sequence_number",
                (
                    run_id,
                    EMBEDDER,
                    2 * (STATE - AROUND) + 1,
                    2 * (STATE + AROUND) + 1,
                ),
            )
        ]
        rows.append(
            {
                "run_id": run_id,
                "prompt": prompt,
                "run_number": run_number,
                "caption_in": steps[text_in][1],
                "seed": steps[image][0],
                "caption_out": steps[text_out][1],
                "around": np.stack(around),
            }
        )
    return rows


def conditions(rows: list[dict]) -> tuple[dict[str, list[str]], list[list[int]]]:
    rng = random.Random(EDIT_SEED)
    inputs = {
        "stored": [r["caption_in"] for r in rows],
        "full stop": [toggle_full_stop(r["caption_in"]) for r in rows],
        "one word": [drop_word(r["caption_in"], rng) for r in rows],
        "one sentence": [drop_sentence(r["caption_in"]) for r in rows],
        "one step on": [r["caption_out"] for r in rows],
    }
    seeds = [[(r["seed"] + k * SEED_OFFSET) % 2**32 for r in rows] for k in range(3)]
    return inputs, seeds


def embed(pm, texts: list[str]) -> np.ndarray:
    return np.stack(
        [
            np.frombuffer(base64.b64decode(b), dtype=np.float32)
            for b in pm.embed_text(EMBEDDER, texts)
        ]
    )


def run(captioner: str) -> None:
    import panic_models as pm

    rows = stored(captioner)
    inputs, seeds = conditions(rows)
    n = len(rows)
    out = RAW / captioner
    (out / "images").mkdir(parents=True, exist_ok=True)

    pm.setup()
    pm.load_model(GENERATOR)
    pm.swap_to_gpu(GENERATOR)
    t0 = time.time()
    pngs: dict[str, list[str]] = {}
    for i, (name, which, seed) in enumerate(GENERATED):
        # the second replay runs in reverse, so each image has other batch mates
        order = list(range(n))[:: -1 if name == "replay again" else 1]
        drawn = pm.invoke_t2i_batch(
            GENERATOR,
            [inputs[which][j] for j in order],
            [seeds[seed][j] for j in order],
        )
        pngs[name] = [drawn[order.index(j)] for j in range(n)]
        print(f"[{captioner}] drew {name} ({i + 1}/{len(GENERATED)}), "
              f"{time.time() - t0:.0f} s", flush=True)  # fmt: skip
    pm.unload_all_models()

    avifs = {name: [to_avif(p) for p in images] for name, images in pngs.items()}
    avifs[RECAPTIONED] = [to_avif(p, LOWER_QUALITY) for p in pngs["replay"]]
    for name, images in avifs.items():
        for j, image in enumerate(images):
            (out / "images" / f"{j:02d} {name}.avif").write_bytes(image)
    replay = [pixels(p) for p in pngs["replay"]]
    pixel_rms = {
        name: [
            float(np.sqrt(np.mean((pixels(p) - replay[j]) ** 2)))
            for j, p in enumerate(images)
        ]
        for name, images in pngs.items()
    }
    del pngs, replay

    pm.load_model(captioner)
    pm.swap_to_gpu(captioner)
    captions: dict[str, list[str]] = {}
    for i, (name, images) in enumerate(avifs.items()):
        order = list(range(n))[:: -1 if name == "replay again" else 1]
        texts = pm.invoke_i2t_batch(
            captioner, [base64.b64encode(images[j]).decode() for j in order]
        )
        captions[name] = [texts[order.index(j)] for j in range(n)]
        print(f"[{captioner}] captioned {name} ({i + 1}/{len(avifs)}), "
              f"{time.time() - t0:.0f} s", flush=True)  # fmt: skip
    pm.unload_all_models()

    pm.load_model(EMBEDDER)
    np.savez(
        out / "vectors.npz",
        **{f"out {name}": embed(pm, texts) for name, texts in captions.items()},
        **{f"in {name}": embed(pm, texts) for name, texts in inputs.items()},
        around=np.stack([r["around"] for r in rows]),
    )
    pm.unload_all_models()
    (out / "captions.json").write_text(
        json.dumps(
            {
                "network": [GENERATOR, captioner],
                "text_state": STATE,
                "steps": [
                    {k: r[k] for k in ("run_id", "prompt", "run_number", "seed")}
                    for r in rows
                ],
                "seeds": seeds,
                "inputs": inputs,
                "captions": captions,
                "stored_caption_out": [r["caption_out"] for r in rows],
                "pixel_rms": pixel_rms,
            },
            indent=1,
        )
    )


def stored_images(captioner: str) -> list[bytes]:
    """The image each replayed step produced in the run, in `stored`'s order."""
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=60)
    network = json.dumps([GENERATOR, captioner], separators=(",", ":"))
    return [
        image
        for (image,) in con.execute(
            "select i.output_image from runs r join invocations i on i.run_id = r.id "
            "where r.experiment_id like ? and r.network = ? and i.sequence_number = ? "
            "order by r.initial_prompt, r.run_number",
            (EXPERIMENT + "%", network, 2 * STATE + 2),
        )
    ]


def avif_pixels(avif: bytes) -> np.ndarray:
    image = pyvips.Image.new_from_buffer(avif, "")
    return image.numpy()[..., :3].astype(np.float32) / 255.0


def recaption_stored(captioner: str) -> None:
    import panic_models as pm

    out = RAW / captioner
    images = stored_images(captioner)
    n = len(images)
    replayed = [
        (out / "images" / f"{j:02d} replay.avif").read_bytes() for j in range(n)
    ]
    pixel_rms = [
        float(np.sqrt(np.mean((avif_pixels(a) - avif_pixels(b)) ** 2)))
        for a, b in zip(images, replayed, strict=True)
    ]
    b64 = [base64.b64encode(image).decode() for image in images]
    pm.setup()
    pm.load_model(captioner)
    pm.swap_to_gpu(captioner)
    once = pm.invoke_i2t_batch(captioner, b64)
    again = pm.invoke_i2t_batch(captioner, b64[::-1])[::-1]
    pm.unload_all_models()
    pm.load_model(EMBEDDER)
    np.savez(out / "stored.npz", once=embed(pm, once), again=embed(pm, again))
    pm.unload_all_models()
    (out / "stored.json").write_text(
        json.dumps(
            {
                "captions": once,
                "captions_again": again,
                "replayed_image_against_stored_pixel_rms": pixel_rms,
                "replayed_image_is_the_stored_bytes": [
                    a == b for a, b in zip(images, replayed, strict=True)
                ],
            },
            indent=1,
        )
    )


def summarise_stored(captioner: str, raw: dict, z) -> dict | None:
    out = RAW / captioner
    if not (out / "stored.json").exists():
        return None
    kept = json.loads((out / "stored.json").read_text())
    v = np.load(out / "stored.npz")
    was = raw["stored_caption_out"]
    return {
        "captioned_again_gives_the_stored_caption": int(
            sum(a == b for a, b in zip(kept["captions"], was, strict=True))
        ),
        "captioned_again_distance_from_the_stored_caption": float(
            cosine(v["once"], z["in one step on"]).mean()
        ),
        "captioned_twice_gives_one_caption": int(
            sum(
                a == b
                for a, b in zip(kept["captions"], kept["captions_again"], strict=True)
            )
        ),
        "replayed_image_is_the_stored_bytes": int(
            sum(kept["replayed_image_is_the_stored_bytes"])
        ),
        "replayed_image_against_stored_pixel_rms": spread(
            np.array(kept["replayed_image_against_stored_pixel_rms"])
        ),
        "replay_caption_distance_from_stored_image_captioned_again": float(
            cosine(z["out replay"], v["once"]).mean()
        ),
    }


def unit(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 1.0 - np.einsum("nd,nd->n", unit(a), unit(b))


def spread(values: np.ndarray) -> dict:
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "quartiles": [float(q) for q in np.quantile(values, [0.25, 0.75])],
    }


def summarise_network(captioner: str) -> dict:
    out = RAW / captioner
    raw = json.loads((out / "captions.json").read_text())
    z = np.load(out / "vectors.npz")
    captions, inputs = raw["captions"], raw["inputs"]
    n = len(raw["steps"])

    around = unit(z["around"])  # (run, state, dim)
    step = 1.0 - np.einsum("rtd,rtd->rt", around[:, :-1], around[:, 1:])
    two = 1.0 - np.einsum("rtd,rtd->rt", around[:, :-2], around[:, 2:])
    own = {
        "text_states": [STATE - AROUND, STATE + AROUND],
        "step": float(step.mean()),
        "two_steps": float(two.mean()),
        "jitter": float(2 * step.mean() - two.mean()),
    }

    which = {name: w for name, w, _ in GENERATED} | {RECAPTIONED: "stored"}
    rows = {}
    for name in [*(g[0] for g in GENERATED[1:]), RECAPTIONED]:
        d = cosine(z[f"out {name}"], z["out replay"])
        changed_in = cosine(z[f"in {which[name]}"], z["in stored"])
        rows[name] = {
            "caption_distance_from_replay": spread(d),
            "as_a_share_of_the_runs_jitter": float(d.mean() / own["jitter"]),
            "as_a_share_of_the_runs_step": float(d.mean() / own["step"]),
            "captions_identical_to_replay": int(
                sum(
                    a == b
                    for a, b in zip(captions[name], captions["replay"], strict=True)
                )
            ),
            "input_distance_from_stored_caption": float(changed_in.mean()),
            "input_words_removed": float(
                np.mean(
                    [
                        len(a.split()) - len(b.split())
                        for a, b in zip(
                            inputs["stored"], inputs[which[name]], strict=True
                        )
                    ]
                )
            ),
            "pixel_rms_from_replay": (
                spread(np.array(raw["pixel_rms"][name]))
                if name in raw["pixel_rms"]
                else None
            ),
        }
    between = cosine(z["out new seed"], z["out another new seed"])
    return {
        "network": raw["network"],
        "steps": n,
        "text_state": raw["text_state"],
        "words_per_caption": float(np.mean([len(c.split()) for c in inputs["stored"]])),
        "the_runs_own": own,
        "replay_reproduces_the_stored_caption": int(
            sum(
                a == b
                for a, b in zip(
                    captions["replay"], raw["stored_caption_out"], strict=True
                )
            )
        ),
        "replay_distance_from_the_stored_caption": float(
            cosine(z["out replay"], z["in one step on"]).mean()
        ),
        "two_new_seeds_apart": spread(between),
        "the_stored_image": summarise_stored(captioner, raw, z),
        "conditions": rows,
    }


def summarise() -> None:
    result = {
        "experiment": EXPERIMENT,
        "generator": GENERATOR,
        "avif_quality": [QUALITY, LOWER_QUALITY],
        "networks": {
            c: summarise_network(c)
            for c in CAPTIONERS
            if (RAW / c / "captions.json").exists()
        },
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    for captioner, r in result["networks"].items():
        own = r["the_runs_own"]
        print(
            f"\n{GENERATOR} + {captioner}: {r['steps']} steps at state {r['text_state']}, "
            f"{r['words_per_caption']:.0f} words a caption"
        )
        print(
            f"the runs' own step {own['step']:.3f}, two steps {own['two_steps']:.3f}, "
            f"jitter {own['jitter']:.3f}"
        )
        print(
            f"replay gives the stored caption in {r['replay_reproduces_the_stored_caption']} "
            f"of {r['steps']} (mean distance {r['replay_distance_from_the_stored_caption']:.3f}); "
            f"two new seeds are {r['two_new_seeds_apart']['mean']:.3f} apart"
        )
        print(
            f"{'':18}{'caption':>9}{'/jitter':>9}{'same':>6}{'input':>8}{'pixels':>8}"
        )
        for name, c in r["conditions"].items():
            px = c["pixel_rms_from_replay"]
            print(
                f"{name:18}{c['caption_distance_from_replay']['mean']:9.3f}"
                f"{c['as_a_share_of_the_runs_jitter']:9.2f}"
                f"{c['captions_identical_to_replay']:6d}"
                f"{c['input_distance_from_stored_caption']:8.3f}"
                + (f"{px['mean']:8.3f}" if px else f"{'':>8}")
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("captioner", choices=CAPTIONERS)
    p = sub.add_parser("stored")
    p.add_argument("captioner", choices=CAPTIONERS)
    sub.add_parser("summarise")
    args = parser.parse_args()
    if args.command == "run":
        run(args.captioner)
    elif args.command == "stored":
        recaption_stored(args.captioner)
    else:
        summarise()


if __name__ == "__main__":
    main()
